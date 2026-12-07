"""Run every system on the benchmark, tune on the tuning split only, report on held-out.

Outputs results/results.json and results/results.md. No LLM is called here: this measures
RETRIEVAL (page-level). Answer generation is not part of this benchmark (see METHODS.md).
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import corpus
from .scoring import (auroc, best_threshold, bootstrap_ci, first_gold_rank, minmax_scale, paired_bootstrap_diff,
                      ranks_from_scores, reciprocal, retrieval_metrics, route_query, rrf, weighted_fusion)

RES = corpus.ROOT / "results"
QFILE = corpus.ROOT / "benchmark" / "questions.json"
CE_TOPN = 20


def load_questions() -> List[Dict]:
    return json.loads(QFILE.read_text(encoding="utf-8"))["questions"]


# ----------------------------------------------------------------------------- evaluation helpers
def gold_indices(q: Dict, pids: List[str]) -> List[int]:
    m = {p: i for i, p in enumerate(pids)}
    return [m[corpus.page_id(g["doc"], g["page"])] for g in q["gold"]]


def rank_of_gold(score_row: np.ndarray, gold_idx: List[int]) -> Optional[int]:
    order = np.argsort(-score_row, kind="stable")
    pos = {int(p): r for r, p in enumerate(order, 1)}
    r = min(pos[g] for g in gold_idx)
    return r


def summarise(ranks: List[Optional[int]]) -> Dict[str, float]:
    m = retrieval_metrics(ranks)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


# ----------------------------------------------------------------------------- tuning
def simplex_grid(n: int, step: float = 0.1):
    k = int(round(1 / step))
    for c in itertools.product(range(k + 1), repeat=n - 1):
        if sum(c) <= k:
            w = list(c) + [k - sum(c)]
            yield tuple(x * step for x in w)


def tune_weights(signals: List[np.ndarray], gold: List[List[int]], idx: List[int], step: float = 0.1) -> Tuple[Tuple[float, ...], float]:
    """Pick simplex weights maximising MRR on the questions in idx (tuning split only)."""
    best, best_w = -1.0, None
    scaled = [np.stack([minmax_scale(s[i]) for i in range(s.shape[0])]) for s in signals]
    for w in simplex_grid(len(signals), step):
        mrr = 0.0
        for i in idx:
            f = sum(wj * sc[i] for wj, sc in zip(w, scaled))
            mrr += reciprocal(rank_of_gold(f, gold[i]))
        mrr /= max(len(idx), 1)
        if mrr > best + 1e-9:
            best, best_w = mrr, w
    return best_w, best


# ----------------------------------------------------------------------------- main
def run(index, verbose: bool = True) -> Dict:
    qs = load_questions()
    pids = index.pids
    queries = [q["question"] for q in qs]
    ans = [i for i, q in enumerate(qs) if q["qtype"] != "unanswerable"]
    unans = [i for i, q in enumerate(qs) if q["qtype"] == "unanswerable"]
    tune = [i for i in ans if qs[i]["split"] == "tune"]
    held = [i for i in ans if qs[i]["split"] == "heldout"]
    gold = [gold_indices(q, pids) if q["gold"] else [] for q in qs]
    index.timing.clear()
    sig = index.signals(queries)
    n_q = len(qs)

    systems: Dict[str, np.ndarray] = {}      # name -> (nq x P) final scores
    notes: Dict[str, str] = {}
    comps: Dict[str, List[str]] = {}         # latency components used

    def add(name, mat, note, used):
        systems[name], notes[name], comps[name] = mat, note, used

    fuse = lambda sl, w: np.stack([weighted_fusion([s[i] for s in sl], w) for i in range(n_q)])  # noqa: E731
    A, C = sig["dense_ocr"], sig["clip"]
    # ---- award-version retrieval and its ablations (all page-level, OCR text) --------------
    add("A0 award: OCR+MiniLM / CLIP 50-50", fuse([A, C], [.5, .5]), "award formula, no captions (no Groq key)", ["clip_encode", "minilm_encode", "clip_dot", "dense_page_dot"])
    add("A1 text-only (OCR+MiniLM)", A, "ablation", ["minilm_encode", "dense_page_dot"])
    add("A2 image-only (CLIP)", C, "ablation", ["clip_encode", "clip_dot"])
    for wt in (0.2, 0.3, 0.7, 0.8):
        add(f"A3 fused text={wt:.1f}/image={1-wt:.1f}", fuse([A, C], [wt, 1 - wt]), "ablation: fusion weight sweep", ["clip_encode", "minilm_encode", "clip_dot", "dense_page_dot"])
    # ---- text sources / baselines -------------------------------------------------------------
    add("B1 BM25 on OCR text", sig["bm25_ocr"], "baseline", ["bm25_ocr"])
    add("B2 BM25 on PDF text layer", sig["bm25_layer"], "extension: text layer instead of OCR", ["bm25_layer"])
    add("B3 BM25 on layer + table rows", sig["bm25_layer_tables"], "extension: find_tables rows appended", ["bm25_layer_tables"])
    add("B4 BM25 on layer + OCR", sig["bm25_merged"], "extension", ["bm25_merged"])
    add("B5 MiniLM page-level on text layer", sig["dense_layer"], "extension", ["minilm_encode", "dense_page_dot"])
    add("B6 MiniLM chunk-level (layer+OCR)", sig["dchunk_merged"], "extension: 90-word chunks, max-pool", ["minilm_encode", "dense_chunk_dot"])
    # ---- hybrids ------------------------------------------------------------------------------------
    H = [sig["bm25_merged"], sig["dchunk_merged"]]
    add("C1 RRF(BM25, MiniLM chunks)", np.stack([rrf([s[i] for s in H]) for i in range(n_q)]), "extension: rank fusion k=60", ["minilm_encode", "bm25_merged", "dense_chunk_dot"])
    H3 = H + [C]
    add("C2 RRF(BM25, MiniLM chunks, CLIP)", np.stack([rrf([s[i] for s in H3]) for i in range(n_q)]), "extension", ["clip_encode", "clip_dot", "minilm_encode", "bm25_merged", "dense_chunk_dot"])
    w2, m2 = tune_weights(H, gold, tune)
    add(f"C3 weighted BM25/MiniLM w={w2[0]:.1f}/{w2[1]:.1f} (tuned)", fuse(H, w2), f"extension: weights tuned on tune split (tune MRR {m2:.3f})", ["minilm_encode", "bm25_merged", "dense_chunk_dot"])
    w3, m3 = tune_weights(H3, gold, tune)
    add(f"C4 weighted BM25/MiniLM/CLIP w={w3[0]:.1f}/{w3[1]:.1f}/{w3[2]:.1f} (tuned)", fuse(H3, w3), f"extension: weights tuned on tune split (tune MRR {m3:.3f})", ["clip_encode", "clip_dot", "minilm_encode", "bm25_merged", "dense_chunk_dot"])
    best_hybrid_name = f"C4 weighted BM25/MiniLM/CLIP w={w3[0]:.1f}/{w3[1]:.1f}/{w3[2]:.1f} (tuned)" if m3 > m2 + 1e-9 else f"C3 weighted BM25/MiniLM w={w2[0]:.1f}/{w2[1]:.1f} (tuned)"
    # ---- query-type routing -------------------------------------------------------------------
    routes = [route_query(q) for q in queries]
    r_w: Dict[str, Tuple[float, ...]] = {}
    routed = np.zeros_like(systems[best_hybrid_name])
    for rt in ("visual", "table", "text"):
        idx_t = [i for i in tune if routes[i] == rt]
        if len(idx_t) >= 8:
            r_w[rt], _ = tune_weights(H3, gold, idx_t)
        else:
            r_w[rt] = w3                       # too few tuning questions: fall back to global weights
    for i in range(n_q):
        routed[i] = weighted_fusion([s[i] for s in H3], r_w[routes[i]])
    add("D1 routed weights per query type", routed, f"extension: router rules; weights {r_w}", ["clip_encode", "clip_dot", "minilm_encode", "bm25_merged", "dense_chunk_dot"])
    # ---- cross-encoder re-rank of the top-20 of the best hybrid ----------------------------------
    base = systems[best_hybrid_name]
    ce_only = np.full_like(base, -1e9); ce_rrf = np.full_like(base, -1e9)
    ce_raw_top = np.zeros(n_q, dtype=np.float32)
    for i in range(n_q):
        cand = np.argsort(-base[i], kind="stable")[:CE_TOPN]
        s = index.ce_scores(queries[i], cand)
        ce_raw_top[i] = float(s.max())
        ce_only[i, cand] = s
        rr = 1.0 / (60 + ranks_from_scores(s)) + 1.0 / (60 + np.arange(1, len(cand) + 1))
        ce_rrf[i, cand] = rr
    add("E1 hybrid + cross-encoder re-rank (top-20)", ce_only, "extension: ms-marco-MiniLM-L-6 cross-encoder, order by CE only", ["clip_encode", "clip_dot", "minilm_encode", "bm25_merged", "dense_chunk_dot", "ce_rerank"])
    add("E2 hybrid + CE, RRF-combined with hybrid rank", ce_rrf, "extension", ["clip_encode", "clip_dot", "minilm_encode", "bm25_merged", "dense_chunk_dot", "ce_rerank"])

    # ---- aggregate ---------------------------------------------------------------------------------------
    comp_ms = {k: float(np.mean(v)) for k, v in index.timing.items()}
    report: Dict = {"n_pages": len(pids), "n_docs": len({p["doc"] for p in index.pages}),
                    "n_questions": len(qs), "n_answerable": len(ans), "n_unanswerable": len(unans),
                    "n_tune": len(tune), "n_heldout": len(held),
                    "tuned": {"C3": list(w2), "C4": list(w3), "routed": {k: list(v) for k, v in r_w.items()}},
                    "systems": {}}
    per_q_rr: Dict[str, Dict[int, float]] = {}
    for name, mat in systems.items():
        ranks = {i: rank_of_gold(mat[i], gold[i]) for i in ans}
        per_q_rr[name] = {i: reciprocal(r) for i, r in ranks.items()}
        by_type = {t: summarise([ranks[i] for i in ans if qs[i]["qtype"] == t]) for t in ("text", "table", "figure")}
        by_type_held = {t: summarise([ranks[i] for i in held if qs[i]["qtype"] == t]) for t in ("text", "table", "figure")}
        lo, hi = bootstrap_ci([per_q_rr[name][i] for i in held])
        report["systems"][name] = {
            "note": notes[name], "tune": summarise([ranks[i] for i in tune]), "heldout": summarise([ranks[i] for i in held]),
            "all": summarise([ranks[i] for i in ans]), "heldout_MRR_CI95": [round(lo, 3), round(hi, 3)],
            "by_type_all": by_type, "by_type_heldout": by_type_held,
            "latency_ms_per_query": round(sum(comp_ms.get(c, 0.0) for c in comps[name]), 1),
        }
    base_name = "A0 award: OCR+MiniLM / CLIP 50-50"
    report["paired_vs_award_heldout_MRR"] = {}
    for name in systems:
        d, lo, hi = paired_bootstrap_diff([per_q_rr[name][i] for i in held], [per_q_rr[base_name][i] for i in held])
        report["paired_vs_award_heldout_MRR"][name] = [round(d, 3), round(lo, 3), round(hi, 3)]
    report["latency_components_ms"] = {k: round(v, 2) for k, v in comp_ms.items()}
    report["ocr_sec_per_page_mean"] = _mean_ocr_time()
    report["best_hybrid"] = best_hybrid_name
    # ---- abstention signals (answerable vs unanswerable), threshold tuned on tune split only ------------------
    qt_max = {}
    for key, vals in {"ce_top_logit": ce_raw_top,
                      "dense_chunk_top_cos": np.array([sig["dchunk_merged"][i].max() for i in range(n_q)]),
                      "bm25_top_norm": np.array([sig["bm25_merged"][i].max() / max(1, len(queries[i].split())) for i in range(n_q)])}.items():
        t_pos = [vals[i] for i in ans if qs[i]["split"] == "tune"]; t_neg = [vals[i] for i in unans if qs[i]["split"] == "tune"]
        h_pos = [vals[i] for i in held]; h_neg = [vals[i] for i in unans if qs[i]["split"] == "heldout"]
        thr, ba = best_threshold(t_pos, t_neg)
        report.setdefault("abstention", {})[key] = {
            "threshold_from_tune": round(thr, 4), "tune_balanced_acc": round(ba, 3),
            "heldout_AUROC": round(auroc(h_pos, h_neg), 3) if h_neg else None,
            "heldout_answerable_kept": round(float(np.mean([v >= thr for v in h_pos])), 3) if h_pos else None,
            "heldout_unanswerable_refused": round(float(np.mean([v < thr for v in h_neg])), 3) if h_neg else None,
            "n_heldout_unanswerable": len(h_neg)}
    RES.mkdir(exist_ok=True)
    (RES / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RES / "results.md").write_text(render_md(report), encoding="utf-8")
    # per-question dump for error analysis
    dump = []
    for i in ans:
        row = {"id": qs[i]["id"], "split": qs[i]["split"], "qtype": qs[i]["qtype"], "question": qs[i]["question"], "gold": [pids[g] for g in gold[i]]}
        for name in (base_name, best_hybrid_name, "E1 hybrid + cross-encoder re-rank (top-20)"):
            row[name] = rank_of_gold(systems[name][i], gold[i])
        dump.append(row)
    (RES / "per_question.json").write_text(json.dumps(dump, indent=1), encoding="utf-8")
    return report


def _mean_ocr_time() -> Optional[float]:
    f = corpus.CACHE / "ocr_times.json"
    if not f.exists():
        return None
    v = list(json.loads(f.read_text()).values())
    return round(float(np.mean(v)), 2) if v else None


def render_md(r: Dict) -> str:
    L = [f"# Benchmark results\n",
         f"Corpus: {r['n_docs']} public Infineon PDFs, {r['n_pages']} pages (first 30 pages per document). "
         f"Questions: {r['n_questions']} ({r['n_answerable']} answerable + {r['n_unanswerable']} unanswerable); "
         f"answerable split into {r['n_tune']} tuning / {r['n_heldout']} held-out (split by document).\n",
         "All numbers below are page-level retrieval over the WHOLE corpus (a question must find the right page among "
         f"{r['n_pages']}). R@k = fraction of questions with a gold page in the top k. Held-out is what to quote; "
         "tuning-split numbers are shown because weights were fitted there.\n",
         "| System | Held-out R@1 | R@3 | R@5 | MRR [95% CI] | Δ MRR vs award (paired, 95% CI) | Tune MRR | All-Q MRR | ms/query |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, s in r["systems"].items():
        h = s["heldout"]; d = r["paired_vs_award_heldout_MRR"][name]
        L.append(f"| {name} | {h['R@1']:.3f} | {h['R@3']:.3f} | {h['R@5']:.3f} | {h['MRR']:.3f} [{s['heldout_MRR_CI95'][0]:.2f}, {s['heldout_MRR_CI95'][1]:.2f}] "
                 f"| {d[0]:+.3f} [{d[1]:+.2f}, {d[2]:+.2f}] | {s['tune']['MRR']:.3f} | {s['all']['MRR']:.3f} | {s['latency_ms_per_query']} |")
    L += ["", "## Per question type (all answerable questions; held-out only in results.json)", "",
          "| System | text R@3 | table R@3 | figure R@3 | text MRR | table MRR | figure MRR |", "|---|---|---|---|---|---|---|"]
    for name, s in r["systems"].items():
        b = s["by_type_all"]
        L.append(f"| {name} | " + " | ".join(f"{b[t]['R@3']:.3f}" for t in ("text", "table", "figure")) + " | " + " | ".join(f"{b[t]['MRR']:.3f}" for t in ("text", "table", "figure")) + " |")
    ns = {t: r["systems"][next(iter(r['systems']))]["by_type_all"][t]["n"] for t in ("text", "table", "figure")}
    L += ["", f"Questions per type (all splits): {ns}", "", "## Abstention signals (answerable vs unanswerable)", "",
          "Threshold chosen on the tuning split; AUROC / kept / refused on held-out.", "",
          "| Signal | thr | tune bal.acc | held-out AUROC | answerable kept | unanswerable refused | n unans. held-out |", "|---|---|---|---|---|---|---|"]
    for k, a in r["abstention"].items():
        L.append(f"| {k} | {a['threshold_from_tune']} | {a['tune_balanced_acc']} | {a['heldout_AUROC']} | {a['heldout_answerable_kept']} | {a['heldout_unanswerable_refused']} | {a['n_heldout_unanswerable']} |")
    L += ["", "## Latency components (mean ms per query, CPU)", "", "```", json.dumps(r["latency_components_ms"], indent=1), "```",
          f"\nEasyOCR indexing cost: {r['ocr_sec_per_page_mean']} s/page (mean, measured while the CPU was heavily loaded by other jobs; not a representative speed). PDF text layer extraction is ~milliseconds/page.",
          f"\nTuned weights: {json.dumps(r['tuned'])}\n"]
    return "\n".join(L)
