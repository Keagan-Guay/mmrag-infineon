"""Extension: cited, abstaining answers with a rule-based faithfulness check.

Retrieval: hybrid (BM25 + MiniLM chunks + CLIP) with the weights tuned on the tuning split
(read from results/results.json): system C4 in bench.py, the one with the best tuning-split MRR.
Citations: document, page, and the text-layer block (bbox in PDF points) that best overlaps the query.
Abstention: refuse when the cross-encoder's top logit over the top 20 pages is below the threshold chosen on the tuning split.
Generation: optional Groq call, key ONLY from the environment (GROQ_API_KEY); without it the demo
returns the cited passages (extractive) and says so.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

from . import corpus
from .scoring import faithfulness_check, tokenize, weighted_fusion

GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"   # same model as the award version


def load_settings() -> Dict:
    f = corpus.ROOT / "results" / "results.json"
    if not f.exists():
        return {"weights": (0.4, 0.4, 0.2), "abstain_thr": None}
    r = json.loads(f.read_text(encoding="utf-8"))
    w = r["tuned"]["C4"]
    return {"weights": tuple(w), "abstain_thr": r["abstention"]["ce_top_logit"]["threshold_from_tune"]}


def best_block(page: Dict, query: str) -> Optional[Dict]:
    """Text-layer block of the page with most query-token overlap (the 'region' we cite)."""
    q = set(tokenize(query))
    best, best_s = None, 0
    for b in page.get("blocks", []):
        s = len(q & set(tokenize(b["text"])))
        if s > best_s:
            best, best_s = b, s
    return best


def retrieve(index, query: str, top_k: int = 3, check_confidence: bool = True) -> Dict:
    st = load_settings()
    sig = index.signals([query])
    fused = weighted_fusion([sig["bm25_merged"][0], sig["dchunk_merged"][0], sig["clip"][0]], st["weights"])
    order = np.argsort(-fused, kind="stable")
    conf = None
    if check_confidence:
        # The cross-encoder is used ONLY as the abstain signal: re-ordering with it did not help consistently.
        conf = float(index.ce_scores(query, order[:20]).max())
    hits = []
    for pi in order[:top_k]:
        p = index.pages[int(pi)]
        b = best_block(p, query)
        hits.append({"pid": p["pid"], "doc": p["doc"], "page": p["page"], "png": str(corpus.CACHE / p["png"]),
                     "region_bbox_pt": b["bbox"] if b else None, "region_text": b["text"][:300] if b else "",
                     "text": index.texts["merged"][int(pi)]})
    abstain = bool(conf is not None and st["abstain_thr"] is not None and conf < st["abstain_thr"])
    return {"hits": hits, "confidence": conf, "abstain": abstain, "threshold": st["abstain_thr"]}


def answer(index, query: str, use_llm: bool = False) -> Dict:
    r = retrieve(index, query)
    if r["abstain"]:
        return {**r, "answer": "I can't answer this from the indexed documents (retrieval confidence below threshold).", "faithfulness": None, "mode": "abstain"}
    cites = [f"[{h['doc']} p.{h['page']}]" for h in r["hits"]]
    ctx = "\n\n".join(f"{c}\n{h['text'][:1800]}" for c, h in zip(cites, r["hits"]))
    key = os.environ.get("GROQ_API_KEY")
    if use_llm and key:
        from groq import Groq
        prompt = ("Answer ONLY from the context. Cite sources as [doc p.N]. If the context does not contain the answer, say so.\n\n"
                  f"Context:\n{ctx}\n\nQuestion: {query}\nAnswer:")
        resp = Groq(api_key=key).chat.completions.create(model=GROQ_MODEL, temperature=0, max_tokens=400,
                                                          messages=[{"role": "user", "content": prompt}])
        text, mode = resp.choices[0].message.content.strip(), "llm"
    else:
        h = r["hits"][0]
        text, mode = f"(no LLM: closest passage on the top page, not a composed answer) {h['region_text']} {cites[0]}", "extractive"
    # The number check is only meaningful for generated text; a copied passage passes trivially.
    return {**r, "answer": text, "faithfulness": faithfulness_check(text, ctx) if mode == "llm" else None, "mode": mode}
