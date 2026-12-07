"""Pure-numpy retrieval maths. No models, no network: everything here is unit-tested.

Contents: tokenizer, BM25, min-max fusion (identical to the award formula),
reciprocal-rank fusion, ranking metrics with bootstrap CIs, query-type router,
chunking, abstention score helpers and a rule-based faithfulness check.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- text
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+")


def tokenize(text: str) -> List[str]:
    """Lower-case; numbers (incl. decimals) and letter runs are separate tokens.
    '650 V' -> ['650','v'], 'R_DS(on)' -> ['r','ds','on'], 'IPDQ60R016CM8' -> ['ipdq','60','r','016','cm','8'].
    """
    return _TOKEN_RE.findall((text or "").lower())


def chunk_words(text: str, size: int = 90, stride: int = 60) -> List[str]:
    """Overlapping word windows. A page with <= size words is a single chunk."""
    words = (text or "").split()
    if len(words) <= size:
        return [" ".join(words)] if words else [""]
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
        i += stride
    return out


# --------------------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25 over pre-tokenised documents (k1=1.5, b=0.75, Lucene-style idf >= 0)."""

    def __init__(self, docs_tokens: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        self.tf = [Counter(d) for d in docs_tokens]
        self.dl = np.array([len(d) for d in docs_tokens], dtype=np.float64)
        self.avgdl = float(self.dl.mean()) if self.n else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: math.log(1.0 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float64)
        if not self.n:
            return s
        for t in set(query_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.dl[i] / (self.avgdl or 1.0))
                    s[i] += idf * f * (self.k1 + 1) / denom
        return s


# --------------------------------------------------------------------------- fusion
def minmax_scale(x: np.ndarray) -> np.ndarray:
    """Verbatim copy of MMRAGBackend._minmax_scale from the award backend.py."""
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-8:
        s = float(np.sum(np.abs(x)))
        return (np.abs(x) / s).astype(np.float32) if s > 1e-12 else np.ones_like(x) / len(x)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def weighted_fusion(score_lists: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Award-style fusion generalised to n signals: sum_i w_i * minmax(score_i)."""
    out = np.zeros_like(np.asarray(score_lists[0], dtype=np.float32))
    for s, w in zip(score_lists, weights):
        if w:
            out = out + np.float32(w) * minmax_scale(s)
    return out


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """1-based rank of every item (ties broken by index, like np.argsort on -scores)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    r = np.empty(len(order), dtype=np.int64)
    r[order] = np.arange(1, len(order) + 1)
    return r


def rrf(score_lists: Sequence[np.ndarray], k: int = 60, weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """Reciprocal rank fusion: sum_i w_i / (k + rank_i)."""
    weights = weights or [1.0] * len(score_lists)
    out = np.zeros(len(score_lists[0]), dtype=np.float64)
    for s, w in zip(score_lists, weights):
        out += w / (k + ranks_from_scores(s))
    return out


def page_scores_from_chunks(chunk_scores: np.ndarray, chunk_page: np.ndarray, n_pages: int) -> np.ndarray:
    """Max-pool chunk scores to page scores (pages with no chunk get the global minimum)."""
    out = np.full(n_pages, float(np.min(chunk_scores)) if len(chunk_scores) else 0.0, dtype=np.float32)
    np.maximum.at(out, chunk_page, chunk_scores.astype(np.float32))
    return out


# --------------------------------------------------------------------------- metrics
def first_gold_rank(ranked_ids: Sequence[str], gold: Iterable[str]) -> Optional[int]:
    g = set(gold)
    for i, pid in enumerate(ranked_ids, 1):
        if pid in g:
            return i
    return None


def retrieval_metrics(ranks: Sequence[Optional[int]], ks=(1, 3, 5)) -> Dict[str, float]:
    """ranks: rank of first gold page for each answerable question (None = not retrieved)."""
    n = len(ranks)
    if n == 0:
        return {**{f"R@{k}": float("nan") for k in ks}, "MRR": float("nan"), "n": 0}
    m = {f"R@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    m["MRR"] = sum((1.0 / r) for r in ranks if r is not None) / n
    m["n"] = n
    return m


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 4000, seed: int = 0) -> Tuple[float, float, float]:
    """mean(a-b) with a 95% paired-bootstrap CI over questions."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    return float(d.mean()), lo, hi


def reciprocal(r: Optional[int]) -> float:
    return 0.0 if r is None else 1.0 / r


# --------------------------------------------------------------------------- router
_VISUAL_RE = re.compile(
    r"\b(figure|fig\.?|diagram|plot|curve|graph|chart|schematic|waveform|illustrat\w*|picture|shown in|drawn|"
    r"block diagram|circuit|layout|footprint|outline|dimension\w*|pinout|pin configuration|safe operating area|soa)\b", re.I)
_TABLE_RE = re.compile(
    r"\b(table|parameter|maximum rating\w*|typical|min(?:imum)?|max(?:imum)?|value|limit|"
    r"how (?:much|many|high|low|long|large)|what is the .*\b(?:resistance|voltage|current|charge|capacitance|frequency|"
    r"temperature|delay|time|power|rating))\b", re.I)


def route_query(query: str) -> str:
    """Rule-based query-type router -> 'visual' | 'table' | 'text'.
    Deliberately simple and inspectable; visual cues win because a figure question rarely
    is answered by a spec-table row."""
    if _VISUAL_RE.search(query or ""):
        return "visual"
    if _TABLE_RE.search(query or "") or re.search(r"\d", query or ""):
        return "table"
    return "text"


# --------------------------------------------------------------------------- abstention
def abstain_decision(confidence: float, threshold: float) -> bool:
    """True = refuse to answer (confidence strictly below threshold)."""
    return confidence < threshold


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(score_pos > score_neg), ties 0.5. pos = answerable confidences, neg = unanswerable."""
    if not len(pos) or not len(neg):
        return float("nan")
    p = np.asarray(pos)[:, None]
    n = np.asarray(neg)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def best_threshold(conf_answerable: Sequence[float], conf_unanswerable: Sequence[float]) -> Tuple[float, float]:
    """Threshold maximising balanced accuracy (abstain iff conf < t). Returns (t, balanced_acc)."""
    pos, neg = np.asarray(conf_answerable), np.asarray(conf_unanswerable)
    cands = np.unique(np.concatenate([pos, neg]))
    best = (float(cands[0]) if len(cands) else 0.0, 0.0)
    for t in np.concatenate([cands, [cands.max() + 1e-6]]) if len(cands) else []:
        tpr = float((pos >= t).mean()) if len(pos) else 0.0        # answerable kept
        tnr = float((neg < t).mean()) if len(neg) else 0.0         # unanswerable refused
        ba = 0.5 * (tpr + tnr)
        if ba > best[1] + 1e-12:
            best = (float(t), ba)
    return best


# --------------------------------------------------------------------------- faithfulness
_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?")


def _norm_num(s: str) -> str:
    s = s.replace(",", ".").lstrip("+")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def numbers_in(text: str) -> List[str]:
    return [_norm_num(m) for m in _NUM_RE.findall(text or "")]


def faithfulness_check(answer: str, context: str) -> Dict[str, object]:
    """Rule-based, deliberately narrow: every number quoted in the answer should occur in the
    retrieved context. It catches invented figures; it does NOT judge reasoning or wording.
    Returns {'supported': bool|None, 'unsupported_numbers': [...], 'n_numbers': int}.
    supported=None when the answer contains no numbers (check not applicable)."""
    nums = numbers_in(answer)
    if not nums:
        return {"supported": None, "unsupported_numbers": [], "n_numbers": 0}
    ctx = set(numbers_in(context))
    bad = sorted({n for n in nums if n not in ctx})
    return {"supported": not bad, "unsupported_numbers": bad, "n_numbers": len(nums)}
