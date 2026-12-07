"""Index over the benchmark corpus + per-signal score matrices.

A "signal" is one (queries x pages) score matrix:
  clip            CLIP ViT-B/32 text-query vs page-image embedding   (award image signal)
  dense_ocr       multi-qa-MiniLM, whole-page OCR text                (award text signal)
  dense_layer     MiniLM, whole-page PDF text layer
  dchunk_merged   MiniLM, max over ~90-word chunks of layer+OCR text
  bm25_ocr / bm25_layer / bm25_merged / bm25_layer_tables
Systems (systems.py) are then just formulas over these matrices.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Sequence

import numpy as np

from . import corpus
from .scoring import BM25, chunk_words, page_scores_from_chunks, tokenize

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
TEXT_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"   # same as award
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SRC = ("ocr", "layer", "layer_tables", "merged")


def page_text(p: Dict, ocr: Dict[str, str], src: str) -> str:
    if src == "ocr":
        return ocr.get(p["pid"], "")
    if src == "layer":
        return p["text_layer"]
    if src == "layer_tables":
        return (p["text_layer"] + "\n" + p["tables_text"]).strip()
    if src == "merged":
        return (p["text_layer"] + "\n" + ocr.get(p["pid"], "")).strip()
    raise ValueError(src)


class Index:
    def __init__(self):
        self.pages: List[Dict] = corpus.build_pages()
        self.ocr: Dict[str, str] = corpus.run_ocr(self.pages)
        self.pids = [p["pid"] for p in self.pages]
        self.texts = {s: [page_text(p, self.ocr, s) for p in self.pages] for s in SRC}
        self.bm25 = {s: BM25([tokenize(t) for t in self.texts[s]]) for s in SRC}
        self._text_model = self._clip = self._ce = None
        self.timing: Dict[str, List[float]] = {}
        self._load_or_embed()

    # ---------------------------------------------------------------- models (lazy)
    @property
    def text_model(self):
        if self._text_model is None:
            from sentence_transformers import SentenceTransformer
            self._text_model = SentenceTransformer(TEXT_MODEL, device="cpu")
        return self._text_model

    @property
    def clip(self):
        if self._clip is None:
            import open_clip
            m, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            self._clip = (m.eval(), pre, open_clip.get_tokenizer("ViT-B-32"))
        return self._clip

    @property
    def ce(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(CE_MODEL, device="cpu", max_length=256)
        return self._ce

    # ---------------------------------------------------------------- embeddings
    def _enc_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.text_model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True,
                                                 show_progress_bar=False, batch_size=32), dtype=np.float32)

    def _enc_clip_q(self, q: str) -> np.ndarray:
        import torch
        m, _, tok = self.clip
        with torch.no_grad():
            f = m.encode_text(tok([q]))
            f = f / f.norm(dim=-1, keepdim=True)
        return f.numpy()[0].astype(np.float32)

    def _load_or_embed(self):
        from PIL import Image
        import torch
        c = corpus.CACHE
        f_clip = c / "emb_clip.npy"
        if f_clip.exists():
            self.clip_img = np.load(f_clip)
        else:
            m, pre, _ = self.clip
            embs = []
            for p in self.pages:
                x = pre(Image.open(c / p["png"]).convert("RGB")).unsqueeze(0)
                with torch.no_grad():
                    f = m.encode_image(x)
                    f = f / f.norm(dim=-1, keepdim=True)
                embs.append(f.numpy()[0])
            self.clip_img = np.vstack(embs).astype(np.float32)
            np.save(f_clip, self.clip_img)
        # page-level dense text (award-style: whole page, model truncates)
        self.page_emb = {}
        for s in ("ocr", "layer"):
            f = c / f"emb_page_{s}.npy"
            if not f.exists():
                np.save(f, self._enc_text([t or "[no text]" for t in self.texts[s]]))
            self.page_emb[s] = np.load(f)
        # chunk-level dense text
        f = c / "emb_chunks_merged.npy"
        fj = c / "chunks_merged.json"
        if not (f.exists() and fj.exists()):
            chunks, cpage = [], []
            for i, t in enumerate(self.texts["merged"]):
                for ch in chunk_words(t):
                    chunks.append(ch or "[no text]")
                    cpage.append(i)
            np.save(f, self._enc_text(chunks))
            fj.write_text(json.dumps({"chunks": chunks, "page": cpage}), encoding="utf-8")
        self.chunk_emb = np.load(f)
        d = json.loads(fj.read_text(encoding="utf-8"))
        self.chunks, self.chunk_page = d["chunks"], np.asarray(d["page"])

    # ---------------------------------------------------------------- signals
    def _time(self, name: str, t0: float):
        self.timing.setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)

    def signals(self, queries: Sequence[str]) -> Dict[str, np.ndarray]:
        """All signal matrices (len(queries) x n_pages), plus per-component timing in self.timing."""
        n, P = len(queries), len(self.pages)
        sig = {k: np.zeros((n, P), dtype=np.float32) for k in
               ["clip", "dense_ocr", "dense_layer", "dchunk_merged",
                "bm25_ocr", "bm25_layer", "bm25_merged", "bm25_layer_tables"]}
        for qi, q in enumerate(queries):
            t0 = time.perf_counter(); qc = self._enc_clip_q(q); self._time("clip_encode", t0)
            t0 = time.perf_counter(); qt = self._enc_text([q])[0]; self._time("minilm_encode", t0)
            t0 = time.perf_counter(); sig["clip"][qi] = self.clip_img @ qc; self._time("clip_dot", t0)
            t0 = time.perf_counter()
            sig["dense_ocr"][qi] = self.page_emb["ocr"] @ qt
            sig["dense_layer"][qi] = self.page_emb["layer"] @ qt
            self._time("dense_page_dot", t0)
            t0 = time.perf_counter()
            sig["dchunk_merged"][qi] = page_scores_from_chunks(self.chunk_emb @ qt, self.chunk_page, P)
            self._time("dense_chunk_dot", t0)
            qtok = tokenize(q)
            for s in ("ocr", "layer", "merged", "layer_tables"):
                t0 = time.perf_counter(); sig[f"bm25_{s}"][qi] = self.bm25[s].scores(qtok); self._time(f"bm25_{s}", t0)
        return sig

    def best_chunks(self, qvec_text: np.ndarray, page_idx: int, top: int = 2) -> List[str]:
        idx = np.where(self.chunk_page == page_idx)[0]
        sc = self.chunk_emb[idx] @ qvec_text
        return [self.chunks[idx[j]] for j in np.argsort(-sc)[:top]]

    def ce_scores(self, query: str, cand: Sequence[int]) -> np.ndarray:
        """Cross-encoder score per candidate page = max over its 2 best chunks (by dense score)."""
        qt = self._enc_text([query])[0]
        pairs, owner = [], []
        for j, pi in enumerate(cand):
            for ch in self.best_chunks(qt, int(pi), 2):
                pairs.append((query, ch)); owner.append(j)
        t0 = time.perf_counter()
        s = np.asarray(self.ce.predict(pairs, show_progress_bar=False), dtype=np.float32)
        self._time("ce_rerank", t0)
        out = np.full(len(cand), -1e9, dtype=np.float32)
        for j, v in zip(owner, s):
            out[j] = max(out[j], v)
        return out
