"""Benchmark corpus: download (hash-verified), rasterise, text-layer extraction, EasyOCR (resumable).

PDFs are never committed. Everything derived lives under the cache dir (default ./.cache,
override with env MMRAG_CACHE), which is git-ignored.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "benchmark" / "sources.json"
PDF_DIR = ROOT / "benchmark" / "pdfs"
CACHE = Path(os.environ.get("MMRAG_CACHE", ROOT / ".cache"))
PDF_DPI = 150          # same as the award backend
OCR_CONF = 0.5         # same as the award backend (OCR_CONF_THRESHOLD)
UA = {"User-Agent": "Mozilla/5.0 (research benchmark downloader)"}


def load_sources() -> Dict:
    return json.loads(SOURCES.read_text(encoding="utf-8"))


def page_id(doc_id: str, page: int) -> str:
    return f"{doc_id}#p{page:03d}"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch(verbose: bool = True) -> List[str]:
    """Download every source PDF into benchmark/pdfs/ and verify its SHA-256.
    Returns a list of problems (empty list = all good)."""
    import requests
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    problems = []
    for d in load_sources()["documents"]:
        dest = PDF_DIR / f"{d['id']}.pdf"
        if not dest.exists() or sha256_file(dest) != d["sha256"]:
            try:
                r = requests.get(d["url"], headers=UA, timeout=120, allow_redirects=True)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF (login/bot page?)")
                dest.write_bytes(r.content)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{d['id']}: download failed: {e}")
                continue
        got = sha256_file(dest)
        if got != d["sha256"]:
            problems.append(f"{d['id']}: HASH MISMATCH (published file changed). expected {d['sha256'][:12]}.. got {got[:12]}..")
        elif verbose:
            print(f"ok  {d['id']}")
    return problems


def _page_png(doc_id: str, n: int) -> Path:
    return CACHE / "pages" / f"{doc_id}_page_{n:03d}.png"


def build_pages(verbose: bool = True) -> List[Dict]:
    """Rasterise (150 dpi) and extract the PDF text layer, text blocks (with bbox) and table rows.
    Cached in CACHE/pages.json."""
    import fitz
    from PIL import Image
    out_json = CACHE / "pages.json"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    (CACHE / "pages").mkdir(parents=True, exist_ok=True)
    pages = []
    for d in load_sources()["documents"]:
        pdf = PDF_DIR / f"{d['id']}.pdf"
        doc = fitz.open(pdf)
        n_pages = min(len(doc), d["max_pages"])
        zoom = PDF_DPI / 72.0
        for i in range(n_pages):
            pg = doc[i]
            png = _page_png(d["id"], i + 1)
            if not png.exists():
                pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                Image.frombytes("RGB", [pix.width, pix.height], pix.samples).save(png, "PNG")
            blocks = []
            for b in pg.get_text("blocks"):
                x0, y0, x1, y1, txt, _no, btype = b[:7]
                txt = " ".join(txt.split())
                if btype == 0 and txt:
                    blocks.append({"bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "text": txt})
            tables_text = []
            try:
                for t in pg.find_tables().tables:
                    for row in t.extract():
                        cells = [" ".join((c or "").split()) for c in row]
                        if any(cells):
                            tables_text.append(" | ".join(cells))
            except Exception:  # noqa: BLE001 - table finder is best-effort
                pass
            pages.append({
                "pid": page_id(d["id"], i + 1), "doc": d["id"], "page": i + 1,
                "png": str(png.relative_to(CACHE)), "width_pt": round(pg.rect.width, 1), "height_pt": round(pg.rect.height, 1),
                "text_layer": " ".join(x["text"] for x in blocks),
                "blocks": blocks, "tables_text": "\n".join(tables_text),
            })
        doc.close()
        if verbose:
            print(f"rendered {d['id']}: {n_pages} pages")
    out_json.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    return pages


def run_ocr(pages: List[Dict], verbose: bool = True) -> Dict[str, str]:
    """EasyOCR on every page PNG exactly as the award backend does (CPU, English, conf>=0.5,
    lines joined by newline). Resumable: results are flushed to CACHE/ocr.json every 10 pages."""
    path = CACHE / "ocr.json"
    ocr: Dict[str, str] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [p for p in pages if p["pid"] not in ocr]
    if not todo:
        return ocr
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    t0 = time.time()
    times = json.loads((CACHE / "ocr_times.json").read_text()) if (CACHE / "ocr_times.json").exists() else {}
    for k, p in enumerate(todo, 1):
        t1 = time.time()
        try:
            res = reader.readtext(str(CACHE / p["png"]))
            ocr[p["pid"]] = "\n".join(t for _, t, c in res if c >= OCR_CONF).strip()
        except Exception as e:  # noqa: BLE001
            print("OCR failed", p["pid"], e)
            ocr[p["pid"]] = ""
        times[p["pid"]] = round(time.time() - t1, 2)
        if k % 10 == 0 or k == len(todo):
            path.write_text(json.dumps(ocr, ensure_ascii=False), encoding="utf-8")
            (CACHE / "ocr_times.json").write_text(json.dumps(times))
            if verbose:
                el = time.time() - t0
                print(f"OCR {k}/{len(todo)}  {el/k:.1f}s/page  eta {el/k*(len(todo)-k)/60:.0f} min", flush=True)
    return ocr
