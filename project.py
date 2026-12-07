#!/usr/bin/env python
"""Entry point for the post-award extensions.

  python project.py test            unit tests (no models, no PDFs, no network)
  python project.py verify-v1       check that v1_award_version/ is byte-identical to the award files
  python project.py fetch           download + hash-verify the 14 benchmark PDFs
  python project.py eval            index the corpus (OCR is slow, cached) and run the benchmark
  python project.py demo "question" [--llm]   cited / abstaining answer on the benchmark corpus

`eval` and `demo` need: pip install -r requirements-ext.txt
"""
import hashlib
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def verify_v1() -> int:
    bad = 0
    for line in (ROOT / "v1_award_version" / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        name = name.strip().lstrip("*")
        ok = hashlib.sha256((ROOT / "v1_award_version" / name).read_bytes()).hexdigest() == h
        print(("ok   " if ok else "DIFF ") + name)
        bad += (not ok)
    return 1 if bad else 0


def main(argv) -> int:
    for stream in (sys.stdout, sys.stderr):        # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    cmd = argv[1] if len(argv) > 1 else "help"
    if cmd == "test":
        return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"])
    if cmd == "verify-v1":
        return verify_v1()
    if cmd == "fetch":
        from mmrag_ext import corpus
        problems = corpus.fetch()
        print("\n".join(problems) or "all documents downloaded and hash-verified")
        return 1 if problems else 0
    if cmd == "eval":
        from mmrag_ext import bench
        from mmrag_ext.index import Index
        rep = bench.run(Index())
        print((ROOT / "results" / "results.md").read_text(encoding="utf-8"))
        return 0
    if cmd == "demo":
        from mmrag_ext import answer
        from mmrag_ext.index import Index
        q = " ".join(a for a in argv[2:] if not a.startswith("--"))
        if not q:
            print(__doc__); return 2
        r = answer.answer(Index(), q, use_llm="--llm" in argv)
        print(f"mode={r['mode']}  confidence={r['confidence']}  threshold={r['threshold']}\n{r['answer']}\n")
        for h in r["hits"]:
            print(f"  - {h['doc']} page {h['page']}  region(pt)={h['region_bbox_pt']}")
        print("faithfulness:", r["faithfulness"])
        return 0
    print(__doc__)
    return 0 if cmd == "help" else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
