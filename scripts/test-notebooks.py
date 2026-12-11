#!/usr/bin/env python3
"""Run the code cells of chapter notebooks top to bottom, each in a fresh
temporary folder, the way a student would in Colab.

    python3 scripts/test-notebooks.py                  # every notebook, both languages
    python3 scripts/test-notebooks.py rl deep-rl       # only these chapters
    python3 scripts/test-notebooks.py --lang ko -j 4   # Korean notebooks, 4 at a time
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import runslot

ROOT = pathlib.Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("chapters", nargs="*")
ap.add_argument("--lang", choices=["en", "ko", "both"], default="both")
ap.add_argument("-j", type=int, default=1, help="notebooks to run at the same time")
args = ap.parse_args()

langs = ["en", "ko"] if args.lang == "both" else [args.lang]
books = []
for lang in langs:
    for f in sorted((ROOT / "notebooks" / lang).glob("*.ipynb")):
        if not args.chapters or f.stem.split("-", 1)[1] in args.chapters:
            books.append(f)
missing = [c for c in args.chapters for lang in langs
           if not list((ROOT / "notebooks" / lang).glob(f"[0-9][0-9]-{c}.ipynb"))]
if missing:
    print("no notebook for:", ", ".join(sorted(set(missing))), "(run scripts/make-notebooks.py first)")


def run(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    with tempfile.TemporaryDirectory(prefix="nbtest-") as d:
        (pathlib.Path(d) / "notebook.py").write_text(code, encoding="utf-8")
        start = time.time()
        r = subprocess.run([sys.executable, "notebook.py"], cwd=d, capture_output=True, text=True, timeout=900,
                           env={**os.environ, **runslot.ENV})
        return path, r.returncode, time.time() - start, r.stderr[-1500:]


runslot.acquire()
failed = 0
with concurrent.futures.ThreadPoolExecutor(max(1, args.j)) as pool:
    for path, rc, secs, err in pool.map(run, books):
        name = f"{path.parent.name}/{path.name}"
        if rc == 0:
            print(f"ok    {name}  ({secs:.0f}s)")
        else:
            failed += 1
            print(f"FAIL  {name}  ({secs:.0f}s)\n{err}")
print(f"{len(books) - failed} ok, {failed} failed")
sys.exit(1 if failed or missing else 0)
