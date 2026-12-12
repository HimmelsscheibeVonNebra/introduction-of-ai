#!/usr/bin/env python3
"""Redraw, or only check, the pictures of the lecture notes.

    python3 scripts/draw-figures.py [--check] [chapter ...]

Runs content/<id>/media/figures.py (concept pictures) and, when redrawing, media/story.py
(the story picture) for the given chapters, or for all of them. --check draws nothing and
only reports the WARN lines (overlapping labels, labels that do not fit, and so on).
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
data = json.loads((ROOT / "chapters.json").read_text(encoding="utf-8"))
ALL = [c["id"] for p in data["parts"] for c in p["chapters"]]
check = "--check" in sys.argv[1:]
ids = [a for a in sys.argv[1:] if not a.startswith("-")] or ALL
warned = failed = drawn = 0
for cid in ids:
    media = ROOT / "content" / cid / "media"
    scripts = [media / "figures.py"] + ([] if check else [media / "story.py"])
    for script in scripts:
        if not script.exists():
            continue
        cmd = [sys.executable, str(script)] + (["--check"] if check and script.name == "figures.py" else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("WARN")]
        drawn += sum(l.startswith("wrote") for l in r.stdout.splitlines())
        warned += len(lines)
        for l in lines:
            print(f"{cid}: {l}")
        if r.returncode:
            failed += 1
            print(f"{cid}: {script.name} FAILED\n{r.stderr.strip()[-600:]}")
print(f"{len(ids)} chapters, {drawn} pictures {'checked' if check else 'drawn'}, {warned} warnings, {failed} failed"
      if not check else f"{len(ids)} chapters checked, {warned} warnings, {failed} failed")
sys.exit(1 if failed else 0)
