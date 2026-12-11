#!/usr/bin/env python3
"""Run every example listed in content/*/meta.json and save its output.

    python3 scripts/run-examples.py            # all chapters
    python3 scripts/run-examples.py math       # one chapter

Each example runs in its own folder (so saved figures land next to it) and
its standard output is written to <name>.out, which gen-pages.mjs shows on
the chapter page. A non-zero exit status stops the script.
"""
import json
import pathlib
import subprocess
import sys

import runslot

ROOT = pathlib.Path(__file__).resolve().parent.parent
only = set(sys.argv[1:])
runslot.acquire()

for meta_path in sorted(ROOT.glob("content/*/meta.json")):
    chapter = meta_path.parent.name
    if only and chapter not in only:
        continue
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    folder = meta_path.parent / "examples"
    for ex in meta["examples"]:
        result = subprocess.run(
            [sys.executable, ex["file"]],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=300,
            env={**runslot.ENV, "PATH": "/usr/bin:/bin"},
        )
        if result.returncode != 0:
            print(result.stderr)
            sys.exit(f"FAILED: {chapter}/{ex['file']}")
        (folder / f"{ex['name']}.out").write_text(result.stdout, encoding="utf-8")
        for image in ex.get("images", []):
            if not (folder / image).exists():
                sys.exit(f"MISSING IMAGE: {chapter}/{image}")
        print(f"ok  {chapter}/{ex['file']}")
