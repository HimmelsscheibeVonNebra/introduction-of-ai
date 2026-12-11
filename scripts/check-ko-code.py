#!/usr/bin/env python3
"""Check that every <name>.ko.py runs the same code as <name>.py.

    python3 scripts/check-ko-code.py [chapter ...]

Only comments may differ. Compared: the Python tokens with comments removed,
the "# %%" cell markers, and the code behind "# notebook-only:" and
"# script-only" lines (those are instructions, not comments). Also reports
examples that have no Korean file yet.
"""
import io
import json
import pathlib
import re
import sys
import tokenize

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING}


def signature(src):
    toks = [(t.type, t.string) for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type not in SKIP]
    lines = src.splitlines()
    cells = sum(1 for l in lines if l.strip() == "# %%")
    nb_only = [re.sub(r"^\s*# notebook-only: ", "", l) for l in lines if "# notebook-only:" in l]
    script_only = [l.split("#")[0].rstrip() for l in lines if "# script-only" in l]
    return toks, cells, nb_only, script_only


chapters = sys.argv[1:] or sorted(p.name for p in (ROOT / "content").iterdir() if (p / "meta.json").exists())
bad = missing = ok = 0
for ch in chapters:
    meta = json.loads((ROOT / "content" / ch / "meta.json").read_text(encoding="utf-8"))
    for ex in meta["examples"]:
        en = ROOT / "content" / ch / "examples" / ex["file"]
        ko = en.with_suffix(".ko.py")
        if not ko.exists():
            missing += 1
            print(f"missing {ch}/{ko.name}")
            continue
        a, b = signature(en.read_text(encoding="utf-8")), signature(ko.read_text(encoding="utf-8"))
        names = ["code tokens", "# %% cells", "notebook-only lines", "script-only lines"]
        diffs = [n for n, x, y in zip(names, a, b) if x != y]
        if diffs:
            bad += 1
            print(f"DIFF    {ch}/{ko.name}: {', '.join(diffs)}")
            if a[0] != b[0]:
                for i, (x, y) in enumerate(zip(a[0], b[0])):
                    if x != y:
                        print(f"        first token difference: {x[1]!r} vs {y[1]!r}")
                        break
        else:
            ok += 1
print(f"{ok} ok, {bad} differ, {missing} missing")
sys.exit(1 if bad else 0)
