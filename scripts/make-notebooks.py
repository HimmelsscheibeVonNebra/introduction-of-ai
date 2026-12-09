#!/usr/bin/env python3
"""Build one Colab notebook per written chapter: notebooks/<NN>-<id>.ipynb.

    python3 scripts/make-notebooks.py

A notebook holds a title cell, the learning objectives, then each example of
the chapter. Inside an example file:
  * the leading comment block becomes a markdown cell,
  * "# %%" splits the code into cells,
  * a cell that is only comments becomes a markdown cell,
  * lines containing "# script-only" are dropped,
  * "# notebook-only: <code>" becomes <code>.
Outputs are left empty: students run the cells themselves.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
data = json.loads((ROOT / "chapters.json").read_text(encoding="utf-8"))
REPO = data["site"]["repo"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def comment_block_to_md(lines):
    out = [re.sub(r"^# ?", "", l) for l in lines]
    return "\n".join(out)


def example_cells(src, title_en, title_ko, summary_en):
    lines = []
    for line in src.splitlines():
        if "# script-only" in line:
            continue
        m = re.match(r"^(\s*)# notebook-only: (.*)$", line)
        lines.append(m.group(1) + m.group(2) if m else line)
    chunks, cur = [], []
    for line in lines:
        if line.strip() == "# %%":
            chunks.append(cur)
            cur = []
        else:
            cur.append(line)
    chunks.append(cur)

    cells = []
    header = chunks.pop(0)
    head_comments = [l for l in header if l.startswith("#")]
    body = "\n".join(l for l in header if not l.startswith("#")).strip()
    intro = comment_block_to_md(head_comments[1:]) if len(head_comments) > 1 else summary_en
    cells.append(md(f"## {title_en}\n*{title_ko}*\n\n{intro}"))
    if body:
        cells.append(code(body))
    for chunk in chunks:
        text = "\n".join(chunk).strip("\n")
        if not text.strip():
            continue
        if all(l.startswith("#") or not l.strip() for l in text.splitlines()):
            cells.append(md(comment_block_to_md([l for l in text.splitlines() if l.strip()])))
        else:
            cells.append(code(text))
    return cells


num = 0
made = 0
for part in data["parts"]:
    for ch in part["chapters"]:
        num += 1
        folder = ROOT / "content" / ch["id"]
        meta_path = folder / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        site = f"https://{REPO.split('/')[0]}.github.io/{REPO.split('/')[1]}/{ch['id']}/"
        objectives = "\n".join(f"{i + 1}. {o}" for i, o in enumerate(meta["objectives"]["en"]))
        cells = [md(
            f"# Chapter {num}. {ch['title']['en']}\n"
            f"**{num}장. {ch['title']['ko']}**\n\n"
            f"Part {data['parts'].index(part) + 1}: {part['title']['en']} · "
            f"[Lecture notes / 강의 노트]({site})\n\n"
            f"### Learning objectives\n{objectives}\n\n"
            "Run the cells from top to bottom (Shift+Enter). Before you change a value, "
            "write down what you expect to happen — then run it and compare."
        )]
        for ex in meta["examples"]:
            src = (folder / "examples" / ex["file"]).read_text(encoding="utf-8")
            cells += example_cells(src, ex["title"]["en"], ex["title"]["ko"], ex["summary"]["en"])
        nb = {
            "cells": cells,
            "metadata": {
                "colab": {"provenance": []},
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        for i, c in enumerate(nb["cells"]):
            c["id"] = f"c{i:03d}"
        out = ROOT / "notebooks" / f"{num:02d}-{ch['id']}.ipynb"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        made += 1
        print("wrote", out.relative_to(ROOT))
print(f"{made} notebooks")
