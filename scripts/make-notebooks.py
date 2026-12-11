#!/usr/bin/env python3
"""Build two Colab notebooks per written chapter, one per language:
notebooks/en/<NN>-<id>.ipynb and notebooks/ko/<NN>-<id>.ipynb.

    python3 scripts/make-notebooks.py              # every chapter; stale notebooks are removed
    python3 scripts/make-notebooks.py rl deep-rl   # only these chapters

A notebook holds a title cell, the learning objectives, then each example of
the chapter. The Korean notebook uses <name>.ko.py (same code, Korean
comments) when it exists. Inside an example file:
  * the leading comment block becomes a markdown cell,
  * "# %%" splits the code into cells,
  * a cell that is only comments becomes a markdown cell,
  * lines containing "# script-only" are dropped,
  * "# notebook-only: <code>" becomes <code>.
If meta.json gives a line-by-line "walk" for an example, each walk item is
placed in a markdown cell right after the code cell that contains its snippet.
Outputs are left empty: students run the cells themselves.
"""
import html
import json
import pathlib
import re
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
data = json.loads((ROOT / "chapters.json").read_text(encoding="utf-8"))
REPO = data["site"]["repo"]

TEXT = {
    "en": {
        "chapter": "Chapter {n}. {t}",
        "part": "Part {p}: {t}",
        "notes": "Lecture notes",
        "objectives": "Learning objectives",
        "howto": "Run the cells from top to bottom (Shift+Enter). Before you change a value, "
                 "write down what you expect to happen — then run it and compare.",
        "walk": "Reading the code above",
    },
    "ko": {
        "chapter": "{n}장. {t}",
        "part": "{p}부: {t}",
        "notes": "강의 노트",
        "objectives": "학습 목표",
        "howto": "셀을 위에서부터 차례로 실행하세요 (Shift+Enter). 값을 바꾸기 전에 어떤 결과가 나올지 "
                 "먼저 적어 보고, 실행해서 비교하세요.",
        "walk": "위 코드 읽기",
    },
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def comment_block_to_md(lines):
    return "\n".join(re.sub(r"^# ?", "", l) for l in lines)


def html_to_md(s):
    """Walk texts are small HTML fragments; turn the common tags into markdown."""
    s = re.sub(r"</?(strong|b)>", "**", s)
    s = re.sub(r"</?(em|i)>", "*", s)
    s = re.sub(r"</?code>", "`", s)
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s)


def example_cells(src, title, summary, walk, lang):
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
    intro = comment_block_to_md(head_comments[1:]) if len(head_comments) > 1 else summary
    cells.append(md(f"## {title}\n\n{intro}"))
    for chunk in chunks:
        text = "\n".join(chunk).strip("\n")
        if not text.strip():
            continue
        if all(l.startswith("#") or not l.strip() for l in text.splitlines()):
            cells.append(md(comment_block_to_md([l for l in text.splitlines() if l.strip()])))
        else:
            cells.append(code(text))
    if body:
        cells.insert(1, code(body))

    # attach each walk item to the first code cell (from the previous match on) containing its snippet
    pending = {}
    code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    pos = 0
    for it in walk:
        for k in range(pos, len(code_idx)):
            if it["code"] in "".join(cells[code_idx[k]]["source"]):
                pending.setdefault(code_idx[k], []).append(it)
                pos = k
                break
        else:
            raise SystemExit(f"walk snippet not found in any code cell: {it['code']!r}")
    out = []
    for i, c in enumerate(cells):
        out.append(c)
        if i in pending:
            parts = [f"**{TEXT[lang]['walk']}**", ""]
            for it in pending[i]:
                snippet = it["code"].strip("\n")
                if "\n" in snippet:
                    parts.append("```python\n" + snippet + "\n```")
                else:
                    parts.append(f"`{snippet.strip()}`")
                parts.append(f"→ {html_to_md(it['text'])}")
                parts.append("")
            out.append(md("\n".join(parts)))
    return out


targets = set(sys.argv[1:])
unknown = targets - {c["id"] for p in data["parts"] for c in p["chapters"]}
if unknown:
    raise SystemExit(f"unknown chapter ids: {sorted(unknown)}")
if not targets:
    for lang in ("en", "ko"):
        shutil.rmtree(ROOT / "notebooks" / lang, ignore_errors=True)
    for old in (ROOT / "notebooks").glob("*.ipynb"):
        old.unlink()

num = 0
made = 0
for pi, part in enumerate(data["parts"]):
    for ch in part["chapters"]:
        num += 1
        if targets and ch["id"] not in targets:
            continue
        for lang in ("en", "ko"):
            for stale in (ROOT / "notebooks" / lang).glob(f"[0-9][0-9]-{ch['id']}.ipynb"):
                stale.unlink()
        folder = ROOT / "content" / ch["id"]
        meta_path = folder / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        site = f"https://{REPO.split('/')[0]}.github.io/{REPO.split('/')[1]}/{ch['id']}/"
        for lang in ("en", "ko"):
            T = TEXT[lang]
            objectives = "\n".join(f"{i + 1}. {o}" for i, o in enumerate(meta["objectives"][lang]))
            cells = [md(
                f"# {T['chapter'].format(n=num, t=ch['title'][lang])}\n\n"
                f"{T['part'].format(p=pi + 1, t=part['title'][lang])} · [{T['notes']}]({site})\n\n"
                f"### {T['objectives']}\n{objectives}\n\n{T['howto']}"
            )]
            for ex in meta["examples"]:
                f = folder / "examples" / ex["file"]
                if lang == "ko" and f.with_suffix(".ko.py").exists():
                    f = f.with_suffix(".ko.py")
                src = f.read_text(encoding="utf-8")
                walk = (ex.get("walk") or {}).get(lang, [])
                cells += example_cells(src, ex["title"][lang], ex["summary"][lang], walk, lang)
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
            out = ROOT / "notebooks" / lang / f"{num:02d}-{ch['id']}.ipynb"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        made += 1
print(f"{made} chapters x 2 languages = {2 * made} notebooks")
