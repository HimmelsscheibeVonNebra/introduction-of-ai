#!/usr/bin/env python3
"""Check chapters against the course's beginner style (see content/vectors/ for a model chapter).

    python3 scripts/check-chapter.py [chapter ...]

ERROR lines must be fixed before the chapter is built. WARN lines deserve a
look; some are fine (a decimal in an exercise that no example prints, say).
Checks:
  pictures every numbered section has at least one concept picture
          (<figure class="note-figure">), the same pictures in the same order in
          both languages, alt text and a caption on every picture, the story box
          has two pictures, every drawn picture is shown
  notes   matching tags; title, "before you start" box; a plain-words box at the
          start of every numbered section; at least one terms box; every formula
          followed by a "how to read it" line; summary and exercises; the same
          sections in both languages; cross-references written as
          <a data-ch="id"></a>; links to examples that exist
  meta    objectives in both languages; every example has its Korean-comment
          twin, output file, images and a line-by-line walk whose snippets are
          found, in order, in the code
  numbers decimals quoted in the English notes that no example output contains
"""
import html.parser
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
data = json.loads((ROOT / "chapters.json").read_text(encoding="utf-8"))
CHAPTERS = {c["id"]: c for p in data["parts"] for c in p["chapters"]}
VOID = {"br", "img", "hr", "wbr", "input", "meta", "link", "col", "source"}
OLD = pathlib.Path("/mnt/user-data/outputs/introduction-of-ai/content")  # last synced copy, for size ratios


class TagCheck(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.problems = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append((tag, self.getpos()[0]))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if self.stack and self.stack[-1][0] == tag:
            self.stack.pop()
        elif any(t == tag for t, _ in self.stack):
            while self.stack[-1][0] != tag:
                t, line = self.stack.pop()
                self.problems.append(f"<{t}> from line {line} is not closed before </{tag}> (line {self.getpos()[0]})")
            self.stack.pop()
        else:
            self.problems.append(f"stray </{tag}> at line {self.getpos()[0]}")

    def finish(self):
        self.close()
        self.problems += [f"<{t}> from line {line} is never closed" for t, line in self.stack]
        return self.problems


def text_of(fragment):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", fragment)).strip()


def sections(html):
    """[(h2 attributes, heading text, body html)] for every <h2>."""
    parts = re.split(r"(<h2[^>]*>.*?</h2>)", html, flags=re.S)
    out = []
    for i in range(1, len(parts), 2):
        m = re.match(r"<h2([^>]*)>(.*?)</h2>", parts[i], flags=re.S)
        out.append((m.group(1), text_of(m.group(2)), parts[i + 1] if i + 1 < len(parts) else ""))
    return out


def check(cid):
    errors, warns, info = [], [], []
    E, W = errors.append, warns.append
    folder = ROOT / "content" / cid
    if cid not in CHAPTERS:
        return [f"{cid} is not in chapters.json"], [], []
    if not (folder / "meta.json").exists():
        return [f"content/{cid}/meta.json is missing"], [], []
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    names = [e["name"] for e in meta.get("examples", [])]

    # ---------- notes ----------
    secs = {}
    for lang in ("en", "ko"):
        path = folder / f"notes.{lang}.html"
        if not path.exists():
            E(f"notes.{lang}.html is missing")
            continue
        html = path.read_text(encoding="utf-8")
        tc = TagCheck()
        tc.feed(html)
        for p in tc.finish()[:8]:
            E(f"notes.{lang}: {p}")
        secs[lang] = sections(html)
        s = secs[lang]
        if not s or 'class="notes-title"' not in s[0][0]:
            E(f"notes.{lang}: must start with <h2 class=\"notes-title\">")
        elif s[0][1] != CHAPTERS[cid]["title"][lang]:
            W(f"notes.{lang}: title '{s[0][1]}' differs from chapters.json '{CHAPTERS[cid]['title'][lang]}'")
        if s and 'class="prereq"' not in s[0][2]:
            E(f"notes.{lang}: no <div class=\"prereq\"> right after the title")
        numbered = [x for x in s if re.match(r"\d+\.", x[1])]
        if len(numbered) < 3:
            E(f"notes.{lang}: only {len(numbered)} numbered sections ('1. ...')")
        for _, head, body in numbered:
            if not re.match(r"\s*(<h3>[^<]*</h3>\s*|<p>[^<]{0,200}</p>\s*)?<div class=\"intuition\">", body):
                if 'class="intuition"' in body:
                    W(f"notes.{lang}: section '{head}' has its plain-words box, but not at the start")
                else:
                    E(f"notes.{lang}: section '{head}' has no <div class=\"intuition\">")
        if 'class="terms"' not in html:
            E(f"notes.{lang}: no <div class=\"terms\"> box")
        for m in re.finditer(r'<p class="formula">.*?</p>', html, flags=re.S):
            if not re.match(r'\s*<p class="read">', html[m.end():]):
                E(f"notes.{lang}: formula '{text_of(m.group(0))[:40]}' is not followed by <p class=\"read\">")
        if 'class="key"' not in html:
            E(f"notes.{lang}: no summary <div class=\"key\">")
        if 'class="exercise"' not in html:
            E(f"notes.{lang}: no <div class=\"exercise\">")
        for m in re.finditer(r'<a data-ch="([^"]*)">(.*?)</a>', html, flags=re.S):
            if m.group(1) not in CHAPTERS:
                E(f"notes.{lang}: cross-reference to unknown chapter '{m.group(1)}'")
            if m.group(2).strip():
                E(f"notes.{lang}: <a data-ch=\"{m.group(1)}\"> must be empty; the chapter number is filled in")
        for m in re.finditer(r'href="#ex-([\w-]+)"', html):
            if m.group(1) not in names:
                E(f"notes.{lang}: link to #ex-{m.group(1)}, but meta.json has no such example")
        plain = text_of(html)
        pat = r"\d+\s*장(?!면)" if lang == "ko" else r"\b(?:Chapters?|Ch\.)\s*\d+"
        for m in re.finditer(pat, plain):
            W(f"notes.{lang}: hand-written chapter number? '…{plain[max(0, m.start() - 25):m.end() + 5]}…' — use <a data-ch=\"id\"></a>")
        old = OLD / cid / path.name
        ratio = f" ({len(html.encode()) / old.stat().st_size:.1f}x the last synced version)" if old.exists() else ""
        info.append(f"notes.{lang}: {len(html.encode()) // 1024} KB, {len(plain)} characters, "
                    f"{len(numbered)} sections, {html.count('class=\"intuition\"')} plain-words boxes, "
                    f"{html.count('class=\"terms\"')} terms boxes{ratio}")
    if len(secs) == 2:
        heads = {lang: [re.match(r"\d+", h).group(0) if re.match(r"\d+\.", h) else a.strip() or "-"
                        for a, h, _ in secs[lang]] for lang in secs}
        if len(secs["en"]) != len(secs["ko"]):
            E(f"notes: {len(secs['en'])} <h2> in English but {len(secs['ko'])} in Korean")
        elif heads["en"] != heads["ko"]:
            E("notes: the numbered sections differ between English and Korean")
        for box in ("intuition", "terms", "formula", "exercise"):
            n = {lang: (folder / f"notes.{lang}.html").read_text(encoding="utf-8").count(f'class="{box}"') for lang in secs}
            if n["en"] != n["ko"]:
                W(f"notes: {n['en']} '{box}' in English but {n['ko']} in Korean")

    # ---------- stories from history and their pictures ----------
    stories = {}
    for lang in ("en", "ko"):
        path = folder / f"notes.{lang}.html"
        if not path.exists():
            continue
        html = path.read_text(encoding="utf-8")
        for m in re.finditer(r'(?:src|href)="(media/[^"]+)"', html):
            if not (folder / m.group(1)).exists():
                E(f"notes.{lang}: {m.group(1)} does not exist")
            elif m.group(1).endswith(".png") and f".{'en' if lang == 'ko' else 'ko'}.png" in m.group(1):
                W(f"notes.{lang}: shows {m.group(1)}, the picture made for the other language")
        boxes = re.findall(r'<div class="story">(.*?)</div>\s*(?=<|$)', html, flags=re.S)
        stories[lang] = len(re.findall(r'<div class="story">', html))
        for body in boxes:
            if "<h3>" not in body:
                E(f"notes.{lang}: a story box has no <h3> title")
            fig = re.search(r'<figure class="story-figure">\s*<img src="media/[^"]+" alt="([^"]*)"', body)
            if not fig:
                E(f"notes.{lang}: a story box has no <figure class=\"story-figure\"><img src=\"media/...\" alt=\"...\">")
            elif not fig.group(1).strip():
                E(f"notes.{lang}: a story picture has empty alt text")
            if "<figcaption>" not in body:
                E(f"notes.{lang}: a story picture has no <figcaption>")
            if not re.search(r'class="story-source".*?href="https?://', body, flags=re.S):
                E(f"notes.{lang}: a story box needs <p class=\"story-source\"> with at least one link")
    if stories and stories.get("en") != stories.get("ko"):
        E(f"notes: {stories.get('en')} story boxes in English but {stories.get('ko')} in Korean")
    if stories and not any(stories.values()):
        W("notes: no story from history (<div class=\"story\">)")
    media = folder / "media"
    if media.exists() and not list(media.glob("*.py")):
        W("media/ has pictures but no script that draws them")

    # ---------- concept pictures ----------
    shown = {}
    for lang in ("en", "ko"):
        path = folder / f"notes.{lang}.html"
        if not path.exists():
            continue
        html = path.read_text(encoding="utf-8")
        for m in re.finditer(r'<figure class="(note|story)-figure">(.*?)</figure>', html, flags=re.S):
            img = re.search(r'<img src="media/([^"]+)" alt="([^"]*)"', m.group(2))
            cap = re.search(r"<figcaption>(.*?)</figcaption>", m.group(2), flags=re.S)
            what = img.group(1) if img else "a picture"
            if not img:
                E(f"notes.{lang}: a figure has no <img src=\"media/...\" alt=\"...\">")
            elif len(img.group(2).strip()) < 20:
                E(f"notes.{lang}: {what} needs alt text that says what the picture shows")
            if not cap or not text_of(cap.group(1)):
                E(f"notes.{lang}: {what} has no <figcaption>")
            elif img and text_of(cap.group(1)) == img.group(2).strip():
                W(f"notes.{lang}: {what} has the same words as alt text and as caption")
        names = re.findall(r'<figure class="note-figure">\s*<img src="media/fig-([a-z0-9-]+)\.(?:ko|en)\.png"', html)
        if len(names) != html.count('class="note-figure"'):
            E(f"notes.{lang}: every <figure class=\"note-figure\"> must show media/fig-NAME.{lang}.png")
        for n in sorted({n for n in names if names.count(n) > 1}):
            W(f"notes.{lang}: fig-{n} is shown more than once")
        shown[lang] = names
        for _, head, body in [x for x in sections(html) if re.match(r"\d+\.", x[1])]:
            if 'class="note-figure"' not in body:
                E(f"notes.{lang}: section '{head}' has no picture (<figure class=\"note-figure\">)")
            elif re.match(r'\s*<figure', body):
                E(f"notes.{lang}: section '{head}' starts with a picture; the plain-words box comes first")
        for tag in ("p", "li", "td", "dd"):
            if re.search(rf"<{tag}\b[^>]*>(?:(?!</{tag}>).)*<figure", html, flags=re.S):
                E(f"notes.{lang}: a <figure> sits inside <{tag}>; put it on its own line between blocks")
        for box in ("intuition", "terms", "prereq", "key", "exercise"):
            for m in re.finditer(rf'<div class="{box}">(.*?)</div>', html, flags=re.S):
                if "<figure" in m.group(1):
                    E(f"notes.{lang}: a <figure> sits inside the {box} box; put it after the box")
        for body in re.findall(r'<div class="story">(.*?)</div>', html, flags=re.S):
            if body.count('class="story-figure"') < 2:
                W(f"notes.{lang}: the story box has only one picture (a second one is expected)")
            if 'class="note-figure"' in body:
                E(f"notes.{lang}: pictures inside the story box use class=\"story-figure\"")
        info.append(f"notes.{lang}: {html.count('<img ')} pictures ({len(names)} concept pictures)")
    if len(shown) == 2 and shown["en"] != shown["ko"]:
        E("notes: the concept pictures differ between English and Korean (same pictures, same order): "
          f"en {shown['en']} / ko {shown['ko']}")
    if media.exists():
        used = set()
        for lang in ("en", "ko"):
            path = folder / f"notes.{lang}.html"
            if path.exists():
                used |= set(re.findall(r'src="media/([^"]+)"', path.read_text(encoding="utf-8")))
        for f in sorted(media.glob("fig-*.ko.png")):
            if not (media / f.name.replace(".ko.png", ".en.png")).exists():
                E(f"media/{f.name} has no English twin")
            if f.name not in used:
                W(f"media/{f.name} is drawn but not shown in the notes")
        if list(media.glob("fig-*.png")) and not (media / "figures.py").exists():
            E("media/ has fig-*.png but no figures.py that draws them")
        try:
            from PIL import Image
            for f in sorted(media.glob("fig-*.png")):
                w, h = Image.open(f).size
                if not (480 <= w <= 1150 and 160 <= h <= 640):
                    W(f"media/{f.name} is {w}x{h} pixels (expected about 770-1000 wide, 280-520 tall)")
        except ImportError:
            pass

    # ---------- meta and examples ----------
    obj = meta.get("objectives", {})
    if set(obj) != {"en", "ko"} or len(obj["en"]) != len(obj["ko"]):
        E("meta: objectives need the same number of items in en and ko")
    elif not 3 <= len(obj["en"]) <= 6:
        W(f"meta: {len(obj['en'])} objectives (3–6 expected)")
    if not names:
        E("meta: no examples")
    for ex in meta.get("examples", []):
        f = folder / "examples" / ex["file"]
        ko = f.with_suffix(".ko.py")
        tag = ex["file"]
        if ex["name"] != f.stem:
            W(f"{tag}: name '{ex['name']}' differs from the file name")
        for key in ("title", "summary"):
            if set(ex.get(key, {})) != {"en", "ko"}:
                E(f"{tag}: {key} needs en and ko")
        if not f.exists():
            E(f"{tag}: file missing")
            continue
        if not ko.exists():
            E(f"{tag}: Korean twin {ko.name} missing")
        if not f.with_suffix(".out").exists():
            E(f"{tag}: no .out (run scripts/run-examples.py {cid})")
        for img in ex.get("images", []):
            if not (folder / "examples" / img).exists():
                E(f"{tag}: image {img} missing")
        src = {"en": f.read_text(encoding="utf-8"), "ko": ko.read_text(encoding="utf-8") if ko.exists() else ""}
        if '"""' in src["en"] or "'''" in src["en"]:
            W(f"{tag}: has a docstring; use comments instead so both languages can differ only in comments")
        first = src["en"].splitlines()[0] if src["en"] else ""
        if not first.startswith("# "):
            W(f"{tag}: should start with a '# Title' comment line")
        walk = ex.get("walk") or {}
        if set(walk) != {"en", "ko"}:
            E(f"{tag}: walk needs en and ko lists")
            continue
        if len(walk["en"]) != len(walk["ko"]):
            E(f"{tag}: walk has {len(walk['en'])} items in en but {len(walk['ko'])} in ko")
        if not 3 <= len(walk["en"]) <= 10:
            W(f"{tag}: walk has {len(walk['en'])} items (4–8 expected)")
        for lang in ("en", "ko"):
            pos = 0
            for it in walk[lang]:
                snip = it.get("code", "")
                if not snip.strip() or not it.get("text", "").strip():
                    E(f"{tag}: empty walk item in {lang}")
                    continue
                at = src[lang].find(snip, pos)
                if at < 0:
                    if snip in src[lang]:
                        E(f"{tag}: walk ({lang}) snippet out of order: {snip.strip()[:60]!r}")
                    else:
                        E(f"{tag}: walk ({lang}) snippet not found in {f.name if lang == 'en' else ko.name}: {snip.strip()[:60]!r}")
                    continue
                line = src[lang][src[lang].rfind("\n", 0, at) + 1:src[lang].find("\n", at + len(snip))]
                if "script-only" in line:
                    E(f"{tag}: walk ({lang}) points at a script-only line, which notebooks drop: {snip.strip()[:60]!r}")
                if "#" in snip and lang == "en" and snip not in src["ko"]:
                    W(f"{tag}: walk snippet includes a comment, so it cannot match the Korean file: {snip.strip()[:60]!r}")
                pos = at

    # ---------- numbers ----------
    outs = "".join(p.read_text(encoding="utf-8") for p in (folder / "examples").glob("*.out"))
    en = folder / "notes.en.html"
    if en.exists():
        notes = text_of(en.read_text(encoding="utf-8"))
        nums = sorted(set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", notes)))
        missing = [n for n in nums if n not in outs]
        if missing:
            W(f"numbers in notes.en not found in any output (check each): {', '.join(missing[:20])}")
    return errors, warns, info


chapters = sys.argv[1:] or [c for c in CHAPTERS if (ROOT / "content" / c / "meta.json").exists()]
total = 0
for cid in chapters:
    errors, warns, info = check(cid)
    total += len(errors)
    print(f"== {cid}: {len(errors)} errors, {len(warns)} warnings")
    for x in info:
        print("   ", x)
    for x in errors:
        print("   ERROR", x)
    for x in warns:
        print("   WARN ", x)
sys.exit(1 if total else 0)
