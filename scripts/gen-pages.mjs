#!/usr/bin/env node
// Generates every page of the site from chapters.json and content/.
//
//   node scripts/gen-pages.mjs
//
// Inputs
//   chapters.json                     parts → chapters (id, nav, title, summary, topics, books)
//   content/<id>/meta.json            only for chapters that are written:
//     {
//       "objectives": { "en": [...], "ko": [...] },
//       "examples": [
//         { "name": "eliza", "file": "eliza.py",
//           "title":   { "en": "...", "ko": "..." },
//           "summary": { "en": "...", "ko": "..." },
//           "images":  ["vacuum.png"] }          // optional, files in examples/
//       ]
//     }
//   content/<id>/notes.ko.html        lecture notes (HTML fragment, Korean)
//   content/<id>/notes.en.html        lecture notes (HTML fragment, English)
//   content/<id>/examples/<file>      example sources; <name>.out = captured output
//                                     (scripts/run-examples.py writes it)
//   notebooks/{en,ko}/<NN>-<id>.ipynb  Colab notebooks, one per language (scripts/make-notebooks.py)
//   content/<id>/examples/<name>.ko.py same code with Korean comments (optional)
//
// Outputs
//   index.html, <id>/index.html for every chapter, 404.html

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const data = JSON.parse(fs.readFileSync(path.join(ROOT, "chapters.json"), "utf8"));
const { repo, branch } = data.site;
const BOOKS = data.books || {};

const esc = (s) =>
  String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const bi = (t, tag = "span") => `<${tag} lang="en">${t.en}</${tag}><${tag} lang="ko">${t.ko}</${tag}>`;
const biText = (t) => `<span lang="en">${esc(t.en)}</span><span lang="ko">${esc(t.ko)}</span>`;
const pad = (n) => String(n).padStart(2, "0");

// ---- flatten chapters, number them, find which ones are written ----
const chapters = [];
data.parts.forEach((part, pi) => {
  part.num = pi + 1;
  part.chapters.forEach((ch) => {
    ch.num = chapters.length + 1;
    ch.part = part;
    const dir = path.join(ROOT, "content", ch.id);
    ch.ready = fs.existsSync(path.join(dir, "meta.json"));
    if (ch.ready) {
      ch.meta = JSON.parse(fs.readFileSync(path.join(dir, "meta.json"), "utf8"));
      ch.notes = {
        en: readOr(path.join(dir, "notes.en.html")),
        ko: readOr(path.join(dir, "notes.ko.html")),
      };
      ch.notebook = {
        en: `notebooks/en/${pad(ch.num)}-${ch.id}.ipynb`,
        ko: `notebooks/ko/${pad(ch.num)}-${ch.id}.ipynb`,
      };
      ch.hasNotebook = fs.existsSync(path.join(ROOT, ch.notebook.en));
    }
    chapters.push(ch);
  });
});
// <a data-ch="id"></a> in notes -> link with the chapter's current number
const byId = Object.fromEntries(chapters.map((c) => [c.id, c]));
for (const ch of chapters) {
  if (!ch.ready) continue;
  for (const lang of ["en", "ko"]) {
    // pictures kept next to the notes (content/<id>/media/) are referenced as src="media/..."
    ch.notes[lang] = ch.notes[lang].replace(/(src|href)="media\//g, `$1="../content/${ch.id}/media/`);
    ch.notes[lang] = ch.notes[lang].replace(/<a data-ch="([\w-]+)"><\/a>/g, (_, id) => {
      const t = byId[id];
      if (!t) throw new Error(`unknown chapter ref ${id} in ${ch.id}`);
      const label = lang === "ko" ? `${t.num}장` : `Chapter ${t.num}`;
      return `<a class="xref" href="../${id}/" title="${esc(t.title[lang])}">${label}</a>`;
    });
    // ids on the headings, and the outline for the "In this chapter" card
    ch.toc = ch.toc || {};
    ch.toc[lang] = outline(ch, lang);
    // pictures load as the reader gets near them
    ch.notes[lang] = ch.notes[lang].replace(/<img (?![^>]*\bloading=)/g, '<img loading="lazy" decoding="async" ');
  }
}
const readyCount = chapters.filter((c) => c.ready).length;
const exampleCount = chapters.reduce((n, c) => n + (c.ready ? c.meta.examples.length : 0), 0);
// pictures a reader sees in one language: those in the notes plus the plots the examples draw
const pictureCount = chapters.reduce(
  (n, c) => n + (c.ready ? (c.notes.ko.match(/<img /g) || []).length + c.meta.examples.reduce((k, e) => k + (e.images || []).length, 0) : 0),
  0
);

// Give the headings of a chapter's notes ids and return its outline:
// [{ id, text, kind }] with kind "section" (numbered <h2>), "sub" (<h3>), "story" (the story box) or "other".
// The two languages sit on the same page, so ids end in -en or -ko.
function outline(ch, lang) {
  const items = [];
  const plain = (t) => t.replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
  let section = "top";
  let subs = 0;
  let others = 0;
  let stories = 0;
  let html = ch.notes[lang].replace(
    /<h2>([\s\S]*?)<\/h2>|<div class="story">(\s*)<h3>([\s\S]*?)<\/h3>|<h3>([\s\S]*?)<\/h3>/g,
    (m, h2, gap, storyTitle, h3) => {
      if (h2 !== undefined) {
        const text = plain(h2);
        const num = text.match(/^(\d+)\./);
        section = num ? `s${num[1]}` : /^(연습 문제|Exercises)$/.test(text) ? "exercises" : `h${++others}`;
        subs = 0;
        items.push({ id: `${section}-${lang}`, text, kind: num ? "section" : "other" });
        return `<h2 id="${section}-${lang}">${h2}</h2>`;
      }
      if (storyTitle !== undefined) {
        const id = `story${stories++ ? stories : ""}-${lang}`;
        items.push({ id, text: plain(storyTitle), kind: "story" });
        return `<div class="story" id="${id}">${gap}<h3>${storyTitle}</h3>`;
      }
      const id = `${section}-${++subs}-${lang}`;
      items.push({ id, text: plain(h3), kind: "sub" });
      return `<h3 id="${id}">${h3}</h3>`;
    }
  );
  // the chapter summary is the last "key" box before the exercises
  const ex = html.indexOf(`<h2 id="exercises-${lang}">`);
  const k = html.lastIndexOf('<div class="key">', ex < 0 ? html.length : ex);
  if (k >= 0 && /이 장의 요약|ummary/.test(html.slice(k, k + 160))) {
    html = html.slice(0, k) + `<div class="key" id="summary-${lang}">` + html.slice(k + '<div class="key">'.length);
    const at = items.findIndex((it) => it.id === `exercises-${lang}`);
    items.splice(at < 0 ? items.length : at, 0, { id: `summary-${lang}`, text: lang === "ko" ? "이 장의 요약" : "Chapter summary", kind: "other" });
  }
  ch.notes[lang] = html;
  return items;
}

// The "In this chapter" card: sections, sub-headings, the story, the summary, the exercises and the examples.
function tocCard(ch, exLinks) {
  const list = (lang) => {
    const top = [];
    for (const it of ch.toc[lang]) {
      if ((it.kind === "sub" || it.kind === "story") && top.length) top[top.length - 1].children.push(it);
      else top.push({ ...it, children: [] });
    }
    const link = (it) =>
      `<a href="#${it.id}">${it.kind === "story" ? `<span class="toc-tag">${lang === "ko" ? "옛날 이야기" : "Story"}</span>` : ""}${esc(it.text)}</a>`;
    return top
      .map((it) => `<li>${link(it)}${it.children.length ? `<ul>${it.children.map((c) => `<li>${link(c)}</li>`).join("")}</ul>` : ""}</li>`)
      .join("");
  };
  return `
      <section class="card chapter-toc">
        <h2>${biText({ en: "In this chapter", ko: "이 장의 목차" })}</h2>
        <nav aria-label="Table of contents">
          <ul lang="en">${list("en")}</ul>
          <ul lang="ko">${list("ko")}</ul>
          <ul><li><a href="#examples">${biText({ en: "Examples", ko: "예제" })}</a><ul>${exLinks}</ul></li></ul>
        </nav>
      </section>`;
}

function readOr(p) {
  return fs.existsSync(p) ? fs.readFileSync(p, "utf8") : "";
}

const colabUrl = (nb) => `https://colab.research.google.com/github/${repo}/blob/${branch}/${nb}`;
const ghUrl = (p) => `https://github.com/${repo}/blob/${branch}/${p}`;

const ICON =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%232b2870'/%3E%3Ctext x='4' y='22' font-family='monospace' font-size='15' font-weight='700' fill='%23ffb547'%3EAI%3C/text%3E%3C/svg%3E";

// ---- shared pieces ----
function head(root, titleEn, titleKo) {
  return `<!DOCTYPE html>
<html lang="en" data-lang="en" data-title-en="${esc(titleEn)}" data-title-ko="${esc(titleKo)}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${esc(titleEn)}</title>
  <meta name="description" content="Introduction to Artificial Intelligence — a bilingual (English/Korean) online course for beginners in ${chapters.length} chapters.">
  <link rel="icon" href="${ICON}">
  <script src="${root}js/lang.js"></script>
  <link rel="stylesheet" href="${root}css/style.css">
</head>`;
}

function topbar(root, current) {
  let menu = "";
  for (const part of data.parts) {
    menu += `          <li class="toc-part">${biText({ en: `Part ${part.num} · ${part.title.en}`, ko: `${part.num}부 · ${part.title.ko}` })}</li>\n`;
    for (const ch of part.chapters) {
      const cur = current === ch ? ' aria-current="page"' : "";
      const cls = ch.ready ? "" : ' class="planned"';
      menu += `          <li><a${cls} href="${root}${ch.id}/"${cur}><span class="toc-num">${pad(ch.num)}</span>${biText(ch.title)}</a></li>\n`;
    }
  }
  const summary = current
    ? `<span class="toc-num">${pad(current.num)}</span>${biText(current.title)}`
    : biText({ en: "Chapters", ko: "목차" });

  // The short nav row: on the home page every part; on a chapter page the
  // chapters of its part.
  let nav = "";
  if (current) {
    for (const ch of current.part.chapters) {
      const cur = current === ch ? ' aria-current="page"' : "";
      nav += `        <a href="${root}${ch.id}/"${cur} title="${esc(ch.title.en)} / ${esc(ch.title.ko)}">${biText(ch.nav)}</a>\n`;
    }
  } else {
    for (const part of data.parts) {
      nav += `        <a href="#${part.id}" title="${esc(part.title.en)} / ${esc(part.title.ko)}">${biText({ en: `${part.num}. ${part.nav.en}`, ko: `${part.num}. ${part.nav.ko}` })}</a>\n`;
    }
  }
  return `  <div class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="${root}index.html"><span class="logo" aria-hidden="true">AI</span><span>Introduction to AI</span></a>
      <details class="toc">
        <summary>${summary}<span class="toc-caret" aria-hidden="true">▾</span></summary>
        <ol class="toc-menu">
${menu}        </ol>
      </details>
      <nav class="chapnav" aria-label="Chapters / 장">
${nav}      </nav>
      <div class="lang-switch" role="group" aria-label="Language / 언어">
        <button type="button" data-set-lang="en" aria-pressed="true">EN</button><button type="button" data-set-lang="ko" aria-pressed="false">한국어</button>
      </div>
    </div>
  </div>`;
}

const footer = (root) => `  <footer class="site-foot">
    ${biText({
      en: "Introduction to Artificial Intelligence · Department of Computer Software, International College, Konkuk University",
      ko: "인공지능 개론 · 건국대학교 국제대학 컴퓨터소프트웨어학과",
    })}
    · <a href="https://github.com/${repo}">GitHub</a>
  </footer>`;

// ---- home page ----
function homePage() {
  let parts = "";
  for (const part of data.parts) {
    let cards = "";
    for (const ch of part.chapters) {
      const topics = ch.topics.en
        .slice(0, 4)
        .map((t, i) => `<li>${biText({ en: t, ko: ch.topics.ko[i] })}</li>`)
        .join("");
      const badge = ch.ready
        ? `<span class="badge ready">${biText({ en: "Ready", ko: "공개" })}</span>`
        : `<span class="badge planned">${biText({ en: "In preparation", ko: "준비 중" })}</span>`;
      const extra = ch.ready
        ? biText({ en: `${ch.meta.examples.length} examples · notebook`, ko: `예제 ${ch.meta.examples.length}개 · 노트북` })
        : biText({ en: `${ch.topics.en.length} topics`, ko: `주제 ${ch.topics.en.length}개` });
      cards += `      <article class="chapter-card${ch.ready ? "" : " planned"}">
        <a class="chapter-card-head" href="${ch.id}/">
          <span class="ch-num">${pad(ch.num)}</span>
          <span class="ch-name">${biText(ch.title)}<small>${extra}</small></span>
          <span class="ch-go" aria-hidden="true">→</span>
        </a>
        <p class="ch-sum">${biText(ch.summary)}</p>
        <ul class="ch-topics">${topics}</ul>
        <p class="ch-foot"><code>${ch.id}/</code>${badge}</p>
      </article>
`;
    }
    parts += `  <section class="part" id="${part.id}">
    <div class="part-head"><span class="part-num">${biText({ en: `Part ${part.num}`, ko: `${part.num}부` })}</span><h2>${biText(part.title)}</h2></div>
    <p class="lead">${biText(part.summary)}</p>
    <div class="chapter-grid">
${cards}    </div>
  </section>
`;
  }

  const first = chapters[0];
  return `${head("", "Introduction to AI", "인공지능 개론")}
<body>
${topbar("", null)}
  <div class="page">
  <header class="hero">
    <div class="hero-text">
      <p class="eyebrow">${biText({ en: "Online course · English / 한국어", ko: "온라인 강의 · 영어 / 한국어" })}</p>
      <h1>${biText({ en: "Introduction to Artificial Intelligence", ko: "인공지능 개론" })}</h1>
      <p class="lead">${biText({
        en: "From search and logic to deep learning, large language models, agents and robots — one continuous course in seven parts. No programming or maths background is needed: every idea starts in plain words, every formula is read aloud, and every example is explained line by line. Read the notes here and run the examples in Google Colab.",
        ko: "탐색과 논리에서 딥러닝, 대규모 언어 모델, 에이전트, 로봇까지 — 일곱 부로 이어지는 하나의 과정입니다. 프로그래밍이나 수학을 몰라도 됩니다. 모든 개념은 쉬운 말로 시작하고, 수식에는 읽는 법을, 예제에는 한 줄씩 해설을 붙였습니다. 강의 노트는 여기서 읽고, 예제는 Google Colab에서 실행합니다.",
      })}</p>
      <div class="hero-actions">
        <a class="btn primary" href="${first.id}/">${biText({ en: "Start with Chapter 1", ko: "1장부터 시작하기" })}</a>
        <a class="btn" href="#${data.parts[0].id}">${biText({ en: "Browse the chapters", ko: "목차 보기" })}</a>
      </div>
      <p class="hero-stats">${biText(readyCount === chapters.length ? {
        en: `7 parts · ${chapters.length} chapters · ${pictureCount} pictures · ${exampleCount} examples · Colab notebooks in English and Korean`,
        ko: `7부 · ${chapters.length}개 장 · 그림 ${pictureCount}개 · 예제 ${exampleCount}개 · 한국어·영어 Colab 노트북`,
      } : {
        en: `7 parts · ${chapters.length} chapters · ${readyCount} published so far · ${exampleCount} examples`,
        ko: `7부 · ${chapters.length}개 장 · 현재 ${readyCount}개 장 공개 · 예제 ${exampleCount}개`,
      })}</p>
    </div>
    <div class="hero-term" aria-hidden="true">
      <div class="term-bar"><span class="dots"><i></i><i></i><i></i></span><span>agent.py</span></div>
      <pre><span class="p">def</span> agent(percept):
    <span class="p">state</span> = update(state, percept)
    <span class="p">action</span> = choose(state, goals)
    <span class="p">return</span> action

<span class="p">&gt;&gt;&gt;</span> agent(("A", "dirty"))
'suck'
<span class="p">&gt;&gt;&gt;</span> <span class="cursor"> </span></pre>
    </div>
  </header>

  <section class="howto" aria-label="How to use / 사용법">
    <ol>
      <li><span class="n">1</span><div><strong>${biText({ en: "Read the notes", ko: "노트 읽기" })}</strong><p>${biText({ en: "Each chapter opens with learning objectives, then the lecture notes: a plain-words box at the start of every section, small examples worked by hand, and a box for every new term.", ko: "각 장은 학습 목표로 시작하고 강의 노트가 이어집니다. 절마다 \"쉽게 말하면\" 상자로 시작하고, 손으로 풀어 보는 작은 예와 새 용어 풀이 상자가 있습니다." })}</p></div></li>
      <li><span class="n">2</span><div><strong>${biText({ en: "Run it in Colab", ko: "Colab에서 실행하기" })}</strong><p>${biText({ en: "Every chapter has a notebook in English and one in Korean (with the code comments translated). Open it in Colab, run each cell, read the line-by-line notes, then change the code and run it again.", ko: "모든 장에 한국어 노트북과 영어 노트북이 있습니다 (코드 주석도 번역됨). Colab에서 열어 셀을 실행하고, 한 줄씩 읽기 해설을 본 다음, 코드를 바꿔 다시 실행해 보세요." })}</p></div></li>
      <li><span class="n">3</span><div><strong>${biText({ en: "Check yourself", ko: "스스로 확인하기" })}</strong><p>${biText({ en: "Exercises at the end of each section. Write lab reports as hypothesis → measurement → first mismatch → conclusion.", ko: "절마다 연습 문제가 있습니다. 실습 보고서는 가설 → 측정 → 처음 어긋난 지점 → 결론 순서로 씁니다." })}</p></div></li>
    </ol>
    <p class="tip">${bi({
      en: 'Short addresses: add a chapter name to the site address, e.g. <a href="agents/"><code>agents/</code></a> or <a href="vectors/"><code>vectors/</code></a>.',
      ko: '짧은 주소: 사이트 주소 뒤에 장 이름을 붙이면 됩니다. 예: <a href="agents/"><code>agents/</code></a>, <a href="vectors/"><code>vectors/</code></a>',
    })}</p>
  </section>

  <main class="list" id="chapters">
${parts}  </main>
${footer("")}
  </div>
</body>
</html>
`;
}

// ---- chapter pages ----
function codeBlock(src) {
  const lines = src.replace(/\n$/, "").split("\n");
  return `<pre class="code"><code>${lines.map((l) => `<span class="ln">${esc(l)}</span>`).join("\n")}</code></pre>`;
}

function booksCard(ch) {
  if (!ch.books || !ch.books.length) return "";
  const items = ch.books
    .map((b) => {
      const bk = BOOKS[b];
      if (!bk) throw new Error(`unknown book ${b} in ${ch.id}`);
      const t = biText(bk);
      return `<li>${bk.url ? `<a href="${bk.url}">${t}</a>` : t}</li>`;
    })
    .join("");
  return `
      <section class="card">
        <h2>${biText({ en: "Further reading", ko: "참고 도서" })}</h2>
        <ul>${items}</ul>
      </section>`;
}

function chapterPage(ch, idx) {
  const root = "../";
  const prev = chapters[idx - 1];
  const next = chapters[idx + 1];
  const pager = `<nav class="pager" aria-label="Previous / next chapter">${
    prev ? `<a href="../${prev.id}/" title="${esc(prev.title.en)}">← ${biText({ en: `Ch. ${prev.num}`, ko: `${prev.num}장` })}</a>` : ""
  }${next ? `<a href="../${next.id}/" title="${esc(next.title.en)}">${biText({ en: `Ch. ${next.num}`, ko: `${next.num}장` })} →</a>` : ""}</nav>`;

  const topics = ch.topics.en.map((t, i) => `<li>${biText({ en: t, ko: ch.topics.ko[i] })}</li>`).join("");

  let main;
  let side = `
      <section class="card">
        <h2>${biText({ en: "Topics", ko: "다루는 주제" })}</h2>
        <ul>${topics}</ul>
      </section>${booksCard(ch)}`;

  if (ch.ready) {
    const m = ch.meta;
    const obj = m.objectives.en.map((t, i) => `<li>${biText({ en: t, ko: m.objectives.ko[i] })}</li>`).join("\n        ");
    let ex = "";
    for (const e of m.examples) {
      const srcPath = `content/${ch.id}/examples/${e.file}`;
      const src = fs.readFileSync(path.join(ROOT, srcPath), "utf8");
      const koFile = e.file.replace(/\.py$/, ".ko.py");
      const koPath = `content/${ch.id}/examples/${koFile}`;
      const srcKo = fs.existsSync(path.join(ROOT, koPath)) ? fs.readFileSync(path.join(ROOT, koPath), "utf8") : null;
      const files = { en: [e.file, srcPath, src], ko: srcKo ? [koFile, koPath, srcKo] : [e.file, srcPath, src] };
      const walk = (lang) => {
        const items = (e.walk && e.walk[lang]) || [];
        if (!items.length) return "";
        const [, , code] = files[lang];
        for (const it of items) {
          if (!code.includes(it.code)) throw new Error(`walk snippet not in ${files[lang][0]} (${ch.id}): ${it.code}`);
        }
        const lis = items.map((it) => `<li><pre class="walk-code"><code>${esc(it.code)}</code></pre><p>${it.text}</p></li>`).join("");
        return `
        <details class="walk" open lang="${lang}">
          <summary>${lang === "ko" ? "코드 한 줄씩 읽기" : "Reading the code, line by line"}</summary>
          <ol>${lis}</ol>
        </details>`;
      };
      const outPath = path.join(ROOT, "content", ch.id, "examples", e.name + ".out");
      const out = fs.existsSync(outPath) ? fs.readFileSync(outPath, "utf8") : null;
      const imgs = (e.images || [])
        .map((im) => `<figure><img src="../content/${ch.id}/examples/${im}" alt="${esc(e.title.en)}" loading="lazy"></figure>`)
        .join("");
      ex += `
      <article class="example" id="ex-${e.name}">
        <div class="example-head">
          <h3>${biText(e.title)}<code lang="en">${esc(files.en[0])}</code><code lang="ko">${esc(files.ko[0])}</code></h3>
          <span class="example-links"><a lang="en" href="${ghUrl(files.en[1])}">Source</a><a lang="ko" href="${ghUrl(files.ko[1])}">소스</a></span>
          <p>${biText(e.summary)}</p>
        </div>
${["en", "ko"].map((lang) => `
        <details lang="${lang}"${e.walk ? " open" : ""}>
          <summary>${lang === "ko" ? "코드" : "Code"} · ${esc(files[lang][0])}</summary>
          ${codeBlock(files[lang][2])}
        </details>${walk(lang)}`).join("")}${
          out !== null
            ? `
        <details open>
          <summary>${biText({ en: "Output", ko: "실행 결과" })}</summary>
          <pre class="output">${esc(out.replace(/\n$/, ""))}</pre>
        </details>`
            : ""
        }${imgs}
      </article>`;
    }
    const notes = `
    <article class="notes" lang="en">${ch.notes.en}</article>
    <article class="notes" lang="ko">${ch.notes.ko}</article>`;

    main = `
    <section class="objectives" aria-label="Learning objectives">
      <h2 class="section-title">${biText({ en: "By the end of this chapter you can", ko: "이 장을 마치면 할 수 있는 것" })}</h2>
      <ol>
        ${obj}
      </ol>
    </section>
${notes}
    <h2 class="section-title" id="examples">${biText({ en: "Examples", ko: "예제" })}</h2>${ex}`;

    const nb = ch.hasNotebook
      ? `<a class="btn primary" lang="en" href="${colabUrl(ch.notebook.en)}">Open in Colab</a><a class="btn primary" lang="ko" href="${colabUrl(ch.notebook.ko)}">Colab에서 열기</a>
        <a class="btn" lang="en" href="${ghUrl(ch.notebook.en)}">View notebook</a><a class="btn" lang="ko" href="${ghUrl(ch.notebook.ko)}">노트북 보기</a>`
      : "";
    const exLinks = m.examples.map((e) => `<li><a href="#ex-${e.name}">${biText(e.title)}</a></li>`).join("");
    side =
      `
      <section class="card">
        <h2>${biText({ en: "Practice", ko: "실습" })}</h2>
        ${nb}
        <p>${biText({
          en: "The notebook contains every example on this page. Run it top to bottom, then change something and predict the result before you run it again.",
          ko: "노트북에 이 페이지의 모든 예제가 들어 있습니다. 위에서부터 실행한 뒤, 무언가를 바꾸고 결과를 먼저 예측한 다음 다시 실행해 보세요.",
        })}</p>
      </section>${tocCard(ch, exLinks)}` + side;
  } else {
    side = booksCard(ch);
    main = `
    <section class="planned-box">
      <p class="callout">${biText({
        en: "This chapter is in preparation. The topics below are what it will cover.",
        ko: "이 장은 준비 중입니다. 아래는 이 장에서 다룰 주제입니다.",
      })}</p>
      <div class="notes">
        <h2 class="notes-title">${biText({ en: "What this chapter will cover", ko: "이 장에서 다룰 내용" })}</h2>
        <ul>${topics}</ul>
      </div>
    </section>`;
  }

  const titleEn = `${pad(ch.num)}. ${ch.title.en} · Introduction to AI`;
  const titleKo = `${pad(ch.num)}. ${ch.title.ko} · 인공지능 개론`;
  return `${head(root, titleEn, titleKo)}
<body>
${topbar(root, ch)}
  <div class="page">
  <header class="page-head">
    <div class="page-head-top">
      <p class="eyebrow">${biText({
        en: `Part ${ch.part.num} · ${ch.part.title.en} — Chapter ${ch.num}`,
        ko: `${ch.part.num}부 · ${ch.part.title.ko} — ${ch.num}장`,
      })}</p>
      ${pager}
    </div>
    <h1>${biText(ch.title)}</h1>
    <p>${biText(ch.summary)}</p>
  </header>
  <div class="chapter-layout${side.trim() ? "" : " single"}">
    <div class="chapter-main">${main}
    </div>${side.trim() ? `
    <aside class="chapter-side">${side}
    </aside>` : ""}
  </div>
  <div class="page-head-top" style="margin-top:32px">${pager}</div>
${footer(root)}
  </div>
</body>
</html>
`;
}

function notFound() {
  return `${head("/introduction-of-ai/", "Not found · Introduction to AI", "찾을 수 없음 · 인공지능 개론")}
<body>
${topbar("/introduction-of-ai/", null)}
  <div class="page">
    <header class="page-head"><h1>${biText({ en: "Page not found", ko: "페이지를 찾을 수 없습니다" })}</h1>
    <p><a href="/introduction-of-ai/">${biText({ en: "Back to the chapter list", ko: "목차로 돌아가기" })}</a></p></header>
  </div>
</body>
</html>
`;
}

// ---- write ----
fs.writeFileSync(path.join(ROOT, "index.html"), homePage());
chapters.forEach((ch, i) => {
  const dir = path.join(ROOT, ch.id);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "index.html"), chapterPage(ch, i));
});
fs.writeFileSync(path.join(ROOT, "404.html"), notFound());
console.log(`${chapters.length} chapters (${readyCount} written, ${exampleCount} examples, ${pictureCount} pictures)`);
const noNb = chapters.filter((c) => c.ready && !c.hasNotebook).map((c) => c.id);
if (noNb.length) console.log("no notebook yet:", noNb.join(", "));

// Remove the pages of chapters that no longer exist (e.g. after a chapter was split or renamed).
const keepIds = new Set(chapters.map((c) => c.id));
for (const name of fs.readdirSync(ROOT)) {
  const dir = path.join(ROOT, name);
  const page = path.join(dir, "index.html");
  if (keepIds.has(name) || !fs.statSync(dir).isDirectory() || !fs.existsSync(page)) continue;
  if (fs.readdirSync(dir).length === 1 && fs.readFileSync(page, "utf8").includes('class="page-head"')) {
    fs.rmSync(dir, { recursive: true });
    console.log("removed the page of a chapter that no longer exists:", name);
  }
}
