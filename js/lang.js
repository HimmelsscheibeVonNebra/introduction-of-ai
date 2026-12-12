"use strict";

// Language switch shared by every page.  Pages carry both languages as
// <span lang="en">…</span><span lang="ko">…</span>; css/style.css shows the
// one named by <html data-lang>.  English is the default; the reader's
// choice is remembered in this browser.  Loaded in <head> (before the body is
// drawn) so the page never flashes the other language.
(function () {
  const KEY = "introduction-of-ai-lang";
  const html = document.documentElement;

  function stored() {
    try {
      const v = localStorage.getItem(KEY);
      return v === "ko" || v === "en" ? v : null;
    } catch (e) {
      return null;
    }
  }

  function apply(lang) {
    html.dataset.lang = lang;
    html.lang = lang;
    const title = html.dataset["title" + (lang === "ko" ? "Ko" : "En")];
    if (title) document.title = title;
    document.querySelectorAll("[data-set-lang]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.setLang === lang));
    });
    document.dispatchEvent(new CustomEvent("langchange", { detail: lang }));
  }

  // Text in the current language, for scripts: lab.lang.t({ en, ko }).
  window.labLang = {
    get: () => html.dataset.lang || "en",
    t: (texts) => texts[html.dataset.lang] || texts.en,
  };

  apply(stored() || "en");

  document.addEventListener("DOMContentLoaded", () => {
    apply(html.dataset.lang);
    document.querySelectorAll("[data-set-lang]").forEach((b) => {
      b.addEventListener("click", () => {
        try {
          localStorage.setItem(KEY, b.dataset.setLang);
        } catch (e) {
          /* private mode: the choice lasts for this page only */
        }
        apply(b.dataset.setLang);
      });
    });
  });
})();

// The chapter menu in the top bar (<details class="toc">): close it on a
// click outside, on Escape, and after choosing a chapter on the same page.
(function () {
  document.addEventListener("click", (ev) => {
    document.querySelectorAll("details.toc[open]").forEach((d) => {
      if (!d.contains(ev.target) || ev.target.closest(".toc-menu a")) d.open = false;
    });
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape") return;
    document.querySelectorAll("details.toc[open]").forEach((d) => {
      d.open = false;
      d.querySelector("summary").focus();
    });
  });
})();

// The chapter bar scrolls sideways when a part has many chapters: keep the
// current chapter in view, and fade the edges that have more chapters behind them.
document.addEventListener("DOMContentLoaded", function () {
  const nav = document.querySelector(".chapnav");
  if (!nav) return;
  const edges = () => {
    nav.classList.toggle("more-left", nav.scrollLeft > 2);
    nav.classList.toggle("more-right", nav.scrollLeft + nav.clientWidth < nav.scrollWidth - 2);
  };
  const center = () => {
    const cur = nav.querySelector('a[aria-current="page"]');
    if (cur && nav.scrollWidth > nav.clientWidth) {
      const a = cur.getBoundingClientRect(), n = nav.getBoundingClientRect();
      nav.scrollLeft += a.left - n.left - (n.width - a.width) / 2;
    }
    edges();
  };
  nav.addEventListener("scroll", edges, { passive: true });
  window.addEventListener("resize", edges);
  // labels change width when the language changes, so re-check after a toggle
  document.addEventListener("click", (ev) => { if (ev.target.closest("[data-set-lang], .lang-toggle button")) setTimeout(center, 0); });
  center();
});

// "In this chapter" (the table of contents of a chapter page): mark the section being
// read, and keep the reader's place when the language is switched. The notes of both
// languages are on the page, so the ids of their headings end in -en or -ko.
document.addEventListener("DOMContentLoaded", function () {
  const toc = document.querySelector(".chapter-toc");
  if (!toc) return;
  const links = Array.from(toc.querySelectorAll('a[href^="#"]'));
  const target = (a) => document.getElementById(a.getAttribute("href").slice(1));
  let current = null;
  const mark = () => {
    let cur = null;
    for (const a of links) {
      const el = target(a);
      if (el && el.offsetParent !== null && el.getBoundingClientRect().top <= 130) cur = a;   // hidden: the other language
    }
    if (cur === current) return;
    if (current) current.classList.remove("current");
    if (cur) cur.classList.add("current");
    current = cur;
  };
  let queued = false;
  window.addEventListener("scroll", () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; mark(); });
  }, { passive: true });
  document.addEventListener("langchange", (ev) => {
    const m = current && current.getAttribute("href").slice(1).match(/^(.*)-(en|ko)$/);
    const twin = m && m[2] !== ev.detail && document.getElementById(m[1] + "-" + ev.detail);
    if (twin) twin.scrollIntoView();
    mark();
  });
  // a link copied in the other language (…#s2-en opened by a Korean reader) still lands on the section
  const lang = document.documentElement.dataset.lang;
  const h = location.hash.match(/^#(.*)-(en|ko)$/);
  if (h && h[2] !== lang && document.getElementById(h[1] + "-" + lang)) location.replace("#" + h[1] + "-" + lang);
  mark();
});
