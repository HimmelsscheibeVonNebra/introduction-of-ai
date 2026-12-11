"""Shared look for the story figures in the lecture notes.

Each chapter that tells a story from history keeps a small script,
content/<id>/media/story.py, that draws one figure twice (Korean and English
labels) with this helper:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
    import storyfig as sf

    def draw(fig, ax, t):          # t picks the label for the current language
        ax.text(0.5, 0.5, t("다리 일곱 개", "Seven bridges"), ...)

    sf.make(__file__, draw, size=(8, 4.5))   # -> story.ko.png and story.en.png

The notes show the picture with
    <figure class="story-figure"><img src="media/story.ko.png" alt="..."><figcaption>...</figcaption></figure>
(story.en.png in notes.en.html); the page generator points media/ at this folder.
Figures are drawn, never copied: no photographs, artworks, logos or faces of real people.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# the site's colours (css/style.css)
INDIGO = "#4f46c8"
INDIGO_SOFT = "#e6e4fb"
AMBER = "#ffb547"
AMBER_SOFT = "#fff1d6"
INK = "#1f2430"
MUTED = "#6b7280"
LINE = "#c9cbd6"
PAPER = "#fbfaf7"
RED = "#d9534f"
GREEN = "#2e9e6b"
BLUE = "#3b82c4"

FONTS = {"ko": ["Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "DejaVu Sans"],
         "en": ["DejaVu Sans", "Noto Sans CJK KR"]}


def use_language(lang):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONTS[lang],
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.edgecolor": LINE,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
    })


def make(script_file, draw, size=(8, 4.5), name="story", dpi=110):
    """Call draw(fig, ax, t) once per language and save <name>.<lang>.png next to script_file.

    t(ko, en) returns the label for the language being drawn. draw may replace the
    single axes with its own layout (fig.clear(); fig.add_subplot(...)).
    """
    out_dir = pathlib.Path(script_file).resolve().parent
    written = []
    for lang in ("ko", "en"):
        use_language(lang)
        fig, ax = plt.subplots(figsize=size)
        fig.patch.set_facecolor(PAPER)
        ax.set_facecolor(PAPER)

        def t(ko, en, _lang=lang):
            return ko if _lang == "ko" else en

        draw(fig, ax, t)
        path = out_dir / f"{name}.{lang}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PAPER)
        plt.close(fig)
        written.append(path.name)
    print("wrote", ", ".join(written))
