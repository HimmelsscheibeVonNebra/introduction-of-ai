# Concept pictures for the notes of "Unsupervised learning".
#   python3 content/unsupervised/media/figures.py              draw every picture (Korean and English)
#   python3 content/unsupervised/media/figures.py elbow        draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (kmeans_gmm.out, hierarchy_dbscan.out, pca_digits.out)
# or are computed here (fixed seeds). Pictures marked "sketch" show an idea, not measured data.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Ellipse, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

SCORES = np.array([1, 2, 3, 10, 11, 13], dtype=float)                 # the quiz scores of the notes
G1 = np.array([0, 1, 1, 1, 1, 1])                                      # step 1 groups
G2 = np.array([0, 0, 0, 1, 1, 1])                                      # step 2 groups
GROUP_COLOURS = [nf.INDIGO, nf.AMBER]
INERTIA = [2635.1, 1054.9, 213.2, 188.7, 163.0, 137.6]                 # kmeans_gmm.out, k = 1..6
FRIENDS = {"Ana": (0, 0), "Ben": (1, 0), "Cho": (5, 4), "Dev": (6, 4), "Eli": (6, 6)}
GREY = "#b8bcc8"


def blob(rng, centre, n=40, spread=(1.0, 0.35), angle=0.0):
    """n points around centre, stretched along `angle` (degrees)."""
    p = rng.normal(size=(n, 2)) * np.array(spread)
    a = np.radians(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ rot.T + np.array(centre)


# ---------------------------------------------------------------- section 0

@nf.figure("labels-or-not", size=(8, 3.6))
def labels_or_not(ax, t):
    nf.text(ax, 22, 40, t("레이블이 있는 데이터 (지도학습)", "Data with labels (supervised)"), bold=True, fs=10.5)
    for k, (lab, col) in enumerate([("스팸", nf.RED_SOFT), ("스팸 아님", nf.GREEN_SOFT), ("스팸", nf.RED_SOFT),
                                    ("스팸 아님", nf.GREEN_SOFT)]):
        x, y = 8 + (k % 2) * 22, 29 - (k // 2) * 14
        nf.doc(ax, x - 1, y, w=7, h=9, lines=3)
        nf.box(ax, x + 8.5, y, 12, 6.5, t(lab, ["spam", "not spam", "spam", "not spam"][k]), fc=col,
               ec=nf.RED if "아님" not in lab else nf.GREEN, fs=9.5)
    nf.note(ax, 22, 4, t("메일마다 사람이 정답을 달았습니다", "a person wrote the answer on every mail"))
    nf.line(ax, (47, 4), (47, 42), color=nf.LINE, dashed=True)
    nf.text(ax, 75, 40, t("레이블이 없는 데이터 (비지도학습)", "Data without labels (unsupervised)"), bold=True, fs=10.5)
    for k in range(4):
        x, y = 62 + (k % 2) * 17, 29 - (k // 2) * 14
        nf.doc(ax, x, y, w=7, h=9, lines=3, color=nf.MUTED)
        nf.text(ax, x + 7, y, "?", fs=16, color=nf.MUTED, bold=True)
    nf.note(ax, 75, 4, t("정답 없이 데이터만 있습니다. 구조는 스스로 찾습니다", "only the data, no answers: find the structure yourself"))


@nf.figure("moving-boxes", size=(8.5, 3.5))
def moving_boxes(ax, t):
    nf.text(ax, 22, 40, t("표시 없는 상자 200개", "200 unmarked boxes"), bold=True, fs=10.5)
    rng = np.random.default_rng(3)
    kinds = [nf.AMBER_SOFT, nf.BLUE_SOFT, nf.GREEN_SOFT]
    kind_edge = [nf.AMBER, nf.BLUE, nf.GREEN]
    for k in range(12):
        x = 7 + (k % 4) * 10 + rng.uniform(-1.2, 1.2)
        y = 28 - (k // 4) * 9 + rng.uniform(-1, 1)
        nf.box(ax, x, y, 8, 7, "", fc=nf.GRAY_SOFT, ec=nf.MUTED, lw=1.2)
    nf.arrow(ax, (42, 21), (55, 21), t("열어 보고\n비슷한 것끼리", "open them,\ngroup alike"), lw=2.2, off=5.5, fs=9.5)
    nf.text(ax, 79, 40, t("스스로 찾아낸 묶음", "groups found by yourself"), bold=True, fs=10.5)
    names = t(["주방 물건", "책", "옷"], ["kitchen things", "books", "clothes"])
    for g in range(3):
        x0 = 66 + (g % 2) * 20 if g < 2 else 76
        y0 = 27 if g < 2 else 12
        for s in range(3):
            nf.box(ax, x0 - 3 + s * 3.2, y0 - 2.5 + s * 3.2 , 7.4, 6, "", fc=kinds[g], ec=kind_edge[g], lw=1.2)
        nf.note(ax, x0 + 1, y0 - 8.2, names[g], fs=10, color=nf.INK)


# ---------------------------------------------------------------- section 1

def number_line(ax, y, x0=26, scale=5.0, ticks=True):
    ax.plot([x0 - 2, x0 + 14.5 * scale], [y, y], color=nf.LINE, lw=1.6, zorder=1)
    return lambda v: x0 + v * scale


@nf.figure("kmeans-steps", size=(8.5, 5.2))
def kmeans_steps(ax, t):
    rows = [
        (52, t("처음", "start"), t("중심 1, 2", "centres 1, 2"), None, [1.0, 2.0]),
        (34, t("1단계 뒤", "after step 1"), t("중심 1.0, 7.8", "centres 1.0, 7.8"), G1, [1.0, 7.8]),
        (16, t("2단계 뒤", "after step 2"), t("중심 2.0, 11.33", "centres 2.0, 11.33"), G2, [2.0, 11.33]),
    ]
    for y, title, sub, groups, centres in rows:
        X = number_line(ax, y)
        nf.text(ax, 1.5, y + 1.5, title, ha="left", bold=True, fs=10.5)
        nf.note(ax, 1.5, y - 2.8, sub, ha="left", fs=9.5)
        for v, g in zip(SCORES, groups if groups is not None else [None] * 6):
            nf.node(ax, X(v), y, "", r=1.7, fc=GREY if g is None else GROUP_COLOURS[g])
            nf.note(ax, X(v), y - 4.2, f"{v:.0f}", fs=9)
        for c in centres:
            ax.plot([X(c)], [y + 4.6], marker="v", color=nf.RED, ms=9, zorder=4)
            nf.text(ax, X(c), y + 8.2, f"{c:g}", fs=9.5, color=nf.RED, bold=True)
    nf.note(ax, 50, 3, t("▼ 빨강 = 중심, 남색 = 그룹 0, 주황 = 그룹 1. 3단계에서는 바뀐 것이 없어 끝납니다",
                       "red ▼ = centre, indigo = group 0, amber = group 1. In step 3 nothing changes, so it stops"), fs=9)


@nf.figure("inertia-sum", size=(8.5, 5.0))
def inertia_sum(ax, t):
    cs = [2.0, 11.0 + 1 / 3]
    X = number_line(ax, 47)
    for v, g in zip(SCORES, G2):
        nf.node(ax, X(v), 47, "", r=1.7, fc=GROUP_COLOURS[g])
        nf.note(ax, X(v), 42.8, f"{v:.0f}", fs=9)
    for c in cs:
        ax.plot([X(c)], [51.6], marker="v", color=nf.RED, ms=9, zorder=4)
        nf.text(ax, X(c), 55.5, f"{c:.2f}".rstrip("0").rstrip("."), fs=9.5, color=nf.RED, bold=True)
    nf.note(ax, 1.5, 55.5, t("중심", "centres"), ha="left", fs=9.5)
    nf.note(ax, 1.5, 47, t("점수", "scores"), ha="left", fs=9.5)
    nf.note(ax, 1.5, 34, t("중심까지 거리", "distance to centre"), ha="left", fs=9.5)
    nf.note(ax, 1.5, 25, t("거리의 제곱", "distance squared"), ha="left", fs=9.5)
    d = np.abs(SCORES - np.array([cs[g] for g in G2]))
    for k, v in enumerate(SCORES):
        nf.text(ax, X(v), 34, f"{d[k]:.2f}", fs=10)
        nf.text(ax, X(v), 25, f"{d[k] ** 2:.2f}", fs=10.5, bold=True, color=nf.INK)
    s0, s1 = (d[:3] ** 2).sum(), (d[3:] ** 2).sum()
    nf.box(ax, X(2.0), 15, 14, 6.5, f"{s0:.2f}", fc=nf.INDIGO_SOFT, ec=nf.INDIGO, bold=True, fs=10.5)
    nf.box(ax, X(11.33), 15, 14, 6.5, f"{s1:.2f}", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    nf.note(ax, 1.5, 15, t("그룹별 합", "sum per group"), ha="left", fs=9.5)
    nf.box(ax, 58, 5, 40, 6.5, f"{s0:.2f} + {s1:.2f} = {s0 + s1:.2f}", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=11)
    nf.note(ax, 1.5, 5, t("관성", "inertia"), ha="left", fs=9.5)


@nf.figure("elbow", size=(7, 3.5), kind="plot")
def elbow(ax, t):
    ks = np.arange(1, 7)
    ax.plot(ks, INERTIA, marker="o", ms=6, lw=2, color=nf.INDIGO)
    ax.plot([3], [INERTIA[2]], marker="o", ms=11, color=nf.AMBER, zorder=5)
    for k, v in zip(ks, INERTIA):
        ax.annotate(f"{v:.1f}", (k, v), xytext=(6, -17) if k == 3 else (6, 7), textcoords="offset points", fontsize=9.5, color=nf.MUTED)
    ax.text(3.7, 1700, t("팔꿈치: k = 3\n(실제 덩어리 3개)", "elbow: k = 3\n(there are 3 blobs)"), fontsize=10.5, color=nf.INK, ha="left")
    ax.annotate("", xy=(3.05, INERTIA[2] + 60), xytext=(3.7, 1600), arrowprops=dict(arrowstyle="->", color=nf.AMBER, lw=1.8))
    ax.set_xticks(ks)
    ax.set_ylim(0, 2950)
    nf.style(ax, t("그룹 수 k", "number of groups k"), t("관성", "inertia"))


@nf.figure("kmeans-round", size=(8, 3.5))
def kmeans_round(ax, t):
    rng = np.random.default_rng(170)
    centres = [(0, 0), (0, 3.4), (0, 6.8)]
    clouds = [blob(rng, c, 45, spread=(2.0, 0.3), angle=35) for c in centres]
    pts = np.vstack(clouds)
    true = np.repeat([0, 1, 2], 45)
    cols = [nf.INDIGO, nf.AMBER, nf.GREEN]
    kc = np.array([c.mean(axis=0) for c in clouds])
    near = np.argmin(((pts[:, None, :] - kc[None]) ** 2).sum(-1), axis=1)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    k = min(42 / (hi[0] - lo[0]), 27 / (hi[1] - lo[1]))

    def place(p, x0):
        return x0 + 4 + (p[0] - lo[0]) * k, 8.5 + (p[1] - lo[1]) * k
    for x0, labels, title in [(0, true, t("실제 세 그룹 (길쭉하고 기울어짐)", "the real three groups (long, tilted)")),
                              (50, near, t("가까운 중심으로만 나눈 결과", "split by the nearest centre only"))]:
        nf.text(ax, x0 + 25, 41, title, bold=True, fs=10.5)
        for p, g in zip(pts, labels):
            ax.add_patch(Circle(place(p, x0), 0.75, color=cols[g], zorder=3))
        if x0:
            for c in kc:
                ax.plot(*[[v] for v in place(c, x0)], marker="x", color=nf.RED, ms=9, mew=2.4, zorder=4)
    nf.arrow(ax, (46, 24), (53, 24), color=nf.MUTED, lw=1.5)
    nf.note(ax, 50, 2.5, t("× = 중심. 색이 섞입니다: 둥근 그룹을 가정한 한계. 개념을 보여 주는 스케치입니다",
                           "x = centre. Colours get mixed: the limit of assuming round groups. A sketch of the idea"), fs=9)


# ---------------------------------------------------------------- section 2

def _cloud_panel(ax, pts, x0, w=44, y0=7, h=29):
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    k = min(w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
    cx, cy = x0 + w / 2, y0 + h / 2
    mid = (lo + hi) / 2
    return k, (lambda p: (cx + (p[0] - mid[0]) * k, cy + (p[1] - mid[1]) * k))


@nf.figure("gmm-shapes", size=(8, 3.8))
def gmm_shapes(ax, t):
    rng = np.random.default_rng(5)
    pts = blob(rng, (0, 0), 70, spread=(2.0, 0.45), angle=30)
    centre = pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(pts.T))
    k = 14 / (2 * np.sqrt(evals[1]))
    cx, cy = 24, 22.5
    for x0, title in [(0, t("k-means: 중심 위치만 압니다", "k-means: knows only the centre")),
                      (50, t("가우스 혼합: 위치, 모양, 방향", "Gaussian mixture: centre, shape, direction"))]:
        nf.text(ax, x0 + 24, 44, title, bold=True, fs=10.5)
        for p in pts:
            ax.add_patch(Circle((cx + x0 + (p[0] - centre[0]) * k, cy + (p[1] - centre[1]) * k), 0.7, color=nf.INDIGO, zorder=3))
        ax.plot([cx + x0], [cy], marker="x", color=nf.RED, ms=9, mew=2.4, zorder=4)
    ax.add_patch(Circle((cx, cy), 2 * np.sqrt(evals.mean()) * k, fill=False, ec=nf.AMBER, lw=2.2, ls="--", zorder=4))
    ang = np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))
    ax.add_patch(Ellipse((cx + 50, cy), 4 * np.sqrt(evals[1]) * k, 4 * np.sqrt(evals[0]) * k, angle=ang,
                         fill=False, ec=nf.GREEN, lw=2.2, zorder=4))
    nf.note(ax, 24, 3.5, t("둥근 원: 길쭉한 그룹을 못 담습니다", "a round circle cannot fit a long group"), fs=9.5)
    nf.note(ax, 74, 3.5, t("타원: 그룹의 모양과 기울기까지 맞춥니다", "an ellipse fits the shape and tilt"), fs=9.5)


@nf.figure("gmm-soft", size=(8.5, 3.9))
def gmm_soft(ax, t):
    rng = np.random.default_rng(8)
    a = blob(rng, (-2.2, 0), 35, spread=(0.9, 0.5), angle=20)
    c = blob(rng, (2.2, 0), 35, spread=(0.9, 0.5), angle=-20)
    allp = np.vstack([a, c])
    k, place = _cloud_panel(ax, allp, 3, w=38, h=24, y0=9)
    for pts, col in [(a, nf.INDIGO), (c, nf.GREEN)]:
        for p in pts:
            x, y = place(p)
            ax.add_patch(Circle((x, y), 0.8, color=col, alpha=0.75, zorder=3))
    qx, qy = place((0.05, 0.0))
    ax.add_patch(Circle((qx, qy), 1.6, color=nf.AMBER, ec=nf.INK, lw=1.5, zorder=5))
    nf.text(ax, 22, 40, t("점 하나가 두 그룹 경계에 있을 때", "a point on the border of two groups"), bold=True, fs=10.5)
    nf.note(ax, 22, 3, t("주황 = 애매한 점", "amber = the unsure point"), fs=9)
    nf.text(ax, 73, 40, t("그룹일 확률", "probability of each group"), bold=True, fs=10.5)
    rows = [(t("첫 번째 점", "first point"), "[1, 0, 0]", [1.0, 0.0, 0.0], 29),
            (t("가장 애매한 점", "the least sure point"), "[0.832, 0, 0.168]", [0.832, 0.0, 0.168], 11)]
    for name, arr, p, y in rows:
        nf.text(ax, 51, y + 6.5, f"{name}   {arr}", ha="left", fs=9.5)
        x = 52
        for share, col in zip(p, [nf.INDIGO, nf.AMBER, nf.GREEN]):
            if share > 0:
                ax.add_patch(Rectangle((x, y - 3.5), 44 * share, 7, facecolor=col, edgecolor=nf.WHITE, lw=1.2, zorder=3))
                if share > 0.1:
                    nf.text(ax, x + 44 * share / 2, y, f"{share * 100:.1f}%".replace(".0%", "%"), fs=9.5,
                            color=nf.WHITE, bold=True)
                x += 44 * share
    nf.note(ax, 74, 3, t("남색 = 첫째 그룹, 초록 = 셋째 그룹", "indigo = first group, green = third group"), fs=9)


# ---------------------------------------------------------------- section 3

@nf.figure("friends-merge", size=(8.5, 4.4))
def friends_merge(ax, t):
    def at(name):
        x, y = FRIENDS[name]
        return 8 + x * 9.5, 12 + y * 5.0
    n = {}
    for k, (x, y) in FRIENDS.items():
        px, py = at(k)
        n[k] = nf.node(ax, px, py, r=2.6, fc=nf.INDIGO if k in ("Ana", "Ben") else nf.AMBER)
        if k == "Eli":
            nf.text(ax, px - 4.5, py, f"{k} ({x}, {y})", fs=9.5, ha="right")
        else:
            nf.text(ax, px, py - 6.6, f"{k}\n({x}, {y})", fs=9.5)
    nf.line(ax, n["Ana"], n["Ben"], lw=2.2, color=nf.GREEN)
    nf.line(ax, n["Cho"], n["Dev"], lw=2.2, color=nf.GREEN)
    nf.line(ax, n["Dev"], n["Eli"], lw=2.2, color=nf.GREEN)
    nf.line(ax, n["Ben"], n["Cho"], lw=1.8, color=nf.RED, dashed=True)
    for num, (x, y) in [(1, (12.75, 16.2)), (2, (60.25, 34.2)), (3, (69.0, 35.5)), (4, (36.5, 22.5))]:
        nf.badge(ax, x, y, num, fc=nf.GREEN if num < 4 else nf.RED, tc=nf.WHITE, r=2.3)
    nf.text(ax, 86, 47, t("숫자 = 합쳐진 순서", "number = merge order"), bold=True, fs=10)
    nf.note(ax, 86, 40, t("1, 2, 3번은\n가까운 쌍부터\n(거리 1.00, 1.00, 2.00)", "1, 2, 3: the closest\npairs first\n(distance 1.00, 1.00, 2.00)"), fs=9.5)
    nf.box(ax, 85.5, 19, 26, 20, t("4번: 두 무리에서\n가장 가까운 둘\nBen–Cho\n√(4² + 4²) ≈ 5.66",
                                   "4: the closest\nmembers of the\ntwo clusters\nBen–Cho\n√(4² + 4²) ≈ 5.66"),
           fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)


@nf.figure("dendrogram", size=(7, 3.8), kind="plot")
def dendrogram(ax, t):
    names = ["Ana", "Ben", "Cho", "Dev", "Eli"]
    x = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    cols_a, cols_b = nf.INDIGO, "#c98200"

    def join(x1, h1, x2, h2, h, col):
        ax.plot([x1, x1, x2, x2], [h1, h, h, h2], color=col, lw=2.4, solid_capstyle="round")
    join(0, 0, 1, 0, 1.0, cols_a)
    join(2, 0, 3, 0, 1.0, cols_b)
    join(2.5, 1.0, 4, 0, 2.0, cols_b)
    join(0.5, 1.0, 3.25, 2.0, 5.66, nf.MUTED)
    ax.axhline(2.5, color=nf.RED, ls="--", lw=1.6)
    ax.text(1.9, 2.65, t("높이 2.5에서 자르면 두 그룹", "cut at height 2.5: two groups"), ha="center", fontsize=10, color=nf.RED)
    for h, xx in [(1.0, 0.5), (1.0, 2.5), (2.0, 3.25)]:
        ax.text(xx + 0.08, h + 0.12, f"{h:.2f}", ha="left", fontsize=9.5, color=nf.MUTED)
    ax.text(1.875, 5.78, "5.66", ha="center", fontsize=9.5, color=nf.MUTED)
    ax.set_xticks(range(5))
    ax.set_xticklabels(names, fontsize=10.5)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0, 6.5)
    nf.style(ax, None, t("합쳐진 거리", "distance when merged"))


# ---------------------------------------------------------------- section 4

@nf.figure("dbscan-roles", size=(8, 4))
def dbscan_roles(ax, t):
    C = (22, 25)
    nb = [(17, 29), (26, 29.5), (16, 21), (30.5, 22)]
    B = nb[3]
    ax.add_patch(Circle(C, 9.5, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, ls="--", lw=1.8, zorder=1))
    ax.add_patch(Circle(B, 9.5, fill=False, edgecolor=nf.BLUE, ls=":", lw=1.6, zorder=1))
    for p in nb[:3]:
        nf.node(ax, *p, r=1.5, fc=GREY)
    nf.node(ax, *B, r=1.5, fc=nf.BLUE)
    nf.node(ax, *C, r=1.9, fc=nf.INDIGO)
    N = (44, 41)
    nf.node(ax, *N, r=1.5, fc=nf.RED)
    ax.plot([C[0], C[0] + 9.5 * 0.7], [C[1], C[1] - 9.5 * 0.7], color=nf.AMBER, lw=1.6, zorder=3)
    nf.text(ax, C[0] + 5.6, C[1] - 4.3, "eps", fs=10, color="#b26a00", bold=True)
    items = [(nf.INDIGO, t("핵심 점", "core point"), t("eps 원 안에 5개 이상 (자기 포함)", "5 or more inside the eps circle (itself included)"), 40),
             (nf.BLUE, t("가장자리 점", "border point"), t("핵심 점의 이웃이지만 자기 원 안은 3개뿐", "next to a core point; only 3 in its own circle"), 27),
             (nf.RED, t("잡음", "noise"), t("어느 핵심 점의 이웃도 아님: 이름표 -1", "next to no core point: label -1"), 14)]
    for col, name, desc, y in items:
        nf.node(ax, 56, y, r=2.0, fc=col)
        nf.text(ax, 61, y + 2.8, name, ha="left", bold=True, fs=10.5)
        nf.text(ax, 61, y - 2.0, desc, ha="left", fs=9.5, color=nf.MUTED)
    nf.note(ax, 25, 9, t("회색 = eps 원 안의 다른 점", "grey = other points inside the circle"), fs=9)
    nf.note(ax, 25, 3.5, t("min_samples = 5 인 경우. 개념을 보여 주는 스케치입니다", "with min_samples = 5. A sketch of the idea"), fs=9)


@nf.figure("eps-effect", size=(8, 3.4), panels=("plot", "plot"))
def eps_effect(axes, t):
    eps = ["0.05", "0.1", "0.2", "0.5"]
    groups, noise = [28, 4, 2, 1], [218, 10, 0, 0]
    for ax, vals, title, top in [(axes[0], groups, t("그룹 수", "number of groups"), 33),
                                 (axes[1], noise, t("잡음 점 수", "number of noise points"), 255)]:
        bars = ax.bar(eps, vals, color=[GREY, GREY, nf.GREEN, GREY], width=0.6, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + top * 0.02, str(v), ha="center", fontsize=10)
        ax.set_ylim(0, top)
        nf.style(ax, "eps", None, title)
        ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- section 5

@nf.figure("pixels-as-vector", size=(8.5, 3.9))
def pixels_as_vector(ax, t):
    nf.text(ax, 16, 43, t("8×8 흑백 이미지 한 장", "one 8×8 grey image"), bold=True, fs=10.5)
    shade = lambda i, j, v: ("#2f3140" if 1.9 < np.hypot((i - 3.5) * 1.25, (j - 3.5) * 0.85) < 3.6 else "#eceef2")
    nf.grid(ax, 4, 39, [[""] * 8] * 8, cell=3.7, colors=shade)
    nf.note(ax, 16, 4, t("픽셀 64개 (0 = 흰색 … 16 = 가장 진한 검정)", "64 pixels (0 = white ... 16 = darkest)"), fs=9)
    c = nf.grid(ax, 60, 37, [["", "", "", ""]] * 4, cell=9.5, cell_h=6.5,
                rows=[t("이미지 1", "image 1"), t("이미지 2", "image 2"), "...", t("이미지 1797", "image 1797")],
                cols=t(["픽셀 1", "픽셀 2", "...", "픽셀 64"], ["pixel 1", "pixel 2", "...", "pixel 64"]),
                colors=lambda i, j, v: nf.AMBER_SOFT if i == 0 else None, fs=9.5)
    nf.arrow(ax, (36, 33), (45, c[0][0][1]), t("한 줄로 펴면", "unrolled"), color=nf.AMBER, lw=2, off=2.8)
    nf.text(ax, 79, 4, t("행 1797개 × 열 64개의 표 (행렬)", "a table (matrix) of 1797 rows x 64 columns"), fs=10, bold=True)


@nf.figure("pca-direction", size=(7, 4), kind="plot")
def pca_direction(ax, t):
    rng = np.random.default_rng(11)
    pts = blob(rng, (0, 0), 60, spread=(2.2, 0.55), angle=30)
    pts -= pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(pts.T))
    v1, v2 = evecs[:, 1], evecs[:, 0]
    v1 = v1 * np.sign(v1[0])
    v2 = v2 * np.sign(v2[1])
    proj = pts @ v1
    for p, a in zip(pts, proj):
        q = a * v1
        ax.plot([p[0], q[0]], [p[1], q[1]], color=nf.LINE, lw=0.8, zorder=1)
    ax.scatter(pts[:, 0], pts[:, 1], s=26, color=nf.INDIGO, alpha=0.8, zorder=3)
    ax.scatter(proj * v1[0], proj * v1[1], s=22, color=nf.AMBER, edgecolor=nf.INK, linewidth=0.6, zorder=4)
    L1, L2 = 2.0 * np.sqrt(evals[1]), 2.0 * np.sqrt(evals[0])
    ax.annotate("", xy=v1 * L1, xytext=-v1 * L1, arrowprops=dict(arrowstyle="<|-|>", color="#e08a00", lw=3), zorder=5)
    ax.annotate("", xy=v2 * L2 * 1.6, xytext=-v2 * L2 * 1.6, arrowprops=dict(arrowstyle="<|-|>", color=nf.GREEN, lw=2.2), zorder=5)
    ax.text(*(-v1 * L1 + [0.3, -0.75]), t("1번 방향: 가장 넓게 퍼짐", "direction 1: widest spread"), color="#b26a00", fontsize=10.5, ha="left", va="center", fontweight="bold")
    ax.text(*(v2 * L2 * 1.6 + [0.15, 0.1]), t("2번 방향", "direction 2"), color=nf.GREEN, fontsize=10.5, ha="left", fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-4.0, 3.6)
    nf.style(ax, t("특징 1", "feature 1"), t("특징 2", "feature 2"))


@nf.figure("how-much-kept", size=(8.5, 3.5), panels=("plot", "plot"))
def how_much_kept(axes, t):
    ks, kept = [2, 5, 10, 20, 30], [29, 54, 74, 89, 96]
    ax = axes[0]
    ax.plot(ks, kept, marker="o", ms=6, lw=2, color=nf.INDIGO)
    for k, v in zip(ks, kept):
        ax.annotate(f"{v}%", (k, v), xytext=(2, -14), textcoords="offset points", fontsize=9.5, color=nf.MUTED)
    ax.set_ylim(0, 108)
    ax.set_xticks(ks)
    nf.style(ax, t("남긴 방향 수", "directions kept"), t("지킨 변화 (%)", "variation kept (%)"), t("64개 중 몇 개를 남기나", "how many of the 64 to keep"))
    ax = axes[1]
    ks2, err = [2, 10, 30], [1.89, 1.02, 0.44]
    bars = ax.bar([str(k) for k in ks2], err, color=[GREY, GREY, nf.GREEN], width=0.55, zorder=3)
    for b, v in zip(bars, err):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylim(0, 2.3)
    nf.style(ax, t("남긴 방향 수", "directions kept"), t("평균 픽셀 오차 (0~16 범위)", "mean pixel error (range 0-16)"), t("숫자 0 복원", "rebuilding the digit 0"))
    ax.grid(axis="x", visible=False)


@nf.figure("neighbour-test", size=(7, 3.4), kind="plot")
def neighbour_test(ax, t):
    labels = [t("원래 64픽셀", "original 64 pixels"), t("PCA 2개", "PCA, 2 directions"), t("t-SNE 지도", "t-SNE map")]
    vals = [99, 59, 99]
    bars = ax.bar(labels, vals, color=[nf.GREEN, nf.RED, nf.GREEN], width=0.55, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 115)
    nf.style(ax, None, t("가장 가까운 이웃이\n같은 숫자인 비율 (%)", "nearest neighbour is\nthe same digit (%)"))
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- section 6

@nf.figure("stability-check", size=(8.5, 4.4))
def stability_check(ax, t):
    rng = np.random.default_rng(21)
    two = np.vstack([blob(rng, (-1.6, 0), 80, (0.5, 0.5)), blob(rng, (1.6, 0), 80, (0.5, 0.5))])
    one = rng.normal(size=(160, 2)) * 0.9
    nf.text(ax, 40, 49.5, t("데이터를 다시 뽑은 표본 1", "resample 1"), bold=True, fs=10)
    nf.text(ax, 72, 49.5, t("표본 2", "resample 2"), bold=True, fs=10)

    def panel(pts, x0, y0, colour_fn):
        for p in pts:
            ax.add_patch(Circle((x0 + 12 + p[0] * 3.4, y0 + 8 + p[1] * 3.4), 0.7, color=colour_fn(p), zorder=3))
        ax.add_patch(Rectangle((x0, y0), 24, 16, fill=False, ec=nf.LINE, lw=1.2, zorder=1))
    sub = lambda a: a[rng.permutation(len(a))[:80]]
    A1, A2 = sub(two), sub(two)
    panel(A1, 28, 29, lambda p: nf.INDIGO if p[0] < 0 else nf.AMBER)
    panel(A2, 60, 29, lambda p: nf.INDIGO if p[0] < 0 else nf.AMBER)
    B1, B2 = sub(one), sub(one)
    panel(B1, 28, 6, lambda p: nf.INDIGO if p[0] < 0 else nf.AMBER)
    panel(B2, 60, 6, lambda p: nf.INDIGO if p[1] > 0.5 * p[0] else nf.AMBER)
    nf.text(ax, 12, 37, t("안정적", "stable"), bold=True, fs=10.5, color=nf.GREEN)
    nf.note(ax, 12, 32, t("두 번 다 같은\n두 묶음", "the same two\ngroups twice"), fs=9)
    nf.text(ax, 12, 14, t("불안정", "unstable"), bold=True, fs=10.5, color=nf.RED)
    nf.note(ax, 12, 9, t("뽑을 때마다\n경계가 달라짐", "the border moves\nevery time"), fs=9)
    nf.arrow(ax, (53, 37), (59, 37), color=nf.GREEN, lw=1.6)
    nf.arrow(ax, (53, 14), (59, 14), color=nf.RED, lw=1.6, dashed=True)
    nf.note(ax, 91, 37, t("믿을 만함", "trustworthy"), fs=9.5, color=nf.GREEN)
    nf.note(ax, 91, 14, t("우연일 수 있음", "may be chance"), fs=9.5, color=nf.RED)
    nf.note(ax, 50, 1.8, t("개념을 보여 주는 스케치입니다", "a sketch of the idea"), fs=9)


# ---------------------------------------------------------------- story box

@nf.figure("story-timeline", size=(8.5, 4.4))
def story_timeline(ax, t):
    X = lambda yr: 8 + (yr - 1869) * 84 / 17
    ax.plot([X(1869) - 3, X(1886) + 3], [26, 26], color=nf.LINE, lw=2.4, zorder=1)
    events = [(1869, True, 14, 22, t("3월, 러시아 화학회에서\n발견을 발표", "March: announces the\ndiscovery to the Russian\nChemical Society")),
              (1871, False, 22, 30, t("표의 빈칸 세 곳에 들어갈\n원소의 성질을 미리 적음", "writes down the traits of\nthe elements for three gaps")),
              (1875, True, 42, 28, t("갈륨 발견\n질량: 예측 68, 실제 약 70", "gallium found\nmass: predicted 68, actual ~70")),
              (1879, False, 58, 24, t("스칸듐 발견", "scandium found")),
              (1886, True, 83, 24, t("저마늄 발견", "germanium found"))]
    for yr, up, bx, w, label in events:
        sign = 1 if up else -1
        nf.line(ax, (X(yr), 26 + sign * 8.5), (X(yr), 26 + sign * 12.5), color=nf.MUTED, lw=1.2)
        nf.node(ax, X(yr), 26, "", r=1.8, fc=nf.INDIGO if yr == 1871 else nf.AMBER)
        nf.text(ax, X(yr), 26 + sign * 5.2, str(yr), bold=True, fs=10.5)
        nf.box(ax, bx, 26 + sign * 18, w, 11, label, fc=nf.INDIGO_SOFT if yr == 1871 else nf.WHITE, fs=9.5)
    nf.note(ax, 50, 1.5, t("이야기를 시간 순서로 정리한 그림입니다", "the story in time order"), fs=9)


nf.run(__file__)
