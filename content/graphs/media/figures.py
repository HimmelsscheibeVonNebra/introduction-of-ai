# Concept pictures for the notes of "Graphs and graph neural networks".
#   python3 content/graphs/media/figures.py              draw every picture (Korean and English)
#   python3 content/graphs/media/figures.py adjacency    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (graph_basics.out, knowledge_graph.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.path import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

NAMES = ["Ana", "Ben", "Cho", "Dia"]
FRIENDS = [("Ana", "Ben"), ("Ana", "Cho"), ("Ben", "Cho"), ("Cho", "Dia")]
A = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]])      # the adjacency matrix of graph_basics.py
AGES = np.array([20.0, 30.0, 40.0, 50.0])


# ---------------------------------------------------------------- section 0

@nf.figure("shapes-of-data", size=(8, 2.9))
def shapes_of_data(ax, t):
    # a photo is a grid
    nf.text(ax, 17, 33, t("사진: 격자", "A photo: a grid"), bold=True)
    shades = [["#e4e7ee", "#cfd5e1", "#b7c0d2", "#cfd5e1"], ["#cfd5e1", "#9aa6bf", "#7f8db0", "#b7c0d2"],
              ["#b7c0d2", "#7f8db0", "#9aa6bf", "#cfd5e1"], ["#cfd5e1", "#b7c0d2", "#cfd5e1", "#e4e7ee"]]
    nf.grid(ax, 7, 29, [[""] * 4] * 4, cell=5, colors=lambda i, j, v: shades[i][j])
    nf.note(ax, 17, 4, t("이웃: 위·아래·왼쪽·오른쪽", "neighbours: up, down, left, right"))
    # text is a line
    nf.text(ax, 50, 33, t("글: 한 줄", "Text: a line"), bold=True)
    prev = None
    for k, word in enumerate(t(["나는", "오늘", "학교에", "간다"], ["I", "walk", "to", "school"])):
        b = nf.box(ax, 35 + k * 10, 19, 7.4, 6, word, fs=9.5, fc=nf.WHITE)
        if prev:
            nf.arrow(ax, prev, b, lw=1.2, color=nf.MUTED, gap=0.3)
        prev = b
    nf.note(ax, 50, 4, t("이웃: 앞 단어와 뒤 단어", "neighbours: the word before and after"))
    # connections are a graph
    nf.text(ax, 83, 33, t("관계: 그래프", "Connections: a graph"), bold=True)
    n = [nf.node(ax, x, y, r=2.3) for x, y in [(73, 23), (83, 27), (93, 20), (78, 11.5), (90, 10)]]
    for a, b in [(0, 1), (1, 2), (0, 3), (1, 3), (3, 4), (2, 4)]:
        nf.line(ax, n[a], n[b], color=nf.MUTED, lw=1.4)
    nf.note(ax, 83, 4, t("이웃: 정해진 모양이 없음", "neighbours: no fixed pattern"))


# ---------------------------------------------------------------- section 1

@nf.figure("adjacency", size=(8, 3.8))
def adjacency(ax, t):
    pos = {"Ana": (15, 37), "Ben": (7, 14), "Cho": (29, 16), "Dia": (44, 32)}
    n = {k: nf.node(ax, x, y, k, r=4.6, fs=10, fc=nf.AMBER if k == "Cho" else nf.INDIGO,
                    tc=nf.INK if k == "Cho" else nf.WHITE) for k, (x, y) in pos.items()}
    for a, b in FRIENDS:
        nf.line(ax, n[a], n[b], lw=1.8)
    nf.note(ax, 24, 4, t("점 = 사람, 선 = 친구 사이", "dot = person, line = friendship"))

    x0, y0, cell = 63, 38, 6.5
    c = nf.grid(ax, x0, y0, A.tolist(), cell=cell, rows=NAMES, cols=NAMES,
                colors=lambda i, j, v: nf.AMBER_SOFT if i == 2 else None)
    nf.text(ax, x0 + 4 * cell + 5.5, y0 + 2.3, t("차수", "degree"), fs=10, color=nf.MUTED)
    for i, row in enumerate(A):
        nf.text(ax, x0 + 4 * cell + 5.5, c[i][0][1], f"= {row.sum()}", bold=i == 2,
                color=nf.RED if i == 2 else nf.MUTED)
    nf.arrow(ax, n["Cho"], (x0 - 8.5, c[2][0][1] - 0.6), color=nf.AMBER, rad=0.15, lw=2)
    nf.note(ax, 76, 6.5, t("Cho의 행에서 1인 칸이 Cho의 친구입니다\n(Ana, Ben, Dia). 1을 세면 차수 3.",
                           "In Cho's row the 1s are Cho's friends\n(Ana, Ben, Dia). Count them: degree 3."))


@nf.figure("three-tasks", size=(8.5, 3.4))
def three_tasks(ax, t):
    grey = "#b8bcc8"
    # 1. what is this node?
    nf.text(ax, 17, 37, t("노드 분류", "Node classification"), bold=True)
    spots = {"a": (7, 28, nf.INDIGO), "b": (16, 31, nf.INDIGO), "c": (27, 27, nf.AMBER), "d": (24, 16, nf.AMBER)}
    n = {k: nf.node(ax, x, y, r=2.4, fc=col) for k, (x, y, col) in spots.items()}
    n["q"] = nf.node(ax, 13, 17, "?", r=3.0, fc=grey, tc=nf.INK)
    for a, b in ["ab", "bc", "cd", "aq", "bq", "qd"]:
        nf.line(ax, n[a], n[b], color=nf.MUTED, lw=1.4)
    nf.note(ax, 17, 6, t("이 노드는 어느 쪽일까?", "which group is this node in?"))
    # 2. should these two be linked?
    nf.text(ax, 50, 37, t("링크 예측", "Link prediction"), bold=True)
    m = [nf.node(ax, x, y, r=2.4) for x, y in [(40, 29), (49, 31), (60, 27), (43, 16), (57, 15)]]
    for a, b in [(0, 1), (1, 2), (0, 3), (1, 3), (2, 4)]:
        nf.line(ax, m[a], m[b], color=nf.MUTED, lw=1.4)
    nf.line(ax, m[3], m[4], "?", color=nf.RED, dashed=True, lw=1.8, fs=12, off=2.6)
    nf.note(ax, 50, 6, t("이 둘은 이어져야 할까?", "should these two be linked?"))
    # 3. what is this whole graph?
    nf.text(ax, 83, 37, t("그래프 분류", "Graph classification"), bold=True)
    nf.box(ax, 81, 22, 24, 20, fc="none", ec=nf.RED, dashed=True)
    g = [nf.node(ax, x, y, r=2.2) for x, y in [(74, 27), (81, 29), (88, 25), (77, 17), (86, 16)]]
    for a, b in [(0, 1), (1, 2), (0, 3), (3, 4), (2, 4)]:
        nf.line(ax, g[a], g[b], color=nf.MUTED, lw=1.4)
    nf.text(ax, 96.5, 22, "?", fs=16, color=nf.RED, bold=True)
    nf.note(ax, 83, 6, t("이 그래프 전체는 무엇일까?", "what is this whole graph?"))


# ---------------------------------------------------------------- section 2

@nf.figure("triples", size=(8, 3.9))
def triples(ax, t):
    for x, label in [(17, t("주어", "subject")), (49, t("관계", "relation")), (81, t("목적어", "object"))]:
        nf.note(ax, x, 45.5, label, fs=10)
    s = nf.box(ax, 17, 22, 24, 9, "Alan Turing", fc=nf.INDIGO, tc=nf.WHITE, bold=True)
    for rel, obj, y in [("born_in", "London", 37), ("worked_at", "University of\nManchester", 22),
                        ("proposed", "Turing test", 7)]:
        o = nf.box(ax, 81, y, 30, 9.5, obj, fc=nf.WHITE)
        nf.arrow(ax, s, o, rel, tc=nf.INDIGO, fs=10.5, off=2.6)


@nf.figure("kg-path", size=(8.5, 2.8))
def kg_path(ax, t):
    labels = ["Frank\nRosenblatt", "perceptron", "Perceptrons\n(book)", "Marvin\nMinsky"]
    b = [nf.box(ax, x, 16, 18, 10, s, fc=nf.AMBER_SOFT if i in (0, 3) else nf.WHITE,
                ec=nf.AMBER if i in (0, 3) else nf.INDIGO) for i, (x, s) in enumerate(zip([11, 37, 63, 89], labels))]
    nf.arrow(ax, b[0], b[1], "invented", off=7.3, tc=nf.INDIGO)
    nf.arrow(ax, b[2], b[1], "criticised", off=7.3, tc=nf.INDIGO)
    nf.arrow(ax, b[3], b[2], "co-authored", off=7.3, tc=nf.INDIGO)
    nf.note(ax, 50, 4.5, t("화살표 방향과 상관없이 선을 따라가면, 세 걸음 만에 두 사람이 이어집니다",
                           "follow the lines in either direction: three steps connect the two people"))


# ---------------------------------------------------------------- section 3

@nf.figure("average-step", size=(8, 4))
def average_step(ax, t):
    pos = {"Ana": (13, 40), "Ben": (7, 15), "Cho": (30, 21), "Dia": (45, 39)}
    n = {k: nf.node(ax, x, y, f"{k}\n{AGES[i]:.0f}", r=5.2, fs=10, fc=nf.AMBER if k == "Cho" else nf.INDIGO,
                    tc=nf.INK if k == "Cho" else nf.WHITE) for i, (k, (x, y)) in enumerate(pos.items())}
    nf.line(ax, n["Ana"], n["Ben"], color=nf.LINE, lw=1.8)
    for k in ("Ana", "Ben", "Dia"):
        nf.arrow(ax, n[k], n["Cho"], color=nf.INDIGO, lw=2)
    nf.note(ax, 24, 5, t("친구들이 Cho에게 자기 숫자를 보냅니다", "the friends send their numbers to Cho"))

    calc = nf.box(ax, 76, 30, 42, 11, "(20 + 30 + 40 + 50) ÷ 4 = 35", fc=nf.WHITE, fs=12, bold=True)
    nf.note(ax, 76, 39.5, t("받은 숫자 셋과 자기 숫자, 넷의 평균", "mean of the three numbers received and Cho's own"))
    nf.arrow(ax, n["Cho"], calc, color=nf.AMBER, lw=2)
    after = nf.node(ax, 76, 10, "Cho\n35", r=5.2, fs=10, fc=nf.GREEN)
    nf.arrow(ax, calc, after, t("한 걸음 뒤", "after one step"), color=nf.GREEN, lw=2, off=9)


@nf.figure("reach", size=(8, 4.2))
def reach(ax, t):
    cx, cy = 30, 26
    ax.add_patch(Circle((cx, cy), 23.5, facecolor=nf.BLUE_SOFT, edgecolor=nf.BLUE, linestyle="--", linewidth=1.2, zorder=0))
    ax.add_patch(Circle((cx, cy), 12.5, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, linestyle="--", linewidth=1.2, zorder=0))
    me = nf.node(ax, cx, cy, t("나", "me"), r=3.6, fc=nf.RED, fs=10)
    for k, angle in enumerate((90, 210, 330)):
        one = nf.node(ax, cx + 9 * math.cos(math.radians(angle)), cy + 9 * math.sin(math.radians(angle)), r=2.4,
                      fc=nf.AMBER)
        nf.line(ax, me, one, lw=1.5)
        for da in (-28, 28):
            two = nf.node(ax, cx + 19 * math.cos(math.radians(angle + da)), cy + 19 * math.sin(math.radians(angle + da)),
                          r=2.4, fc=nf.BLUE)
            nf.line(ax, one, two, lw=1.5)
    nf.badge(ax, 60, 37, 1)
    nf.text(ax, 64, 37, t("층 1개: 바로 옆 이웃의 값이\n나에게 들어옵니다", "1 layer: my direct neighbours'\nvalues reach me"),
            ha="left", fs=10.5)
    nf.badge(ax, 60, 24, 2, fc=nf.BLUE, tc=nf.WHITE)
    nf.text(ax, 64, 24, t("층 2개: 이웃의 이웃의 값까지\n들어옵니다", "2 layers: values from neighbours\nof neighbours reach me too"),
            ha="left", fs=10.5)
    nf.note(ax, 64, 11, t("층을 k개 쌓으면\nk걸음 떨어진 노드까지 요약합니다", "k layers summarise everything\nwithin k steps"), ha="left", fs=10)


@nf.figure("normalised-adjacency", size=(8.5, 3.9))
def normalised_adjacency(ax, t):
    M = A + np.eye(4, dtype=int)                       # "I am my own friend too"
    d = M.sum(axis=1)                                  # entries per row: 3, 3, 4, 2
    N = M / np.sqrt(np.outer(d, d))
    nf.text(ax, 23, 43, "A + I", bold=True, fs=12)
    c1 = nf.grid(ax, 11, 35, M.tolist(), cell=6, rows=NAMES, cols=NAMES,
                 colors=lambda i, j, v: nf.INDIGO_SOFT if i == j else None)
    nf.text(ax, 41.5, 37.3, t("항목 수", "entries"), fs=9.5, color=nf.MUTED)
    for i in range(4):
        nf.text(ax, 41.5, c1[i][0][1], f"= {d[i]}", color=nf.MUTED)
    nf.arrow(ax, (47.5, 23), (57, 23), lw=2.2, color=nf.INDIGO)
    nf.text(ax, 81, 43, "Â", bold=True, fs=12)
    nf.grid(ax, 67, 35, [[f"{v:.2f}" if v else "0" for v in row] for row in N], cell=7, cell_h=6, rows=NAMES,
            cols=NAMES, fs=10, colors={(2, 3): nf.AMBER_SOFT, (3, 2): nf.AMBER_SOFT, (2, 2): nf.GREEN_SOFT})
    nf.note(ax, 30, 5.5, t("각 칸을 √(행의 항목 수 × 열의 항목 수)로 나눕니다",
                           "divide every cell by √(entries in its row × entries in its column)"))
    nf.text(ax, 81, 7, f"Cho–Dia: 1 ÷ √(4 × 2) ≈ {N[2, 3]:.2f}", fs=10, color="#b26a00")
    nf.text(ax, 81, 3.2, f"Cho–Cho: 1 ÷ 4 = {N[2, 2]:.2f}", fs=10, color=nf.GREEN)


# ---------------------------------------------------------------- section 4

def _blend(c1, c2, k):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(a, b))


@nf.figure("label-spreading", size=(9, 3.5))
def label_spreading(ax, t):
    pts = [(3, 22), (8, 29), (9, 15), (14, 22), (19, 16), (24, 23), (24, 9), (29, 16)]
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 6), (5, 6), (5, 7), (6, 7)]
    P = np.eye(8)
    for a, b in edges:
        P[a, b] = P[b, a] = 1
    P = P / P.sum(axis=1, keepdims=True)               # "average me and my friends"
    belief = np.zeros(8)
    belief[0], belief[7] = 1.0, -1.0                   # the only two people we know about
    shown = {}
    for step in range(11):
        if step in (0, 1, 10):
            shown[step] = belief.copy()
        belief = P @ belief
        belief[0], belief[7] = 1.0, -1.0               # known answers stay fixed
    titles = {0: t("처음: 두 사람만 압니다", "start: we know two people"),
              1: t("이웃과 한 번 평균 낸 뒤", "after one round of averaging"),
              10: t("열 번 뒤", "after ten rounds")}
    for x0, step in zip((1, 34, 67), (0, 1, 10)):
        nf.text(ax, x0 + 15, 35.5, titles[step], bold=True, fs=10.5)
        n = []
        for (x, y), v in zip(pts, shown[step]):
            colour = _blend("#c9cbd6", nf.INDIGO if v > 0 else "#e08a00", min(1.0, abs(v) ** 0.6))
            n.append(nf.node(ax, x0 + x, y, r=2.5, fc=colour))
        for a, b in edges:
            nf.line(ax, n[a], n[b], color=nf.MUTED, lw=1.3)
    nf.note(ax, 50, 3.2, t("파랑과 주황은 두 편, 회색은 아직 모름. 색이 진할수록 그 편이라는 믿음이 강합니다",
                           "blue and orange are the two sides, grey is unknown; a stronger colour means a stronger belief"))


# ---------------------------------------------------------------- section 5

@nf.figure("over-smoothing", size=(7, 3.6), kind="plot")
def over_smoothing(ax, t):
    M = A + np.eye(4)
    P = M / M.sum(axis=1, keepdims=True)
    history = [AGES]
    for _ in range(8):
        history.append(P @ history[-1])                # step 1 gives [30, 30, 35, 45], as in graph_basics.out
    history = np.array(history)
    styles = [(nf.INDIGO, "-"), (nf.BLUE, "--"), (nf.AMBER, "-"), (nf.RED, "-")]
    for k, (colour, ls) in enumerate(styles):
        ax.plot(range(9), history[:, k], marker="o", ms=4, lw=2, color=colour, linestyle=ls, label=NAMES[k])
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=10)
    ax.set_ylim(17, 56)
    nf.style(ax, t("평균 낸 횟수 (층 수)", "rounds of averaging (layers)"), t("각 사람의 숫자", "each person's number"))
    ax.annotate(t("모두 비슷해집니다\n(과평활화)", "everyone ends up alike\n(over-smoothing)"),
                xy=(7, history[7].mean()), xytext=(6.3, 23), ha="center", fontsize=10, color=nf.MUTED,
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))


@nf.figure("graphs-everywhere", size=(8.5, 3.5))
def graphs_everywhere(ax, t):
    # a molecule: water
    nf.text(ax, 16, 38, t("분자", "A molecule"), bold=True)
    o = nf.node(ax, 16, 25, "O", r=4.2, fc=nf.RED)
    for dx in (-10, 10):
        h = nf.node(ax, 16 + dx, 17, "H", r=3.0, fc="#b8bcc8", tc=nf.INK)
        nf.line(ax, o, h, lw=2.4)
    nf.note(ax, 16, 6.5, t("점 = 원자, 선 = 결합", "dot = atom, line = bond"))
    # a road network
    nf.text(ax, 50, 38, t("도로망", "A road network"), bold=True)
    pts = [(38, 30), (50, 32), (62, 29), (40, 17), (52, 19), (63, 15)]
    for a, b in [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color="#b8bcc8", lw=5, solid_capstyle="round", zorder=1)
    for x, y in pts:
        ax.add_patch(Rectangle((x - 1.4, y - 1.4), 2.8, 2.8, color=nf.INK, zorder=2))
    nf.note(ax, 50, 6.5, t("점 = 교차로, 선 = 도로", "dot = junction, line = road"))
    # who bought what
    nf.text(ax, 84, 38, t("추천", "Recommendation"), bold=True)
    users = [nf.person(ax, x, 26, s=6.5) for x in (73, 84, 95)]
    items = [nf.box(ax, x, 15, 8.4, 5, s, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
             for x, s in zip((73, 84, 95), t(["책", "영화", "노래"], ["book", "film", "song"]))]
    for u, i in [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2)]:
        nf.line(ax, (users[u].x, 25.4), items[i].T, color=nf.MUTED, lw=1.3)
    nf.note(ax, 84, 6.5, t("점 = 사용자와 상품, 선 = 구매", "dot = user or item, line = a purchase"))


# ---------------------------------------------------------------- the story box: a map of Königsberg around 1736
# A sketch map that follows the layout of the old town (not to scale). Bridge names and what each bridge joined:
# Wikipedia "Kneiphof" and "Lomse"; In Your Pocket, "The Seven Bridges of Königsberg".
LAND, WATER, SHORE, BLOCK, BLOCK_EDGE, WOOD = "#efe6d2", "#c3daee", "#7fa6c9", "#d9c8a2", "#bfa97c", "#8a5a2b"
NORTH_BANK = [(-5, 39.5), (18, 39.5), (23, 42.5), (27.5, 46.0), (33, 46.6), (58, 46.6), (66, 46.9), (80, 47.6), (105, 49.0)]
SOUTH_BANK = [(-5, 32.5), (18, 32.5), (23, 29.5), (27.5, 26.0), (33, 25.4), (58, 25.4), (66, 25.0), (80, 23.9), (105, 21.5)]
KNEIPHOF = [(28.0, 36), (30.5, 40.5), (34, 43), (54.5, 43.2), (55.3, 40), (55.3, 32), (54.5, 28.8), (34, 29), (30.5, 31.5)]
LOMSE = [(59.5, 36), (60.2, 41), (62, 43.2), (80, 44.0), (105, 45.2), (105, 25.3), (80, 27.2), (62, 28.8), (60.2, 31)]
BRIDGES = [  # number, x, y, upright?, German name, Korean, English
    (1, 33.5, 44.8, True, "Krämerbrücke", "상인 다리", "Shopkeeper Bridge"),
    (2, 49.0, 44.9, True, "Schmiedebrücke", "대장장이 다리", "Blacksmith Bridge"),
    (3, 34.5, 27.2, True, "Grüne Brücke", "초록 다리", "Green Bridge"),
    (4, 48.0, 27.1, True, "Köttelbrücke", "내장 다리", "Giblets Bridge"),
    (5, 57.4, 37.0, False, "Honigbrücke", "꿀 다리", "Honey Bridge"),
    (6, 66.0, 45.1, True, "Holzbrücke", "나무 다리", "Wooden Bridge"),
    (7, 70.0, 26.7, True, "Hohe Brücke", "높은 다리", "High Bridge"),
]


def _smooth(points, rounds=3):
    """Chaikin corner cutting: turns a polygon into a soft outline."""
    pts = np.array(points, dtype=float)
    for _ in range(rounds):
        nxt = np.roll(pts, -1, axis=0)
        pts = np.column_stack([0.75 * pts + 0.25 * nxt, 0.25 * pts + 0.75 * nxt]).reshape(-1, 2)
    return pts


@nf.figure("story-map", size=(9, 5.4))
def story_map(ax, t):
    frame = Rectangle((0.6, 16), 98.8, 42.6, facecolor=LAND, edgecolor=nf.MUTED, linewidth=1.2, zorder=0)
    ax.add_patch(frame)

    def put(patch):
        ax.add_patch(patch)
        patch.set_clip_path(frame)
        return patch

    def halo(txt, colour=LAND, width=3):
        txt.set_path_effects([withStroke(linewidth=width, foreground=colour)])
        return txt

    # water and islands
    put(Polygon(_smooth(NORTH_BANK + SOUTH_BANK[::-1], 2), closed=True, facecolor=WATER, edgecolor=SHORE, linewidth=1.1, zorder=1))
    kneiphof = _smooth(KNEIPHOF)
    lomse = _smooth(LOMSE)
    for outline in (kneiphof, lomse):
        put(Polygon(outline, closed=True, facecolor=LAND, edgecolor=SHORE, linewidth=1.1, zorder=2))

    # town blocks (a hint of streets, not real streets)
    rng = np.random.default_rng(1736)
    nb = lambda x: np.interp(x, *zip(*NORTH_BANK))                # noqa: E731
    sb = lambda x: np.interp(x, *zip(*SOUTH_BANK))                # noqa: E731
    keep_out = [(46.0, 33.6, 54.2, 41.2), (41.5, 50.6, 50.5, 58), (0, 50.8, 28.5, 59)]  # cathedral close, castle, title

    def blocks(x0, x1, y0, y1, inside, w=3.3, h=2.1, gap=0.75):
        y = y0
        while y + h <= y1:
            x = x0 + rng.uniform(0, 1.2)
            while x + w <= x1:
                ww = w + rng.uniform(-0.7, 0.9)
                corners = [(x, y), (x + ww, y), (x, y + h), (x + ww, y + h)]
                free = all(not (a <= cx <= c and b <= cy <= d) for cx, cy in corners for a, b, c, d in keep_out)
                if free and x + ww <= x1 and all(inside(cx, cy) for cx, cy in corners):
                    put(Rectangle((x, y), ww, h, facecolor=BLOCK, edgecolor=BLOCK_EDGE, linewidth=0.5, zorder=3))
                x += ww + gap
            y += h + gap

    k_path, l_path = Path(kneiphof), Path(lomse)
    blocks(29, 56, 29.6, 43.4, lambda x, y: _deep(k_path, x, y, 0.8), w=3.0, h=1.9, gap=0.7)
    blocks(61, 73, 28, 44, lambda x, y: _deep(l_path, x, y))
    blocks(21, 58, 48.2, 57.6, lambda x, y: y >= nb(x) + 1.5)                  # Altstadt
    blocks(60.5, 84, 48.6, 57.6, lambda x, y: y >= nb(x) + 1.5)                # Löbenicht
    blocks(23, 58, 17.0, 24.4, lambda x, y: y <= sb(x) - 1.5)                  # Vorstadt
    blocks(60.5, 84, 17.0, 23.9, lambda x, y: y <= sb(x) - 1.5)                # Haberberg

    # bridges
    for n, x, y, upright, *_ in BRIDGES:
        w, h = (1.8, 4.9) if upright else (5.6, 1.8)
        put(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=WOOD, edgecolor="#5e3c1a", linewidth=0.8, zorder=4))
        dx, dy = (0, 3.1) if not upright else ((-3.1, 0) if n in (1, 3) else (3.1, 0))
        nf.badge(ax, x + dx, y + dy, n, r=1.75, fs=9.5)

    # the cathedral and the castle, as plain symbols
    put(Rectangle((48.2, 36.2), 4.4, 2.6, facecolor=nf.INDIGO, edgecolor="none", zorder=4))
    put(Polygon([(48.2, 38.8), (50.4, 40.4), (52.6, 38.8)], closed=True, facecolor=nf.INDIGO, edgecolor="none", zorder=4))
    put(Rectangle((47.0, 36.2), 1.3, 4.0, facecolor=nf.INDIGO, edgecolor="none", zorder=4))
    halo(nf.text(ax, 50.2, 34.7, t("대성당", "cathedral"), fs=9, color=nf.INDIGO))
    put(Rectangle((43.2, 52.6), 5.6, 4.0, facecolor=nf.INDIGO, edgecolor="none", zorder=4))
    put(Rectangle((44.4, 53.6), 3.2, 2.0, facecolor=LAND, edgecolor="none", zorder=5))
    halo(nf.text(ax, 46.0, 51.4, t("성", "castle"), fs=9, color=nf.INDIGO))

    # names
    for x, y, ko, en in [(31.5, 53.6, "알트슈타트", "Altstadt"), (73, 53.6, "뢰베니히트", "Löbenicht"),
                         (38.3, 36.1, "크나이프호프 섬", "Kneiphof island"), (84, 35.5, "롬제 섬", "Lomse island"),
                         (40, 20.5, "포어슈타트", "Vorstadt"), (73, 19.5, "하버베르크", "Haberberg")]:
        nf.text(ax, x, y, t(ko, en), fs=10.5, bold=True, bg=LAND)
    river = "#2f6194"
    halo(nf.text(ax, 10, 37.3, t("프레겔강", "River Pregel"), fs=10, color=river, italic=True), WATER, 2)
    nf.arrow(ax, (14.5, 34.5), (5.5, 34.5), color=river, lw=1.2)
    halo(nf.text(ax, 88, 46.25, t("새 프레겔 (북쪽 물길)", "New Pregel (north arm)"), fs=8.5, color=river, italic=True, rot=3.2), WATER, 2)
    halo(nf.text(ax, 88, 24.75, t("옛 프레겔 (남쪽 물길)", "Old Pregel (south arm)"), fs=8.5, color=river, italic=True, rot=-5.2), WATER, 2)
    halo(nf.text(ax, 2.4, 55.8, t("쾨니히스베르크, 1736년 무렵", "Königsberg, around 1736"), fs=11.5, bold=True, ha="left"))
    halo(nf.text(ax, 2.4, 52.6, t("지금의 러시아 칼리닌그라드", "today Kaliningrad, Russia"), fs=9, color=nf.MUTED, ha="left"))
    nf.arrow(ax, (95.5, 50.8), (95.5, 55.6), lw=1.6)
    nf.text(ax, 95.5, 56.9, "N", fs=9.5, bold=True)

    # the seven bridges by name
    for k, (n, _, _, _, german, ko, en) in enumerate(BRIDGES):
        x, y = 3.2 + (k % 4) * 24.5, 10.6 - (k // 4) * 6.2
        nf.badge(ax, x, y, n, r=1.75, fs=9.5)
        nf.text(ax, x + 3.2, y + 1.15, t(ko, en), fs=10, bold=True, ha="left")
        nf.text(ax, x + 3.2, y - 1.5, german, fs=9, color=nf.MUTED, ha="left")
    nf.note(ax, 76.7, 4.4, t("옛 시가지 구조를 따라\n다시 그린 약도 (축척 없음)", "a sketch map of the old town's\nlayout (not to scale)"), fs=9, ha="left")


def _deep(path, x, y, margin=1.0):
    """True if (x, y) lies inside the outline and at least `margin` away from it."""
    return all(path.contains_point((x + dx, y + dy)) for dx in (-margin, margin) for dy in (-margin, margin))


# ---------------------------------------------------------------- the story box: the bridges today

@nf.figure("story-today", size=(8.5, 4))
def story_today(ax, t):
    names = {"N": t("북", "N"), "S": t("남", "S"), "K": t("크", "K"), "L": t("롬", "L")}

    def city(x0, edges, degree, title, verdict, colour):
        pos = {"N": (x0 + 22, 35), "S": (x0 + 22, 11), "K": (x0 + 8, 23), "L": (x0 + 36, 23)}
        nf.text(ax, x0 + 22, 43.5, title, bold=True)
        n = {k: nf.node(ax, x, y, names[k], r=3.6) for k, (x, y) in pos.items()}
        for a, b, rad in edges:
            nf.line(ax, n[a], n[b], lw=2, rad=rad)
        for k, (x, y) in pos.items():
            dx, dy = {"N": (7.5, 2.5), "S": (7.5, -2.5), "K": (-2, 6), "L": (2, 6)}[k]
            nf.text(ax, x + dx, y + dy, str(degree[k]), fs=11, bold=True,
                    color=nf.RED if degree[k] % 2 else nf.GREEN)
        nf.text(ax, x0 + 22, 3.5, verdict, fs=10, color=colour, bold=True)

    city(3, [("K", "N", 0.25), ("K", "N", -0.25), ("K", "S", 0.25), ("K", "S", -0.25), ("K", "L", 0), ("L", "N", 0),
             ("L", "S", 0)], {"N": 3, "S": 3, "K": 5, "L": 3},
         t("1736년: 다리 7개", "1736: seven bridges"), t("홀수가 넷 → 길이 없음", "four odd numbers → no such walk"), nf.RED)
    city(53, [("K", "N", 0), ("K", "S", 0), ("K", "L", 0), ("L", "N", 0), ("L", "S", 0)],
         {"N": 2, "S": 2, "K": 3, "L": 3},
         t("오늘날: 다리 5개", "Today: five bridges"), t("홀수가 둘 → 섬에서 섬으로 가는 길이 있음",
                                               "two odd numbers → a walk from island to island"), nf.GREEN)
    nf.arrow(ax, (46.5, 23), (52.5, 23), lw=2.2, color=nf.MUTED)


nf.run(__file__)
