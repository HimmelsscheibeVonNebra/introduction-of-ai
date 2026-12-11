# Story figure: MENACE, Donald Michie's matchbox noughts-and-crosses learner (1961).
# Left: three "matchboxes" (board + beads) from a simulated learner after training.
# Right: results over games from a small simulation written here (not Michie's data).
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for a, c, d in LINES:
        if b[a] != "." and b[a] == b[c] == b[d]:
            return b[a]
    return "draw" if "." not in b else None


def simulate(n_games=3000, seed=0):
    """MENACE plays X (first). Opponent plays O at random. One box per position (no symmetry merging)."""
    rng = random.Random(seed)
    boxes = {}
    results = []
    for _ in range(n_games):
        b = "." * 9
        used = []
        turn = "X"
        while winner(b) is None:
            if turn == "X":
                if b not in boxes:
                    moves = [i for i, c in enumerate(b) if c == "."]
                    start = {9: 4, 7: 3, 5: 2, 3: 1}.get(len(moves), 1)   # 4,3,2,1 beads as in the 1961 machine
                    boxes[b] = {m: start for m in moves}
                box = boxes[b]
                mv = rng.choices(list(box), weights=list(box.values()))[0]
                used.append((b, mv))
            else:
                mv = rng.choice([i for i, c in enumerate(b) if c == "."])
            b = b[:mv] + turn + b[mv + 1:]
            turn = "O" if turn == "X" else "X"
        w = winner(b)
        for bx, mv in used:
            if w == "X":
                boxes[bx][mv] += 3
            elif w == "draw":
                boxes[bx][mv] += 1
            elif boxes[bx][mv] > 1:
                boxes[bx][mv] -= 1
        results.append(w)
    return results, boxes


def rolling(results, kind, win=100):
    out = []
    for i in range(win, len(results) + 1):
        out.append(sum(1 for r in results[i - win:i] if r == kind) / win)
    return out


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.40, 0.9])
    right = fig.add_axes([0.52, 0.12, 0.46, 0.68])
    left.set_xlim(0, 10)
    left.set_ylim(0, 12)
    left.axis("off")

    runs = [simulate(seed=s) for s in range(20)]
    n = len(runs[0][0])
    # box display: use run 0 after training, for three positions MENACE meets
    boxes = runs[0][1]
    shows = ["." * 9, "X...O....", "X.O.X...O"]
    shows = [s for s in shows if s in boxes]
    if len(shows) < 3:
        shows = ["." * 9] + [k for k in boxes if k.count(".") == 7][:2]
    colors = [sf.INDIGO, sf.AMBER, sf.RED, sf.GREEN, sf.BLUE, sf.MUTED, "#8a5a2b", "#b05fc4", "#2aa6a6"]
    left.set_title(t("성냥갑 세 개 (시뮬레이션 학습 뒤)", "Three matchboxes (after simulated training)"), fontsize=10.5)
    for row, s in enumerate(shows[:3]):
        y0 = 8.2 - row * 4.0
        left.add_patch(Rectangle((0.2, y0 - 0.2), 9.6, 3.5, fc=sf.AMBER_SOFT, ec="#8a5a2b", lw=1.5))
        for i in range(9):
            cx, cy = 0.7 + (i % 3) * 0.9, y0 + 2.4 - (i // 3) * 0.9
            left.add_patch(Rectangle((cx, cy - 0.35), 0.9, 0.9, fc="white", ec=sf.LINE, lw=1))
            if s[i] != ".":
                left.text(cx + 0.45, cy + 0.1, s[i], ha="center", va="center", fontsize=11, fontweight="bold",
                          color=sf.INDIGO if s[i] == "X" else sf.RED)
        box = boxes[s]
        tot = sum(box.values())
        left.text(3.9, y0 + 2.85, t(f"구슬 {tot}개", f"{tot} beads"), fontsize=9.5, color=sf.MUTED)
        # draw beads as dots in 3x3 grid layout by move square; label count of top 3 moves
        top = sorted(box.items(), key=lambda kv: -kv[1])[:3]
        for k, (m, c) in enumerate(top):
            yy = y0 + 2.0 - k * 0.72
            left.scatter([4.0], [yy], s=90, color=colors[m], zorder=3)
            left.text(4.4, yy, t(f"{m + 1}번 칸 · {c}개", f"square {m + 1} · {c}"), va="center", fontsize=9.5)
    left.text(5, -0.6, t("칸 번호 1~9: 왼쪽 위부터 오른쪽으로", "squares 1-9: left to right, top to bottom"),
              ha="center", fontsize=9, color=sf.MUTED)

    for kind, col, lab in (("X", sf.GREEN, t("이김", "win")), ("draw", sf.BLUE, t("비김", "draw")),
                           ("O", sf.RED, t("짐", "loss"))):
        curves = [rolling(r[0], kind) for r in runs]
        mean = [sum(c[i] for c in curves) / len(curves) for i in range(len(curves[0]))]
        right.plot(range(100, n + 1), [100 * m for m in mean], color=col, lw=2.2, label=lab)
    right.set_ylim(0, 100)
    right.set_xlim(100, n)
    right.set_xlabel(t("게임 수", "games played"), fontsize=10)
    right.set_ylabel(t("최근 100판 중 비율 (%)", "share of last 100 games (%)"), fontsize=10)
    right.tick_params(labelsize=9)
    right.legend(fontsize=9.5, loc="center right", frameon=False)
    right.grid(alpha=0.3)
    right.set_title(t("성냥갑 학습기 vs 무작위 상대\n(이 글을 위한 시뮬레이션, 20번 평균)",
                      "A matchbox learner vs a random player\n(simulation for this page, mean of 20 runs)"),
                    fontsize=10)


sf.make(__file__, draw, size=(9.5, 4.6))
