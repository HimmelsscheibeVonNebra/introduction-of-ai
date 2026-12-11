# Story figure: the same grid searched without a heuristic (h = 0, like uniform-cost search) and with A*
# (h = Manhattan distance to the goal). The script runs both searches and counts the cells each one expanded.
import heapq
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

W, H = 20, 11
START, GOAL = (1, 5), (18, 5)
WALLS = {(10, y) for y in range(3, 8)} | {(7, y) for y in range(2, 6)}


def search(use_h):
    def h(c):
        return abs(c[0] - GOAL[0]) + abs(c[1] - GOAL[1]) if use_h else 0
    best = {START: 0}
    parent = {}
    heap = [(h(START), 0, START)]
    closed = []
    done = set()
    while heap:
        f, g, cur = heapq.heappop(heap)
        if cur in done:
            continue
        done.add(cur)
        closed.append(cur)
        if cur == GOAL:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (cur[0] + dx, cur[1] + dy)
            if not (0 <= n[0] < W and 0 <= n[1] < H) or n in WALLS:
                continue
            ng = g + 1
            if ng < best.get(n, 10 ** 9):
                best[n] = ng
                parent[n] = cur
                heapq.heappush(heap, (ng + h(n), ng, n))
    path = [GOAL]
    while path[-1] != START:
        path.append(parent[path[-1]])
    return closed, path[::-1]


def panel(a, closed, path, title, t):
    a.set_xlim(0, W)
    a.set_ylim(H, 0)
    a.set_aspect("equal")
    a.axis("off")
    for x in range(W):
        for y in range(H):
            col = sf.PAPER
            if (x, y) in WALLS:
                col = sf.INK
            elif (x, y) in set(closed):
                col = "#ffd98f"
            a.add_patch(Rectangle((x, y), 1, 1, facecolor=col, edgecolor=sf.LINE, lw=0.5))
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        a.plot([x1 + .5, x2 + .5], [y1 + .5, y2 + .5], color=sf.RED, lw=2.6)
    a.add_patch(Rectangle(START, 1, 1, facecolor=sf.INDIGO))
    a.add_patch(Rectangle(GOAL, 1, 1, facecolor=sf.GREEN))
    a.text(START[0] + .5, START[1] + .5, "S", color="white", ha="center", va="center", fontsize=9, fontweight="bold")
    a.text(GOAL[0] + .5, GOAL[1] + .5, "G", color="white", ha="center", va="center", fontsize=9, fontweight="bold")
    a.set_title(title, fontsize=11.5)


def draw(fig, ax, t):
    c0, p0 = search(False)
    c1, p1 = search(True)
    assert len(p0) == len(p1)
    fig.clear()
    left = fig.add_axes([0.0, 0.1, 0.48, 0.8])
    right = fig.add_axes([0.52, 0.1, 0.48, 0.8])
    panel(left, c0, p0, t(f"휴리스틱 없이: 살펴본 칸 {len(c0)}개", f"No heuristic: {len(c0)} cells explored"), t)
    panel(right, c1, p1, t(f"A* (휴리스틱 사용): 살펴본 칸 {len(c1)}개", f"A* (with a heuristic): {len(c1)} cells explored"), t)
    fig.text(0.5, 0.0, t(f"주황색 = 살펴본 칸, 빨간 선 = 찾은 최단 경로({len(p0) - 1}걸음, 두 경우 모두 같음), 검은 칸 = 벽. 휴리스틱은 목표까지의 격자 거리.",
                         f"orange = explored cells, red line = shortest path found ({len(p0) - 1} steps, the same in both), black = wall. Heuristic = grid distance to the goal."),
             ha="center", fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 3.9))
