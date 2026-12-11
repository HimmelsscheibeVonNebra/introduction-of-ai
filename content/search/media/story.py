# Story figure: Ariadne's thread as depth-first search in a maze.
# The script builds a small random maze (fixed seed), then walks it depth-first:
# the thread (red) is the path from the entrance to the cell we stand on, dead ends are marked with X,
# and every step back along the thread is backtracking. All counts below are computed here.
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402

W, H = 10, 6


def make_maze(seed=50):
    """Random spanning tree (randomized Prim): many short branches, so there are dead ends to find."""
    rng = random.Random(seed)
    links = {(x, y): set() for x in range(W) for y in range(H)}
    seen = {(0, 0)}
    frontier = [((0, 0), (1, 0)), ((0, 0), (0, 1))]
    while frontier:
        a, b = frontier.pop(rng.randrange(len(frontier)))
        if b in seen:
            continue
        seen.add(b)
        links[a].add(b)
        links[b].add(a)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (b[0] + dx, b[1] + dy)
            if n in links and n not in seen:
                frontier.append((b, n))
    return links


def dfs(links, start, goal):
    order = [(1, 0), (0, 1), (-1, 0), (0, -1)]      # always try right, down, left, up
    visited = {start}
    stack = [start]
    path_edges = []          # edges walked forward
    back_steps = 0
    dead_ends = []
    forward = 0
    while stack[-1] != goal:
        x, y = stack[-1]
        nxt = None
        for dx, dy in order:
            c = (x + dx, y + dy)
            if c in links[(x, y)] and c not in visited:
                nxt = c
                break
        if nxt:
            visited.add(nxt)
            stack.append(nxt)
            path_edges.append(((x, y), nxt))
            forward += 1
        else:
            if len(links[(x, y)]) == 1 and (x, y) != start:
                dead_ends.append((x, y))
            stack.pop()
            back_steps += 1
    return visited, stack, path_edges, dead_ends, forward, back_steps


def draw(fig, ax, t):
    links = make_maze()
    start, goal = (0, 0), (W - 1, H - 1)
    visited, thread, edges, dead_ends, fwd, back = dfs(links, start, goal)
    thread_edges = set(zip(thread, thread[1:]))
    fig.clear()
    ax = fig.add_axes([0.0, 0.0, 0.66, 0.9])
    ax.set_xlim(-0.6, W + 0.6)
    ax.set_ylim(H + 0.6, -0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    # walls: draw a wall segment wherever two neighbouring cells are not linked
    for x in range(W):
        for y in range(H):
            if (x + 1, y) in links and (x + 1, y) not in links[(x, y)]:
                ax.plot([x + 1, x + 1], [y, y + 1], color=sf.INK, lw=2.2, solid_capstyle="round")
            if (x, y + 1) in links and (x, y + 1) not in links[(x, y)]:
                ax.plot([x, x + 1], [y + 1, y + 1], color=sf.INK, lw=2.2, solid_capstyle="round")
    # outer wall with an entrance (top-left) and an exit (bottom-right)
    ax.plot([0, W, W, 0, 0], [0, 0, H, H, 0], color=sf.INK, lw=2.2)
    ax.plot([0, 0], [0.05, 0.95], color=sf.PAPER, lw=4)
    ax.plot([W, W], [H - 0.95, H - 0.05], color=sf.PAPER, lw=4)
    c = lambda p: (p[0] + 0.5, p[1] + 0.5)
    for a, b in edges:                      # everything we walked
        if (a, b) in thread_edges:
            continue
        ax.plot([c(a)[0], c(b)[0]], [c(a)[1], c(b)[1]], color=sf.AMBER, lw=3.5, solid_capstyle="round")
    for a, b in thread_edges:               # the thread
        ax.plot([c(a)[0], c(b)[0]], [c(a)[1], c(b)[1]], color=sf.RED, lw=3.5, solid_capstyle="round")
    for d in dead_ends:
        ax.plot(*c(d), marker="x", color=sf.INK, ms=9, mew=2.2)
    ax.plot(*c(start), "o", color=sf.INDIGO, ms=11)
    ax.plot(*c(goal), "*", color=sf.GREEN, ms=17)
    ax.text(-0.15, 0.5, t("입구", "start"), ha="right", va="center", fontsize=10, color=sf.INDIGO, fontweight="bold")
    ax.text(W + 0.15, H - 0.5, t("출구", "exit"), ha="left", va="center", fontsize=10, color=sf.GREEN, fontweight="bold")
    ax.set_title(t("깊이 우선으로 미로를 걷는 모습 (컴퓨터가 만든 미로)",
                   "Walking a maze depth-first (a maze made by the script)"), fontsize=11.5)

    side = fig.add_axes([0.68, 0.05, 0.32, 0.8])
    side.axis("off")
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    items = [
        (sf.RED, "line", t("실 (입구에서 지금까지 온 길)", "the thread (path from the start)")),
        (sf.AMBER, "line", t("들어갔다가 되돌아온 길", "tried, then walked back")),
        (sf.INK, "x", t("막다른 곳", "dead end")),
    ]
    y = 0.92
    for col, kind, label in items:
        if kind == "line":
            side.plot([0.0, 0.1], [y, y], color=col, lw=4)
        else:
            side.plot(0.05, y, "x", color=col, ms=9, mew=2.2)
        side.text(0.14, y, label, va="center", fontsize=9.5)
        y -= 0.13
    side.text(0.0, 0.46, t(f"미로의 칸: {W * H}개\n가 본 칸: {len(visited)}개\n실의 길이: {len(thread) - 1}걸음\n"
                           f"막다른 곳: {len(dead_ends)}군데\n되돌아온 걸음: {back}번",
                           f"cells in the maze: {W * H}\ncells visited: {len(visited)}\nthread length: {len(thread) - 1} steps\n"
                           f"dead ends met: {len(dead_ends)}\nsteps back: {back}"),
              va="top", fontsize=10.5, linespacing=1.6)


sf.make(__file__, draw, size=(9.5, 4.6))
