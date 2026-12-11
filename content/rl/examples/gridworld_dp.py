# Planning with the Bellman equation: a tiny gridworld solved exactly
# When we know the rules of a world, we can work out how good every square is
# without any trial and error. This is called dynamic programming.
#   . . . +1        (0,3): apple, reward +1, the episode ends
#   . # . -1        (1,1): wall;  (1,3): bomb, reward -1, the episode ends
#   S . . .         start at (2,0); every other move gives reward 0
# Actions: up, down, left, right. Bumping into the wall or the edge: stay put.

# %%
H, W = 3, 4
WALL, GOAL, BOMB = (1, 1), (0, 3), (1, 3)
ACTIONS = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}
STATES = [(r, c) for r in range(H) for c in range(W) if (r, c) != WALL]
GAMMA = 0.9     # discount: a reward one step later is worth 0.9 times as much


# The rules of the world: from square s, action a leads to square n with reward r.
def step(s, a):
    if s in (GOAL, BOMB):
        return s, 0.0                     # the episode is over: nothing more happens
    dr, dc = ACTIONS[a]
    n = (s[0] + dr, s[1] + dc)
    if not (0 <= n[0] < H and 0 <= n[1] < W) or n == WALL:
        n = s                             # bumped into the edge or the wall
    reward = 1.0 if n == GOAL else -1.0 if n == BOMB else 0.0
    return n, reward


print("from (0,2) going >:", step((0, 2), ">"))
print("from (2,0) going <:", step((2, 0), "<"))


# Print a value (and optionally an arrow) for every square, in the grid's shape.
def show(V, pi=None):
    lines = []
    for r in range(H):
        cells = []
        for c in range(W):
            s = (r, c)
            if s == WALL:
                cells.append("  ####  ")
            elif s == GOAL:
                cells.append("   +1   ")
            elif s == BOMB:
                cells.append("   -1   ")
            else:
                arrow = pi[s] if pi else " "
                cells.append(f" {arrow} {V[s]:.3f}")
        lines.append(" |".join(cells))
    return "\n".join(lines)


# %%
# Value iteration: start with every value at 0, then sweep over all squares again
# and again, replacing each value by the best "reward + discounted next value".
# Watch the good news spread outwards from the apple.
V = {s: 0.0 for s in STATES}
for sweep in range(1, 100):
    biggest_change = 0.0
    for s in STATES:
        if s in (GOAL, BOMB):
            continue
        # Bellman optimality equation: V(s) = max over a of [ r + GAMMA * V(next) ]
        best = max(r + GAMMA * V[n] for n, r in (step(s, a) for a in ACTIONS))
        biggest_change = max(biggest_change, abs(best - V[s]))
        V[s] = best
    print(f"after sweep {sweep} (biggest change {biggest_change:.3f}):")
    print(show(V))
    if biggest_change < 1e-6:
        break
print(f"value iteration converged after {sweep} sweeps")


# %%
# The best action in each square: the one with the best "reward + discounted value".
def greedy_policy(V):
    pi = {}
    for s in STATES:
        if s in (GOAL, BOMB):
            continue
        pi[s] = max(ACTIONS, key=lambda a: step(s, a)[1] + GAMMA * V[step(s, a)[0]])
    return pi


pi_vi = greedy_policy(V)
print("values and best actions:")
print(show(V, pi_vi))


# %%
# Policy iteration: start from a silly policy (always go up), then alternate
#   1. evaluate: how good is every square if we follow this policy?
#   2. improve:  in every square, switch to the action that looks best
# until the policy stops changing.
def policy_iteration():
    pi = {s: "^" for s in STATES if s not in (GOAL, BOMB)}
    for it in range(1, 100):
        V = {s: 0.0 for s in STATES}
        for _ in range(500):                      # 1. evaluate (repeat until settled)
            for s, a in pi.items():
                n, r = step(s, a)
                V[s] = r + GAMMA * V[n]
        new_pi = greedy_policy(V)                 # 2. improve
        changed = sum(new_pi[s] != pi[s] for s in pi)
        print(f"improvement step {it}: {changed} squares changed their action")
        if changed == 0:
            return pi, V, it
        pi = new_pi


pi_pi, V_pi, its = policy_iteration()
print(f"policy iteration converged after {its} improvement steps; same policy: {pi_pi == pi_vi}")

# %%
# Try: set GAMMA = 0.5 or 0.99 and rerun. How many sweeps are needed now? Do the
# values change? Do the arrows change?
