# Constraint satisfaction: map colouring and Sudoku
# A CSP has variables, a domain of values for each, and constraints between
# them. Backtracking search assigns one variable at a time and undoes an
# assignment as soon as it breaks a constraint. Two cheap ideas make it much
# faster: choose the variable with the fewest legal values left (MRV), and
# after each assignment remove values the neighbours can no longer take
# (forward checking).

# %%
# Part 1: colour the map of Australia with 3 colours so that neighbouring
# regions differ.
AUSTRALIA = {
    "WA": ["NT", "SA"],
    "NT": ["WA", "SA", "Q"],
    "SA": ["WA", "NT", "Q", "NSW", "V"],
    "Q": ["NT", "SA", "NSW"],
    "NSW": ["Q", "SA", "V"],
    "V": ["SA", "NSW"],
    "T": [],
}


def colour_map(graph, colours):
    assignment = {}

    def backtrack():
        if len(assignment) == len(graph):
            return True
        var = next(v for v in graph if v not in assignment)
        for colour in colours:
            if all(assignment.get(n) != colour for n in graph[var]):
                assignment[var] = colour
                if backtrack():
                    return True
                del assignment[var]
        return False

    return assignment if backtrack() else None


print(colour_map(AUSTRALIA, ["red", "green", "blue"]))
print("with 2 colours:", colour_map(AUSTRALIA, ["red", "green"]))

# %%
# Part 2: Sudoku = 81 variables, domain 1-9, "all different" in every row,
# column and 3x3 box.
PUZZLE = (
    "530070000"
    "600195000"
    "098000060"
    "800060003"
    "400803001"
    "700020006"
    "060000280"
    "000419005"
    "000080079"
)

PEERS = []
for i in range(81):
    r, c = divmod(i, 9)
    box = {(r // 3 * 3 + dr) * 9 + (c // 3 * 3 + dc) for dr in range(3) for dc in range(3)}
    row = {r * 9 + k for k in range(9)}
    col = {k * 9 + c for k in range(9)}
    PEERS.append((box | row | col) - {i})


def solve(puzzle, use_mrv, use_forward_checking):
    domains = [set(range(1, 10)) if ch == "0" else {int(ch)} for ch in puzzle]
    if use_forward_checking:                       # propagate the givens once
        for i, ch in enumerate(puzzle):
            if ch != "0":
                for p in PEERS[i]:
                    domains[p].discard(int(ch))
    grid = [int(ch) for ch in puzzle]
    stats = {"assignments": 0}

    def consistent(i, v):
        return all(grid[p] != v for p in PEERS[i])

    def backtrack():
        empty = [i for i in range(81) if grid[i] == 0]
        if not empty:
            return True
        i = min(empty, key=lambda k: len(domains[k])) if use_mrv else empty[0]
        for v in sorted(domains[i]):
            if not consistent(i, v):
                continue
            grid[i] = v
            stats["assignments"] += 1
            removed = []
            ok = True
            if use_forward_checking:
                for p in PEERS[i]:
                    if grid[p] == 0 and v in domains[p]:
                        domains[p].discard(v)
                        removed.append(p)
                        if not domains[p]:
                            ok = False             # a neighbour has no value left
            if ok and backtrack():
                return True
            for p in removed:
                domains[p].add(v)
            grid[i] = 0
        return False

    backtrack()
    return grid, stats["assignments"]


for mrv, fc in [(False, False), (False, True), (True, True)]:
    grid, n = solve(PUZZLE, mrv, fc)
    label = f"MRV={'on ' if mrv else 'off'}  forward checking={'on ' if fc else 'off'}"
    print(f"{label}  -> {n:6,} assignments")

print()
for r in range(9):
    print(" ".join(str(v) for v in grid[r * 9:r * 9 + 9]))

# %%
# Same answer every time; the number of assignments tells you how much
# searching was needed. Try the techniques on a harder puzzle -- puzzles with
# fewer givens make the difference between plain backtracking and MRV +
# forward checking much larger.
