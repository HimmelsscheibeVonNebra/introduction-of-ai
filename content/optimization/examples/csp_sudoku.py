# Constraint satisfaction: map colouring and Sudoku
# A CSP has variables, a domain of values for each, and constraints between
# them. Backtracking search assigns one variable at a time and undoes an
# assignment as soon as it breaks a constraint. Two cheap ideas make it much
# faster: choose the variable with the fewest legal values left (MRV), and
# after each assignment remove values the neighbours can no longer take
# (forward checking).

# %%
# Part 1: colour the map of Australia so that neighbouring regions differ.
# Variables = the 7 regions. Domain = the colours. Constraint = neighbours differ.
# The map as a dictionary: each region lists the regions it touches.
AUSTRALIA = {
    "WA": ["NT", "SA"],
    "NT": ["WA", "SA", "Q"],
    "SA": ["WA", "NT", "Q", "NSW", "V"],
    "Q": ["NT", "SA", "NSW"],
    "NSW": ["Q", "SA", "V"],
    "V": ["SA", "NSW"],
    "T": [],
}


# Backtracking: give the next uncoloured region the first colour that none of
# its neighbours already has. If it leads to a dead end, remove the colour
# again (that is the "back" in backtracking) and try the next colour.
# Returns the colouring, or None if there is none.
def colour_map(graph, colours):
    assignment = {}

    def backtrack():
        if len(assignment) == len(graph):
            return True                                     # every region is coloured
        var = next(v for v in graph if v not in assignment)  # the next region to colour
        for colour in colours:
            if all(assignment.get(n) != colour for n in graph[var]):
                assignment[var] = colour
                if backtrack():
                    return True
                del assignment[var]                         # dead end: undo and try the next colour
        return False

    return assignment if backtrack() else None


print(colour_map(AUSTRALIA, ["red", "green", "blue"]))
print("with 2 colours:", colour_map(AUSTRALIA, ["red", "green"]))

# %%
# Part 2: Sudoku = 81 variables (the cells), domain 1-9, and "all different"
# in every row, column and 3x3 box. The puzzle is one string of 81 digits,
# row by row; 0 means an empty cell.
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

# The "peers" of a cell are the other cells that must differ from it: the rest of
# its row, its column and its 3x3 box. Cells are numbered 0..80, row by row.
PEERS = []
for i in range(81):
    r, c = divmod(i, 9)
    box = {(r // 3 * 3 + dr) * 9 + (c // 3 * 3 + dc) for dr in range(3) for dc in range(3)}
    row = {r * 9 + k for k in range(9)}
    col = {k * 9 + c for k in range(9)}
    PEERS.append((box | row | col) - {i})

# By hand: 8 others in the row + 8 in the column + 4 more in the box = 20 peers.
print("every cell has", len(PEERS[0]), "peers")


# %%
# Solve the puzzle by backtracking. Two switches turn the speed-ups on and off:
#   use_mrv              pick the empty cell with the fewest legal values first
#   use_forward_checking after placing a digit, remove it from its peers' options
# Returns the finished grid and the number of digits we placed (assignments).
def solve(puzzle, use_mrv, use_forward_checking):
    # domains[i] = the digits cell i could still take
    domains = [set(range(1, 10)) if ch == "0" else {int(ch)} for ch in puzzle]
    if use_forward_checking:                       # use the given digits once, at the start
        for i, ch in enumerate(puzzle):
            if ch != "0":
                for p in PEERS[i]:
                    domains[p].discard(int(ch))
    grid = [int(ch) for ch in puzzle]
    stats = {"assignments": 0}

    # Can digit v go in cell i? Only if no peer already holds v.
    def consistent(i, v):
        return all(grid[p] != v for p in PEERS[i])

    def backtrack():
        empty = [i for i in range(81) if grid[i] == 0]
        if not empty:
            return True                            # no empty cell left: solved
        # MRV picks the cell with the smallest number of options; otherwise the first empty cell.
        i = min(empty, key=lambda k: len(domains[k])) if use_mrv else empty[0]
        for v in sorted(domains[i]):
            if not consistent(i, v):
                continue
            grid[i] = v
            stats["assignments"] += 1
            removed = []                           # remember what we removed, to put it back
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
            for p in removed:                      # undo: put the options back
                domains[p].add(v)
            grid[i] = 0
        return False

    backtrack()
    return grid, stats["assignments"]


# Run the same puzzle three ways and count the assignments.
for mrv, fc in [(False, False), (False, True), (True, True)]:
    grid, n = solve(PUZZLE, mrv, fc)
    label = f"MRV={'on ' if mrv else 'off'}  forward checking={'on ' if fc else 'off'}"
    print(f"{label}  -> {n:6,} assignments")

# Print the solved grid (the same every time).
print()
for r in range(9):
    print(" ".join(str(v) for v in grid[r * 9:r * 9 + 9]))

# %%
# Same answer every time; the number of assignments tells you how much
# searching was needed.

# %%
# Try: run the techniques on a harder puzzle. Puzzles with fewer given digits
# make the difference between plain backtracking and MRV + forward checking
# much larger.
