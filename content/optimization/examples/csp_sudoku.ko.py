# 제약 만족: 지도 색칠과 스도쿠
# CSP는 변수, 변수마다의 값의 범위(도메인), 그리고 변수 사이의 제약으로 이루어집니다.
# 백트래킹 탐색은 변수를 하나씩 정하다가, 제약을 어기는 순간 방금 한 선택을 되돌립니다.
# 값싼 아이디어 둘로 훨씬 빨라집니다. 남은 선택지가 가장 적은 변수를 먼저 고르기(MRV),
# 그리고 하나를 정할 때마다 이웃이 더는 가질 수 없는 값을 지우기(전방 검사)입니다.

# %%
# 1부: 이웃한 지역의 색이 다르도록 오스트레일리아 지도를 칠합니다.
# 변수 = 7개 지역. 도메인 = 색. 제약 = 이웃은 서로 다른 색.
# 지도를 딕셔너리로: 각 지역 옆에 맞닿은 지역들을 적습니다.
AUSTRALIA = {
    "WA": ["NT", "SA"],
    "NT": ["WA", "SA", "Q"],
    "SA": ["WA", "NT", "Q", "NSW", "V"],
    "Q": ["NT", "SA", "NSW"],
    "NSW": ["Q", "SA", "V"],
    "V": ["SA", "NSW"],
    "T": [],
}


# 백트래킹: 아직 칠하지 않은 다음 지역에, 이웃 중 아무도 쓰지 않은 첫 번째 색을 줍니다.
# 막다른 길에 이르면 그 색을 도로 지우고(백트래킹의 "백") 다음 색을 시도합니다.
# 색칠 결과를 돌려주고, 방법이 없으면 None을 돌려줍니다.
def colour_map(graph, colours):
    assignment = {}

    def backtrack():
        if len(assignment) == len(graph):
            return True                                     # 모든 지역을 칠했습니다
        var = next(v for v in graph if v not in assignment)  # 다음에 칠할 지역
        for colour in colours:
            if all(assignment.get(n) != colour for n in graph[var]):
                assignment[var] = colour
                if backtrack():
                    return True
                del assignment[var]                         # 막다른 길: 되돌리고 다음 색을 시도
        return False

    return assignment if backtrack() else None


print(colour_map(AUSTRALIA, ["red", "green", "blue"]))
print("with 2 colours:", colour_map(AUSTRALIA, ["red", "green"]))

# %%
# 2부: 스도쿠 = 변수 81개(칸), 도메인 1~9, 그리고 모든 행, 열, 3x3 상자 안에서
# "모두 다르다"는 제약. 퍼즐은 행 순서로 쓴 81자리 숫자열이고, 0은 빈칸입니다.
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

# 한 칸의 "피어(peer)"는 그 칸과 달라야 하는 다른 칸들, 즉 같은 행, 같은 열,
# 같은 3x3 상자의 나머지 칸입니다. 칸 번호는 행 순서로 0~80입니다.
PEERS = []
for i in range(81):
    r, c = divmod(i, 9)
    box = {(r // 3 * 3 + dr) * 9 + (c // 3 * 3 + dc) for dr in range(3) for dc in range(3)}
    row = {r * 9 + k for k in range(9)}
    col = {k * 9 + c for k in range(9)}
    PEERS.append((box | row | col) - {i})

# 손으로 세면: 행에 8칸 + 열에 8칸 + 상자에서 (행·열과 겹치지 않는) 4칸 = 피어 20칸.
print("every cell has", len(PEERS[0]), "peers")


# %%
# 백트래킹으로 퍼즐을 풉니다. 두 스위치로 속도 향상 기법을 켜고 끕니다:
#   use_mrv              가능한 숫자가 가장 적은 빈칸을 먼저 고른다
#   use_forward_checking 숫자를 놓으면 그 칸의 피어들의 선택지에서 그 숫자를 지운다
# 완성된 격자와, 우리가 숫자를 놓은 횟수(할당 수)를 돌려줍니다.
def solve(puzzle, use_mrv, use_forward_checking):
    # domains[i] = i번 칸이 아직 가질 수 있는 숫자들
    domains = [set(range(1, 10)) if ch == "0" else {int(ch)} for ch in puzzle]
    if use_forward_checking:                       # 처음에 주어진 숫자를 한 번 반영합니다
        for i, ch in enumerate(puzzle):
            if ch != "0":
                for p in PEERS[i]:
                    domains[p].discard(int(ch))
    grid = [int(ch) for ch in puzzle]
    stats = {"assignments": 0}

    # 숫자 v를 i번 칸에 놓을 수 있을까? 피어 중 누구도 v를 갖고 있지 않을 때만.
    def consistent(i, v):
        return all(grid[p] != v for p in PEERS[i])

    def backtrack():
        empty = [i for i in range(81) if grid[i] == 0]
        if not empty:
            return True                            # 빈칸이 없습니다: 풀었습니다
        # MRV는 선택지가 가장 적은 칸을 고르고, 아니면 첫 번째 빈칸을 고릅니다.
        i = min(empty, key=lambda k: len(domains[k])) if use_mrv else empty[0]
        for v in sorted(domains[i]):
            if not consistent(i, v):
                continue
            grid[i] = v
            stats["assignments"] += 1
            removed = []                           # 지운 것을 기억해 두었다가 되돌립니다
            ok = True
            if use_forward_checking:
                for p in PEERS[i]:
                    if grid[p] == 0 and v in domains[p]:
                        domains[p].discard(v)
                        removed.append(p)
                        if not domains[p]:
                            ok = False             # 이웃 칸에 가능한 값이 하나도 안 남았습니다
            if ok and backtrack():
                return True
            for p in removed:                      # 되돌리기: 선택지를 도로 넣습니다
                domains[p].add(v)
            grid[i] = 0
        return False

    backtrack()
    return grid, stats["assignments"]


# 같은 퍼즐을 세 가지 방식으로 풀고 할당 수를 셉니다.
for mrv, fc in [(False, False), (False, True), (True, True)]:
    grid, n = solve(PUZZLE, mrv, fc)
    label = f"MRV={'on ' if mrv else 'off'}  forward checking={'on ' if fc else 'off'}"
    print(f"{label}  -> {n:6,} assignments")

# 푼 격자를 출력합니다 (언제나 같습니다).
print()
for r in range(9):
    print(" ".join(str(v) for v in grid[r * 9:r * 9 + 9]))

# %%
# 답은 언제나 같습니다. 할당 수는 탐색이 얼마나 필요했는지를 알려 줍니다.

# %%
# 해 보기: 더 어려운 퍼즐에 이 기법들을 써 보세요. 주어진 숫자가 적은 퍼즐일수록
# 기본 백트래킹과 MRV + 전방 검사의 차이가 훨씬 커집니다.
