# 울퉁불퉁한 지형에서 언덕 오르기
# 12개의 자리가 한 줄로 놓여 있고, 자리마다 높이가 있다고 상상해 보세요. 언덕 오르기는
# 한 자리에 서서 더 높은 이웃으로 계속 한 걸음씩 옮겨 갑니다. 어디에서 끝날까요?
# 어디서 출발하느냐에 따라 다릅니다. 이것이 이 방법의 가장 큰 문제입니다.

# %%
# 자리마다의 높이. 0번(맨 왼쪽)부터 11번(맨 오른쪽)까지.
HEIGHT = [2, 4, 6, 5, 3, 3, 3, 4, 7, 9, 8, 5]

# 지형을 그려 봅니다: 자리마다 한 줄, 막대가 길수록 높은 땅입니다.
for position, h in enumerate(HEIGHT):
    print(f"position {position:2}  height {h}  {'#' * h}")


# %%
# 언덕 오르기: 이웃(왼쪽 한 칸, 오른쪽 한 칸)을 보고 더 높은 쪽으로 옮겨 가다가,
# 서 있는 곳보다 높은 이웃이 없으면 멈춥니다.
# 지나온 자리들을 순서대로 돌려줍니다.
def climb(position):
    path = [position]
    while True:
        here = HEIGHT[position]
        options = [p for p in (position - 1, position + 1) if 0 <= p < len(HEIGHT)]
        best = max(options, key=lambda p: HEIGHT[p])
        if HEIGHT[best] <= here:
            return path                  # 더 높은 이웃이 없습니다: 멈춤
        position = best
        path.append(position)


# %%
# 모든 자리에서 차례로 출발해 어디서 멈추는지 봅니다.
top = max(HEIGHT)
winners = 0
for start in range(len(HEIGHT)):
    path = climb(start)
    end = path[-1]
    reached_top = HEIGHT[end] == top
    winners = winners + reached_top
    print(f"start {start:2}: path {path} -> stops at {end:2}, height {HEIGHT[end]}"
          f"{'  <- the highest point' if reached_top else ''}")
print(f"{winners} of {len(HEIGHT)} starts reach the highest point")

# %%
# 0번부터 5번까지는 갇힙니다. 0~4번 어디서 출발해도 2번 자리(높이 6)에 이르는데,
# 이곳은 "지역" 최댓값입니다. 이웃이 모두 더 낮지만 가장 좋은 곳은 아닙니다.
# 5번에서 출발하면 아예 움직이지 못합니다. 양쪽 이웃이 똑같이 높기 때문입니다
# (평지). 6~11번에서 출발해야만 9번 자리의 진짜 꼭대기에 닿습니다.
# 해 보기: 7번 자리의 높이를 2로 바꿔 보세요. 이제 어느 출발점이 꼭대기에 닿나요?
