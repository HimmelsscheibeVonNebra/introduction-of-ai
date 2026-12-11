# 아주 작은 지도를 한 단계씩 탐색하기
# 일방통행 도로로 이어진 장소 여섯 곳이 있습니다. 프런티어(방문을 기다리는 장소들의 목록)가
# 한 걸음마다 어떻게 바뀌는지, 너비 우선 탐색과 깊이 우선 탐색으로 한 번씩 지켜봅니다.
# 두 탐색의 차이는 "다음에 어느 장소를 꺼내느냐" 하나뿐입니다.

# %%
# 지도를 딕셔너리로 나타냅니다: 각 장소 옆에, 거기서 걸어갈 수 있는 장소들을 적습니다.
ROADS = {
    "S": ["B", "A"],
    "A": ["C"],
    "B": ["G"],
    "C": ["D", "A"],     # C에서 A로 돌아가는 길이 있습니다: 순환(루프)!
    "D": ["G"],
    "G": [],
}
START = "S"
GOAL = "G"


# %%
# 탐색 루프 하나. take_newest가 전략을 정합니다:
#   False -> 기다린 지 가장 오래된 장소를 꺼냄 (큐)  = 너비 우선 탐색
#   True  -> 가장 최근에 들어온 장소를 꺼냄 (스택)  = 깊이 우선 탐색
def search(take_newest):
    frontier = [START]               # 만들어졌지만 아직 방문하지 않은 장소들
    parent = {START: None}           # 어디서 왔는지 기록. "이미 본 장소" 목록도 겸합니다
    step = 0
    while frontier:
        place = frontier.pop(-1 if take_newest else 0)
        step = step + 1
        print(f"step {step}: visit {place}")
        if place == GOAL:
            # 목표에서 부모를 따라 거꾸로 걸어가며 경로를 만듭니다.
            path = [place]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            path.reverse()
            return path
        for nxt in ROADS[place]:
            if nxt not in parent:    # 이미 본 장소는 건너뜁니다 (순환 방지)
                parent[nxt] = place
                frontier.append(nxt)
        print(f"        frontier is now {frontier}")


# %%
# 너비 우선 탐색: 가장 오래 기다린 장소부터.
print("Breadth-first search")
bfs_path = search(take_newest=False)
print("path found:", " -> ".join(bfs_path), f"({len(bfs_path) - 1} roads)")

# %%
# 깊이 우선 탐색: 가장 최근에 들어온 장소부터.
print("Depth-first search")
dfs_path = search(take_newest=True)
print("path found:", " -> ".join(dfs_path), f"({len(dfs_path) - 1} roads)")

# %%
# 해 보기: ROADS["S"]를 ["A", "B"] 순서로 바꿔 보세요. 어느 탐색의 답이 바뀌고
# 어느 쪽은 안 바뀌나요? 그다음 `if nxt not in parent` 검사를 지우고 깊이 우선 탐색을
# 다시 실행해 보세요 (멈출 준비를 하세요: 끝나지 않을 수 있습니다).
