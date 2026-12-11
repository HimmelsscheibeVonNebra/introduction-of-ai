# 작은 게임 트리에서 미니맥스와 알파-베타
# MAX가 먼저 a, b, c 세 수 가운데 하나를 고릅니다. 그러면 MIN이 세 가지 응수 가운데
# 하나로 답하고, 게임은 점수와 함께 끝납니다. 점수는 MAX의 입장에서 매깁니다:
# MAX는 높은 점수를, MIN은 낮은 점수를 원합니다.

# %%
# 트리를 딕셔너리로: MAX의 수마다 MIN의 응수가 낳는 점수들이 이어집니다.
TREE = {
    "a": [3, 12, 8],
    "b": [2, 4, 6],
    "c": [14, 5, 2],
}

# %%
# 손으로 하는 미니맥스. 각 수 아래에서 MIN은 가장 작은 점수를 고르므로,
# 그 수의 가치는 점수들의 최솟값입니다. 그다음 MAX는 가치가 가장 큰 수를 고릅니다.
values = {}
for move, scores in TREE.items():
    values[move] = min(scores)
    print(f"move {move}: scores {scores} -> MIN chooses {values[move]}")
best = max(values, key=values.get)
print(f"MAX chooses move {best}, worth {values[best]}")

# %%
# 알파-베타: 점수를 덜 보고도 같은 답을 얻습니다.
# alpha = 지금까지 살펴본 수들로 MAX가 이미 확보한 가치.
# 새 수 아래에서 MIN이 alpha 이하의 점수를 하나라도 찾으면, 이 수는 MAX가 이미
# 가진 것을 이길 수 없으므로 그 아래 남은 점수는 건너뜁니다.
alpha = float("-inf")
looked_at = 0
for move, scores in TREE.items():
    value = float("inf")
    pruned = False
    for i, score in enumerate(scores):
        looked_at += 1
        value = min(value, score)
        rest = scores[i + 1:]
        if value <= alpha and rest:
            print(f"move {move}: MIN can already force {value} <= alpha = {alpha}, so skip {rest}")
            pruned = True
            break
    if pruned:
        print(f"move {move}: worth at most {value}")
    else:
        print(f"move {move}: looked at all of {scores}, worth {value}")
    alpha = max(alpha, value)
total = sum(len(scores) for scores in TREE.values())
print(f"best value {alpha}; scores looked at: {looked_at} of {total}")

# %%
# 해 보기: 수 c 아래의 점수를 [1, 5, 2]로 바꿔 보세요. 이제 알파-베타는 어떤 점수를
# 건너뛰나요? 그다음 딕셔너리에서 수 b를 맨 앞에 두면, 살펴보는 점수의 개수가
# 달라지나요?
