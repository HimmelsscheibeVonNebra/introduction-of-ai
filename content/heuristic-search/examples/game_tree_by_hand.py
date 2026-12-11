# Minimax and alpha-beta on a tiny game tree
# MAX moves first and chooses one of three moves: a, b or c. Then MIN answers
# with one of three replies, and the game ends with a score. Scores are from
# MAX's point of view: MAX wants them high, MIN wants them low.

# %%
# The tree as a dictionary: each MAX move leads to the scores of MIN's replies.
TREE = {
    "a": [3, 12, 8],
    "b": [2, 4, 6],
    "c": [14, 5, 2],
}

# %%
# Minimax by hand. Under each move, MIN will choose the smallest score, so a
# move is worth the minimum of its scores. MAX then takes the move worth most.
values = {}
for move, scores in TREE.items():
    values[move] = min(scores)
    print(f"move {move}: scores {scores} -> MIN chooses {values[move]}")
best = max(values, key=values.get)
print(f"MAX chooses move {best}, worth {values[best]}")

# %%
# Alpha-beta: the same answer while looking at fewer scores.
# alpha = the value MAX is already sure of, from the moves checked so far.
# Under a new move, once MIN finds a score <= alpha, this move cannot beat what
# MAX already has, so the remaining scores under it are skipped.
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
# Try: change the scores under move c to [1, 5, 2]. Which scores does
# alpha-beta skip now? Then put move b first in the dictionary: does the
# number of scores looked at change?
