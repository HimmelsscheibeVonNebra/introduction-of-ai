# 어느 에이전트가 합리적인가? 성능 척도에 달려 있다
# 진공청소기 에이전트 셋을, 가능한 모든 시작 상태에서 각각 평가합니다:
#   random       아무 행동이나 무작위로 고른다
#   reflex       더러우면 빨아들이고, 아니면 다른 칸으로 간다
#   model-based  본 것을 기억하고, 다 깨끗하면 쉰다

# %%
import random

ACTIONS = ["Left", "Right", "Suck", "NoOp"]


# 에이전트마다 지각과, 쓸 수 있는 기억을 받습니다(실제로 기억을 쓰는 것은 하나뿐입니다).
def random_agent(percept, memory):
    return random.choice(ACTIONS)


def reflex_agent(percept, memory):
    location, status = percept
    if status == "Dirty":
        return "Suck"
    if location == "A":
        return "Right"
    return "Left"


def model_based_agent(percept, memory):
    location, status = percept
    memory[location] = status
    if status == "Dirty":
        memory[location] = "Clean"     # 빨아들이고 나면 깨끗해질 것이므로
        return "Suck"
    other = "B" if location == "A" else "A"
    if memory.get(other) == "Clean":
        return "NoOp"                  # 일이 끝났다고 믿는다
    if location == "A":
        return "Right"
    return "Left"


# %%
# 성능 척도. 매 단계가 끝날 때마다: 깨끗한 칸 하나에 +1점, 이동 한 번에 `move_cost`점 감점.
# 20단계 동안 두 칸이 모두 깨끗하면 가장 높은 점수인 2 x 20 = 40점을 받습니다.
# 먼지는 다시 생길 수 있습니다: 매 단계 뒤에, 깨끗한 칸마다 `regrow` 확률로
# 다시 더러워집니다(0.1은 10% 확률이라는 뜻).
def run(agent, world, location, steps, regrow, move_cost):
    memory = {}                        # 실행할 때마다 새로운 빈 기억
    score = 0.0
    for _ in range(steps):
        action = agent((location, world[location]), memory)
        if action == "Suck":
            world[location] = "Clean"
        elif action == "Left" or action == "Right":
            location = "A" if action == "Left" else "B"
            score = score - move_cost
        for square in world:
            if world[square] == "Clean":
                score = score + 1
        for square in world:
            if world[square] == "Clean" and random.random() < regrow:
                world[square] = "Dirty"
    return score


# 가능한 모든 시작 상태: A의 상태, B의 상태, 에이전트가 출발하는 칸.
STARTS = [
    ("Clean", "Clean", "A"), ("Clean", "Clean", "B"),
    ("Clean", "Dirty", "A"), ("Clean", "Dirty", "B"),
    ("Dirty", "Clean", "A"), ("Dirty", "Clean", "B"),
    ("Dirty", "Dirty", "A"), ("Dirty", "Dirty", "B"),
]


# 시작 상태 8가지를 200번씩 돌린 평균 점수(20단계짜리 실행 1600번).
def average_score(agent, regrow, move_cost, trials=200, steps=20):
    total = 0.0
    for _ in range(trials):
        for status_a, status_b, location in STARTS:
            world = {"A": status_a, "B": status_b}
            total = total + run(agent, world, location, steps, regrow, move_cost)
    return total / (trials * len(STARTS))


# %%
random.seed(0)   # 시드 고정: 실행할 때마다 똑같은 "무작위" 수가 나옵니다
agents = {"random": random_agent, "reflex": reflex_agent, "model-based": model_based_agent}
settings = [
    ("static dirt, moves free", 0.0, 0.0),
    ("static dirt, moves cost 1", 0.0, 1.0),
    ("dirt regrows 10%, moves cost 1", 0.1, 1.0),
]
print("average score (best possible: 40)")
for label, regrow, move_cost in settings:
    print(label)
    for name, agent in agents.items():
        print(f"   {name:12} {average_score(agent, regrow, move_cost):5.1f}")

# %%
# 결과를 설정별로 읽어 봅시다:
# - 이동이 공짜일 때는 반사형과 모델 기반이 비깁니다. 쓸데없이 움직여도 손해가 없으니까요.
# - 이동에 에너지가 들면, 끝없이 오가는 반사형 에이전트는 무작위 에이전트보다도
#   낮아집니다. 모델 기반 에이전트는 쉴 줄 알아서 이깁니다.
# - 먼지가 다시 생기면 "다른 칸은 아직 깨끗하다"는 믿음이 낡은 정보가 되어,
#   모델 기반 에이전트의 앞선 정도가 줄어듭니다.

# %%
# 해 보기: regrow를 0.3과 0.5로, 그다음 move_cost를 0.2로 바꿔 보세요.
# 이제는 어느 에이전트가 이기나요? 왜 그럴까요?
