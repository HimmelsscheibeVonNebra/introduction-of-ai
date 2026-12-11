# 진공청소기 세계, 한 단계씩
# Russell과 Norvig의 고전적인 두 칸짜리 세계입니다. 칸 A와 B는 각각 깨끗하거나(Clean)
# 더럽습니다(Dirty). 에이전트는 자기가 서 있는 칸만 볼 수 있고, 왼쪽으로 가기(Left),
# 오른쪽으로 가기(Right), 빨아들이기(Suck)를 할 수 있습니다. 에이전트 둘을 실행해 모든 단계를 출력합니다.

# %%
# 환경이 하는 일: 에이전트의 행동을 실행한 다음, 에이전트가 이제 어디에 있는지 알려 줍니다.
# `world`는 {"A": "Dirty", "B": "Clean"} 같은 딕셔너리입니다.
def environment_step(world, location, action):
    if action == "Suck":
        world[location] = "Clean"
    elif action == "Right":
        location = "B"
    elif action == "Left":
        location = "A"
    return location   # "NoOp"(아무것도 안 하기) 행동은 아무것도 바꾸지 않습니다


# 에이전트를 몇 단계 실행합니다. 단계마다 에이전트는 지각(나는 어디에 있고, 내 칸이
# 더러운가?)을 받고, 행동을 고르고, 환경이 그 행동을 실행합니다.
# 두 칸 모두 더러운 상태에서 시작하고, 에이전트는 A에서 출발합니다.
def run(agent, steps=6):
    world = {"A": "Dirty", "B": "Dirty"}
    location = "A"
    for t in range(1, steps + 1):
        percept = (location, world[location])
        action = agent(percept)
        location = environment_step(world, location, action)
        print(f"step {t}: sees {percept} -> {action} -> world {world}, agent at {location}")


# %%
# 에이전트 1, 단순 반사 에이전트: 행동이 오직 지금 보이는 것에만 달려 있습니다.
def reflex_agent(percept):
    location, status = percept
    if status == "Dirty":
        return "Suck"
    if location == "A":
        return "Right"
    return "Left"


print("Simple reflex agent")
run(reflex_agent)

# %%
# 에이전트 2, 모델 기반 반사 에이전트. 기억(세계에 대한 "모델")도 가지고 있습니다.
# 칸마다 마지막으로 본 상태를 적어 둡니다.
memory = {}


def model_based_agent(percept):
    location, status = percept
    memory[location] = status
    if status == "Dirty":
        memory[location] = "Clean"     # 빨아들이고 나면 깨끗해질 것이므로
        return "Suck"
    other = "B" if location == "A" else "A"
    if memory.get(other) == "Clean":
        return "NoOp"                  # 두 칸 모두 깨끗하다고 알고 있음: 쉰다
    if location == "A":
        return "Right"
    return "Left"


print("Model-based reflex agent")
run(model_based_agent)

# %%
# 해 보기: run() 안에서 world = {"A": "Clean", "B": "Dirty"}로 시작하게 바꿔 보세요.
# 각 에이전트는 청소를 마치는 데 몇 단계가 걸리나요? (모델 기반 에이전트를 다시
# 실행하기 전에 memory = {} 줄을 다시 실행해서, 기억이 빈 상태로 시작하게 하세요.)
