# 작은 전문가 시스템: 전방 연쇄와 후방 연쇄
# 지식은 "만약 ~이면 ~이다" 규칙(확정 절)으로 저장합니다. 전방 연쇄는 아는 사실에서
# 출발해 새로운 것이 나오지 않을 때까지 규칙을 발동시킵니다(데이터 주도). 후방 연쇄는
# 질문에서 출발해 필요한 사실까지 거꾸로 거슬러 갑니다(목표 주도).
# 둘 다 답에 이른 과정을 출력합니다.

# %%
# 규칙 하나는 (모두 알려져 있어야 하는 조건들의 집합, 결론) 쌍입니다.
# 예를 들어 ({"has_hair"}, "mammal")은 "털이 있으면 포유류"라고 읽습니다.
RULES = [
    ({"has_hair"}, "mammal"),
    ({"gives_milk"}, "mammal"),
    ({"has_feathers"}, "bird"),
    ({"flies", "lays_eggs"}, "bird"),
    ({"mammal", "eats_meat"}, "carnivore"),
    ({"mammal", "has_pointed_teeth", "has_claws"}, "carnivore"),
    ({"carnivore", "tawny", "dark_spots"}, "cheetah"),
    ({"carnivore", "tawny", "black_stripes"}, "tiger"),
    ({"bird", "does_not_fly", "long_neck"}, "ostrich"),
    ({"bird", "swims", "does_not_fly"}, "penguin"),
]


# 전방 연쇄: 조건이 모두 알려져 있고 결론이 새로운 규칙을 계속 찾아 "발동"시킵니다
# (결론을 아는 사실에 추가). 규칙을 한 바퀴 다 돌아도 더해지는 것이 없으면 멈춥니다.
def forward_chain(facts):
    facts = set(facts)
    changed = True
    while changed:
        changed = False
        for premises, conclusion in RULES:
            if premises <= facts and conclusion not in facts:    # <=는 "~의 부분집합이다"라는 뜻입니다
                print(f"  fire: {' & '.join(sorted(premises))}  ->  {conclusion}")
                facts.add(conclusion)
                changed = True
    return facts


# 후방 연쇄: 목표를 증명하려면, 이미 아는 사실이거나, 그것을 결론으로 하는 규칙이 있고
# 그 규칙의 조건을 "모두" 차례로 증명할 수 있어야 합니다(조건 하나하나가 새 목표가
# 되고, 함수가 자기 자신을 부릅니다). depth는 출력 줄의 들여쓰기에만 쓰입니다.
def backward_chain(goal, facts, depth=0):
    pad = "  " * (depth + 1)
    if goal in facts:
        print(f"{pad}{goal}: known fact")
        return True
    for premises, conclusion in RULES:
        if conclusion == goal:
            print(f"{pad}{goal}: try rule {' & '.join(sorted(premises))}")
            if all(backward_chain(p, facts, depth + 1) for p in sorted(premises)):
                return True
    print(f"{pad}{goal}: cannot prove")
    return False


# %%
# 동물에 대해 관찰한 것.
observations = {"has_hair", "has_pointed_teeth", "has_claws", "tawny", "black_stripes"}
print("forward chaining from", sorted(observations))
derived = forward_chain(observations)
print("new conclusions:", sorted(derived - observations))

# %%
# 후방 연쇄로 예/아니오 질문 두 개를 던집니다.
print("\nbackward chaining: is it a cheetah?")
print("answer:", backward_chain("cheetah", observations))
print("\nbackward chaining: is it a tiger?")
print("answer:", backward_chain("tiger", observations))

# %%
# 전방 연쇄는 관련이 있든 없든 끌어낼 수 있는 것을 모두 끌어냈습니다. 후방 연쇄는
# 질문으로 이어질 수 있는 규칙만 살펴봤습니다. 확정 절에서는 둘 다 완전하지만,
# 이 시스템이 못 하는 일에 주목하세요. 규칙이 없는 동물(돌고래)이나 빠진 관찰이
# 있으면 시스템은 아무 말도 못 합니다. 이런 깨지기 쉬움이 1980년대 전문가 시스템
# 열풍을 끝냈습니다.

# %%
# 해 보기: "zebra"와 "giraffe" 규칙을 더하고 사실 몇 개를 관찰시킨 뒤 두 연쇄를
# 실행해 보세요. 전방 연쇄가 틀렸다고 생각되는 결론에 이르는 입력을 찾을 수 있나요?
# 어느 규칙 탓일까요?
