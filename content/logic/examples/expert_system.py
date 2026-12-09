# A tiny expert system: forward and backward chaining
# Knowledge is stored as if-then rules (definite clauses). Forward chaining
# starts from known facts and fires rules until nothing new appears
# (data-driven). Backward chaining starts from a question and works back to
# the facts it needs (goal-driven). Both print how they reached the answer.

# %%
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


def forward_chain(facts):
    facts = set(facts)
    changed = True
    while changed:
        changed = False
        for premises, conclusion in RULES:
            if premises <= facts and conclusion not in facts:
                print(f"  fire: {' & '.join(sorted(premises))}  ->  {conclusion}")
                facts.add(conclusion)
                changed = True
    return facts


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
observations = {"has_hair", "has_pointed_teeth", "has_claws", "tawny", "black_stripes"}
print("forward chaining from", sorted(observations))
derived = forward_chain(observations)
print("new conclusions:", sorted(derived - observations))

# %%
print("\nbackward chaining: is it a cheetah?")
print("answer:", backward_chain("cheetah", observations))
print("\nbackward chaining: is it a tiger?")
print("answer:", backward_chain("tiger", observations))

# %%
# Forward chaining derived everything it could, relevant or not. Backward
# chaining only explored rules that could lead to the question. Both are
# complete for definite clauses -- but notice what the system cannot do: an
# animal with no rule (a dolphin) or a missing observation leaves it silent.
# This brittleness ended the expert-system boom of the 1980s (Chapter 1).
