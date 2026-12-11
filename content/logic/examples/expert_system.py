# A tiny expert system: forward and backward chaining
# Knowledge is stored as if-then rules (definite clauses). Forward chaining
# starts from known facts and fires rules until nothing new appears
# (data-driven). Backward chaining starts from a question and works back to
# the facts it needs (goal-driven). Both print how they reached the answer.

# %%
# Each rule is a pair: (the set of conditions that must all be known, the
# conclusion). For example ({"has_hair"}, "mammal") reads: IF has_hair THEN mammal.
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


# Forward chaining: keep looking for a rule whose conditions are all known and
# whose conclusion is new, and "fire" it (add the conclusion to the known facts).
# Stop when a whole pass through the rules adds nothing.
def forward_chain(facts):
    facts = set(facts)
    changed = True
    while changed:
        changed = False
        for premises, conclusion in RULES:
            if premises <= facts and conclusion not in facts:    # <= means "is a subset of"
                print(f"  fire: {' & '.join(sorted(premises))}  ->  {conclusion}")
                facts.add(conclusion)
                changed = True
    return facts


# Backward chaining: to prove a goal, either it is already a known fact, or some
# rule concludes it and ALL of that rule's conditions can be proven in turn
# (each condition becomes a new goal; the function calls itself).
# depth only controls how far the printed lines are indented.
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
# What we observed about the animal.
observations = {"has_hair", "has_pointed_teeth", "has_claws", "tawny", "black_stripes"}
print("forward chaining from", sorted(observations))
derived = forward_chain(observations)
print("new conclusions:", sorted(derived - observations))

# %%
# Ask two yes/no questions with backward chaining.
print("\nbackward chaining: is it a cheetah?")
print("answer:", backward_chain("cheetah", observations))
print("\nbackward chaining: is it a tiger?")
print("answer:", backward_chain("tiger", observations))

# %%
# Forward chaining derived everything it could, relevant or not. Backward
# chaining only explored rules that could lead to the question. Both are
# complete for definite clauses -- but notice what the system cannot do: an
# animal with no rule (a dolphin) or a missing observation leaves it silent.
# This brittleness ended the expert-system boom of the 1980s.

# %%
# Try: add a rule for "zebra" and "giraffe", then observe a few facts and run
# both chains. Can you find an input for which forward chaining reaches a
# conclusion you think is wrong? Which rule is to blame?
