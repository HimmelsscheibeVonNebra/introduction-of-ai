# Entailment by model checking
# A knowledge base (KB) entails a sentence a if a is true in EVERY model
# (an assignment of true/false to the symbols) in which the KB is true.
# With n symbols there are 2^n models, so we can simply check them all.
#
# The world: a small corner of the Wumpus cave. A square is breezy exactly
# when a neighbouring square has a pit. The agent stands in [1,1], feels no
# breeze, moves to [2,1] and feels a breeze. Where are the pits?
#
#   [1,2] [2,2]
#   [1,1] [2,1] [3,1]

# %%
from itertools import product

# The symbols: P12 means "there is a pit in square [1,2]", B21 means "there is a
# breeze in square [2,1]", and so on. 6 symbols, each True or False.
SYMBOLS = ["P12", "P22", "P21", "P31", "B11", "B21"]
print(len(SYMBOLS), "symbols, so", 2 ** len(SYMBOLS), "models in all")


# The knowledge base as a function: give it one model m (a dictionary from
# symbol to True/False) and it says whether the KB is true in that model.
def kb(m):
    rules = [
        m["B11"] == (m["P12"] or m["P21"]),            # B11 <=> (P12 or P21): breezy exactly when a neighbour has a pit
        m["B21"] == (m["P22"] or m["P31"]),            # B21 <=> (P22 or P31)  (we know [1,1] has no pit)
    ]
    percepts = [not m["B11"], m["B21"]]                # observed: no breeze in [1,1], breeze in [2,1]
    return all(rules) and all(percepts)


# Does the KB entail the sentence? Try every model: if the KB is true in some
# model where the sentence is false, the answer is no. Also counts the models of the KB.
def entails(kb, sentence):
    models_of_kb = 0
    for values in product([True, False], repeat=len(SYMBOLS)):
        m = dict(zip(SYMBOLS, values))
        if kb(m):
            models_of_kb += 1
            if not sentence(m):
                return False, models_of_kb
    return True, models_of_kb


# %%
# Five questions, each written as a small function of a model.
questions = {
    "no pit in [1,2]":          lambda m: not m["P12"],
    "no pit in [2,1]":          lambda m: not m["P21"],
    "pit in [2,2]":             lambda m: m["P22"],
    "no pit in [2,2]":          lambda m: not m["P22"],
    "pit in [2,2] or in [3,1]": lambda m: m["P22"] or m["P31"],
}
for text, sentence in questions.items():
    result, _ = entails(kb, sentence)
    print(f"KB entails '{text}'? {result}")

# %%
# List the models of the KB: every world consistent with what the agent knows.
print("\nmodels of the KB:")
count = 0
for values in product([True, False], repeat=len(SYMBOLS)):
    m = dict(zip(SYMBOLS, values))
    if kb(m):
        count += 1
        print("  " + "  ".join(f"{s}={'T' if m[s] else 'F'}" for s in SYMBOLS))
print(f"{count} of {2 ** len(SYMBOLS)} models remain")

# %%
# Three models remain. In all of them [1,2] and [2,1] are safe, so the agent
# KNOWS it can go there. "Pit in [2,2]" is true in some models and false in
# others: neither it nor its negation is entailed, so the agent does not know.
# The chapter on probability attaches numbers to exactly this kind of uncertainty.

# %%
# Try: delete the percept "breeze in [2,1]" (the second item of percepts). How
# many models remain, and does the KB still entail "no pit in [1,2]"?
