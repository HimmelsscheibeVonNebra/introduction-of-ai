# Truth tables and entailment, by hand
# A sentence in propositional logic is either True or False. A "model" says
# which symbols are True and which are False. We write out every case, once for
# the tricky connective "implies", and once to prove a conclusion with modus ponens.

# %%
from itertools import product


# "if p then q" is a promise. It is broken (False) only when p is True and q is
# False. Every other case is True, including when p is False: nothing was promised.
def implies(p, q):
    if p and not q:
        return False
    return True


# %%
# The truth table of P => Q, next to "(not P) or Q". product([True, False],
# repeat=2) gives all four ways to set P and Q.
print(f"{'P':6} {'Q':6} {'P => Q':8} (not P) or Q")
same = True
for p, q in product([True, False], repeat=2):
    left = implies(p, q)
    right = (not p) or q
    same = same and (left == right)
    print(f"{str(p):6} {str(q):6} {str(left):8} {right}")
print("the two columns are identical:", same)

# %%
# Entailment by listing every model. Let P = "it rained" and Q = "the street is
# wet". The knowledge base says: "it rained" and "if it rained, the street is wet".
# We list all 4 models, keep those where the whole knowledge base is True, and
# check whether Q is True in all of them.
models_of_kb = []
for p, q in product([True, False], repeat=2):
    kb_is_true = p and implies(p, q)
    print(f"P={p!s:5} Q={q!s:5}  KB true? {kb_is_true}")
    if kb_is_true:
        models_of_kb.append((p, q))

print("models where the KB is true:", models_of_kb)
print("Q is true in all of them, so the KB entails Q:", all(q for p, q in models_of_kb))

# %%
# Try: remove "p and" from kb_is_true, so the KB only says "if it rained, the
# street is wet". Does the KB still entail Q? Which model is the troublemaker?
