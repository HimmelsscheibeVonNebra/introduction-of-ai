# A Bayesian network: the burglar alarm
# Five yes/no facts. A burglary or an earthquake can set off the alarm; the
# neighbours John and Mary phone when they hear it (and sometimes by mistake).
# The network stores only small local tables, yet can answer any question,
# such as: how likely is a burglary if both John and Mary call?
#
#   Burglary   Earthquake
#        \       /
#         Alarm
#        /     \
#   JohnCalls  MaryCalls

# %%
import itertools
import random

# Each fact has a small table: its chance of being "yes", given its parents.
P_B = 0.001                                  # burglary: 1 day in 1000
P_E = 0.002                                  # earthquake: 2 days in 1000
P_A = {(True, True): 0.95, (True, False): 0.94,     # alarm, given (burglary, earthquake)
       (False, True): 0.29, (False, False): 0.001}
P_J = {True: 0.90, False: 0.05}              # John calls, given alarm yes / no
P_M = {True: 0.70, False: 0.01}              # Mary calls, given alarm yes / no
print("numbers stored in the network:", 1 + 1 + len(P_A) + len(P_J) + len(P_M))
print("numbers in a full joint table:", 2 ** 5 - 1)


def chance(value, p_yes):
    # Chance that a yes/no fact has this value, when "yes" has chance p_yes.
    if value:
        return p_yes
    return 1 - p_yes


# The chance of one complete "world": multiply each fact's chance given its parents.
def joint(b, e, a, j, m):
    return (chance(b, P_B) * chance(e, P_E) * chance(a, P_A[(b, e)])
            * chance(j, P_J[a]) * chance(m, P_M[a]))


# %%
# One world, by hand: no burglary, no earthquake, the alarm rings, both call.
factors = [chance(False, P_B), chance(False, P_E), P_A[(False, False)], P_J[True], P_M[True]]
print(" x ".join(str(f) for f in factors), "=", f"{joint(False, False, True, True, True):.6f}")

# %%
# Exact inference by enumeration. The evidence is fixed (John and Mary call).
# List every value of the hidden facts, add up the chances, then normalise.
totals = {True: 0.0, False: 0.0}
print("burglary  quake  alarm  P(world and both call)")
for b, e, a in itertools.product([True, False], repeat=3):
    p = joint(b, e, a, True, True)
    totals[b] = totals[b] + p
    print(f"{str(b):8}  {str(e):5}  {str(a):5}  {p:.7f}")
exact = totals[True] / (totals[True] + totals[False])
print(f"sum with burglary {totals[True]:.7f}, without {totals[False]:.7f}")
print(f"exact: P(burglary | John and Mary call) = {exact:.4f}")

# %%
# Approximate inference 1: rejection sampling. Simulate the world many times
# and keep only the simulations in which John AND Mary called.
def sample_world(rng):
    b = rng.random() < P_B
    e = rng.random() < P_E
    a = rng.random() < P_A[(b, e)]
    j = rng.random() < P_J[a]
    m = rng.random() < P_M[a]
    return b, e, a, j, m


def rejection_sampling(n, rng):
    kept = 0
    burglaries = 0
    for _ in range(n):
        b, e, a, j, m = sample_world(rng)
        if j and m:
            kept = kept + 1
            burglaries = burglaries + b
    return burglaries / kept, kept


# Approximate inference 2: likelihood weighting. Fix the evidence, simulate
# only the rest, and weight each simulation by how likely the evidence was.
def likelihood_weighting(n, rng):
    weights = {True: 0.0, False: 0.0}
    for _ in range(n):
        b = rng.random() < P_B
        e = rng.random() < P_E
        a = rng.random() < P_A[(b, e)]
        weights[b] = weights[b] + P_J[a] * P_M[a]
    return weights[True] / (weights[True] + weights[False])


rng = random.Random(42)
for n in [10_000, 100_000, 1_000_000]:
    estimate, kept = rejection_sampling(n, rng)
    weighted = likelihood_weighting(n, rng)
    print(f"n = {n:>9,}   rejection {estimate:.4f} (kept {kept:,})   likelihood weighting {weighted:.4f}")

# %%
# Try: what is P(burglary | John calls, Mary does not)? Change the evidence in
# the enumeration cell (joint(b, e, a, True, False)) and predict first.
