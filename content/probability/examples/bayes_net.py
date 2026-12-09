# A Bayesian network: the burglar alarm
# Five variables: Burglary and Earthquake can each set off the Alarm; neighbours
# John and Mary call when they hear it (sometimes wrongly). The network stores
# only small local tables, yet answers any question such as
#   P(Burglary | John calls and Mary calls).
# We answer it exactly (enumeration) and approximately (two sampling methods).
#
#   Burglary   Earthquake
#        \       /
#         Alarm
#        /     \
#   JohnCalls  MaryCalls

# %%
import itertools
import random

P_B = 0.001
P_E = 0.002
P_A = {(True, True): 0.95, (True, False): 0.94, (False, True): 0.29, (False, False): 0.001}
P_J = {True: 0.90, False: 0.05}          # P(John calls | Alarm)
P_M = {True: 0.70, False: 0.01}          # P(Mary calls | Alarm)


def p(value, prob_true):
    return prob_true if value else 1 - prob_true


def joint(b, e, a, j, m):
    """Chain rule along the network: each variable given only its parents."""
    return p(b, P_B) * p(e, P_E) * p(a, P_A[(b, e)]) * p(j, P_J[a]) * p(m, P_M[a])


# %%
# Exact inference by enumeration: sum the joint over the hidden variables.
def enumerate_query(j=True, m=True):
    totals = {True: 0.0, False: 0.0}
    for b, e, a in itertools.product([True, False], repeat=3):
        totals[b] += joint(b, e, a, j, m)
    return totals[True] / (totals[True] + totals[False])


exact = enumerate_query()
print(f"exact:              P(burglary | john, mary) = {exact:.4f}")

# %%
# Approximate inference 1: rejection sampling. Simulate the world many times,
# keep only samples where John AND Mary called.
def sample_world(rng):
    b = rng.random() < P_B
    e = rng.random() < P_E
    a = rng.random() < P_A[(b, e)]
    return b, e, a, rng.random() < P_J[a], rng.random() < P_M[a]


def rejection_sampling(n, rng):
    kept = burglaries = 0
    for _ in range(n):
        b, e, a, j, m = sample_world(rng)
        if j and m:
            kept += 1
            burglaries += b
    return burglaries / kept if kept else float("nan"), kept


# Approximate inference 2: likelihood weighting. Fix the evidence, sample the
# rest, and weight each sample by how likely the evidence was.
def likelihood_weighting(n, rng):
    weights = {True: 0.0, False: 0.0}
    for _ in range(n):
        b = rng.random() < P_B
        e = rng.random() < P_E
        a = rng.random() < P_A[(b, e)]
        weights[b] += P_J[a] * P_M[a]
    return weights[True] / (weights[True] + weights[False])


rng = random.Random(42)
for n in [10_000, 100_000, 1_000_000]:
    est, kept = rejection_sampling(n, rng)
    lw = likelihood_weighting(n, rng)
    print(f"n={n:>9,}  rejection: {est:.4f} (kept {kept:,} samples)   likelihood weighting: {lw:.4f}")

# %%
# Even when both neighbours call, a burglary is only about 28% likely: burglaries
# are rare (prior 0.1%) and false alarms are not. Rejection sampling throws
# away almost every sample because the evidence is rare; likelihood weighting
# uses all of them. Try: what is P(burglary | john calls, mary does not)?
