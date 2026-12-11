# A joint probability table: every answer in one table
# Three yes/no facts about a dental patient: is there a cavity, does the tooth
# ache, and does the dentist's probe catch on the tooth? A joint table lists the
# chance of every combination. Any question is answered by adding up rows.

# %%
import itertools

# Three facts we know from experience (made-up numbers for this example):
p_cavity = 0.2                       # 2 patients in 10 have a cavity
p_ache = {True: 0.6, False: 0.05}   # chance of toothache, with / without a cavity
p_catch = {True: 0.9, False: 0.2}    # chance the probe catches, with / without a cavity


def chance(value, p_yes):
    # Chance that a yes/no fact has this value, when "yes" has chance p_yes.
    if value:
        return p_yes
    return 1 - p_yes


def yn(flag):
    # Print True/False as "yes"/"no".
    if flag:
        return "yes"
    return "no"


# %%
# Build the joint table: one row for each of the 2 x 2 x 2 = 8 combinations.
# Each row multiplies three chances together (the chain rule).
table = {}
for cavity, ache, catch in itertools.product([True, False], repeat=3):
    table[(cavity, ache, catch)] = (chance(cavity, p_cavity)
                                    * chance(ache, p_ache[cavity])
                                    * chance(catch, p_catch[cavity]))

print("cavity  ache  catch  probability")
for (cavity, ache, catch), p in table.items():
    print(f"{yn(cavity):6}  {yn(ache):4}  {yn(catch):5}  {p:.3f}")
print("sum of all 8 rows:", round(sum(table.values()), 3))

# %%
# Marginalising: P(cavity) is the sum of every row where cavity is "yes".
p_c = sum(p for (cavity, ache, catch), p in table.items() if cavity)
p_a = sum(p for (cavity, ache, catch), p in table.items() if ache)
p_k = sum(p for (cavity, ache, catch), p in table.items() if catch)
print(f"P(cavity)    = {p_c:.3f}")
print(f"P(toothache) = {p_a:.3f}")
print(f"P(catch)     = {p_k:.3f}")

# %%
# Conditional probability: keep only the rows where the tooth aches,
# then ask what share of them has a cavity.
p_cavity_and_ache = sum(p for (cavity, ache, catch), p in table.items() if cavity and ache)
print(f"P(cavity and toothache) = {p_cavity_and_ache:.3f}")
print(f"P(cavity | toothache)   = {p_cavity_and_ache:.3f} / {p_a:.3f} = {p_cavity_and_ache / p_a:.3f}")

# The same answer from Bayes' rule, without looking at the table at all:
bayes = p_ache[True] * p_cavity / p_a
print(f"Bayes' rule: {p_ache[True]} x {p_cavity} / {p_a:.3f} = {bayes:.3f}")

# %%
# Independence: are "toothache" and "catch" independent? If they were,
# P(ache and catch) would equal P(ache) x P(catch).
p_ache_and_catch = sum(p for (cavity, ache, catch), p in table.items() if ache and catch)
print(f"P(ache and catch) = {p_ache_and_catch:.3f}   P(ache) x P(catch) = {p_a * p_k:.3f}")

# Now look only at patients WITH a cavity (rows rescaled so they add up to 1).
with_cavity = {key: p / p_c for key, p in table.items() if key[0]}
a = sum(p for (cavity, ache, catch), p in with_cavity.items() if ache)
k = sum(p for (cavity, ache, catch), p in with_cavity.items() if catch)
ak = sum(p for (cavity, ache, catch), p in with_cavity.items() if ache and catch)
print(f"given a cavity: P(ache and catch) = {ak:.3f}   P(ache) x P(catch) = {a * k:.3f}")

# %%
# Why not keep a joint table for everything? It doubles with every yes/no fact.
for n in [3, 10, 30, 100]:
    print(f"{n:>3} yes/no facts -> {2 ** n:,} rows")

# %%
# Try: make the disease rarer (p_cavity = 0.05). First guess what happens to
# P(cavity | toothache), then run the cells again and compare.
