# Bayes' rule: how worrying is a positive test?
# A test for a rare disease is fairly accurate, yet most positive results are
# false alarms. We count people by hand, apply Bayes' rule, and check with a
# simulation of one million people.

# %%
import numpy as np

rng = np.random.default_rng(seed=7)

# %%
# The facts: 1 person in 100 is sick. The test says "positive" for 95 of every
# 100 sick people and, wrongly, for 5 of every 100 healthy people.
p_sick = 0.01
p_pos_given_sick = 0.95
p_pos_given_healthy = 0.05

# %%
# Count by hand: imagine 10,000 people.
people = 10_000
sick = people * p_sick
healthy = people - sick
true_positives = sick * p_pos_given_sick
false_positives = healthy * p_pos_given_healthy
print(f"sick people:    {sick:.0f}   of whom test positive: {true_positives:.0f}")
print(f"healthy people: {healthy:.0f}   of whom test positive: {false_positives:.0f}")
print(f"all positives:  {true_positives + false_positives:.0f}")
print(f"share of positives who are really sick: {true_positives / (true_positives + false_positives):.3f}")

# %%
# Bayes' rule says the same thing with probabilities:
# P(sick | positive) = P(positive | sick) * P(sick) / P(positive)
# where P(positive) adds up both ways of testing positive.
p_pos = p_pos_given_sick * p_sick + p_pos_given_healthy * (1 - p_sick)
posterior = p_pos_given_sick * p_sick / p_pos
print(f"P(positive) = {p_pos:.4f}")
print(f"P(sick | positive) = {posterior:.3f}")

# %%
# Check by simulation: make one million people, decide who is sick, then give
# each one a test result with the right chance of "positive".
n = 1_000_000
is_sick = rng.random(n) < p_sick
chance_of_positive = np.where(is_sick, p_pos_given_sick, p_pos_given_healthy)
positive = rng.random(n) < chance_of_positive
print("people who tested positive:", positive.sum())
print(f"of those, share who are sick: {is_sick[positive].mean():.3f}")

# %%
# The answer depends strongly on how common the disease is (the base rate).
# Same test, different base rates:
for base_rate in [0.001, 0.01, 0.10, 0.50]:
    pos = p_pos_given_sick * base_rate + p_pos_given_healthy * (1 - base_rate)
    print(f"base rate {base_rate:5.3f}: P(sick | positive) = {p_pos_given_sick * base_rate / pos:.3f}")

# %%
# Try: add a second, independent positive test: after the first positive, the
# new "base rate" is 0.161. What is P(sick | positive twice)? Predict first.
