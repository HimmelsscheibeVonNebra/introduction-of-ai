# A STRIPS action by hand
# A state is the set of facts that are true. An action has preconditions (facts
# that must hold before), a delete list (facts it makes false) and an add list
# (facts it makes true). There is no search here: we check and apply the actions
# of a plan ourselves, one at a time, and watch the set of facts change.

# %%
# The start state: block C sits on block A, and block B sits on the table.
# A set is a collection of items with no order and no repeats; here each item is
# one fact written as a piece of text.
start = {"on(C,A)", "ontable(A)", "ontable(B)", "clear(C)", "clear(B)"}
goal = {"on(A,B)", "on(B,C)"}          # we want A on B, and B on C
print("start:", sorted(start))
print("goal: ", sorted(goal))

# %%
# An action is written as (name, preconditions, add list, delete list).
# "unstack(C,A)": lift C off A and put it on the table.
unstack_C_A = ("unstack(C,A)",
               {"clear(C)", "on(C,A)"},        # needs: nothing on C, and C on A
               {"ontable(C)", "clear(A)"},     # makes true: C on the table, A free
               {"on(C,A)"})                    # makes false: C is no longer on A
# "stack(B,C)": move B from the table onto C.
stack_B_C = ("stack(B,C)",
             {"clear(B)", "clear(C)", "ontable(B)"},
             {"on(B,C)"},
             {"clear(C)", "ontable(B)"})
# "stack(A,B)": move A from the table onto B.
stack_A_B = ("stack(A,B)",
             {"clear(A)", "clear(B)", "ontable(A)"},
             {"on(A,B)"},
             {"clear(B)", "ontable(A)"})

# %%
# Two small helpers. "pre <= state" asks: is every precondition a member of the state?
def applicable(state, action):
    name, pre, add, delete = action
    return pre <= state


# Applying an action: first remove the delete list, then add the add list.
# Everything not mentioned stays exactly as it was (no need to list it).
def apply_action(state, action):
    name, pre, add, delete = action
    return (state - delete) | add


# %%
# Try the first action by hand: check each precondition one by one.
name, pre, add, delete = unstack_C_A
for fact in sorted(pre):
    print(f"precondition {fact}: {fact in start}")
after = apply_action(start, unstack_C_A)
print("after unstack(C,A):", sorted(after))

# %%
# Run the whole plan, checking the preconditions of every step.
state = start
for step in [unstack_C_A, stack_B_C, stack_A_B]:
    print(f"{step[0]}: preconditions hold = {applicable(state, step)}")
    state = apply_action(state, step)
    print("   facts now:", sorted(state))
print("goal reached:", goal <= state)

# %%
# What if we try the last action first? Subtracting sets shows which
# preconditions are missing.
name, pre, add, delete = stack_A_B
print("stack(A,B) at the start: applicable =", applicable(start, stack_A_B))
print("   missing preconditions:", sorted(pre - start))

# %%
# Try: invent the action "unstack(B,C)" (lift B off C onto the table) with its
# preconditions, add list and delete list, then undo the middle step of the plan.
# Which facts must the delete list contain so that the state really goes back?
