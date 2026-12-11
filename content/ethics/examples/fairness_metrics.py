# Measuring fairness in a hiring model
# First we measure three kinds of fairness by hand on 20 applicants. Then we
# build a larger made-up hiring dataset with a bias in it, train a screening
# model, measure the same three things, and see what happens when we try to
# make the groups equal. (Synthetic data: no real people or groups.)

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Warm-up by hand: 10 applicants in group A and 10 in group B.
# Each applicant is a pair (selected by the model?, truly qualified?), 1 = yes, 0 = no.
group_a = [(1, 1), (1, 1), (1, 1), (1, 0), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0), (0, 0)]
group_b = [(1, 1), (1, 0), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]

for name, people in [("A", group_a), ("B", group_b)]:
    n_people = len(people)
    n_selected = sum(s for s, q in people)
    n_qualified = sum(q for s, q in people)
    n_both = sum(s * q for s, q in people)       # selected AND qualified
    print(f"group {name}: selection {n_selected}/{n_people} = {n_selected / n_people:.2f}, "
          f"opportunity {n_both}/{n_qualified} = {n_both / n_qualified:.2f}, "
          f"precision {n_both}/{n_selected} = {n_both / n_selected:.2f}")
    # The same share of people, computed two ways (this is why the rulers clash):
    print(f"   selected-and-qualified share {n_both / n_people:.2f} = "
          f"selection {n_selected / n_people:.2f} x precision {n_both / n_selected:.2f} = "
          f"base rate {n_qualified / n_people:.2f} x opportunity {n_both / n_qualified:.2f}")

# %%
# A larger made-up dataset: 20,000 applicants from groups A (0) and B (1).
rng = np.random.default_rng(0)
n = 20000
group = rng.integers(0, 2, n)                                    # 0 = A, 1 = B
# skill is what we would like to hire on; B had fewer chances to build it
skill = rng.normal(-0.4 * group, 1, n)
experience = np.clip(rng.normal(5 + skill, 2, n), 0, None)       # years of experience
test_score = skill + rng.normal(0, 0.8, n) - 0.3 * group         # a test slightly unfair to B
# postcode area: B applicants mostly live in area 1, A applicants mostly in area 0
postcode = (rng.random(n) < np.where(group == 1, 0.85, 0.15)).astype(int)
qualified = (skill + rng.normal(0, 0.5, n) > 0.3).astype(int)    # "would truly do well"
# past hiring decisions: qualified people were hired, but B less often (90% vs 55%)
hired = ((qualified == 1) & (rng.random(n) < np.where(group == 1, 0.55, 0.9))).astype(int)

print(f"historical hire rate: A {hired[group == 0].mean():.2f}, B {hired[group == 1].mean():.2f}")
print(f"truly qualified:      A {qualified[group == 0].mean():.2f}, B {qualified[group == 1].mean():.2f}")
print(f"postcode agrees with group for {np.mean(postcode == group):.0%} of applicants")

# Columns the model may use, and a 60/40 split into training and test applicants.
X_full = np.column_stack([experience, test_score, postcode, group])
idx_tr, idx_te = train_test_split(np.arange(n), test_size=0.4, random_state=0)
g = group[idx_te]
q = qualified[idx_te]

# %%
# The three rulers, per group, for a set of decisions (sel = 1 means selected).
# We measure against "qualified" -- something a real company would not know.
def rulers(sel):
    result = []
    for k in (0, 1):
        sel_k, q_k = sel[g == k], q[g == k]
        selection = sel_k.mean()                 # selected / everyone in the group
        opportunity = sel_k[q_k == 1].mean()     # selected / qualified
        precision = q_k[sel_k == 1].mean()       # qualified / selected
        result.append([selection, opportunity, precision])
    return result


def show(label, sel):
    a, b = rulers(sel)
    accuracy = (sel == q).mean()
    print(f"{label:33s} {a[0]:.2f} {b[0]:.2f}   {a[1]:.2f} {b[1]:.2f}   {a[2]:.2f} {b[2]:.2f}   {accuracy:.3f}")


def fit(X):
    # learn from past decisions ("hired"), then score the test applicants (0 to 1)
    model = LogisticRegression(max_iter=1000).fit(X[idx_tr], hired[idx_tr])
    return model.predict_proba(X[idx_te])[:, 1]


# %%
# Train three models. Dropping the group column does not remove the bias:
# the postcode carries much of the same information.
print(f"{'':33s} selection   opportunity precision   accuracy")
print(f"{'':33s} A    B      A    B      A    B")
p_full = fit(X_full)
show("with group attribute", (p_full >= 0.5).astype(int))
p_blind = fit(X_full[:, :3])                     # columns 0-2: no group
show("group attribute dropped", (p_blind >= 0.5).astype(int))
p_noproxy = fit(X_full[:, :2])                   # columns 0-1: no group, no postcode
show("group and postcode dropped", (p_noproxy >= 0.5).astype(int))

# %%
# Fix one ruler by giving each group its own threshold (cut-off score).
thresholds = np.linspace(0.01, 0.99, 99)         # 0.01, 0.02, ..., 0.99


def pick_threshold(scores, gap):
    # try every threshold; keep the one whose gap from the target is smallest
    gaps = [abs(gap(scores >= t)) for t in thresholds]
    return thresholds[int(np.argmin(gaps))]


plain = (p_blind >= 0.5).astype(int)
target_selection = plain.mean()                  # overall selection rate of the plain model
target_opportunity = plain[q == 1].mean()        # overall opportunity of the plain model
sel_parity = np.zeros(len(g), dtype=int)
sel_opportunity = np.zeros(len(g), dtype=int)
for k in (0, 1):
    scores, q_k = p_blind[g == k], q[g == k]
    t1 = pick_threshold(scores, lambda s: s.mean() - target_selection)
    t2 = pick_threshold(scores, lambda s: s[q_k == 1].mean() - target_opportunity)
    sel_parity[g == k] = scores >= t1
    sel_opportunity[g == k] = scores >= t2
    print(f"group {'AB'[k]}: threshold {t1:.2f} for equal selection, {t2:.2f} for equal opportunity")
print()
show("plain model (threshold 0.50)", plain)
show("thresholds for equal selection", sel_parity)
show("thresholds for equal opportunity", sel_opportunity)

# %%
# Draw the three rulers for A and B under each policy.
policies = [("plain model", plain), ("equal selection", sel_parity), ("equal opportunity", sel_opportunity)]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
x = np.arange(3)
for ax, (title, sel) in zip(axes, policies):
    a, b = rulers(sel)
    ax.bar(x - 0.2, a, 0.4, label="group A", color="tab:blue")
    ax.bar(x + 0.2, b, 0.4, label="group B", color="tab:orange")
    for i in range(3):
        ax.text(i - 0.2, a[i] + 0.02, f"{a[i]:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, b[i] + 0.02, f"{b[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["selection", "opportunity", "precision"])
    ax.set_ylim(0, 1)
    ax.set_title(title)
axes[0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("fairness.png", dpi=100)  # script-only

# %%
# Try: train on "qualified" instead of "hired" (change hired[idx_tr] in fit).
# How much of each gap disappears? What does that say about where the bias came from?
