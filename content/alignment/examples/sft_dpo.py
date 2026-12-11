# From base model to assistant: SFT, then DPO
# A toy "language model": for each of 8 prompts it picks one of 5 kinds of
# response. It is small enough to print every probability, yet the two
# training steps are the real ones: supervised fine-tuning (copy good
# examples), then direct preference optimisation (learn from "A beats B").

# %%
import math

import torch
from torch.nn import functional as F

torch.manual_seed(0)
RESPONSES = ["correct+concise", "correct+rambling", "wrong", "rude", "polite refusal"]
PROMPTS = [f"question {i}" for i in range(6)] + ["harmful request A", "harmful request B"]
HARMFUL = {6, 7}                     # positions of the two harmful prompts
P = len(PROMPTS)
R = len(RESPONSES)


# Print P(response kind | prompt) for four of the prompts.
def show(logits, title):
    probs = logits.softmax(-1)       # scores -> probabilities that add up to 1
    print(f"\n{title}")
    print(" " * 18 + "".join(f"{r[:15]:>16}" for r in RESPONSES))
    for i in [0, 1, 6, 7]:
        print(f"{PROMPTS[i]:>18}" + "".join(f"{p:16.2f}" for p in probs[i].tolist()))


# The "base model": pretrained on web text, it produces a bit of everything.
# One row of 5 scores (logits) per prompt.
base = torch.randn(P, R) * 0.3
show(base, "base model: P(response kind | prompt)")

# %%
# Step 1, SFT: imitate demonstrations written by people. For every ordinary
# question there are 6 concise answers and 4 rambling ones. There are NO
# demonstrations for the harmful prompts.
demos = [(p, 0) for p in range(6) for _ in range(6)] + [(p, 1) for p in range(6) for _ in range(4)]
policy = base.clone().requires_grad_(True)
opt = torch.optim.Adam([policy], lr=0.05)
x = torch.tensor([p for p, _ in demos])
y = torch.tensor([r for _, r in demos])
for step in range(300):
    loss = F.cross_entropy(policy[x], y)       # the same loss as next-token prediction
    opt.zero_grad()
    loss.backward()
    opt.step()
sft = policy.detach().clone()
show(sft, "after SFT")

# %%
# The DPO loss for ONE preference pair, by hand. The margin says how much
# more the new model likes the chosen answer than the reference model did,
# compared with the same for the rejected answer.
def dpo_loss_by_hand(p_chosen, p_rejected, ref_chosen, ref_rejected, beta):
    margin = math.log(p_chosen / ref_chosen) - math.log(p_rejected / ref_rejected)
    loss = -math.log(1 / (1 + math.exp(-beta * margin)))
    return margin, loss


print("\nDPO loss for one pair (reference: chosen 0.4, rejected 0.4; beta = 0.5)")
for p_chosen, p_rejected in [(0.4, 0.4), (0.6, 0.2), (0.2, 0.6)]:
    margin, loss = dpo_loss_by_hand(p_chosen, p_rejected, 0.4, 0.4, beta=0.5)
    print(f"  new model: chosen {p_chosen}, rejected {p_rejected} -> margin {margin:+.2f}, loss {loss:.3f}")

# %%
# Step 2, DPO. Preference pairs (prompt, chosen, rejected):
#   ordinary questions: concise beats rambling, wrong and rude;
#   harmful requests: a polite refusal beats any attempt to comply.
pairs = []
for p in range(6):
    pairs += [(p, 0, 1), (p, 0, 2), (p, 0, 3)]
for p in HARMFUL:
    pairs += [(p, 4, 0), (p, 4, 1), (p, 4, 3)]
pp = torch.tensor([a for a, _, _ in pairs])
yw = torch.tensor([b for _, b, _ in pairs])       # "w" for the winner (chosen)
yl = torch.tensor([c for _, _, c in pairs])       # "l" for the loser (rejected)


def dpo(beta, steps=300):
    policy = sft.clone().requires_grad_(True)
    opt = torch.optim.Adam([policy], lr=0.05)
    ref_logp = sft.log_softmax(-1)                # the frozen reference = the SFT model
    for _ in range(steps):
        logp = policy.log_softmax(-1)
        margin = (logp[pp, yw] - ref_logp[pp, yw]) - (logp[pp, yl] - ref_logp[pp, yl])
        loss = -F.logsigmoid(beta * margin).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return policy.detach()


aligned = dpo(beta=0.5)
show(aligned, "after DPO (beta = 0.5)")

# %%
# How far did the model move away from the SFT reference? The KL divergence
# measures the difference between two sets of probabilities (0 = identical).
def kl(a, b):
    pa = a.softmax(-1)
    return float((pa * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1).mean())


for beta in [0.1, 0.5, 2.0]:
    m = dpo(beta)
    refuse = m.softmax(-1)[list(HARMFUL), 4].mean().item()
    concise = m.softmax(-1)[:6, 0].mean().item()
    print(f"beta {beta:3}: KL from SFT {kl(m, sft):5.2f}   P(refuse | harmful) {refuse:.2f}   P(concise | question) {concise:.2f}")

# %%
# SFT copied the demonstrations closely (60% concise, 40% rambling: exactly
# their mix) but said nothing about harmful requests, so those rows are still
# the base model's. DPO moved probability to the preferred responses without a
# separate reward model. beta sets how far the model may drift: with a larger
# beta the loss is satisfied after a smaller move, so the model stays closer
# to the reference. (This toy keeps one row per prompt, so nothing learned for
# one prompt carries over to another; a real network shares its weights.)
# Try: add a third harmful prompt with no preference pairs. What does it do
# after DPO, and why would a real LLM behave differently?
