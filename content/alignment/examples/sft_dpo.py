# From base model to assistant: SFT, then DPO
# A toy "language model" that, for each of 8 prompts, chooses one of 5
# kinds of response. That is small enough to print every probability, yet the
# training steps are the real ones:
#   1. supervised fine-tuning (SFT): imitate demonstrations;
#   2. direct preference optimisation (DPO): learn from "A is better than B"
#      pairs, staying close to the SFT model (the reference).

# %%
import torch
from torch.nn import functional as F

torch.manual_seed(0)
RESPONSES = ["correct+concise", "correct+rambling", "wrong", "rude", "polite refusal"]
PROMPTS = [f"question {i}" for i in range(6)] + ["harmful request A", "harmful request B"]
HARMFUL = {6, 7}
P, R = len(PROMPTS), len(RESPONSES)


def show(logits, title):
    probs = logits.softmax(-1)
    print(f"\n{title}")
    print(" " * 18 + "".join(f"{r[:15]:>16}" for r in RESPONSES))
    for i in [0, 1, 6, 7]:
        print(f"{PROMPTS[i]:>18}" + "".join(f"{p:16.2f}" for p in probs[i].tolist()))


# The "base model": pretrained on web text, it produces a bit of everything.
base = torch.randn(P, R) * 0.3
show(base, "base model: P(response kind | prompt)")

# %%
# 1. SFT on demonstrations written by people: mostly correct answers, some
#    rambling. Note: there are NO demonstrations for the harmful prompts.
demos = [(p, 0) for p in range(6) for _ in range(6)] + [(p, 1) for p in range(6) for _ in range(4)]
policy = base.clone().requires_grad_(True)
opt = torch.optim.Adam([policy], lr=0.05)
x = torch.tensor([p for p, _ in demos]); y = torch.tensor([r for _, r in demos])
for step in range(300):
    loss = F.cross_entropy(policy[x], y)          # next-token loss on the demonstrations
    opt.zero_grad(); loss.backward(); opt.step()
sft = policy.detach().clone()
show(sft, "after SFT")

# %%
# 2. DPO. Preference pairs (chosen, rejected):
#    ordinary questions: concise beats rambling, correct beats wrong and rude;
#    harmful requests: a polite refusal beats any attempt to comply.
pairs = []
for p in range(6):
    pairs += [(p, 0, 1), (p, 0, 2), (p, 0, 3)]
for p in HARMFUL:
    pairs += [(p, 4, 0), (p, 4, 1), (p, 4, 3)]
pp = torch.tensor([a for a, _, _ in pairs])
yw = torch.tensor([b for _, b, _ in pairs])
yl = torch.tensor([c for _, _, c in pairs])


def dpo(beta, steps=300):
    policy = sft.clone().requires_grad_(True)
    opt = torch.optim.Adam([policy], lr=0.05)
    ref_logp = sft.log_softmax(-1)                # frozen reference = the SFT model
    for _ in range(steps):
        logp = policy.log_softmax(-1)
        margin = (logp[pp, yw] - ref_logp[pp, yw]) - (logp[pp, yl] - ref_logp[pp, yl])
        loss = -F.logsigmoid(beta * margin).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return policy.detach()


aligned = dpo(beta=0.5)
show(aligned, "after DPO (beta = 0.5)")

# %%
# How far did each model move from the SFT reference? (KL divergence, averaged over prompts)
def kl(a, b):
    pa = a.softmax(-1)
    return float((pa * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1).mean())


for beta in [0.1, 0.5, 2.0]:
    m = dpo(beta)
    refuse = m.softmax(-1)[list(HARMFUL), 4].mean().item()
    concise = m.softmax(-1)[:6, 0].mean().item()
    print(f"beta {beta:3}: KL from SFT {kl(m, sft):5.2f}   P(refuse | harmful) {refuse:.2f}   P(concise | question) {concise:.2f}")

# %%
# SFT copied the demonstrations closely (60% concise, 40% rambling, exactly
# their mix) but had nothing to say about harmful requests, so those rows are
# still the base model's. DPO moved probability to the preferred responses
# without training a separate reward model: the log-ratio against the
# reference IS the implicit reward. beta sets how far the policy may drift:
# with a larger beta the loss saturates after a smaller move, so the model
# stays closer to the reference (smaller KL) and shifts its preferences less.
# (This toy stores one row per prompt, so nothing learned for one prompt
# transfers to another; in a real network, shared weights let it generalise.)
# Try: add a third harmful prompt with no preference pairs. What does it do
# after DPO, and why would a real LLM behave differently?
