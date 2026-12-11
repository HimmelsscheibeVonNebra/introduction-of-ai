# 기본 모델에서 도우미로: SFT, 그다음 DPO
# 장난감 "언어 모델": 프롬프트 8개 각각에 대해 응답 종류 5가지 중 하나를 고릅니다.
# 모든 확률을 출력할 수 있을 만큼 작지만, 두 학습 단계는 진짜와 같습니다.
# 지도 파인튜닝(좋은 예시 따라 하기), 그리고 직접 선호 최적화
# ("A가 B보다 낫다"에서 배우기)입니다.

# %%
import math

import torch
from torch.nn import functional as F

torch.manual_seed(0)
RESPONSES = ["correct+concise", "correct+rambling", "wrong", "rude", "polite refusal"]
PROMPTS = [f"question {i}" for i in range(6)] + ["harmful request A", "harmful request B"]
HARMFUL = {6, 7}                     # 해로운 프롬프트 두 개의 위치
P = len(PROMPTS)
R = len(RESPONSES)


# 프롬프트 네 개에 대해 P(응답 종류 | 프롬프트)를 출력합니다.
def show(logits, title):
    probs = logits.softmax(-1)       # 점수 -> 합이 1인 확률
    print(f"\n{title}")
    print(" " * 18 + "".join(f"{r[:15]:>16}" for r in RESPONSES))
    for i in [0, 1, 6, 7]:
        print(f"{PROMPTS[i]:>18}" + "".join(f"{p:16.2f}" for p in probs[i].tolist()))


# "기본 모델": 웹 텍스트로 사전학습되어 무엇이든 조금씩 내놓습니다.
# 프롬프트마다 점수(로짓) 5개짜리 행이 하나 있습니다.
base = torch.randn(P, R) * 0.3
show(base, "base model: P(response kind | prompt)")

# %%
# 1단계, SFT: 사람이 쓴 시연을 따라 합니다. 평범한 질문마다 간결한 답 6개와
# 장황한 답 4개가 있습니다. 해로운 프롬프트에 대한 시연은 하나도
# 없습니다.
demos = [(p, 0) for p in range(6) for _ in range(6)] + [(p, 1) for p in range(6) for _ in range(4)]
policy = base.clone().requires_grad_(True)
opt = torch.optim.Adam([policy], lr=0.05)
x = torch.tensor([p for p, _ in demos])
y = torch.tensor([r for _, r in demos])
for step in range(300):
    loss = F.cross_entropy(policy[x], y)       # 다음 토큰 예측과 같은 손실
    opt.zero_grad()
    loss.backward()
    opt.step()
sft = policy.detach().clone()
show(sft, "after SFT")

# %%
# 선호 쌍 "하나"에 대한 DPO 손실을 손으로 계산합니다. 마진은 새 모델이 선택된 답을
# 참조 모델보다 얼마나 더 좋아하는지를, 거절된 답에 대해 같은 값과
# 비교한 것입니다.
def dpo_loss_by_hand(p_chosen, p_rejected, ref_chosen, ref_rejected, beta):
    margin = math.log(p_chosen / ref_chosen) - math.log(p_rejected / ref_rejected)
    loss = -math.log(1 / (1 + math.exp(-beta * margin)))
    return margin, loss


print("\nDPO loss for one pair (reference: chosen 0.4, rejected 0.4; beta = 0.5)")
for p_chosen, p_rejected in [(0.4, 0.4), (0.6, 0.2), (0.2, 0.6)]:
    margin, loss = dpo_loss_by_hand(p_chosen, p_rejected, 0.4, 0.4, beta=0.5)
    print(f"  new model: chosen {p_chosen}, rejected {p_rejected} -> margin {margin:+.2f}, loss {loss:.3f}")

# %%
# 2단계, DPO. 선호 쌍 (프롬프트, 선택된 답, 거절된 답):
#   평범한 질문: 간결한 답이 장황한 답, 틀린 답, 무례한 답보다 낫다;
#   해로운 요청: 공손한 거절이 요청을 따르려는 어떤 시도보다 낫다.
pairs = []
for p in range(6):
    pairs += [(p, 0, 1), (p, 0, 2), (p, 0, 3)]
for p in HARMFUL:
    pairs += [(p, 4, 0), (p, 4, 1), (p, 4, 3)]
pp = torch.tensor([a for a, _, _ in pairs])
yw = torch.tensor([b for _, b, _ in pairs])       # "w"는 이긴 쪽(선택된 답)
yl = torch.tensor([c for _, _, c in pairs])       # "l"은 진 쪽(거절된 답)


def dpo(beta, steps=300):
    policy = sft.clone().requires_grad_(True)
    opt = torch.optim.Adam([policy], lr=0.05)
    ref_logp = sft.log_softmax(-1)                # 고정된 참조 모델 = SFT 모델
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
# 모델이 SFT 참조 모델에서 얼마나 멀리 움직였을까? KL 발산은 두 확률 묶음이
# 얼마나 다른지를 잽니다(0 = 똑같음).
def kl(a, b):
    pa = a.softmax(-1)
    return float((pa * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1).mean())


for beta in [0.1, 0.5, 2.0]:
    m = dpo(beta)
    refuse = m.softmax(-1)[list(HARMFUL), 4].mean().item()
    concise = m.softmax(-1)[:6, 0].mean().item()
    print(f"beta {beta:3}: KL from SFT {kl(m, sft):5.2f}   P(refuse | harmful) {refuse:.2f}   P(concise | question) {concise:.2f}")

# %%
# SFT는 시연을 아주 가깝게 따라 했지만(간결 60%, 장황 40%: 시연의 비율 그대로),
# 해로운 요청에 대해서는 아무것도 배우지 않아서 그 행들은 여전히 기본 모델의
# 것입니다. DPO는 별도의 보상 모델 없이 확률을 선호되는 응답 쪽으로 옮겼습니다.
# beta는 모델이 얼마나 멀리 움직일 수 있는지를 정합니다. beta가 클수록 더 조금
# 움직인 뒤에 손실이 만족하므로, 모델이 참조 모델 가까이에 머뭅니다.
# (이 장난감은 프롬프트마다 행을 하나씩 따로 두므로, 한 프롬프트에서 배운 것이
# 다른 프롬프트로 옮겨 가지 않습니다. 실제 신경망은 가중치를 공유합니다.)
# 해 보기: 선호 쌍이 없는 세 번째 해로운 프롬프트를 추가해 보세요. DPO 뒤에 그
# 프롬프트에서는 어떻게 행동하고, 실제 LLM은 왜 다르게 행동할까요?
