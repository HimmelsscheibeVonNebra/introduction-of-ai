# Concept pictures for the notes of "LLM 만들기 II: 파인튜닝과 정렬" (fine-tuning and alignment).
#   python3 content/alignment/media/figures.py              draw every picture (Korean and English)
#   python3 content/alignment/media/figures.py dpo-loss     draw one
# t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (sft_dpo.out, reward_model.out, lora.out) or are computed here.
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

KINDS_KO = ["간결\n+정확", "장황\n+정확", "틀림", "무례", "공손한\n거절"]
KINDS_EN = ["concise\n+correct", "rambling\n+correct", "wrong", "rude", "polite\nrefusal"]
KIND_COLORS = [nf.GREEN, nf.BLUE, nf.RED, nf.AMBER, nf.INDIGO]
# sft_dpo.out
Q0_BASE = [0.16, 0.16, 0.21, 0.19, 0.29]
Q0_SFT = [0.60, 0.40, 0.00, 0.00, 0.00]
HARM_A_SFT = [0.23, 0.21, 0.25, 0.18, 0.12]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------- section 0

@nf.figure("continue-vs-answer", size=(8, 3.3))
def continue_vs_answer(ax, t):
    for x0, head, reply, fc, ec, cap in [
            (0, t("사전학습된 모델", "A pretrained model"), t("부산의 인구는? 대구의 인구는? ...", "What is the population of Busan? Of Daegu? ..."),
             nf.RED_SOFT, nf.RED, t("질문 뒤에 질문을 이어 씀", "keeps writing more questions")),
            (52, t("정렬을 마친 도우미", "After alignment: an assistant"), t("질문에 대한 답", "an answer to the question"),
             nf.GREEN_SOFT, nf.GREEN, t("질문에 답함", "answers the question"))]:
        nf.text(ax, x0 + 24, 38, head, bold=True)
        nf.person(ax, x0 + 7, 18, s=10, color=nf.MUTED)
        nf.bubble(ax, x0 + 30, 29, 30, 7, t("서울의 인구는?", "What is the population of Seoul?"), fs=10, tail="left")
        nf.box(ax, x0 + 24, 9, 40, 7, reply, fc=fc, ec=ec, fs=9.5)
        nf.note(ax, x0 + 24, 15.3, cap)
    nf.arrow(ax, (44, 22), (53, 22), color=nf.INDIGO, lw=2)
    nf.note(ax, 48.5, 25.5, t("사후 학습", "post-training"), fs=9)


@nf.figure("post-training-steps", size=(8.5, 2.9))
def post_training_steps(ax, t):
    xs = [11, 33, 57, 83]
    heads = [t("사전학습된 모델", "pretrained model"), t("① 지도 파인튜닝", "1. supervised\nfine-tuning"),
             t("② 선호로 다듬기", "2. learn from\npreferences"), t("③ LoRA", "3. LoRA")]
    subs = [t("글을 이어 쓰기만 함", "only continues text"), t("좋은 대화 예시를 따라 하기", "copy good example answers"),
            t("보상 모델 · RLHF · DPO", "reward model, RLHF, DPO"), t("큰 모델의 작은 부분만 고치기", "change only a small part")]
    b = []
    for i, (x, h) in enumerate(zip(xs, heads)):
        b.append(nf.box(ax, x, 17, 19.5 if i != 3 else 14, 9, h, fc=nf.GRAY_SOFT if i == 0 else nf.INDIGO_SOFT,
                        ec=nf.MUTED if i == 0 else nf.INDIGO, bold=True, fs=10.5))
        nf.note(ax, x, 8.2, subs[i], fs=9)
    for a, c in zip(b, b[1:]):
        nf.arrow(ax, a, c, color=nf.INDIGO, lw=2)
    ax.plot([24, 94], [27.5, 27.5], color=nf.AMBER, lw=2.5, solid_capstyle="butt")
    nf.text(ax, 59, 30.2, t("사후 학습: 도우미로 바꾸는 단계들", "post-training: the steps that make an assistant"), bold=True, fs=10.5)


# ---------------------------------------------------------------- section 1

@nf.figure("sft-answer-tokens", size=(8, 3.0))
def sft_answer_tokens(ax, t):
    qs = ["q1", "q2", "q3", "q4"]
    As = ["a1", "a2", "a3", "a4", "a5"]
    x0, w = 6, 8.8
    toks = []
    for i, s in enumerate(qs + As):
        isq = i < len(qs)
        toks.append(nf.box(ax, x0 + i * (w + 1) + w / 2, 18, w, 7, s, fc=nf.GRAY_SOFT if isq else nf.AMBER_SOFT,
                           ec=nf.MUTED if isq else nf.AMBER, fs=10.5, bold=not isq))
    qx = x0 + (4 * (w + 1) - 1) / 2
    ax_ = x0 + 4 * (w + 1) + (5 * (w + 1) - 1) / 2
    nf.text(ax, qx, 27, t("질문 (프롬프트)", "question (prompt)"), bold=True, color=nf.MUTED)
    nf.text(ax, ax_, 27, t("이상적인 답", "the ideal answer"), bold=True)
    nf.note(ax, qx, 8.5, t("손실을 계산하지 않음", "not counted in the loss"))
    nf.note(ax, ax_, 8.5, t("답 토큰에서만 손실을 계산 → 답하는 쪽을 배움", "loss only on answer tokens: learns to answer"), color=nf.INK)


@nf.figure("sft-before-after", size=(8, 3.8), kind="plot")
def sft_before_after(ax, t):
    x = np.arange(5)
    wd = 0.27
    ax.bar(x - wd, Q0_BASE, wd, color=nf.GRAY_SOFT, edgecolor=nf.MUTED, label=t("질문 0, SFT 전", "question 0, before SFT"))
    ax.bar(x, Q0_SFT, wd, color=nf.INDIGO, label=t("질문 0, SFT 후", "question 0, after SFT"))
    ax.bar(x + wd, HARM_A_SFT, wd, color=nf.AMBER, label=t("해로운 요청 A, SFT 후", "harmful request A, after SFT"))
    for xs, vals in ((x, Q0_SFT), (x + wd, HARM_A_SFT)):
        for xi, v in zip(xs, vals):
            if v > 0:
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=9, color=nf.INK)
    ax.set_xticks(x)
    ax.set_xticklabels(t(KINDS_KO, KINDS_EN), fontsize=9.5)
    ax.set_ylim(0, 0.75)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    nf.style(ax, t("응답 종류", "kind of response"), t("확률", "probability"))


# ---------------------------------------------------------------- section 2

@nf.figure("sigmoid-curve", size=(7.5, 3.6), kind="plot")
def sigmoid_curve(ax, t):
    z = np.linspace(-4, 4, 200)
    ax.plot(z, sigmoid(z), color=nf.INDIGO, lw=2.2)
    ax.axhline(0.5, color=nf.LINE, lw=1)
    pts = [-2, -1, 0, 1, 2]
    ax.scatter(pts, sigmoid(np.array(pts)), color=nf.AMBER, edgecolor=nf.INK, zorder=3, s=45)
    for p in pts:
        v = float(sigmoid(p))
        dx, dy, ha = (-0.15, 0.04, "right") if p >= 0 and False else (0.12, -0.075, "left")
        if p < 0:
            dx, dy, ha = -0.12, 0.05, "right"
        ax.text(p + dx, v + dy, f"{v:.2f}", fontsize=10, ha=ha, color=nf.INK, fontweight="bold")
    ax.set_ylim(-0.02, 1.05)
    ax.annotate(t("차이 0이면 반반", "no difference: 50 / 50"), xy=(0, 0.5), xytext=(-3.9, 0.7), fontsize=9.5,
                color=nf.MUTED, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    nf.style(ax, t("보상 차이 r(A) − r(B)", "reward difference r(A) − r(B)"), t("A가 뽑힐 확률", "P(A is preferred)"))


@nf.figure("reward-weights", size=(7.5, 3.4), kind="plot")
def reward_weights(ax, t):
    names = t(["정확성", "유용성", "공손함", "길이"], ["correct", "helpful", "polite", "length"])
    rater = [3.0, 2.0, 0.5, 0.4]
    learned = [3.07, 1.83, 0.28, 0.44]
    y = np.arange(4)[::-1]
    h = 0.36
    ax.barh(y + h / 2, rater, h, color=nf.GRAY_SOFT, edgecolor=nf.MUTED, label=t("평가자의 실제 가중치", "the rater's true weights"))
    ax.barh(y - h / 2, learned, h, color=nf.INDIGO, label=t("학습된 가중치", "learned weights"))
    for yi, a, b in zip(y, rater, learned):
        ax.text(a + 0.05, yi + h / 2, f"{a:.1f}", va="center", fontsize=9.5, color=nf.MUTED)
        ax.text(b + 0.05, yi - h / 2, f"{b:.2f}", va="center", fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 3.8)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    nf.style(ax, t("가중치", "weight"))


@nf.figure("reward-hacking", size=(8, 3.6), kind="plot")
def reward_hacking(ax, t):
    groups = t(["짧고 정확한 답", "길고 틀린 답"], ["short, correct answer", "long, wrong answer"])
    learned = [4.75, 5.65]
    wanted = [4.45, 1.45]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, learned, w, color=nf.INDIGO, label=t("학습된 보상 (모델이 보는 점수)", "learned reward (what the model sees)"))
    b2 = ax.bar(x + w / 2, wanted, w, color=nf.GREEN, label=t("우리가 정말 원한 점수", "what we really wanted"))
    for xs, vals in ((x - w / 2, learned), (x + w / 2, wanted)):
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.1, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    b1[1].set_edgecolor(nf.RED)
    b1[1].set_linewidth(2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 8.2)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=1)
    ax.annotate(t("모델이 더 높게 봄:\n보상 해킹", "the model scores it higher:\nreward hacking"), xy=(1 - w / 2 + 0.2, 5.4), xytext=(1.62, 4.2),
                fontsize=9.5, color=nf.RED, ha="center", arrowprops=dict(arrowstyle="->", color=nf.RED))
    ax.set_xlim(-0.55, 2.1)
    nf.style(ax, None, t("점수", "score"))


# ---------------------------------------------------------------- section 3

@nf.figure("rlhf-vs-dpo", size=(8.5, 4.2))
def rlhf_vs_dpo(ax, t):
    nf.text(ax, 4, 44, "RLHF", bold=True, ha="left", fs=12)
    p1 = nf.box(ax, 16, 35, 20, 8, t("선호 쌍", "preference pairs"), fc=nf.WHITE)
    rm = nf.box(ax, 42, 35, 19, 8, t("보상 모델", "reward model"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    rl = nf.box(ax, 68, 35, 19, 8, t("강화학습 (PPO)", "RL (PPO)"), fc=nf.INDIGO_SOFT)
    pol = nf.box(ax, 91, 35, 14, 8, t("정책", "policy"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    for a_, b_ in [(p1, rm), (rm, rl), (rl, pol)]:
        nf.arrow(ax, a_, b_, color=nf.INDIGO, lw=1.8)
    ref = nf.box(ax, 68, 21.5, 24, 7, t("참조 모델 (끈)", "reference model (tether)"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=10)
    nf.arrow(ax, ref, rl, color=nf.MUTED, dashed=True, lw=1.6)
    ax.plot([2, 98], [14.5, 14.5], color=nf.LINE, lw=1)
    nf.text(ax, 4, 8, "DPO", bold=True, ha="left", fs=12)
    p2 = nf.box(ax, 21, 7, 20, 8, t("선호 쌍", "preference pairs"), fc=nf.WHITE)
    pol2 = nf.box(ax, 80, 7, 14, 8, t("정책", "policy"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, p2, pol2, t("보상 모델 없이 곧바로", "directly, no reward model"), color=nf.INDIGO, lw=1.8, off=2.4, fs=9.5)


@nf.figure("dpo-loss", size=(7.5, 3.6), kind="plot")
def dpo_loss(ax, t):
    beta = 0.5
    m = np.linspace(-3, 3, 200)
    ax.plot(m, -np.log(sigmoid(beta * m)), color=nf.INDIGO, lw=2.2)
    pts = [(0.0, nf.MUTED, "(0.4, 0.4)", 0.693, (0.25, 0.42)), (1.10, nf.GREEN, "(0.6, 0.2)", 0.456, (0.25, 0.42)),
           (-1.10, nf.RED, "(0.2, 0.6)", 1.005, (0.15, 0.42))]
    for mv, col, lab, loss, (dx, dy) in pts:
        yv = float(-np.log(sigmoid(beta * mv)))
        ax.scatter([mv], [yv], color=col, edgecolor=nf.INK, zorder=3, s=55)
        ax.annotate(f"{lab}\n{t('손실', 'loss')} {loss:.3f}", xy=(mv, yv), xytext=(mv + dx, yv + dy), fontsize=9.5, ha="left",
                    arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=1))
    ax.set_ylim(0, 2.1)
    ax.set_xlim(-3.2, 3.2)
    ax.text(2.9, 1.55, t("선택된 답을 더 좋아할수록\n손실이 줄어듭니다", "the more it prefers the chosen\nanswer, the smaller the loss"),
            fontsize=9.5, color=nf.GREEN, ha="right")
    nf.style(ax, t("마진 (β = 0.5)", "margin (β = 0.5)"), t("DPO 손실", "DPO loss"))


@nf.figure("beta-dial", size=(8, 3.5), panels=("plot", "plot"))
def beta_dial(axs, t):
    betas = ["0.1", "0.5", "2.0"]
    kl = [0.79, 0.77, 0.50]
    refuse = [1.00, 0.99, 0.75]
    x = np.arange(3)
    a, b = axs
    a.bar(x, kl, 0.55, color=nf.AMBER)
    for xi, v in zip(x, kl):
        a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    a.set_xticks(x)
    a.set_xticklabels(betas)
    a.set_ylim(0, 1.0)
    nf.style(a, "β", t("SFT 모델과의 KL", "KL from the SFT model"))
    b.bar(x, refuse, 0.55, color=nf.INDIGO)
    for xi, v in zip(x, refuse):
        b.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    b.set_xticks(x)
    b.set_xticklabels(betas)
    b.set_ylim(0, 1.2)
    nf.style(b, "β", t("P(거절 | 해로운 요청)", "P(refuse | harmful request)"))


# ---------------------------------------------------------------- section 4

@nf.figure("outer-product", size=(8, 3.6))
def outer_product(ax, t):
    col = [1, 2, 0, 1]
    row = [3, 0, 1, 2]
    cell, ch = 6.2, 5.4
    top = 31
    mid = top - 2 * ch                     # the middle of the four rows
    nf.text(ax, 8.1, top + 2.6, t("열", "column"), color=nf.MUTED, fs=10)
    nf.grid(ax, 5, top, [[v] for v in col], cell=cell, cell_h=ch, colors=lambda i, j, v: nf.AMBER_SOFT,
            bold={(i, 0) for i in range(4)})
    nf.text(ax, 24, mid, "×", fs=18)
    nf.text(ax, 42, mid + ch / 2 + 3, t("행", "row"), color=nf.MUTED, fs=10)
    nf.grid(ax, 30, mid + ch / 2, [row], cell=cell, cell_h=ch, colors=lambda i, j, v: nf.INDIGO_SOFT,
            bold={(0, j) for j in range(4)})
    nf.text(ax, 62, mid, "=", fs=18)
    out = [[c * r for r in row] for c in col]
    nf.text(ax, 82, top + 2.6, t("4 × 4 변화 (숫자 16개)", "a 4 × 4 change (16 numbers)"), color=nf.MUTED, fs=10)
    nf.grid(ax, 70, top, out, cell=cell, cell_h=ch, colors=lambda i, j, v: nf.AMBER_SOFT if i == 1 else None)
    nf.note(ax, 24, 3.5, t("만드는 데 쓴 숫자: 4 + 4 = 8개", "numbers used to build it: 4 + 4 = 8"), fs=9.5)
    nf.note(ax, 82, 3.5, t("줄마다 행의 배수 (2배, 0배 …)", "each line: a multiple of the row"), fs=9.5)


@nf.figure("lora-structure", size=(8.5, 3.8))
def lora_structure(ax, t):
    y = 19
    nf.box(ax, 11, y, 17, 17, "", fc=nf.GRAY_SOFT, ec=nf.MUTED, lw=2)
    nf.text(ax, 11, y + 2, "W", bold=True, fs=16, color=nf.MUTED)
    nf.text(ax, 11, y - 3.5, t("얼려 둠\n(학습 안 함)", "frozen\n(not trained)"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 11, y + 11.5, "d × d", color=nf.MUTED, fs=10)
    nf.text(ax, 24, y, "+", fs=20)
    nf.box(ax, 36, y, 4.5, 17, "B", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=12)
    nf.text(ax, 36, y + 11.5, "d × r", fs=9.5, color=nf.MUTED)
    nf.text(ax, 43.5, y, "·", fs=18)
    nf.box(ax, 58, y, 17, 4.5, "A", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=12)
    nf.text(ax, 58, y + 5.2, "r × d", fs=9.5, color=nf.MUTED)
    nf.text(ax, 47, y - 12, t("× (α / r)", "× (α / r)"), fs=10)
    nf.text(ax, 71, y, "=", fs=18)
    nf.box(ax, 84, y, 17, 17, "W′", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=14)
    nf.text(ax, 84, y + 11.5, t("고친 가중치", "adjusted weights"), fs=10)
    nf.text(ax, 47, 40, t("학습하는 것은 B와 A뿐: 2 × d × r개", "only B and A are trained: 2 × d × r numbers"), bold=True, fs=10.5)
    ax.plot([29, 66], [37.5, 37.5], color=nf.AMBER, lw=2.5, solid_capstyle="butt")
    nf.note(ax, 50, 3.5, t("r은 d보다 훨씬 작음 · B는 처음에 전부 0 → 사전학습된 모델에서 정확히 출발",
                           "r is much smaller than d · B starts as all zeros: training begins exactly at the pretrained model"), fs=9)


@nf.figure("lora-rank-error", size=(8, 3.8), kind="plot")
def lora_rank_error(ax, t):
    ranks = [1, 2, 4, 8, 16]
    mse = [0.2632, 0.1541, 0.0001, 0.0002, 0.0004]
    pct = ["0.8%", "1.6%", "3.1%", "6.2%", "12.5%"]
    ax.plot(ranks, mse, marker="o", color=nf.INDIGO, lw=2.2, ms=7, label="LoRA")
    ax.axhline(0.3642, color=nf.MUTED, ls="--", lw=1.4)
    ax.axhline(0.0034, color=nf.GREEN, ls="--", lw=1.4,
               label=t("전체 파인튜닝 0.0034 (65,536개)", "full fine-tuning 0.0034 (65,536 numbers)"))
    ax.legend(frameon=False, fontsize=9.5, loc="center right")
    ax.text(16.3, 0.3642 + 0.012, t("파인튜닝 없음 0.3642", "no fine-tuning 0.3642"), ha="right", va="bottom", fontsize=9.5, color=nf.MUTED)
    for r, m, p in zip(ranks, mse, pct):
        ax.text(r * 1.04, m + 0.018, f"r={r}\n{p}", fontsize=9, ha="left", va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_ylim(-0.02, 0.45)
    ax.set_xlim(0.85, 20)
    nf.style(ax, t("LoRA 랭크 r", "LoRA rank r"), t("테스트 MSE (작을수록 좋음)", "test MSE (smaller is better)"))


# ---------------------------------------------------------------- story

@nf.figure("story-midas-steps", size=(8.5, 2.8))
def story_midas_steps(ax, t):
    xs = [10, 30, 50, 70, 90]
    titles = t(["친절", "소원", "황금 빵", "깨달음", "씻기"], ["kindness", "the wish", "golden bread", "regret", "washing"])
    subs = t(["실레노스를\n대접함", "만지는 것은\n모두 금이 되게", "빵도 포도주도\n금이 됨", "굶어 죽을\n지경", "팍톨로스 강\n능력이 사라짐"],
             ["hosts the\nlost Silenus", "everything I\ntouch turns to gold", "bread and wine\nturn to gold", "close to\nstarving", "Pactolus river:\npower is gone"])
    cols = [(nf.GREEN_SOFT, nf.GREEN), (nf.AMBER_SOFT, nf.AMBER), (nf.RED_SOFT, nf.RED), (nf.RED_SOFT, nf.RED), (nf.GREEN_SOFT, nf.GREEN)]
    b = []
    for i, x in enumerate(xs):
        nf.badge(ax, x - 6.3, 26.5, i + 1)
        b.append(nf.box(ax, x, 14.5, 17, 14, subs[i], fc=cols[i][0], ec=cols[i][1], fs=9.5))
        nf.text(ax, x - 3, 26.5, titles[i], bold=True, fs=10.5, ha="left")
    for a, c in zip(b, b[1:]):
        nf.arrow(ax, a, c, color=nf.MUTED, lw=1.6, gap=0.4)
    nf.note(ax, 50, 3.5, t("말한 소원은 정확히 이루어졌지만, 말하지 않은 조건이 빠져 있었습니다", "the wish came true exactly as spoken, but the unspoken conditions were missing"), fs=9.5)


nf.run(__file__)
