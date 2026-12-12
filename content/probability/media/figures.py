# Concept pictures for the notes of "Uncertainty and probabilistic reasoning".
#   python3 content/probability/media/figures.py              draw every picture (Korean and English)
#   python3 content/probability/media/figures.py chain-rule   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (joint_table.out, naive_bayes_spam.out, bayes_net.out)
# or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the eight worlds of joint_table.py: (cavity, ache, catch, probability)
JOINT = [(1, 1, 1, 0.108), (1, 1, 0, 0.012), (1, 0, 1, 0.072), (1, 0, 0, 0.008),
         (0, 1, 1, 0.008), (0, 1, 0, 0.032), (0, 0, 1, 0.152), (0, 0, 0, 0.608)]
P_ACHE_GIVEN_CAVITY, P_ACHE_GIVEN_NO_CAVITY = 0.6, 0.05
# bayes_net.out: (burglary, earthquake, alarm) -> P(world and both call)
WORLDS = [("T", "T", "T", 0.0000012), ("T", "T", "F", 0.0), ("T", "F", "T", 0.0005910), ("T", "F", "F", 0.0),
          ("F", "T", "T", 0.0003650), ("F", "T", "F", 0.0000007), ("F", "F", "T", 0.0006281),
          ("F", "F", "F", 0.0004980)]
MINUS = "−"


def yn(t, v):
    return t("있음", "yes") if v else t("없음", "no")


# ---------------------------------------------------------------- section 0

@nf.figure("uncertainty-scale", size=(8, 3.0))
def uncertainty_scale(ax, t):
    nf.text(ax, 6, 31, t("논리", "Logic"), bold=True, ha="left")
    nf.box(ax, 30, 31, 16, 7, t("거짓", "false"), fc=nf.RED_SOFT, ec=nf.RED)
    nf.box(ax, 70, 31, 16, 7, t("참", "true"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.note(ax, 50, 31, t("둘 중 하나뿐", "only two answers"))
    nf.text(ax, 6, 19, t("확률", "Probability"), bold=True, ha="left")
    x0, x1, y = 14, 94, 8
    nf.line(ax, (x0, y), (x1, y), lw=3, color=nf.LINE)
    for v, lab in [(0, t("0 절대 아니다", "0 never")), (1, t("1 확실하다", "1 certain"))]:
        x = x0 + v * (x1 - x0)
        ax.plot([x, x], [y - 1.5, y + 1.5], color=nf.INK, lw=1.6)
        nf.text(ax, x, y - 5, lab, fs=10)
    for v, lab, col in [(0.7, t("비 올 확률 0.7", "rain tomorrow: 0.7"), nf.BLUE),
                        (0.8, t("충치일 확률 0.8", "cavity: 0.8"), nf.AMBER)]:
        x = x0 + v * (x1 - x0)
        nf.node(ax, x, y, r=1.6, fc=col)
    nf.text(ax, x0 + 0.7 * (x1 - x0) - 3, y + 5.8, t("비 올 확률 0.7", "rain tomorrow: 0.7"), fs=10, color=nf.BLUE)
    nf.text(ax, x0 + 0.8 * (x1 - x0) + 6, y + 3.8, t("충치일 확률 0.8", "cavity: 0.8"), fs=10, color="#b26a00")
    nf.note(ax, 36, 19, t("0과 1 사이의 모든 값", "every value between 0 and 1"))


# ---------------------------------------------------------------- section 1

@nf.figure("umbrella-tree", size=(8, 4.3))
def umbrella_tree(ax, t):
    nf.text(ax, 50, 51.5, t("비 올 확률 0.7 · 비를 맞으면 −10 · 우산이 번거로우면 −1",
                          "chance of rain 0.7 · getting wet −10 · carrying an umbrella −1"), fs=10, color=nf.MUTED)
    rows = [(38, t("우산을 챙긴다", "take the umbrella"), [(MINUS + "1", MINUS + "1"), (MINUS + "1", MINUS + "1")], MINUS + "1", nf.GREEN),
            (15, t("그냥 간다", "go without"), [(MINUS + "10", MINUS + "10"), ("0", "0")], MINUS + "7", nf.RED)]
    for y, name, outs, eu, col in rows:
        a = nf.box(ax, 14, y, 22, 9, name, fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
        r = nf.box(ax, 89, y, 18, 11, t("기대 효용\n", "expected\nutility\n") + eu, fc=nf.GREEN_SOFT if col == nf.GREEN else nf.RED_SOFT,
                   ec=col, bold=True, fs=10)
        for k, (dy, lab, p) in enumerate([(5.5, t("비가 온다", "rain"), "0.7"), (-5.5, t("비가 안 온다", "no rain"), "0.3")]):
            o = nf.box(ax, 50, y + dy, 26, 8, f"{lab}: {outs[k][0]}", fc=nf.WHITE)
            nf.arrow(ax, a, o, p, tc=nf.INDIGO, off=2.3, fs=10)
            nf.arrow(ax, o, r, lw=1.2, color=nf.MUTED, gap=0.6, head=False)
    nf.note(ax, 50, 1.8, t("−1이 −7보다 크므로 우산을 챙기는 쪽이 낫습니다", "−1 is larger than −7, so take the umbrella"))


@nf.figure("one-number-for-exceptions", size=(8, 3.6))
def one_number(ax, t):
    r = nf.box(ax, 14, 22, 22, 10, t("치통", "toothache"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    causes = [(33, t("충치", "cavity")), (23, t("잇몸 문제", "gum problem")), (13, t("농양", "abscess")), (3.5, "…")]
    for y, s in causes:
        c = nf.box(ax, 50, y + 4, 22, 7, s, fc=nf.WHITE)
        nf.arrow(ax, r, c, lw=1.3, color=nf.MUTED, gap=0.6)
    nf.note(ax, 50, 43.5, t("원인을 전부 나열? 끝이 없습니다", "list every cause? it never ends"), fs=9.5)
    nf.arrow(ax, (63, 22), (73, 22), lw=2.4, color=nf.INDIGO)
    nf.box(ax, 87, 22, 22, 14, t("충치일 확률\n0.8", "chance of\ncavity\n0.8"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.note(ax, 87, 9.5, t("게으름과 무지를\n숫자 하나로", "laziness and ignorance\nin one number"), fs=9.5)


# ---------------------------------------------------------------- section 2

@nf.figure("chain-rule-paths", size=(8, 4.2))
def chain_rule(ax, t):
    chains = [(38, [(t("충치", "cavity") + " " + yn(t, 1), "0.2"), (t("치통", "ache") + " " + yn(t, 1), "0.6"),
                    (t("탐침 걸림", "catch: yes"), "0.9")], "0.2 × 0.6 × 0.9 = 0.108"),
              (14, [(t("충치", "cavity") + " " + yn(t, 0), "0.8"), (t("치통", "ache") + " " + yn(t, 0), "0.95"),
                    (t("탐침 안 걸림", "catch: no"), "0.8")], "0.8 × 0.95 × 0.8 = 0.608")]
    for y, steps, result in chains:
        prev = nf.node(ax, 5, y, "", r=1.6, fc=nf.INK)
        for k, (lab, p) in enumerate(steps):
            b = nf.box(ax, 20 + k * 23, y, 18, 9, lab, fc=nf.AMBER_SOFT if k == 0 else nf.WHITE,
                       ec=nf.AMBER if k == 0 else nf.INDIGO)
            nf.arrow(ax, prev, b, p, tc=nf.INDIGO, off=2.6, fs=10.5)
            prev = b
        end = nf.box(ax, 90, y, 16, 9, "= " + result.split("= ")[1], fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
        nf.arrow(ax, prev, end, lw=1.6)
        nf.note(ax, 50, y - 7.2, result, fs=10)
    nf.note(ax, 50, 3.0, t("8가지 세계 중 두 줄의 계산입니다", "two of the eight worlds"), fs=9.5)


@nf.figure("marginalise-table", size=(8, 4.2))
def marginalise(ax, t):
    cell, ch = 13, 4.6
    vals = [[yn(t, c), yn(t, a), t("걸림", "yes") if k else t("안 걸림", "no"), f"{p:.3f}"] for c, a, k, p in JOINT]
    c = nf.grid(ax, 4, 44, vals, cell=cell, cell_h=ch, fs=10, cols=[t("충치", "cavity"), t("치통", "ache"), t("탐침", "catch"), t("확률", "prob.")],
                colors=lambda i, j, v: nf.AMBER_SOFT if JOINT[i][1] else None)
    rows = [i for i, w in enumerate(JOINT) if w[1]]
    nf.box(ax, 82, 33, 28, 13, "0.108 + 0.012\n+ 0.008 + 0.032\n= 0.160", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
    for i in rows:
        nf.arrow(ax, (c[i][3][0] + 6.5, c[i][3][1]), (68, 33), lw=1.1, color=nf.AMBER, gap=0.3)
    nf.text(ax, 82, 44.5, t("P(치통)", "P(ache)"), bold=True)
    nf.note(ax, 82, 19, t("치통이 \"있음\"인\n줄만 더합니다\n(주변화)", "add only the rows\nwhere ache is \"yes\"\n(marginalisation)"), fs=10)


# ---------------------------------------------------------------- section 3

@nf.figure("condition-zoom", size=(8, 3.8))
def condition_zoom(ax, t):
    x0, w = 10, 80
    a = 0.160
    nf.text(ax, 50, 42, t("모든 환자 (합 1.0)", "all patients (sum 1.0)"), bold=True)
    ax.add_patch(Rectangle((x0, 32), w, 6, facecolor=nf.GRAY_SOFT, edgecolor=nf.LINE, zorder=2))
    ax.add_patch(Rectangle((x0, 32), w * a, 6, facecolor=nf.AMBER, edgecolor=nf.INK, zorder=3))
    nf.text(ax, x0 + w * a + 4, 35, "0.160", fs=10, ha="left", bold=True, color="#b26a00")
    for xa, xb in [(x0, x0), (x0 + w * a, x0 + w)]:
        ax.plot([xa, xb], [32, 17], color=nf.AMBER, lw=1.3, ls="--", zorder=1)
    nf.text(ax, 14, 23, t("이 줄들만 남기고\n합이 1이 되게 키웁니다", "keep only these rows,\nscale them up to sum 1"), fs=10, color=nf.MUTED, ha="left")
    ax.add_patch(Rectangle((x0, 8), w * 0.75, 9, facecolor=nf.INDIGO, edgecolor=nf.INK, zorder=3))
    ax.add_patch(Rectangle((x0 + w * 0.75, 8), w * 0.25, 9, facecolor=nf.GRAY_SOFT, edgecolor=nf.INK, zorder=3))
    nf.text(ax, x0 + w * 0.375, 12.5, t("충치 0.120 / 0.160 = 0.75", "cavity 0.120 / 0.160 = 0.75"), color=nf.WHITE, bold=True, fs=10.5)
    nf.text(ax, x0 + w * 0.875, 12.5, t("0.25", "0.25"), fs=10.5)
    nf.note(ax, 50, 3.5, t("치통이 있는 환자 안에서의 충치 비율 = P(충치 | 치통)", "share of cavities among patients with ache = P(cavity | ache)"))


@nf.figure("prior-matters", size=(7, 3.8), kind="plot")
def prior_matters(ax, t):
    p = np.linspace(0, 1, 201)
    post = P_ACHE_GIVEN_CAVITY * p / (P_ACHE_GIVEN_CAVITY * p + P_ACHE_GIVEN_NO_CAVITY * (1 - p))
    ax.plot(p, post, color=nf.INDIGO, lw=2.2)
    ax.plot(p, p, color=nf.LINE, lw=1.4, ls="--")
    for pr, col, dx, dy in [(0.2, nf.GREEN, 0.06, -0.12), (0.05, nf.RED, 0.2, -0.27)]:
        v = P_ACHE_GIVEN_CAVITY * pr / (P_ACHE_GIVEN_CAVITY * pr + P_ACHE_GIVEN_NO_CAVITY * (1 - pr))
        ax.plot([pr], [v], "o", color=col, ms=8, zorder=5)
        ax.annotate(t(f"사전 {pr} → 사후 {v:.2f}", f"prior {pr} → posterior {v:.2f}"),
                    xy=(pr, v), xytext=(pr + dx, v + dy), fontsize=10, color=col, ha="left")
    ax.text(0.62, 0.52, t("사전 = 사후 (증거가 아무것도\n바꾸지 못하는 선)", "prior = posterior (a line where\nthe evidence changes nothing)"), fontsize=9.5, color=nf.MUTED, rotation=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    nf.style(ax, t("사전 확률 P(충치)", "prior P(cavity)"), t("사후 확률 P(충치 | 치통)", "posterior P(cavity | ache)"))


# ---------------------------------------------------------------- section 4

@nf.figure("independence-check", size=(8, 3.8))
def independence_check(ax, t):
    for x, known in [(25, False), (75, True)]:
        nf.text(ax, x, 44, t("충치 여부를 모르면", "cavity unknown") if not known else t("충치가 있는 환자만", "cavity patients only"), bold=True, fs=10.5)
        cv = nf.node(ax, x, 35, t("충치", "cavity"), r=4.6, fc=nf.AMBER if known else nf.GRAY_SOFT, tc=nf.INK, fs=9.5)
        a = nf.node(ax, x - 11, 22, t("치통", "ache"), r=4.6, fs=9.5)
        k = nf.node(ax, x + 11, 22, t("탐침", "catch"), r=4.6, fs=9.5)
        nf.arrow(ax, cv, a, lw=1.5, color=nf.MUTED)
        nf.arrow(ax, cv, k, lw=1.5, color=nf.MUTED)
        if not known:
            nf.line(ax, a, k, color=nf.RED, lw=2, dashed=True)
        else:
            nf.text(ax, x, 22, "×", fs=14, color=nf.GREEN, bold=True)
    nf.box(ax, 25, 10, 42, 9, "0.116 ≠ 0.160 × 0.340 = 0.054", fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    nf.box(ax, 75, 10, 42, 9, "0.540 = 0.6 × 0.9 = 0.540", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.note(ax, 25, 3, t("독립이 아닙니다", "not independent"))
    nf.note(ax, 75, 3, t("조건부 독립입니다", "conditionally independent"))


@nf.figure("table-explosion", size=(7.5, 3.8), kind="plot")
def table_explosion(ax, t):
    ns = [3, 10, 30, 100]
    rows = [2.0 ** n for n in ns]
    labels = ["8", "1,024", "1,073,741,824", r"≈ 1.27 × $10^{30}$"]
    ax.bar(range(4), rows, color=[nf.INDIGO, nf.INDIGO, nf.AMBER, nf.RED], width=0.6)
    ax.set_yscale("log")
    ax.set_ylim(1, 1e36)
    for i, (r, s) in enumerate(zip(rows, labels)):
        ax.text(i, r * 3, s, ha="center", fontsize=10, color=nf.INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels([str(n) for n in ns])
    nf.style(ax, t("예/아니오 사실의 수", "number of yes/no facts"), t("표의 줄 수 (로그 눈금)", "rows in the table (log scale)"))
    ax.set_yticks([1, 1e6, 1e12, 1e18, 1e24, 1e30])
    ax.set_yticklabels(["1", "$10^{6}$", "$10^{12}$", "$10^{18}$", "$10^{24}$", "$10^{30}$"])


# ---------------------------------------------------------------- section 5

@nf.figure("smoothing-counts", size=(8, 4))
def smoothing_counts(ax, t):
    nf.note(ax, 50, 47.5, t("단어 \"free\"가 한 종류의 메시지에서 나올 확률", "chance of the word \"free\" in one kind of message"), fs=10)
    rows = [(34, t("스팸", "spam"), nf.RED, nf.RED_SOFT, t("\"free\" 4번\n전체 단어 22개", "\"free\" 4 times\n22 words in all"), "(4 + 1) / (22 + 39)", "5/61 ≈ 0.0820"),
            (13, t("정상", "ham"), nf.BLUE, nf.BLUE_SOFT, t("\"free\" 0번\n전체 단어 33개", "\"free\" 0 times\n33 words in all"), "(0 + 1) / (33 + 39)", "1/72 ≈ 0.0139")]
    for y, name, col, soft, counts, calc, res in rows:
        nf.box(ax, 8, y, 10, 8, name, fc=soft, ec=col, bold=True, fs=10)
        a = nf.box(ax, 29, y, 22, 11, counts, fc=nf.WHITE, ec=col, fs=10)
        b = nf.box(ax, 60, y, 24, 8, calc, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
        c = nf.box(ax, 88, y, 20, 8, res, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
        nf.arrow(ax, a, b)
        nf.arrow(ax, b, c)
    nf.note(ax, 60, 24, t("분자 +1, 분모 +어휘 39개", "top +1, bottom + 39 vocabulary words"), fs=9.5)
    nf.note(ax, 50, 3, t("평활이 없으면 정상 메시지의 \"free\"는 0이 되어 곱 전체가 0이 됩니다",
                         "without smoothing, \"free\" in ham would be 0 and the whole product 0"), fs=9.5)


@nf.figure("running-scores", size=(7.5, 3.8), kind="plot")
def running_scores(ax, t):
    spam = [0.444, 2.19e-2, 7.17e-4, 5.87e-5, 2.89e-6]
    ham = [0.556, 7.72e-3, 1.07e-4, 1.49e-6, 2.07e-8]
    xs = range(5)
    ax.plot(xs, spam, "o-", color=nf.RED, lw=2.2, label=t("스팸 점수", "spam score"))
    ax.plot(xs, ham, "o--", color=nf.BLUE, lw=2.2, label=t("정상 점수", "ham score"))
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([t("시작", "start"), "claim", "your", "free", "prize"])
    ax.set_xlim(-0.3, 4.9)
    ax.set_ylim(1e-9, 3)
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.annotate(t("스팸 2.89e-06\n정상 2.07e-08\n→ 스팸 확률 0.993", "spam 2.89e-06\nham 2.07e-08\n→ P(spam) = 0.993"), xy=(4, 2.89e-6), xytext=(3.0, 3e-3),
                fontsize=10, color=nf.INK, ha="center", arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    nf.style(ax, t("단어를 하나씩 곱한 뒤", "after multiplying in each word"), t("점수 (로그 눈금)", "score (log scale)"))


@nf.figure("spam-verdicts", size=(7.5, 3.4), kind="plot")
def spam_verdicts(ax, t):
    msgs = ["claim your free prize", "project meeting on friday", "free lunch with the team on monday", "the notes are free to download now"]
    pct = [99.3, 4.1, 5.1, 39.0]
    ys = list(range(4))[::-1]
    ax.barh(ys, pct, color=[nf.RED if p > 50 else nf.BLUE for p in pct], height=0.6)
    for y, p in zip(ys, pct):
        if 30 < p < 50:
            ax.text(p - 1.5, y, f"{p}%", va="center", ha="right", fontsize=10, color=nf.WHITE, fontweight="bold")
        else:
            ax.text(p + 1.5, y, f"{p}%", va="center", fontsize=10)
    ax.axvline(50, color=nf.MUTED, ls="--", lw=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(msgs, fontsize=9.5)
    ax.set_xlim(0, 125)
    ax.text(51, 3.55, t("50%", "50%"), fontsize=9.5, color=nf.MUTED)
    ax.text(116, 2.2, t("스팸", "spam"), fontsize=10, color=nf.RED, ha="center", va="center")
    ax.text(116, 0.8, t("정상", "ham"), fontsize=10, color=nf.BLUE, ha="center", va="center")
    nf.style(ax, t("스팸일 확률 (%)", "chance of spam (%)"), None)


@nf.figure("log-trick", size=(8, 3.2))
def log_trick(ax, t):
    rows = [(27, t("곱하기", "multiply"), "0.01 × 0.01 × … (400)", "0.0", t("자릿수가 모자라 0", "underflow: 0"), nf.RED, nf.RED_SOFT),
            (9, t("로그를 더하기", "add logs"), "log 0.01 + log 0.01 + … (400)", f"{400 * math.log(0.01):.1f}".replace("-", MINUS),
             t("멀쩡한 값", "a fine number"), nf.GREEN, nf.GREEN_SOFT)]
    for y, name, expr, res, why, col, soft in rows:
        nf.text(ax, 4, y, name, bold=True, ha="left", fs=10)
        a = nf.box(ax, 40, y, 38, 9, expr, fc=nf.WHITE, fs=10)
        b = nf.box(ax, 73, y, 14, 9, res, fc=soft, ec=col, bold=True, fs=11)
        nf.arrow(ax, a, b)
        nf.note(ax, 90.5, y, why, fs=9.5, ha="center")


# ---------------------------------------------------------------- section 6

@nf.figure("alarm-network", size=(8, 4.2))
def alarm_network(ax, t):
    bq = nf.box(ax, 11, 40, 17, 8, t("도둑", "burglary"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10)
    eq = nf.box(ax, 43, 40, 17, 8, t("지진", "earthquake"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10)
    al = nf.box(ax, 27, 24, 17, 8, t("경보", "alarm"), fc=nf.INDIGO_SOFT, bold=True, fs=10)
    jo = nf.box(ax, 11, 8, 17, 8, t("존 전화", "John calls"), bold=True, fs=10)
    ma = nf.box(ax, 43, 8, 17, 8, t("메리 전화", "Mary calls"), bold=True, fs=10)
    for a, b in [(bq, al), (eq, al), (al, jo), (al, ma)]:
        nf.arrow(ax, a, b, color=nf.INDIGO, lw=1.8)
    nf.note(ax, 11, 47.3, "P = 0.001", fs=9.5)
    nf.note(ax, 43, 47.3, "P = 0.002", fs=9.5)
    nf.text(ax, 78, 51.3, t("경보가 울릴 확률", "P(alarm is on)"), bold=True, fs=10)
    pairs = [(1, 1, 0.95), (1, 0, 0.94), (0, 1, 0.29), (0, 0, 0.001)]
    nf.grid(ax, 60, 45, [[yn(t, b), yn(t, e), f"{p}"] for b, e, p in pairs], cell=12, cell_h=4.6, fs=9.5,
            cols=[t("도둑", "burg."), t("지진", "quake"), t("확률", "prob.")])
    nf.text(ax, 78, 23.3, t("전화할 확률", "P(calls)"), bold=True, fs=10)
    nf.grid(ax, 60, 17.5, [[t("울림", "on"), "0.90", "0.70"], [t("안 울림", "off"), "0.05", "0.01"]], cell=12, cell_h=4.6, fs=9.5,
            cols=[t("경보", "alarm"), t("존", "John"), t("메리", "Mary")])
    nf.note(ax, 78, 2.5, t("저장한 숫자 1 + 1 + 4 + 2 + 2 = 10개", "numbers stored: 1 + 1 + 4 + 2 + 2 = 10"), fs=9.5)


@nf.figure("world-product", size=(8, 3.6))
def world_product(ax, t):
    items = [(t("도둑 없음", "no burglary"), "0.999", ""), (t("지진 없음", "no quake"), "0.998", ""),
             (t("경보 울림", "alarm on"), "0.001", t("도둑·지진\n둘 다 없을 때", "with neither\nburglary nor quake")),
             (t("존 전화", "John calls"), "0.9", t("경보가 울릴 때", "when the\nalarm is on")), (t("메리 전화", "Mary calls"), "0.7", t("경보가 울릴 때", "when the\nalarm is on"))]
    for k, (lab, p, cond) in enumerate(items):
        x = 10 + k * 20
        nf.box(ax, x, 27, 16, 11, f"{lab}\n{p}", fc=nf.AMBER_SOFT if k < 2 else nf.WHITE, ec=nf.AMBER if k < 2 else nf.INDIGO, fs=10, bold=True)
        if cond:
            nf.note(ax, x, 17.5, cond, fs=9)
        if k < 4:
            nf.text(ax, x + 10, 27, "×", fs=14, bold=True)
    nf.arrow(ax, (50, 13), (50, 9.8), lw=1.8, color=nf.GREEN)
    nf.box(ax, 50, 6, 40, 7, "0.999 × 0.998 × 0.001 × 0.9 × 0.7 = 0.000628", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.note(ax, 50, 35.5, t("세계 하나의 확률 = 각 사실의 확률을 부모가 주어졌을 때로 곱한 것", "one world = each fact's chance given its parents, multiplied"), fs=9.5)


# ---------------------------------------------------------------- section 7

@nf.figure("enumeration-worlds", size=(7.5, 3.8), kind="plot")
def enumeration_worlds(ax, t):
    vals = [w[3] * 1e4 for w in WORLDS]
    cols = [nf.AMBER if w[0] == "T" else nf.BLUE for w in WORLDS]
    ax.bar(range(8), vals, color=cols, width=0.65)
    ax.set_xticks(range(8))
    ax.set_xticklabels([" ".join(w[:3]) for w in WORLDS], fontsize=9.5)
    ax.set_ylim(0, 9.8)
    ax.text(1.5, 8.2, t("도둑 있음\n합 0.0005922", "burglary\nsum 0.0005922"), ha="center", fontsize=10, color="#b26a00")
    ax.text(5.5, 8.2, t("도둑 없음\n합 0.0014919", "no burglary\nsum 0.0014919"), ha="center", fontsize=10, color=nf.BLUE)
    ax.set_title("0.0005922 / (0.0005922 + 0.0014919) = 0.2842", fontsize=10.5, color=nf.INK)
    nf.style(ax, t("(도둑, 지진, 경보) T = True, F = False", "(burglary, quake, alarm)  T = True, F = False"), t("세계와 \"둘 다 전화\"의 확률 (×$10^{-4}$)", "P(world and both call) (×$10^{-4}$)"))


@nf.figure("sampling-converges", size=(7.5, 3.8), kind="plot")
def sampling_converges(ax, t):
    ns = [1e4, 1e5, 1e6]
    ax.axhline(0.2842, color=nf.GREEN, lw=1.8, ls="--")
    ax.text(1.2e4, 0.2885, t("정확한 값 0.2842", "exact value 0.2842"), color=nf.GREEN, fontsize=10)
    ax.plot(ns, [0.1250, 0.2788, 0.2617], "o-", color=nf.RED, lw=2, label=t("기각 샘플링", "rejection sampling"))
    ax.plot(ns, [0.2194, 0.2923, 0.2825], "s-", color=nf.INDIGO, lw=2, label=t("가능도 가중", "likelihood weighting"))
    ax.set_xscale("log")
    ax.set_xlim(5e3, 2e6)
    ax.set_ylim(0.08, 0.36)
    ax.annotate(t("남은 세계 24개뿐", "only 24 worlds kept"), xy=(1e4, 0.125), xytext=(1.6e4, 0.095), fontsize=10, color=nf.RED,
                arrowprops=dict(arrowstyle="->", color=nf.RED))
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    nf.style(ax, t("시뮬레이션 횟수 n (로그 눈금)", "number of simulations n (log scale)"), t("P(도둑 | 존과 메리 전화)", "P(burglary | John and Mary call)"))


# ---------------------------------------------------------------- section 8

@nf.figure("belief-loop", size=(8, 3.8))
def belief_loop(ax, t):
    a = nf.box(ax, 15, 40, 24, 10, t("믿음\n(사전 확률)", "belief\n(prior)"), fc=nf.INDIGO_SOFT, bold=True, fs=10)
    b = nf.box(ax, 50, 40, 24, 10, t("증거를 본다", "see evidence"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10)
    c = nf.box(ax, 85, 40, 24, 10, t("새 믿음\n(사후 확률)", "new belief\n(posterior)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, a, b, lw=2)
    nf.arrow(ax, b, c, lw=2)
    nf.text(ax, 67.5, 46.5, t("베이즈 정리", "Bayes' rule"), fs=10, color=nf.INDIGO)
    nf.arrow(ax, (85, 34.2), (15, 34.2), lw=1.5, color=nf.MUTED, gap=0)
    nf.text(ax, 50, 31.2, t("새 믿음이 다음 증거를 만날 때의 출발점이 됩니다", "the new belief is the start when the next evidence arrives"), fs=9.5, color=nf.MUTED)
    for y, p0, ev, p1 in [(19, t("P(충치) = 0.2", "P(cavity) = 0.2"), t("치통", "ache"), t("P(충치 | 치통)\n= 0.75", "P(cavity | ache)\n= 0.75")),
                          (6.5, t("P(도둑) = 0.001", "P(burglary) = 0.001"), t("존·메리 전화", "John and Mary call"),
                           t("P(도둑 | 둘 다 전화)\n= 0.2842", "P(burglary | both call)\n= 0.2842"))]:
        nf.box(ax, 15, y, 24, 9, p0, fc=nf.WHITE, fs=9.5)
        nf.box(ax, 50, y, 24, 9, ev, fc=nf.WHITE, ec=nf.AMBER, fs=9.5)
        nf.box(ax, 85, y, 24, 9, p1, fc=nf.WHITE, ec=nf.GREEN, fs=9.5, bold=True)
        nf.arrow(ax, (28, y), (37, y), lw=1.2, color=nf.MUTED, gap=0)
        nf.arrow(ax, (63, y), (72, y), lw=1.2, color=nf.MUTED, gap=0)


# ---------------------------------------------------------------- story

@nf.figure("story-timeline", size=(8, 3.4))
def story_timeline(ax, t):
    y = 24
    nf.line(ax, (4, y), (96, y), lw=3, color=nf.LINE)
    pts = [(14, "1975", t("스티브 셀빈의 편지\n『The American Statistician』", "Steve Selvin's letter\nin The American Statistician"), nf.INDIGO, 33),
           (60, t("1990년 9월", "Sept 1990"), t("『Parade』 \"Ask Marilyn\"\n\"바꾸면 3분의 2\"", "Parade, \"Ask Marilyn\":\n\"switching wins 2 of 3\""), nf.AMBER, 33),
           (88, "1991", t("뉴욕타임스 기사\n몬티 홀 본인도\n종이 문으로 확인", "The New York Times;\nMonty Hall tries it\nwith paper doors"), nf.GREEN, 33)]
    for x, year, what, col, ty in pts:
        nf.node(ax, x, y, r=1.7, fc=col)
        nf.text(ax, x, y - 4.2, year, bold=True, fs=10.5)
        nf.text(ax, x, 32, what, fs=9.5)
    nf.text(ax, 37, y, "//", fs=14, bold=True, color=nf.MUTED, bg=nf.PAPER)
    nf.box(ax, 60, 11, 26, 6.5, t("편지 약 1만 통", "about 10,000 letters"), fc=nf.WHITE, fs=9.5)
    nf.note(ax, 60, 4.2, t("그중 박사 서명 항의 편지가 1,000통 가까이", "close to 1,000 of them signed with a PhD"), fs=9)


nf.run(__file__)
