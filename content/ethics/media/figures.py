# Concept pictures for the notes of "Fairness and privacy".
#   python3 content/ethics/media/figures.py              draw every picture (Korean and English)
#   python3 content/ethics/media/figures.py bias-paths   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (fairness_metrics.out, privacy_attacks.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# group A is INDIGO, group B is AMBER in every picture of this chapter
CA, CB = nf.INDIGO, nf.AMBER
# the four kinds of applicant: selected + qualified, selected + not, not selected + qualified, not selected + not
KIND = [nf.GREEN, nf.RED, nf.AMBER, "#9aa3b5"]
COUNTS = {"A": [3, 1, 2, 4], "B": [1, 1, 2, 6]}                  # the hand-worked table of section 2


def dots(ax, x, y, n, color, per=3, step=4.2, r=1.6, ec="none", lw=1):
    """n small dots in rows of `per`, the first dot's centre at (x, y)."""
    for k in range(n):
        ax.add_patch(Circle((x + (k % per) * step, y - (k // per) * step), r, facecolor=color, edgecolor=ec,
                            linewidth=lw, zorder=3))


# ---------------------------------------------------------------- section 0

@nf.figure("two-harms", size=(8, 3.5))
def two_harms(ax, t):
    nf.text(ax, 24, 40.5, t("불공정", "Unfairness"), bold=True, fs=12)
    nf.person(ax, 7, 22, s=7, color=CA, label="A")
    nf.person(ax, 7, 7, s=7, color=CB, label="B")
    r = nf.robot(ax, 26, 17, s=10, label=t("이력서 AI", "résumé AI"))
    ok = nf.box(ax, 45, 24, 12, 7, t("합격", "pass"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    no = nf.box(ax, 45, 9.5, 12, 7, t("탈락", "reject"), fc=nf.RED_SOFT, ec=nf.RED)
    nf.arrow(ax, (12, 24), r, color=CA)
    nf.arrow(ax, (12, 9), r, color=CB)
    nf.arrow(ax, r, ok, color=nf.GREEN)
    nf.arrow(ax, r, no, color=nf.RED)
    ax.plot([52, 52], [3, 40], color=nf.LINE, lw=1.2)
    nf.text(ax, 76, 40.5, t("프라이버시 침해", "Privacy breach"), bold=True, fs=12)
    c = nf.grid(ax, 58, 34, [["10012", "1990", "F"], ["10045", "1985", "F"]], cell=8, cell_h=6,
                cols=[t("우편번호", "ZIP"), t("출생", "born"), t("성별", "sex")], fs=9.5,
                colors={(0, 0): nf.AMBER_SOFT, (0, 1): nf.AMBER_SOFT, (0, 2): nf.AMBER_SOFT})
    nf.note(ax, 70, 18.5, t("이름이 없는 표", "a table with no names"))
    nf.magnifier(ax, 87, 30, s=6)
    nf.person(ax, 91, 9, s=7, color=nf.MUTED, label="Kim")
    nf.arrow(ax, (82, 33), (91, 17.5), color=nf.RED, dashed=True)
    nf.note(ax, 74, 4.5, t("누구의 기록인지 드러남", "whose record it is gets revealed"))


# ---------------------------------------------------------------- section 1

@nf.figure("bias-paths", size=(8.5, 3.3))
def bias_paths(ax, t):
    steps = t(["재기\n(시험, 점수)", "모으기\n(데이터)", "정답 붙이기\n(라벨)", "모델", "쓰기\n(현장)"],
              ["measure\n(tests, scores)", "collect\n(data)", "label the\nanswers", "model", "use\n(real world)"])
    xs = [10, 30, 50, 70, 90]
    b = [nf.box(ax, x, 32, 16.5, 11, s, fc=nf.WHITE, fs=10) for x, s in zip(xs, steps)]
    for i in range(4):
        nf.arrow(ax, b[i], b[i + 1], color=nf.MUTED)
    tags = {0: (t("측정 편향", "measurement bias"), t("같은 잣대가\n집단마다 다르게 작동", "the same yardstick works\ndifferently per group")),
            1: (t("대표성 편향", "representation bias"), t("어떤 집단이\n데이터에 거의 없음", "a group is almost\nmissing from the data")),
            2: (t("역사적 편향", "historical bias"), t("정답 자체가\n과거의 불공정한 결정", "the answer is itself an\nunfair past decision")),
            4: (t("배포 편향", "deployment bias"), t("만든 곳과 쓰는 곳의\n사람이 다름", "people where it is built\ndiffer from where it is used"))}
    for i, (name, desc) in tags.items():
        nf.box(ax, xs[i], 13, 18.5, 5.5, name, fc=nf.RED_SOFT, ec=nf.RED, fs=10, bold=True)
        nf.note(ax, xs[i], 4.5, desc, fs=9)
        nf.line(ax, (xs[i], 16), (xs[i], 26.5), color=nf.RED, dashed=True, lw=1.2)
    nf.note(ax, 70, 12, t("모델은\n배운 것을\n그대로 따라 함", "the model\ncopies what\nit was shown"), fs=9.5)


@nf.figure("hire-gap", size=(7, 3.4), kind="plot")
def hire_gap(ax, t):
    x = np.arange(2)
    w = 0.34
    a, b = [0.35, 0.40], [0.14, 0.26]
    ax.bar(x - w / 2, a, w, color=CA, label=t("A 집단", "group A"))
    ax.bar(x + w / 2, b, w, color=CB, label=t("B 집단", "group B"))
    for xi, va, vb in zip(x, a, b):
        ax.text(xi - w / 2, va + 0.012, f"{va:.2f}", ha="center", fontsize=10.5)
        ax.text(xi + w / 2, vb + 0.012, f"{vb:.2f}", ha="center", fontsize=10.5)
    ax.set_xticks(x, [t("과거 채용 비율", "historical hire rate"), t("실제 적임자 비율", "truly qualified")], fontsize=10.5)
    ax.set_ylim(0, 0.5)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, None, t("집단 안의 비율", "share of the group"))


# ---------------------------------------------------------------- section 2

@nf.figure("group-dots", size=(8.5, 3.0))
def group_dots(ax, t):
    heads = t(["뽑힘 +\n적임자", "뽑힘 +\n적임자 아님", "안 뽑힘 +\n적임자", "안 뽑힘 +\n적임자 아님"],
              ["selected +\nqualified", "selected +\nnot qualified", "not selected +\nqualified", "not selected +\nnot qualified"])
    x0, cw = 18, 19
    nf.grid(ax, x0, 27, [[""] * 4] * 2, cell=cw, cell_h=11, cols=heads, fs=9.5,
            colors=lambda i, j, v: nf.WHITE)
    for i, g in enumerate("AB"):
        yc = 27 - (i + 0.5) * 11
        nf.node(ax, 9, yc, g, r=3.4, fc=CA if g == "A" else CB, tc=nf.WHITE if g == "A" else nf.INK)
        for j in range(4):
            n = COUNTS[g][j]
            dots(ax, x0 + j * cw + 3.6, yc + 2.1, n, KIND[j], per=3, step=3.8, r=1.6)
            nf.text(ax, x0 + j * cw + cw - 3, yc, str(n), bold=True, fs=12)
    nf.note(ax, 55, 1.8, t("한 점은 지원자 한 명. 집단마다 10명입니다.", "one dot is one applicant; each group has 10"))


@nf.figure("three-yardsticks", size=(8.5, 4.8))
def three_yardsticks(ax, t):
    rows = [(t("선발 비율", "selection rate"), [0, 1, 2, 3], [0, 1, 2, 3], 4, 10, "4/10 = 0.40"),
            (t("기회", "opportunity"), [0, 2, 1, 3], [0, 1, 2], 3, 5, "3/5 = 0.60"),
            (t("정밀도", "precision"), [0, 1, 2, 3], [0, 1, 2, 3], 3, 4, "3/4 = 0.75")]
    # kinds in order: 0 selected+qualified (3), 1 selected+not (1), 2 not selected+qualified (2), 3 not+not (4)
    cnt = COUNTS["A"]
    spec = [
        ([0, 1], [0, 1, 2, 3], 4, 10, "4/10 = 0.40", t("선발 비율", "selection rate"), t("뽑힌 사람 ÷ 전체", "selected ÷ everyone")),
        ([0], [0, 2], 3, 5, "3/5 = 0.60", t("기회", "opportunity"), t("뽑힌 적임자 ÷ 적임자", "selected qualified ÷ qualified")),
        ([0], [0, 1], 3, 4, "3/4 = 0.75", t("정밀도", "precision"), t("뽑힌 적임자 ÷ 뽑힌 사람", "selected qualified ÷ selected")),
    ]
    nf.text(ax, 53, 54, t("A 집단 10명", "group A, 10 people"), bold=True)
    for r, (num, den, nn, dd, res, name, how) in enumerate(spec):
        y = 44 - r * 12.5
        order = {0: [0, 1, 2, 3], 1: [0, 2, 1, 3], 2: [0, 1, 2, 3]}[r]
        pos = 0
        xs = {}
        for kind in order:
            xs[kind] = []
            for _ in range(cnt[kind]):
                xs[kind].append(30 + pos * 4.6)
                pos += 1
        for kind in order:
            for x in xs[kind]:
                ax.add_patch(Circle((x, y), 1.8, facecolor=KIND[kind], edgecolor=nf.INK if kind in num else "none",
                                    linewidth=2 if kind in num else 0, zorder=3))
        members = [x for kind in den for x in xs[kind]]
        lo, hi = min(members) - 3, max(members) + 3
        ax.add_patch(Rectangle((lo, y - 4.2), hi - lo, 8.4, facecolor="none", edgecolor=nf.INDIGO, linestyle="--",
                               linewidth=1.4, zorder=2))
        nf.text(ax, 2, y + 1.6, name, bold=True, ha="left", fs=10.5)
        nf.note(ax, 2, y - 2.6, how, ha="left", fs=8.5)
        nf.text(ax, 82, y, res, bold=True, ha="left", fs=11.5)
    # legend
    lx = 3
    for k, lab in enumerate(t(["뽑힘 + 적임자", "뽑힘 + 적임자 아님", "안 뽑힘 + 적임자", "안 뽑힘 + 적임자 아님"],
                              ["selected + qualified", "selected +\nnot qualified", "not selected +\nqualified", "not selected +\nnot qualified"])):
        ax.add_patch(Circle((lx, 4), 1.5, facecolor=KIND[k], edgecolor="none", zorder=3))
        nf.text(ax, lx + 2.6, 4, lab, ha="left", fs=9)
        lx += t([22, 26, 24, 0], [24, 22, 22, 0])[k]
    nf.note(ax, 53, 9, t("점선 상자 = 나누는 수(분모), 검은 테두리 = 나누어지는 수(분자)",
                           "dashed box = what we divide by; dark ring = what we count"), fs=9.5)


# ---------------------------------------------------------------- section 3

@nf.figure("same-share", size=(8.5, 3.6))
def same_share(ax, t):
    data = [("A", 31, CA, ("0.40", "0.75"), ("0.50", "0.60"), "0.30", "="),
            ("B", 13, CB, ("0.20", "0.50"), ("0.30", "0.33"), "0.10", "≈")]
    nf.text(ax, 20, 40.5, t("뽑힌 사람 중 적임자", "of those selected: qualified"), fs=10, color=nf.MUTED)
    nf.text(ax, 80, 40.5, t("적임자 중 뽑힌 사람", "of those qualified: selected"), fs=10, color=nf.MUTED)
    for g, y, col, s, q, res, eq in data:
        y = y + 0
        mid = nf.box(ax, 50, y, 19, 11, t(f"뽑힌 적임자\n{res}", f"selected & qualified\n{res}"), fc=nf.GREEN_SOFT,
                     ec=nf.GREEN, bold=True, fs=10)
        l = nf.box(ax, 21.5, y, 29, 11, t(f"선발 비율 {s[0]} × 정밀도 {s[1]}", f"selection {s[0]} × precision {s[1]}"), fc=nf.WHITE, fs=10.5)
        r = nf.box(ax, 78.5, y, 29, 11, t(f"기저율 {q[0]} × 기회 {q[1]}", f"base rate {q[0]} × opportunity {q[1]}"), fc=nf.WHITE, fs=10.5)
        nf.arrow(ax, l, mid, eq[0], color=nf.GREEN, off=2.6, fs=11)
        nf.arrow(ax, r, mid, eq[0], color=nf.GREEN, off=2.6, fs=11)
        nf.node(ax, 3.4, y, g, r=2.4, fc=col, tc=nf.WHITE if g == "A" else nf.INK, fs=10)
    nf.note(ax, 50, 3.5, t("모델이 무엇이든 이 등식은 늘 성립합니다", "this equality holds for any model whatsoever"))


@nf.figure("conflict-calc", size=(8.5, 3.5))
def conflict_calc(ax, t):
    y = 29
    nf.text(ax, 50, 38, t("B 집단에게 A와 같은 기회 0.60과 정밀도 0.75를 요구하면", "Ask group B for A's opportunity 0.60 and precision 0.75"), bold=True, fs=10.5)
    b1 = nf.box(ax, 8, y, 14, 11, t("기저율\n0.30", "base rate\n0.30"), fc=nf.WHITE)
    b2 = nf.box(ax, 27, y, 14, 11, t("기회\n0.60", "opportunity\n0.60"), fc=nf.WHITE)
    b3 = nf.box(ax, 47, y, 17, 11, t("뽑힌 적임자\n0.18", "selected &\nqualified 0.18"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    b4 = nf.box(ax, 70, y, 14, 11, t("정밀도\n0.75", "precision\n0.75"), fc=nf.WHITE)
    b5 = nf.box(ax, 89, y, 16, 11, t("B의 선발 비율\n0.24", "B selection\n0.24"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    nf.text(ax, 17.5, y, "×", fs=15, bold=True)
    nf.arrow(ax, b2, b3, color=nf.MUTED)
    nf.text(ax, 58.5, y, "÷", fs=15, bold=True)
    nf.arrow(ax, b4, b5, color=nf.MUTED)
    a = nf.box(ax, 89, 6.5, 16, 10, t("A의 선발 비율\n0.40", "A selection\n0.40"), fc=nf.INDIGO_SOFT, ec=CA, bold=True)
    nf.text(ax, 89, 17.5, "≠", fs=22, bold=True, color=nf.RED)
    nf.note(ax, 40, 8, t("기저율이 0.50과 0.30으로 다르면 기회와 정밀도를 같게 맞춰도\n선발 비율은 같을 수 없습니다.",
                         "with base rates 0.50 and 0.30, equal opportunity and precision\nleave the selection rates unequal."))


# ---------------------------------------------------------------- section 4

@nf.figure("proxy-chain", size=(8, 3.1))
def proxy_chain(ax, t):
    g = nf.box(ax, 12, 27, 18, 11, t("집단 열", "group column"), fc=nf.GRAY_SOFT, ec=nf.MUTED, dashed=True)
    nf.line(ax, (5, 22.5), (19, 31.5), color=nf.RED, lw=2.4)
    nf.line(ax, (5, 31.5), (19, 22.5), color=nf.RED, lw=2.4)
    nf.note(ax, 12, 17, t("지웠습니다", "removed"), color=nf.RED)
    z = nf.box(ax, 45, 27, 20, 11, t("우편번호", "postcode"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    m = nf.robot(ax, 76, 27, s=10, label=t("모델", "model"))
    nf.arrow(ax, (21.5, 27), z, t("85% 일치", "agrees 85%"), color=nf.RED, dashed=True, off=3.2)
    nf.arrow(ax, z, m, t("그대로 남음", "still used"), color=nf.INDIGO, off=3.2)
    out = nf.box(ax, 76, 6, 30, 6.5, t("선발 비율 A 0.26 / B 0.08", "selection A 0.26 / B 0.08"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, (76, 15.5), out, color=nf.RED)
    nf.note(ax, 26, 6, t("우편번호가 집단을 대신 알려 줍니다", "the postcode tells the group for it"))


@nf.figure("drop-columns", size=(7.5, 3.5), kind="plot")
def drop_columns(ax, t):
    sel = {"A": [0.29, 0.26, 0.23], "B": [0.05, 0.08, 0.10]}
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, sel["A"], w, color=CA, label=t("A 집단", "group A"))
    ax.bar(x + w / 2, sel["B"], w, color=CB, label=t("B 집단", "group B"))
    for xi in range(3):
        ax.text(xi - w / 2, sel["A"][xi] + 0.008, f"{sel['A'][xi]:.2f}", ha="center", fontsize=10.5)
        ax.text(xi + w / 2, sel["B"][xi] + 0.008, f"{sel['B'][xi]:.2f}", ha="center", fontsize=10.5)
    ax.set_xticks(x, [t("집단 열 포함", "with group column"), t("집단 열 제거", "group column dropped"),
                      t("집단 열 + 우편번호 제거", "group column + postcode dropped")], fontsize=10)
    ax.set_ylim(0, 0.36)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, None, t("선발 비율", "selection rate"))


# ---------------------------------------------------------------- section 5

@nf.figure("threshold-lines", size=(8, 3.3), kind="plot")
def threshold_lines(ax, t):
    th = {"A": {"base": 0.50, "sel": 0.62, "opp": 0.57}, "B": {"base": 0.50, "sel": 0.33, "opp": 0.37}}
    ys = {"A": 1, "B": 0}
    ax.axvline(0.5, color=nf.LINE, lw=1.5, linestyle="--", zorder=1)
    for g in "AB":
        ax.plot([0, 1], [ys[g]] * 2, color=nf.LINE, lw=3, zorder=1, solid_capstyle="round")
    spec = [("base", "o", nf.MUTED, t("기본 (모두 0.50)", "plain model (0.50)")),
            ("sel", "s", nf.INDIGO, t("선발 비율을 같게", "equal selection")),
            ("opp", "^", nf.GREEN, t("기회를 같게", "equal opportunity"))]
    for key, mk, col, lab in spec:
        ax.scatter([th[g][key] for g in "AB"], [ys[g] for g in "AB"], marker=mk, s=110, color=col, zorder=3, label=lab)
    for g in "AB":
        for key, dy in (("sel", 0.17), ("opp", -0.2)):
            ax.text(th[g][key], ys[g] + dy, f"{th[g][key]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_yticks([0, 1], [t("B 집단", "group B"), t("A 집단", "group A")], fontsize=10.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 1.6)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=9.5)
    nf.style(ax, t("합격선(임곗값): 점수가 이 값 이상이면 뽑음", "threshold: selected if the score is at least this"), None, grid=False)


# ---------------------------------------------------------------- section 6

@nf.figure("linkage-match", size=(8.5, 5.0))
def linkage_match(ax, t):
    L = [[t("우편번호", "ZIP"), t("출생", "born"), t("성별", "sex"), t("질환", "cond.")],
         ["10012", "1990", "F", t("있음", "yes")], ["10012", "1990", "M", t("없음", "no")],
         ["10045", "1985", "F", t("없음", "no")], ["10045", "1985", "F", t("있음", "yes")],
         ["10078", "2001", "M", t("없음", "no")]]
    R = [[t("이름", "name"), t("우편번호", "ZIP"), t("출생", "born"), t("성별", "sex")],
         ["Kim", "10012", "1990", "F"], ["Lee", "10045", "1985", "F"], ["Park", "10078", "2001", "M"]]
    ch = 6
    top = 49
    cl = nf.grid(ax, 3, top, L, cell=8, cell_h=ch, fs=9.5, bold={(0, j) for j in range(4)},
                 colors=lambda i, j, v: nf.GRAY_SOFT if i == 0 else (
                     nf.GREEN_SOFT if i in (1, 5) else (nf.AMBER_SOFT if i in (3, 4) else None)))
    cr = nf.grid(ax, 65, top, R, cell=8.5, cell_h=ch, fs=9.5, bold={(0, j) for j in range(4)},
                 colors=lambda i, j, v: nf.GRAY_SOFT if i == 0 else None)
    nf.text(ax, 19, 54.5, t("공개된 표 (이름 없음)", "released table (no names)"), bold=True, fs=10.5)
    nf.text(ax, 82, 54.5, t("공개 명부 (이름 있음)", "public list (with names)"), bold=True, fs=10.5)
    sx, ex = 63.5, 36
    nf.arrow(ax, (sx, cr[1][1][1]), (ex, cl[1][2][1]), color=nf.GREEN, lw=2)
    nf.arrow(ax, (sx, cr[2][1][1]), (ex, cl[3][2][1]), color=nf.AMBER, lw=2)
    nf.arrow(ax, (sx, cr[2][1][1]), (ex, cl[4][2][1]), color=nf.AMBER, lw=2)
    nf.arrow(ax, (sx, cr[3][1][1]), (ex, cl[5][2][1]), color=nf.GREEN, lw=2)
    nf.text(ax, 50, 7, t("Kim: 한 행만 맞음 → 질환 있음   Park: 한 행만 맞음 → 질환 없음", "Kim: one row matches → condition yes   Park: one row matches → no"), fs=9.5, color=nf.GREEN)
    nf.text(ax, 50, 3, t("Lee: 두 행이 맞음 → 어느 쪽인지 알 수 없음", "Lee: two rows match → cannot tell which"), fs=9.5, color=nf.AMBER)


@nf.figure("combos-vs-people", size=(8, 3.4))
def combos_vs_people(ax, t):
    nf.text(ax, 26, 38, t("조합의 수와 사람 수", "combinations and people"), bold=True)
    a = 46
    nf.box(ax, 3 + a / 2, 28, a, 6, t("22,400 가지 조합", "22,400 combinations"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    nf.box(ax, 3 + a * 5000 / 22400 / 2, 18, a * 5000 / 22400, 6, "5,000", fc=nf.INDIGO_SOFT, ec=CA, bold=True, fs=10)
    nf.text(ax, 3 + a * 5000 / 22400 + 2, 18, t("명", "people"), ha="left", fs=10, color=nf.MUTED)
    nf.note(ax, 26, 9, t("조합 = 우편번호 200 × 출생 연도 56 × 성별 2", "combinations = 200 postcodes × 56 birth years × 2 sexes"), fs=9)
    nf.text(ax, 80, 38, t("조합이 혼자뿐인 행", "rows unique in their combination"), bold=True)
    for k in range(100):
        i, j = divmod(k, 10)
        ax.add_patch(Rectangle((71 + j * 2.7, 33 - i * 2.5), 2.4, 2.2, facecolor=nf.RED if k < 80 else nf.GRAY_SOFT,
                               edgecolor="none", zorder=2))
    nf.text(ax, 62, 22, "80%", bold=True, fs=14, color=nf.RED)
    nf.note(ax, 82, 3, t("알려진 300명 중 243명(81%)을 찾아냄", "243 of 300 known people (81%) found"), fs=9)


# ---------------------------------------------------------------- section 7

@nf.figure("coarsen-example", size=(8, 3.6))
def coarsen_example(ax, t):
    nf.text(ax, 26, 40.5, t("일반화: 더 거친 단위로", "Generalisation: coarser units"), bold=True)
    for y, a, b in [(30, "10037", "1003*"), (18, t("1993년", "1993"), t("1990년대", "the 1990s"))]:
        l = nf.box(ax, 10, y, 16, 7.5, a, fc=nf.WHITE, bold=True)
        r = nf.box(ax, 40, y, 18, 7.5, b, fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
        nf.arrow(ax, l, r, color=nf.MUTED)
    nf.note(ax, 26, 8, t("우편번호와 출생 연도 모두 같은 방식", "the same idea for postcode and birth year"))
    ax.plot([54, 54], [3, 40], color=nf.LINE, lw=1.2)
    nf.text(ax, 78, 40.5, t("거칠어지면 그 안에 숨습니다", "coarser data lets people hide"), bold=True)
    nf.person(ax, 63, 22, s=8, color=nf.RED)
    nf.note(ax, 63, 15, t("정확한 값:\n나 혼자", "exact values:\nalone"), fs=9)
    ax.add_patch(Circle((86, 25), 11.5, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, linestyle="--", linewidth=1.3, zorder=0))
    for k, (dx, dy) in enumerate([(-5, 3), (0, 5), (5, 3), (-3, -3), (3, -3)]):
        nf.person(ax, 86 + dx, 24 + dy - 2, s=5, color=nf.MUTED if k else nf.RED)
    nf.note(ax, 86, 9.5, t("거친 값: 최소 k명이 함께", "coarse values: at least k together"), fs=9)


@nf.figure("reid-by-level", size=(8, 3.5), kind="plot")
def reid_by_level(ax, t):
    labels = t(["정확한 우편번호,\n정확한 연도", "정확한 우편번호,\n5년 구간", "10개 우편번호 묶음,\n정확한 연도",
                "10개 우편번호 묶음,\n5년 구간", "10개 우편번호 묶음,\n10년 구간"],
               ["exact postcode,\nexact year", "exact postcode,\n5-year bins", "10-postcode area,\nexact year",
                "10-postcode area,\n5-year bins", "10-postcode area,\n10-year bins"])
    vals = [243, 101, 35, 0, 0]
    ks = [1, 1, 1, 1, 6]
    y = np.arange(5)[::-1]
    ax.barh(y, vals, color=nf.RED, height=0.6)
    for yi, v, k in zip(y, vals, ks):
        ax.text(v + 4, yi, f"{v}", va="center", fontsize=11, fontweight="bold")
        ax.text(420, yi, t(f"가장 작은 묶음 {k}", f"smallest group {k}"), va="center", ha="right", fontsize=9.5, color=nf.MUTED)
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.set_xlim(0, 420)
    nf.style(ax, t("재식별된 사람 (알려진 300명 중)", "people re-identified (of 300 known)"), None)


# ---------------------------------------------------------------- section 8

@nf.figure("noise-error", size=(7, 3.6), kind="plot")
def noise_error(ax, t):
    eps = np.array([0.01, 0.1, 1, 10])
    got = np.array([82.5, 10.9, 0.8, 0.1])
    xs = np.logspace(-2.2, 1.2, 50)
    ax.plot(xs, 1 / xs, color=nf.LINE, lw=2.5, label=t("예상 오차 1/ε", "expected error 1/ε"), zorder=1)
    ax.plot(eps, got, "o", color=nf.RED, ms=8, label=t("실제 평균 절대 오차", "measured mean absolute error"), zorder=3)
    for e, g in zip(eps, got):
        ax.annotate(f"{g:g}", (e, g), textcoords="offset points", xytext=(8, 6), fontsize=10)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.006, 20)
    ax.set_ylim(0.05, 300)
    ax.set_xticks(eps, ["0.01", "0.1", "1", "10"])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    nf.style(ax, t("ε (작을수록 사생활이 더 보호됨)", "ε (smaller = more private)"), t("오차 (명)", "error (people)"))


@nf.figure("epsilon-ratio", size=(7, 3.2), kind="plot")
def epsilon_ratio(ax, t):
    eps = [0.1, 1.0, 10.0]
    ratio = [math.exp(e) for e in eps]
    ax.bar([str(e) for e in eps], ratio, color=[nf.GREEN, nf.AMBER, nf.RED], width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(0.9, 1e5)
    for i, r in enumerate(ratio):
        ax.text(i, r * 1.35, f"{r:,.2f}", ha="center", fontsize=11, fontweight="bold")
    ax.axhline(1, color=nf.MUTED, lw=1, linestyle="--")
    nf.style(ax, "ε", t("답이 나올 확률의 최대 비율 (e^ε)", "largest probability ratio (e^ε)"))


@nf.figure("query-budget", size=(8, 3.6), kind="plot")
def query_budget(ax, t):
    rng = np.random.default_rng(3)
    answers = 25 + rng.laplace(0, 1.0, 100)             # 100 answers, each with epsilon 1 (noise size 1)
    ax.scatter(np.arange(1, 101), answers, s=14, color=nf.INDIGO, alpha=0.7, zorder=3, label=t("ε = 1짜리 답 100개", "100 answers, ε = 1 each"))
    ax.axhline(25, color=nf.GREEN, lw=2, label=t("진짜 개수 25", "true count 25"), zorder=2)
    ax.axhline(answers.mean(), color=nf.RED, lw=2, linestyle="--", zorder=2,
               label=t(f"100개의 평균 {answers.mean():.1f}", f"mean of the 100: {answers.mean():.1f}"))
    ax.set_ylim(18, 34)
    ax.set_xlim(0, 101)
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    nf.style(ax, t("같은 질문을 한 번씩 더 할 때마다 ε를 씀 (모두 합쳐 ε = 100)", "each repeat of the question spends ε (total ε = 100)"),
             t("공개된 값", "released value"))


# ---------------------------------------------------------------- section 9

@nf.figure("checklist-flow", size=(8.5, 3.8))
def checklist_flow(ax, t):
    items = [(t("누가 해를 입나?", "Who could be harmed?"), t("대표성 편향", "representation bias")),
             (t("라벨은 어디서?", "Where do labels come from?"), t("역사적 편향", "historical bias")),
             (t("집단별로, 여러 잣대로 재기", "Measure by group, several ways"), t("세 가지 잣대", "three yardsticks")),
             (t("꼭 필요한 개인정보만?", "Only the data we need?"), t("준식별자 조합", "quasi-identifiers")),
             (t("공개 통계는 안전한가?", "Are published stats safe?"), t("일반화, 잡음", "generalise, add noise")),
             (t("이의 제기 길이 있나?", "Can people appeal?"), t("사람의 검토", "human review"))]
    xs = [17, 50, 83]
    shapes = []
    for k, (q, tag) in enumerate(items):
        x, y = xs[k % 3], 33 if k < 3 else 11
        b = nf.box(ax, x, y, 28, 14, q, fc=nf.WHITE, fs=10)
        nf.badge(ax, x - 12.5, y + 5.5, k + 1)
        nf.note(ax, x, y - 5, tag, fs=9, color=nf.RED)
        shapes.append(b)
    nf.arrow(ax, shapes[0], shapes[1], color=nf.MUTED)
    nf.arrow(ax, shapes[1], shapes[2], color=nf.MUTED)
    ax.plot([83, 83, 17], [26, 22, 22], color=nf.MUTED, lw=1.6, zorder=3, solid_capstyle="butt")
    nf.arrow(ax, (17, 22), (17, 18.2), color=nf.MUTED, gap=0)
    nf.arrow(ax, shapes[3], shapes[4], color=nf.MUTED)
    nf.arrow(ax, shapes[4], shapes[5], color=nf.MUTED)


# ---------------------------------------------------------------- story box

@nf.figure("story-linkage", size=(8.5, 3.7))
def story_linkage(ax, t):
    nf.text(ax, 20, 41, t("건강 기록 13만 5천 명", "135,000 health records"), bold=True, fs=10.5)
    nf.text(ax, 80, 41, t("유권자 명부", "voter list"), bold=True, fs=10.5)
    L = [[t("우편번호", "ZIP"), t("생년월일", "birth date"), t("성별", "sex"), t("건강 기록", "health data")], ["…", "…", "…", "…"]]
    R = [[t("이름", "name"), t("우편번호", "ZIP"), t("생년월일", "birth date"), t("성별", "sex")], ["…", "…", "…", "…"]]
    cl = nf.grid(ax, 3, 36, L, cell=9, cell_h=7, fs=8.5, colors=lambda i, j, v: nf.GRAY_SOFT if i == 0 else (nf.AMBER_SOFT if j < 3 else None))
    cr = nf.grid(ax, 61, 36, R, cell=9, cell_h=7, fs=8.5, colors=lambda i, j, v: nf.GRAY_SOFT if i == 0 else (nf.AMBER_SOFT if j > 0 else None))
    nf.note(ax, 20, 19.5, t("이름은 지웠지만 이 세 칸은 남김", "names removed, these three columns kept"), fs=9)
    nf.note(ax, 80, 19.5, t("이름과 같은 세 칸이 있음", "names plus the same three columns"), fs=9)
    nf.arrow(ax, (21, 17), (46, 8), color=nf.AMBER, lw=2)
    nf.arrow(ax, (79, 17), (54, 8), color=nf.AMBER, lw=2)
    nf.box(ax, 50, 6, 40, 7.5, t("세 칸이 같은 행 = 한 사람의 기록", "same three values = one person's record"), fc=nf.RED_SOFT, ec=nf.RED, fs=9.5, bold=True)


nf.run(__file__)
