# Concept pictures for the notes of "Time series forecasting and speech".
#   python3 content/time-series/media/figures.py              draw every picture (Korean and English)
#   python3 content/time-series/media/figures.py time-split   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (baselines_by_hand.out, forecasting.out,
# speech_features.out) or are computed here (fixed seeds).
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the shop's sales of baselines_by_hand.py: 3 years x 4 seasons
SALES = [10, 14, 8, 20, 12, 15, 10, 22, 14, 18, 11, 24]
TRAIN, TEST = SALES[:8], SALES[8:]
NAIVE = [22, 22, 22, 22]
SEASONAL = [12, 15, 10, 22]
MOVING = [14.75] * 4
LEARNED = [13.76, 16.73, 11.79, 23.64]
# colours with a fixed meaning in this chapter
PAST, PAST_SOFT = nf.BLUE, nf.BLUE_SOFT          # what we know / training
FUTURE, FUTURE_SOFT = nf.AMBER, nf.AMBER_SOFT    # what we must guess / test
SEASONS = lambda t: t(["봄", "여름", "가을", "겨울"], ["spring", "summer", "autumn", "winter"])  # noqa: E731


# ---------------------------------------------------------------- section 0

@nf.figure("forecast-uses", size=(8, 3.8))
def forecast_uses(ax, t):
    for x, s in [(18, t("알고 있는 과거", "the past we know")), (50, t("맞히고 싶은 미래", "the future we want")),
                 (82, t("미리 하는 준비", "the preparation"))]:
        nf.note(ax, x, 44.5, s, fs=10)
    rows = [(36, t("지난 전력 수요", "past power demand"), t("내일의 전력 수요?", "tomorrow's demand?"),
              t("발전소 준비", "power plants")),
            (22, t("지난 매출", "past sales"), t("다음 달 매출?", "next month's sales?"), t("재고 준비", "stock")),
            (8, t("지난 병상 수요", "past bed demand"), t("다음 주 병상 수요?", "next week's beds?"),
             t("병원 인력 준비", "hospital staff"))]
    for y, a, b, c in rows:
        p = nf.box(ax, 18, y, 29, 9, a, fc=PAST_SOFT, ec=PAST)
        q = nf.box(ax, 50, y, 29, 9, b, fc=FUTURE_SOFT, ec=FUTURE)
        r = nf.box(ax, 82, y, 29, 9, c, fc=nf.GREEN_SOFT, ec=nf.GREEN)
        nf.arrow(ax, p, q, color=nf.MUTED)
        nf.arrow(ax, q, r, color=nf.MUTED)


@nf.figure("compare-habit", size=(8, 3.4))
def compare_habit(ax, t):
    base = nf.box(ax, 17, 32, 27, 9, t("단순한 기준선의 오차", "error of a simple baseline"), fc=nf.GRAY_SOFT, ec=nf.MUTED)
    model = nf.box(ax, 17, 11, 27, 9, t("복잡한 모델의 오차", "error of a complex model"), fc=nf.INDIGO_SOFT)
    cmp_ = nf.box(ax, 50, 21.5, 20, 11, t("어느 쪽이\n더 작은가?", "which one\nis smaller?"), fc=FUTURE_SOFT, ec=FUTURE,
                  bold=True)
    win = nf.box(ax, 83, 32, 31, 9, t("모델이 더 작다 → 쓸모 있다", "model smaller → useful"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    lose = nf.box(ax, 83, 11, 31, 9, t("기준선이 더 작다 → 쓸모없다", "baseline smaller → not useful"), fc=nf.RED_SOFT, ec=nf.RED)
    nf.arrow(ax, base, cmp_, color=nf.MUTED)
    nf.arrow(ax, model, cmp_, color=nf.MUTED)
    nf.arrow(ax, cmp_, win, color=nf.GREEN)
    nf.arrow(ax, cmp_, lose, color=nf.RED)
    nf.note(ax, 50, 3.5, t("모델을 만들기 전에 기준선부터 재는 습관입니다", "measure the baseline before you trust a model"))


# ---------------------------------------------------------------- section 1

@nf.figure("baselines-plot", size=(8, 3.9), kind="plot")
def baselines_plot(ax, t):
    x = np.arange(1, 13)
    ax.axvspan(8.5, 12.5, color=FUTURE_SOFT, zorder=0)
    ax.plot(x[:8], TRAIN, marker="o", ms=5, lw=2, color=PAST, label=t("아는 과거 (1~2년차)", "known past (years 1-2)"))
    ax.plot(x[8:], TEST, marker="o", ms=6, lw=0, color=nf.INK, label=t("정답 (3년차)", "answer (year 3)"))
    ax.plot(x[8:], NAIVE, marker="s", ms=4, lw=1.4, ls="--", color=nf.RED, label=t("단순 예측", "naive"))
    ax.plot(x[8:], MOVING, marker="^", ms=4, lw=1.4, ls="--", color=FUTURE, label=t("이동 평균", "moving average"))
    ax.plot(x[8:], SEASONAL, marker="D", ms=4, lw=1.6, ls="--", color=nf.GREEN, label=t("계절 단순 예측", "seasonal naive"))
    ax.set_xticks(x)
    ax.set_xticklabels(SEASONS(t) * 3, fontsize=9)
    ax.set_ylim(0, 33)
    ax.set_xlim(0.5, 12.5)
    for xc, s in [(4.5, t("1년차 · 2년차: 학습", "years 1-2: training")), (10.5, t("3년차: 시험", "year 3: test"))]:
        ax.text(xc if xc > 5 else 4.5, 30.5, s, ha="center", fontsize=10, color=nf.INK)
    ax.axvline(8.5, color=nf.MUTED, lw=1, ls=":")
    ax.legend(frameon=False, ncol=3, loc="lower center", fontsize=9, bbox_to_anchor=(0.5, -0.02))
    nf.style(ax, "", t("매출", "sales"))


@nf.figure("mae-by-hand", size=(8, 3.4))
def mae_by_hand(ax, t):
    cols = SEASONS(t)
    rows = t(["정답", "예측", "실수 크기"], ["answer", "forecast", "mistake"])
    for x0, title, fc, formula, mae in [
            (14, t("단순 예측", "naive"), NAIVE, "(8 + 4 + 11 + 2) ÷ 4", "6.25"),
            (63, t("계절 단순 예측", "seasonal naive"), SEASONAL, "(2 + 3 + 1 + 2) ÷ 4", "2.0")]:
        mist = [abs(f - a) for f, a in zip(fc, TEST)]
        nf.text(ax, x0 + 17, 39.5, title, bold=True)
        nf.grid(ax, x0, 33, [TEST, fc, mist], cell=8.5, cell_h=6, rows=rows, cols=cols, fs=10.5,
                colors=lambda i, j, v: nf.RED_SOFT if i == 2 else (FUTURE_SOFT if i == 0 else None))
        nf.text(ax, x0 + 17, 8, f"MAE = {formula} = {mae}", bold=True, fs=10, color=nf.RED if mae == "6.25" else nf.GREEN)


@nf.figure("which-baseline", size=(8, 3.1))
def which_baseline(ax, t):
    rng = np.random.default_rng(3)
    xs = np.linspace(0, 1, 49)
    for x0, title, ys, verdict, col in [
            (5, t("되풀이 무늬가 있는 데이터", "data with a repeating pattern"),
             np.sin(xs * 4 * 2 * np.pi), t("계절 단순 예측이 강하다", "seasonal naive is strong"), nf.GREEN),
            (55, t("무늬가 없는 데이터", "data with no pattern"),
             np.cumsum(rng.normal(0, 0.35, 49)) * 0.6, t("단순 예측·이동 평균이 강하다", "naive or moving average is strong"),
             nf.BLUE)]:
        ax.add_patch(Rectangle((x0, 9), 40, 22, facecolor=nf.WHITE, edgecolor=nf.LINE, lw=1.2, zorder=1))
        ys = (ys - ys.mean()) / (np.abs(ys - ys.mean()).max() * 1.15) * 8 + 20
        ax.plot(x0 + 2 + xs * 36, ys, color=nf.INDIGO, lw=2, zorder=3)
        nf.text(ax, x0 + 20, 35, title, bold=True, fs=10.5)
        nf.text(ax, x0 + 20, 4, verdict, fs=10.5, color=col, bold=True)


# ---------------------------------------------------------------- section 2

@nf.figure("time-split", size=(8, 3.8))
def time_split(ax, t):
    leak = {2, 5, 7, 10}                                # test cells picked at random (an example shuffle)
    nf.text(ax, 5, 43, t("무작위로 섞어 나누면", "split at random"), bold=True, ha="left")
    nf.grid(ax, 11, 40, [SALES], cell=6.5, fs=10.5, colors=lambda i, j, v: FUTURE_SOFT if j in leak else PAST_SOFT)
    nf.text(ax, 50, 28.5, t("시험 칸의 앞뒤 값을 학습에서 이미 봄 → 거짓으로 좋은 결과", "test cells have training cells on both sides → falsely good"),
            fs=10, color=nf.RED, bold=True)
    nf.text(ax, 5, 21, t("시간 순서로 나누면", "split in time order"), bold=True, ha="left")
    nf.grid(ax, 11, 18, [SALES], cell=6.5, fs=10.5, colors=lambda i, j, v: PAST_SOFT if j < 8 else FUTURE_SOFT)
    nf.text(ax, 50, 6.5, t("시험은 항상 학습보다 나중 → 정직한 점수", "test always after training → an honest score"), fs=10,
            color=nf.GREEN, bold=True)
    ax.add_patch(Rectangle((75, 41.8), 3, 2.6, facecolor=PAST_SOFT, edgecolor=nf.LINE))
    nf.text(ax, 79.5, 43.1, t("학습", "train"), fs=9.5, ha="left")
    ax.add_patch(Rectangle((88, 41.8), 3, 2.6, facecolor=FUTURE_SOFT, edgecolor=nf.LINE))
    nf.text(ax, 92.5, 43.1, t("시험", "test"), fs=9.5, ha="left")


@nf.figure("peek-vs-honest", size=(8, 2.9))
def peek_vs_honest(ax, t):
    nf.text(ax, 26, 32.5, t("미래를 훔쳐보면", "peeking at the future"), bold=True, color=nf.RED)
    a = nf.box(ax, 9, 20, 13, 9, t("어제", "yesterday"), fc=PAST_SOFT, ec=PAST)
    b = nf.box(ax, 26, 20, 13, 9, t("오늘 ?", "today ?"), fc=FUTURE_SOFT, ec=FUTURE, bold=True)
    c = nf.box(ax, 43, 20, 13, 9, t("내일", "tomorrow"), fc=PAST_SOFT, ec=PAST)
    nf.arrow(ax, a, b, rad=0.0, color=nf.MUTED, gap=0.3)
    nf.arrow(ax, c, b, color=nf.MUTED, gap=0.3)
    nf.note(ax, 26, 9, t("앞뒤를 알면 너무 쉽다", "knowing both sides is too easy"), fs=10)
    nf.text(ax, 75, 32.5, t("실제 상황", "the real situation"), bold=True, color=nf.GREEN)
    d = nf.box(ax, 58, 20, 13, 9, t("그제", "2 days ago"), fc=PAST_SOFT, ec=PAST)
    e = nf.box(ax, 75, 20, 13, 9, t("어제", "yesterday"), fc=PAST_SOFT, ec=PAST)
    f = nf.box(ax, 92, 20, 13, 9, t("내일 ?", "tomorrow ?"), fc=FUTURE_SOFT, ec=FUTURE, bold=True)
    nf.arrow(ax, d, e, color=nf.MUTED, gap=0.3)
    nf.arrow(ax, e, f, color=nf.MUTED, gap=0.3)
    nf.note(ax, 76, 9, t("지금까지의 과거만 알고 맞힌다", "we only know the past up to now"), fs=10)
    ax.plot([50.5, 50.5], [4, 34], color=nf.LINE, lw=1.2, ls="--")



# ---------------------------------------------------------------- section 3

A_W, B_W = 0.988, 1.905                                  # learned by baselines_by_hand.py


@nf.figure("ar-pairs", size=(7, 3.6), kind="plot")
def ar_pairs(ax, t):
    pairs = [(10, 12), (14, 15), (8, 10), (20, 22)]
    xs = np.array([6, 24])
    ax.plot(xs, A_W * xs + B_W, color=nf.GREEN, lw=2.2, label=t("학습된 직선", "the learned line"))
    ax.scatter(*zip(*pairs), s=60, color=PAST, zorder=3, label=t("학습용 짝", "training pairs"))
    for (x, y), dx, dy in zip(pairs, (-0.2, 0.5, -0.2, -2.3), (1.4, -2.0, 1.4, 0.6)):
        ax.annotate(f"({x}, {y})", (x, y), xytext=(x + dx, y + dy), fontsize=10, color=nf.INK)
    ax.text(14.5, 6.5, t("지금 값 = 0.988 × (4단계 전 값) + 1.905", "value = 0.988 × (value 4 steps earlier) + 1.905"),
            fontsize=10.5, color=nf.GREEN, ha="center")
    ax.set_xlim(6, 24)
    ax.set_ylim(5, 26)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, t("4단계 전 값", "value 4 steps earlier"), t("지금 값", "value now"))


@nf.figure("ar-forecast", size=(8, 3.1))
def ar_forecast(ax, t):
    rows = t(["입력: 2년차 값", "× 0.988 + 1.905", "예측", "정답", "실수 크기"],
             ["input: year 2", "× 0.988 + 1.905", "forecast", "answer", "mistake"])
    vals = [SEASONAL, ["→"] * 4, LEARNED, TEST, [0.24, 1.27, 0.79, 0.36]]
    nf.grid(ax, 31, 34.5, vals, cell=11, cell_h=6, rows=rows, cols=SEASONS(t), fs=10.5,
            colors=lambda i, j, v: {0: PAST_SOFT, 2: nf.GREEN_SOFT, 3: FUTURE_SOFT, 4: nf.RED_SOFT}.get(i))
    nf.box(ax, 89, 20, 17, 12, "MAE\n0.664", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.note(ax, 89, 9.5, t("계절 단순 예측은 2.000", "seasonal naive: 2.000"), fs=9.5)


@nf.figure("ar-ranking", size=(7, 2.9), kind="plot")
def ar_ranking(ax, t):
    names = t(["단순 예측", "이동 평균", "계절 단순 예측", "선형 자기회귀"],
              ["naive", "moving average", "seasonal naive", "linear autoregression"])
    vals = [6.25, 4.25, 2.0, 0.664]
    ys = np.arange(4)[::-1]
    ax.barh(ys, vals, color=[nf.MUTED, nf.MUTED, nf.MUTED, nf.GREEN], height=0.6)
    for y, v in zip(ys, vals):
        ax.text(v + 0.1, y, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 7.3)
    nf.style(ax, t("MAE (작을수록 좋습니다)", "MAE (smaller is better)"))


# ---------------------------------------------------------------- section 4

@nf.figure("series-parts", size=(8, 4.2), kind="plot")
def series_parts(ax, t):
    rng = np.random.default_rng(7)
    h = np.arange(0, 168)
    daily = 3 * np.sin(2 * np.pi * h / 24)
    weekly = 1.5 * np.sin(2 * np.pi * h / 168)
    noise = rng.normal(0, 0.5, h.size)
    total = 10 + daily + weekly + noise
    rows = [(26, total - 10, nf.INK, t("전부 더한 것", "all added together")),
            (16, daily, nf.BLUE, t("24시간 파동 (크기 3)", "24-hour wave (size 3)")),
            (8, weekly, nf.GREEN, t("168시간 파동 (크기 1.5)", "168-hour wave (size 1.5)")),
            (1, noise, nf.RED, t("무작위 잡음 (표준편차 0.5)", "random noise (std 0.5)"))]
    for off, y, col, _ in rows:
        ax.plot(h, off + y, color=col, lw=1.6)
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[3] for r in rows], fontsize=10)
    ax.set_xticks(range(0, 169, 24))
    ax.set_xlim(0, 168)
    ax.set_ylim(-3, 32)
    nf.style(ax, t("시간 (한 주 = 168시간)", "hours (one week = 168 hours)"))
    ax.grid(False, axis="y")


@nf.figure("window-split", size=(8, 3.6))
def window_split(ax, t):
    nf.text(ax, 50, 41, t("모델이 보는 것: 직전 48시간 → 다음 한 시간", "what the model sees: the last 48 hours → the next hour"),
            bold=True, fs=10.5)
    a = nf.box(ax, 28, 30, 36, 9, t("직전 48시간", "the last 48 hours"), fc=PAST_SOFT, ec=PAST)
    b = nf.box(ax, 70, 30, 24, 9, t("다음 한 시간", "the next hour"), fc=FUTURE_SOFT, ec=FUTURE)
    nf.arrow(ax, a, b, t("예측", "predict"), color=nf.MUTED)
    nf.note(ax, 50, 21.5, t("한 시간씩 밀면서 되풀이해 구간 1,968개를 만듭니다", "slide one hour at a time: 1,968 windows"), fs=10)
    ax.add_patch(Rectangle((5, 8), 72, 7, facecolor=PAST_SOFT, edgecolor=PAST, lw=1.4))
    ax.add_patch(Rectangle((77, 8), 18, 7, facecolor=FUTURE_SOFT, edgecolor=FUTURE, lw=1.4))
    nf.text(ax, 41, 11.5, t("학습: 앞 80% (1,574개 구간)", "training: first 80% (1,574 windows)"), fs=10)
    nf.text(ax, 86, 11.5, t("시험 394개", "test: 394"), fs=10)
    nf.note(ax, 50, 3.5, t("시간 순서대로: 시험은 가장 나중 20%", "in time order: the test is the last 20%"), fs=10)


@nf.figure("noise-floor", size=(7, 3.5), kind="plot")
def noise_floor(ax, t):
    x = np.linspace(-1.8, 1.8, 400)
    pdf = np.exp(-0.5 * (x / 0.5) ** 2) / (0.5 * np.sqrt(2 * np.pi))
    ax.fill_between(x, pdf, color=nf.RED_SOFT)
    ax.plot(x, pdf, color=nf.RED, lw=2)
    floor = 0.5 * np.sqrt(2 / np.pi)
    for sgn in (-1, 1):
        ax.axvline(sgn * floor, color=nf.GREEN, lw=2, ls="--")
    ax.annotate("", xy=(-floor, 0.25), xytext=(floor, 0.25), arrowprops=dict(arrowstyle="<->", color=nf.GREEN, lw=1.6))
    ax.text(0, 0.1, f"±{floor:.3f}", ha="center", fontsize=11, color=nf.GREEN, fontweight="bold",
            bbox=dict(facecolor=nf.RED_SOFT, edgecolor="none", pad=1.5))
    ax.text(1.8, 0.93, t("잡음의 표준편차 0.5", "noise standard deviation 0.5"), ha="right", fontsize=10, color=nf.INK)
    ax.text(1.8, 0.84, t("평균 크기 = 0.5 × √(2 ÷ π) = 0.399", "average size = 0.5 × √(2 ÷ π) = 0.399"), ha="right",
            fontsize=10, color=nf.GREEN)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-1.8, 1.8)
    ax.set_yticks([])
    nf.style(ax, t("잡음 값", "noise value"), t("나올 가능성", "how likely"))


@nf.figure("hour-vs-yesterday", size=(8, 2.9))
def hour_vs_yesterday(ax, t):
    ax.plot([4, 96], [14, 14], color=nf.LINE, lw=2, zorder=1)
    for x, label, col, (lx, ly, ha) in [(8, t("어제 같은 시간", "same hour yesterday"), nf.MUTED, (3, 21.5, "left")),
                                         (79, t("바로 전 시간", "last hour"), nf.BLUE, (79, 8, "center")),
                                         (92, t("맞힐 시간", "hour to predict"), FUTURE, (97, 21.5, "right"))]:
        nf.node(ax, x, 14, r=2.2, fc=col)
        nf.text(ax, lx, ly, label, fs=10, ha=ha)
    ax.annotate("", xy=(90, 27.5), xytext=(10, 27.5), arrowprops=dict(arrowstyle="<->", color=nf.RED, lw=1.8))
    nf.text(ax, 50, 33, t("24시간 떨어짐: 주간 파동의 변화와 잡음 두 번이 끼어듭니다", "24 hours apart: the weekly wave changes and noise enters twice"),
            fs=10.5, color=nf.RED, bold=True)
    nf.note(ax, 40, 3, t("1시간 떨어짐: 파동이 매끄러워 거의 변하지 않습니다", "1 hour apart: the wave is smooth, so it barely changes"), fs=10, color=nf.BLUE)


@nf.figure("forecast-mae-bars", size=(8, 3.9), kind="plot")
def forecast_mae_bars(ax, t):
    names = t(["이동 평균 (24시간)", "계절 평균 (이틀)", "계절 단순 예측", "단순 예측", "GRU", "선형 자기회귀", "잡음 바닥 (최선)"],
              ["moving average (24 h)", "seasonal average (2 days)", "seasonal naive", "naive", "GRU", "linear autoregression",
               "noise floor (best possible)"])
    vals = [1.986, 1.159, 0.932, 0.745, 0.531, 0.435, 0.399]
    cols = [nf.MUTED] * 4 + [nf.BLUE, nf.GREEN, nf.AMBER]
    ys = np.arange(7)[::-1]
    ax.barh(ys, vals, color=cols, height=0.62)
    ax.axvline(0.399, color=nf.AMBER, lw=1.5, ls="--")
    for y, v in zip(ys, vals):
        ax.text(v + 0.03, y, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlim(0, 2.3)
    nf.style(ax, t("MAE (작을수록 좋습니다)", "MAE (smaller is better)"))


# ---------------------------------------------------------------- section 5

@nf.figure("waveform-frames", size=(8, 3.9))
def waveform_frames(ax, t):
    k = np.arange(0, 70, 0.1)                              # the first 70 ms of a 120 Hz voiced sound
    wave = np.sin(2 * np.pi * 0.120 * k) + 0.6 * np.sin(2 * np.pi * 0.240 * k + 1) + 0.35 * np.sin(2 * np.pi * 0.600 * k)
    per_ms = 1.2
    ax.plot(8 + k * per_ms, 38 + wave * 2.6, color=nf.INDIGO, lw=1.3, zorder=3)
    nf.text(ax, 50, 46.5, t("파형: 0.3초 × 8,000 표본/초 = 숫자 2,400개", "waveform: 0.3 s × 8,000 samples/s = 2,400 numbers"),
            bold=True, fs=10.5)
    nf.note(ax, 50, 32, t("(앞 70 ms만 확대해서 그렸습니다)", "(only the first 70 ms, enlarged)"), fs=9.5)
    for i, y in enumerate((24, 18, 12)):
        x0 = 8 + i * 10 * per_ms
        ax.add_patch(Rectangle((x0, y - 2.4), 25 * per_ms, 4.8, facecolor=FUTURE_SOFT, edgecolor=FUTURE, lw=1.3, zorder=2))
        nf.text(ax, x0 + 12.5 * per_ms, y, t(f"구간 {i + 1}  (25 ms)", f"frame {i + 1}  (25 ms)"), fs=10)
    ax.annotate("", xy=(8 + 12, 28.3), xytext=(8, 28.3), arrowprops=dict(arrowstyle="<->", color=nf.RED, lw=1.4))
    nf.text(ax, 8 + 6, 29.8, "10 ms", fs=9.5, color=nf.RED)
    nf.text(ax, 70, 22, t("구간 하나 = 25 ms (표본 200개)", "one frame = 25 ms (200 samples)"), fs=10, ha="left")
    nf.text(ax, 70, 16.5, t("10 ms마다 새 구간 시작", "a new frame every 10 ms"), fs=10, ha="left")
    nf.text(ax, 70, 11, t("0.3초 전체에서 28개 구간", "28 frames in the whole 0.3 s"), fs=10.5, ha="left", bold=True)
    nf.note(ax, 50, 3, t("구간마다 푸리에 변환 → 28 × 101 표 = 스펙트로그램", "a Fourier transform per frame → a 28 × 101 table = the spectrogram"),
            fs=10)


@nf.figure("harmonics-formants", size=(8, 3.7), kind="plot")
def harmonics_formants(ax, t):
    f = np.linspace(0, 2000, 800)
    env = lambda x: np.exp(-0.5 * ((x - 730) / 160) ** 2) + 0.85 * np.exp(-0.5 * ((x - 1090) / 170) ** 2) + 0.04  # noqa: E731
    harm = np.arange(120, 2001, 120)
    ax.vlines(harm, 0, env(harm), color=nf.INDIGO, lw=2.2, label=t("배음: 120 Hz의 배수", "harmonics: multiples of 120 Hz"))
    ax.plot(f, env(f), color=nf.AMBER, lw=2.4, ls="--", label=t("입 모양이 만든 공명 (포먼트)", "resonance of the mouth (formants)"))
    ax.set_xticks([0, 500, 730, 1090, 1500, 2000])
    ax.set_yticks([])
    ax.set_ylim(0, 1.35)
    ax.set_xlim(0, 2000)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, t("주파수 (Hz), 모음 /a/", "frequency (Hz), vowel /a/"), t("세기", "strength"))


@nf.figure("mel-bands", size=(8, 3.6), kind="plot")
def mel_bands(ax, t):
    hz_to_mel = lambda h: 2595 * np.log10(1 + h / 700)           # noqa: E731
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)           # noqa: E731
    edges = mel_to_hz(np.linspace(hz_to_mel(100), hz_to_mel(4000), 22))
    cols = [nf.BLUE, nf.INDIGO]
    for b in range(20):
        ax.fill([edges[b], edges[b + 1], edges[b + 2]], [0, 1, 0], color=cols[b % 2], alpha=0.35, lw=0)
        ax.plot([edges[b], edges[b + 1], edges[b + 2]], [0, 1, 0], color=cols[b % 2], lw=1.2)
    ax.set_xlim(0, 4000)
    ax.set_ylim(0, 1.6)
    ax.set_yticks([])
    first = ", ".join(f"{e:.0f}" for e in edges[:4])
    ax.annotate(t(f"처음 경계: {first} Hz\n낮은 쪽은 촘촘하고", f"first edges: {first} Hz\nnarrow at the low end"), xy=(250, 1.0),
                xytext=(900, 1.3), fontsize=10, ha="left", va="center", arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.text(3300, 1.28, t("높은 쪽은 넓습니다", "wide at the high end"), fontsize=10, ha="center", va="center")
    ax.annotate("", xy=(3900, 1.12), xytext=(2750, 1.12), arrowprops=dict(arrowstyle="<->", color=nf.MUTED))
    nf.style(ax, t("주파수 (Hz): 삼각형 20개가 대역 20개", "frequency (Hz): 20 triangles = 20 bands"), t("대역의 반응", "band weight"))


@nf.figure("speech-pipeline", size=(8.5, 3.4))
def speech_pipeline(ax, t):
    steps = [(t("파형", "waveform"), t("숫자 2,400개", "2,400 numbers"), t("0.3초, 초당 8,000번", "0.3 s, 8,000/s")),
             (t("스펙트로그램", "spectrogram"), "28 × 101", t("25 ms 구간 + 푸리에 변환", "25 ms frames + Fourier")),
             (t("로그 멜 에너지", "log mel energies"), t("숫자 20개", "20 numbers"), t("삼각형 20개로 묶기", "20 triangles")),
             ("MFCC", t("숫자 8개", "8 numbers"), t("코사인 변환, 앞 8개", "cosine transform, first 8"))]
    boxes = []
    for i, (name, size, how) in enumerate(steps):
        x = 12 + i * 25.3
        nf.badge(ax, x - 9, 37.5, i + 1)
        b = nf.box(ax, x, 27, 21, 15, f"{name}\n{size}", fc=[PAST_SOFT, PAST_SOFT, nf.INDIGO_SOFT, nf.GREEN_SOFT][i],
                   ec=[PAST, PAST, nf.INDIGO, nf.GREEN][i], bold=True, fs=10.5)
        boxes.append(b)
        nf.note(ax, x, 14, how, fs=9.5)
    for a, b in zip(boxes, boxes[1:]):
        nf.arrow(ax, a, b, color=nf.MUTED)
    nf.note(ax, 50, 5, t("스펙트로그램에서 20개, 8개로 줄이면 음높이의 세부는 사라지고 모음의 모양이 남습니다", "from the spectrogram down to 20 and then 8 numbers, pitch details fade and the vowel shape stays"), fs=10)


@nf.figure("pitch-train-test", size=(8, 2.4))
def pitch_train_test(ax, t):
    px = lambda hz: 6 + (hz - 80) / 200 * 88                  # noqa: E731
    ax.plot([5, 95], [12, 12], color=nf.INK, lw=1.6)
    ax.add_patch(Rectangle((px(100), 9), px(140) - px(100), 6, facecolor=PAST_SOFT, edgecolor=PAST, lw=1.4, zorder=2))
    ax.add_patch(Rectangle((px(200), 9), px(260) - px(200), 6, facecolor=FUTURE_SOFT, edgecolor=FUTURE, lw=1.4, zorder=2))
    for hz in (100, 140, 200, 260):
        nf.text(ax, px(hz), 4.5, str(hz), fs=10)
    nf.text(ax, 96, 4.5, "Hz", fs=10, ha="left")
    nf.text(ax, (px(100) + px(140)) / 2, 20.5, t("학습: 낮은 목소리", "training: low voices"), fs=10.5, bold=True, color=PAST)
    nf.text(ax, (px(200) + px(260)) / 2, 20.5, t("시험: 높은 목소리", "test: high voices"), fs=10.5, bold=True, color="#b26a00")
    nf.arrow(ax, (px(145), 12), (px(195), 12), t("처음 보는 음높이", "unseen pitches"), color=nf.RED, off=3.2, fs=10)


@nf.figure("feature-accuracy", size=(7, 3.3), kind="plot")
def feature_accuracy(ax, t):
    rows = [(t("원래 스펙트럼 (101개)", "spectrum (101 numbers)"), 0.947, 1.000, 0.965),
            (t("로그 멜 에너지 (20개)", "log mel energies (20)"), 1.000, 1.000, 1.000),
            (t("MFCC (8개)", "MFCC (8 numbers)"), 0.973, 0.987, 0.983)]
    for y, (name, lo, hi, mean) in zip((2, 1, 0), rows):
        ax.plot([lo, hi], [y, y], color=nf.MUTED, lw=5, solid_capstyle="round", alpha=0.5)
        ax.plot(mean, y, "o", ms=11, color=nf.GREEN, zorder=3)
        ax.text(mean, y + 0.28, f"{mean:.3f}", ha="center", fontsize=10)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_ylim(-0.6, 2.7)
    ax.set_xlim(0.93, 1.01)
    nf.style(ax, t("시험 정확도: 점 = 평균, 굵은 선 = 가장 나쁠 때~가장 좋을 때", "test accuracy: dot = mean, bar = worst to best"))


@nf.figure("asr-steps", size=(8.5, 3.8))
def asr_steps(ax, t):
    steps = [(t("로그 멜\n스펙트로그램", "log-mel\nspectrogram"), t("소리를 약 25 ms\n구간으로 자른다", "cut the sound into\n~25 ms frames")),
             (t("음향 모델", "acoustic model"), t("구간을 글자나\n단어 조각에 대응", "map frames to letters\nor word pieces")),
             (t("CTC 또는\n어텐션 학습", "CTC or\nattention"), t("소리와 글자의 길이가\n달라도 학습", "learn although the\nlengths differ")),
             (t("언어 모델", "language model"), t("비슷한 소리 후보 중\n알맞은 문장을 고른다", "choose the fitting one\namong similar sounds"))]
    boxes = []
    for i, (name, how) in enumerate(steps):
        x = 12 + i * 25.3
        nf.badge(ax, x - 9, 36, i + 1)
        boxes.append(nf.box(ax, x, 26, 21, 13, name, fc=nf.INDIGO_SOFT, bold=True, fs=10.5))
        nf.note(ax, x, 15, how, fs=9.5)
    for a, b in zip(boxes, boxes[1:]):
        nf.arrow(ax, a, b, color=nf.MUTED)
    nf.note(ax, 45, 4.8, t("비슷하게 들리는 후보:", "similar-sounding candidates:"), fs=10, ha="right")
    nf.box(ax, 62, 4.8, 22, 6, '"recognise speech"', fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.box(ax, 87, 4.8, 22, 6, '"wreck a nice beach"', fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)



# ---------------------------------------------------------------- the story box: Richardson's "forecast factory"
# Facts used are the ones in the story text: his hand calculation started from the observations of the morning of
# 20 May 1910, and he imagined a huge hall with tens of thousands of human calculators (told as 64,000).

@nf.figure("story-forecast-factory", size=(8.5, 3.6))
def story_forecast_factory(ax, t):
    left = nf.box(ax, 11, 24, 19, 14, t("1910년 5월 20일\n아침의 관측값", "observations of\nthe morning of\n20 May 1910"), fc=PAST_SOFT, ec=PAST)
    ax.add_patch(Rectangle((27, 6), 46, 36, facecolor=nf.GRAY_SOFT, edgecolor=nf.MUTED, lw=1.4, ls="--", zorder=1))
    nf.text(ax, 50, 38, t("상상 속의 \"예보 공장\"", "the imagined \"forecast factory\""), bold=True, fs=10.5)
    for r, y in enumerate((11.5, 19.5, 27.5)):
        for c in range(7):
            nf.person(ax, 33 + c * 5.7, y, s=6, color=nf.INDIGO)
    right = nf.box(ax, 89, 24, 19, 14, t("6시간 뒤의\n기압 변화", "pressure change\n6 hours later"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, left, (27, 24), color=nf.MUTED)
    nf.arrow(ax, (73, 24), right, color=nf.MUTED)
    nf.note(ax, 50, 2.5, t("계산원이 수만 명(전해지는 이야기로는 64,000명) 있어야 제때 끝낼 수 있다고 상상했습니다",
                           "he imagined tens of thousands of human calculators (64,000, as the story goes) to finish in time"), fs=9.5)


nf.run(__file__)
