# Concept pictures for the notes of "Robots: localization and mapping".
#   python3 content/robotics/media/figures.py              draw every picture (Korean and English)
#   python3 content/robotics/media/figures.py drift-map    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (kalman_1d.out, localization.out, occupancy_grid.out)
# or are computed here (fixed seeds, numpy only).
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, Polygon, Rectangle, Wedge

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# colours with a fixed meaning in this chapter
C_TRUTH = nf.INK        # the true value / true path
C_WHEEL = nf.RED        # wheels only: dead reckoning
C_SENSOR = nf.AMBER     # the sensor
C_FILTER = nf.BLUE      # the Kalman filter's belief
C_PARTICLE = nf.GREEN   # particles

# kalman_1d.out: first two steps and the summary
P0, STEP1_WHEEL, STEP1_SENSOR = 0.0, 1.09, 1.18
Q, R = 0.01, 0.25                                   # variance of a wheel step (0.1 m) and of the sensor (0.5 m)
STEP1_TRUE = 1.02


# ---------------------------------------------------------------- section 0

@nf.figure("blind-walk", size=(8, 3.3))
def blind_walk(ax, t):
    xs = [9, 31, 53, 75]
    radii = [1.6, 4.5, 8.5, 12.5]
    titles = t(["출발", "몇 걸음", "열 걸음쯤", "벽을 짚음"], ["start", "a few steps", "about ten steps", "touch the wall"])
    y = 22
    ax.plot([3, 97], [y - 5.5, y - 5.5], color=nf.LINE, lw=2, zorder=1)
    for k, (x, r) in enumerate(zip(xs, radii)):
        last = k == 3
        ax.add_patch(Circle((x, y), r if not last else 3.0, facecolor=nf.GREEN_SOFT if last else nf.AMBER_SOFT,
                            edgecolor=nf.GREEN if last else nf.AMBER, linestyle="--", linewidth=1.4, zorder=1))
        nf.node(ax, x, y, r=1.1, fc=nf.INK)
        nf.text(ax, x, 5, titles[k], fs=10, bold=True)
        if k < 3:
            nf.arrow(ax, (x + radii[k] + 1.5, y), (xs[k + 1] - (radii[k + 1] if k < 2 else 3.0) - 1.5, y), color=nf.MUTED, lw=1.4)
    ax.add_patch(Rectangle((90, 8), 3.5, 30, facecolor=nf.GRAY_SOFT, edgecolor=nf.MUTED, linewidth=1.5, zorder=2))
    nf.arrow(ax, (80, y), (89.3, y), color=nf.GREEN, lw=2)
    nf.note(ax, 31, 38.3, t("점선 원 = \"이쯤에 있겠지\"의 불확실한 정도", "dashed circle = how unsure \"about here\" is"))
    nf.note(ax, 75, 38.3, t("바로잡힘", "corrected"), color=nf.GREEN)


@nf.figure("story-longitude", size=(8, 3.6))
def story_longitude(ax, t):
    # left: the Earth seen from above, cut into 24 slices of 15 degrees
    cx, cy, rad = 24, 24, 17
    for k in range(24):
        ax.add_patch(Wedge((cx, cy), rad, k * 15, (k + 1) * 15, facecolor=nf.AMBER_SOFT if k in (0, 1) else nf.WHITE,
                           edgecolor=nf.LINE, linewidth=1, zorder=1))
    ax.add_patch(Circle((cx, cy), rad, fill=False, edgecolor=nf.MUTED, linewidth=1.6, zorder=2))
    nf.node(ax, cx + rad, cy, r=1.4, fc=nf.INDIGO)
    nf.text(ax, cx + rad + 1.6, cy - 3.6, t("출발한 항구", "home port"), fs=9.5, ha="left", color=nf.INDIGO)
    a = math.radians(30)
    nf.node(ax, cx + rad * math.cos(a), cy + rad * math.sin(a), r=1.4, fc=nf.RED)
    nf.text(ax, cx + rad * math.cos(a) + 1.2, cy + rad * math.sin(a) + 3.2, t("배", "ship"), fs=9.5, ha="left",
            color=nf.RED)
    nf.text(ax, cx - 3, cy, t("한 칸 = 15도\n= 1시간", "one slice = 15°\n= 1 hour"), fs=10, bold=True, bg=nf.WHITE)
    nf.note(ax, cx, 3.8, t("지구는 한 시간에 15도씩 돕니다", "the Earth turns 15° in one hour"))
    # right: from clock difference to longitude
    b1 = nf.box(ax, 66, 37, 28, 8, t("항구의 시각을 알려 주는 시계", "home port's clock"),
                fc=nf.INDIGO_SOFT, fs=10)
    b2 = nf.box(ax, 66, 24, 28, 8, t("배가 있는 곳의 정오와의 차이", "gap to local noon"),
                fc=nf.WHITE, fs=10)
    b3 = nf.box(ax, 66, 11, 28, 8, t("시간 차이 × 15도 = 경도", "hours × 15° = longitude"),
                fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
    nf.arrow(ax, b1, b2, color=nf.MUTED)
    nf.arrow(ax, b2, b3, color=nf.MUTED)
    nf.text(ax, 89, 24, t("예: 2시간\n→ 30도", "e.g. 2 hours\n→ 30°"), fs=9.5, color=nf.GREEN, bold=True)


# ---------------------------------------------------------------- section 1

@nf.figure("sense-plan-act", size=(8.5, 3.8))
def sense_plan_act(ax, t):
    names = t(["센서", "인식", "위치 추정과\n지도 작성", "계획", "제어", "구동기"],
              ["sensor", "perception", "localization\nand mapping", "planning", "control", "actuator"])
    xs = [9.5 + 16.2 * k for k in range(6)]
    boxes = []
    for k, (x, s) in enumerate(zip(xs, names)):
        here = k < 3
        boxes.append(nf.box(ax, x, 21, 14, 11, s, fc=nf.AMBER_SOFT if here else nf.GRAY_SOFT,
                            ec=nf.AMBER if here else nf.MUTED, fs=10.5))
    for a, b in zip(boxes, boxes[1:]):
        nf.arrow(ax, a, b, color=nf.INK, lw=1.6)
    world = nf.cloud(ax, 50, 40, w=26, h=9, s=t("세계", "the world"))
    nf.arrow(ax, (xs[5], 27.5), (64, 38), color=nf.MUTED, rad=0.3, dashed=True)
    nf.arrow(ax, (36, 38), (xs[0], 27.5), color=nf.MUTED, rad=0.3, dashed=True)
    nf.line(ax, (xs[0] - 7, 10), (xs[2] + 7, 10), color=nf.AMBER, lw=2.5)
    nf.line(ax, (xs[3] - 7, 10), (xs[5] + 7, 10), color=nf.MUTED, lw=2.5)
    nf.text(ax, xs[1], 5.2, t("이 장: 내가 어디에 있고 주변이 어떤가", "this chapter: where am I, what is around me"),
            fs=10, bold=True)
    nf.text(ax, xs[4], 5.2, t("다음 장: 계획과 제어", "next chapter: planning and control"), fs=10, color=nf.MUTED)


@nf.figure("pose-and-joints", size=(8, 3.6))
def pose_and_joints(ax, t):
    # left: a wheeled robot and its pose (x, y, heading)
    ox, oy = 8, 7
    nf.arrow(ax, (ox - 3, oy), (44, oy), color=nf.MUTED, lw=1.2)
    nf.arrow(ax, (ox, oy - 3), (ox, 40), color=nf.MUTED, lw=1.2)
    nf.text(ax, 44.5, oy - 2.8, "x", fs=10, color=nf.MUTED)
    nf.text(ax, ox - 2.8, 40, "y", fs=10, color=nf.MUTED)
    rx, ry, th = 30, 22, math.radians(40)
    c, s = math.cos(th), math.sin(th)
    body = [(rx + c * u - s * v, ry + s * u + c * v) for u, v in [(-6, -4), (6, -4), (6, 4), (-6, 4)]]
    ax.add_patch(Polygon(body, closed=True, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INDIGO, linewidth=1.6, zorder=3))
    nf.arrow(ax, (rx, ry), (rx + 11 * c, ry + 11 * s), color=nf.RED, lw=2, gap=0)
    nf.node(ax, rx, ry, r=1.1, fc=nf.INDIGO)
    ax.plot([rx, rx], [oy, ry], color=nf.LINE, lw=1.2, linestyle="--", zorder=1)
    ax.plot([ox, rx], [ry, ry], color=nf.LINE, lw=1.2, linestyle="--", zorder=1)
    ax.add_patch(Arc((rx, ry), 14, 14, theta1=0, theta2=40, color=nf.RED, linewidth=1.4, zorder=4))
    nf.text(ax, rx + 9.5, ry + 1.6, t("방향", "heading"), fs=9.5, color=nf.RED, ha="left")
    nf.text(ax, 25, 42, t("바퀴 달린 로봇: 자세 (x, y, 방향)", "wheeled robot: pose (x, y, heading)"), bold=True, fs=10.5)
    # right: an arm and its joint angles
    bx, by = 66, 14
    ax.add_patch(Rectangle((bx - 6, by - 4), 12, 4, facecolor=nf.GRAY_SOFT, edgecolor=nf.MUTED, linewidth=1.4, zorder=2))
    a1, a2, l1, l2 = math.radians(65), math.radians(20), 16, 14
    j1 = (bx, by)
    j2 = (bx + l1 * math.cos(a1), by + l1 * math.sin(a1))
    tip = (j2[0] + l2 * math.cos(a2), j2[1] + l2 * math.sin(a2))
    ax.plot([j1[0], j2[0]], [j1[1], j2[1]], color=nf.INDIGO, lw=5, solid_capstyle="round", zorder=3)
    ax.plot([j2[0], tip[0]], [j2[1], tip[1]], color=nf.BLUE, lw=5, solid_capstyle="round", zorder=3)
    ax.plot([j2[0], j2[0] + 11], [j2[1], j2[1]], color=nf.LINE, lw=1.2, linestyle="--", zorder=1)
    ax.plot([bx, bx + 14], [by, by], color=nf.LINE, lw=1.2, linestyle="--", zorder=1)
    ax.add_patch(Arc(j1, 12, 12, theta1=0, theta2=65, color=nf.INDIGO, linewidth=1.4, zorder=4))
    ax.add_patch(Arc(j2, 12, 12, theta1=0, theta2=20, color=nf.BLUE, linewidth=1.4, zorder=4))
    nf.text(ax, bx + 8.5, by + 4.5, t("관절 1", "joint 1"), fs=9.5, color=nf.INDIGO, ha="left")
    nf.text(ax, j2[0] + 9, j2[1] - 2.4, t("관절 2", "joint 2"), fs=9.5, color=nf.BLUE, ha="left")
    nf.node(ax, j1[0], j1[1], r=1.5, fc=nf.INDIGO)
    nf.node(ax, j2[0], j2[1], r=1.5, fc=nf.BLUE)
    nf.node(ax, tip[0], tip[1], r=1.8, fc=nf.AMBER)
    nf.text(ax, tip[0] + 2.5, tip[1] + 4.2, t("손끝", "hand"), fs=9.5, color="#b26a00", ha="left")
    nf.text(ax, 75, 42, t("로봇 팔: 관절 각도", "robot arm: joint angles"), bold=True, fs=10.5)
    nf.note(ax, 75, 5.0, t("각도 → 손끝: 기구학\n손끝 → 각도: 역기구학", "angles → hand: kinematics\nhand → angles: inverse kinematics"))
    ax.plot([52, 52], [8, 44], color=nf.LINE, lw=1, zorder=0)


# ---------------------------------------------------------------- section 2

@nf.figure("noise-vs-bias", size=(8.5, 3.4))
def noise_vs_bias(ax, t):
    # left: three readings of one desk, scattered around the value (noise)
    nf.text(ax, 24, 36.5, t("잡음: 이쪽저쪽으로 흔들림", "noise: wobbles both ways"), bold=True)
    x0 = lambda v: 24 + (v - 120.0) * 60                      # 119.6 .. 120.4 cm -> 0 .. 48
    ax.plot([2, 46], [20, 20], color=nf.LINE, lw=2, zorder=1)
    ax.plot([x0(120.0)] * 2, [15, 25], color=nf.INK, lw=1.6, linestyle="--", zorder=2)
    nf.note(ax, x0(120.0), 11.3, t("진짜 값 근처", "near the true value"))
    for v, dy in [(120.2, 5.5), (119.8, 5.5), (120.1, 5.5)]:
        nf.node(ax, x0(v), 20 + (dy - 6.5) * 0.0, r=1.4, fc=nf.AMBER)
        nf.text(ax, x0(v), 20 + dy, f"{v}", fs=9.5)
    nf.note(ax, 24, 3.6, t("책상을 세 번 잰 값 (cm)", "three measurements of a desk (cm)"))
    ax.plot([50, 50], [3, 44], color=nf.LINE, lw=1, zorder=0)
    # right: a worn wheel that always counts 3 cm too many (bias)
    nf.text(ax, 76, 36.5, t("편향: 늘 같은 쪽으로 치우침", "bias: always off the same way"), bold=True)
    x1 = lambda m: 56 + m * 12                                 # 0 .. 3.3 m -> 56 .. 95.6
    ax.plot([56, 95.6], [20, 20], color=nf.LINE, lw=2, zorder=1)
    for k in (1, 2, 3):
        ax.plot([x1(k)] * 2, [16.5, 23.5], color=nf.INK, lw=1.6, zorder=2)
        nf.text(ax, x1(k), 12.2, f"{k} m", fs=9.5)
        nf.node(ax, x1(k + 0.03 * k), 20, r=1.4, fc=nf.RED)
        nf.text(ax, x1(k + 0.03 * k) + 0.6, 27.5, f"+{3 * k} cm", fs=9.5, color=nf.RED)
    nf.note(ax, 76, 3.6, t("검정 눈금 = 진짜 위치, 빨간 점 = 바퀴가 센 값", "black tick = true place, red dot = wheel's count"))


@nf.figure("beacon-readings", size=(7.5, 3.4), kind="plot")
def beacon_readings(ax, t):
    true = np.array([2.54, 8.09, 11.64, 8.74])
    meas = np.array([2.73, 8.12, 11.48, 8.85])
    k = np.arange(4)
    ax.bar(k - 0.19, true, 0.36, color=nf.INK, label=t("진짜 거리", "true distance"))
    ax.bar(k + 0.19, meas, 0.36, color=nf.AMBER, label=t("잰 값", "measured"))
    for i in k:
        ax.text(i - 0.19, true[i] + 0.25, f"{true[i]:.2f}", ha="center", fontsize=9, color=nf.INK)
        ax.text(i + 0.19, meas[i] + 0.25, f"{meas[i]:.2f}", ha="center", fontsize=9, color="#b26a00")
    ax.set_xticks(k, [t(f"비콘 {i + 1}", f"beacon {i + 1}") for i in k])
    ax.set_ylim(0, 14.5)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, None, t("거리 (m)", "distance (m)"))

# ---------------------------------------------------------------- section 3

@nf.figure("drift-accumulates", size=(7.5, 3.4), kind="plot")
def drift_accumulates(ax, t):
    n = np.arange(0, 51)
    ax.plot(n, 0.03 * n, color=C_WHEEL, lw=2.4, linestyle="--")
    ax.scatter([50], [1.5], color=C_WHEEL, zorder=3)
    ax.annotate(t("50걸음 × 0.03 m = 1.5 m", "50 steps × 0.03 m = 1.5 m"), xy=(50, 1.5), xytext=(22, 1.45),
                ha="center", fontsize=10.5, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("한 걸음에 3 cm씩 더 셉니다", "3 cm too many on every step"), xy=(12, 0.36), xytext=(25, 0.3),
                ha="left", va="center", fontsize=10, color=nf.MUTED)
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 1.8)
    nf.style(ax, t("걸음 수", "steps"), t("위치 오차 (m)", "position error (m)"))


@nf.figure("predict-update", size=(8, 3.1))
def predict_update(ax, t):
    nf.text(ax, 50, 35.5, t("칼만 필터의 한 걸음", "one step of the Kalman filter"), bold=True)
    p = nf.box(ax, 22, 22, 34, 14, t("예측\n바퀴로 믿음을 옮김", "predict\nmove the belief by the wheels"),
               fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    u = nf.box(ax, 78, 22, 34, 14, t("갱신\n센서와 비교해 믿음을 고침", "update\ncompare with the sensor"),
               fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10.5)
    nf.arrow(ax, p, u, color=nf.INK, rad=-0.35, lw=1.8)
    nf.arrow(ax, u, p, color=nf.INK, rad=-0.35, lw=1.8)
    nf.text(ax, 22, 7, t("불확실성이 커짐\n(분산 0 → 0.01)", "uncertainty grows\n(variance 0 → 0.01)"), color=nf.RED, bold=True, fs=10)
    nf.text(ax, 78, 7, t("불확실성이 줄어듦\n(분산 0.01 → 0.0096)", "uncertainty shrinks\n(variance 0.01 → 0.0096)"), color=nf.BLUE, bold=True, fs=10)
    nf.note(ax, 50, 22, t("되풀이", "repeat"), fs=10)


@nf.figure("uncertainty-sawtooth", size=(7.5, 3.4), kind="plot")
def uncertainty_sawtooth(ax, t):
    # kalman_1d.out, steps 1..5: error of the prediction and of the estimate after the update
    pred = [0.10, 0.14, 0.17, 0.19, 0.20]
    est = [0.10, 0.13, 0.16, 0.18, 0.19]
    prev = 0.0
    for k in range(5):
        ax.plot([k, k + 0.5], [prev, pred[k]], color=C_WHEEL, lw=2.2)
        ax.plot([k + 0.5, k + 1], [pred[k], est[k]], color=C_FILTER, lw=2.2)
        prev = est[k]
    ax.scatter([k + 0.5 for k in range(5)], pred, color=C_WHEEL, zorder=3, label=t("예측 뒤", "after predict"))
    ax.scatter([k + 1 for k in range(5)], est, color=C_FILTER, zorder=3, label=t("갱신 뒤", "after update"))
    ax.set_xticks(range(0, 6))
    ax.set_xlim(0, 5.3)
    ax.set_ylim(0, 0.26)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.text(2.6, 0.045, t("예측 때마다 오차가 커지고, 갱신 때마다 조금 줄어듭니다", "up at each predict, down a little at each update"),
            ha="center", fontsize=10, color=nf.MUTED)
    nf.style(ax, t("걸음", "step"), t("오차 (m)", "error (m)"))


@nf.figure("gaussian-blend", size=(8, 3.6), kind="plot")
def gaussian_blend(ax, t):
    K = Q / (Q + R)
    mean = STEP1_WHEEL + K * (STEP1_SENSOR - STEP1_WHEEL)          # 1.0935
    var = (1 - K) * Q                                              # 0.0096
    x = np.linspace(0.0, 2.4, 600)
    pdf = lambda m, v: np.exp(-(x - m) ** 2 / (2 * v)) / math.sqrt(2 * math.pi * v)
    ax.plot(x, pdf(STEP1_SENSOR, R), color=C_SENSOR, lw=2.4, label=t("센서 (1.18, 오차 0.5)", "sensor (1.18, error 0.5)"))
    ax.plot(x, pdf(STEP1_WHEEL, Q), color=C_WHEEL, lw=2.2, linestyle="--", label=t("예측 (1.09, 오차 0.10)", "predicted (1.09, error 0.10)"))
    ax.fill_between(x, pdf(mean, var), color=C_FILTER, alpha=0.25)
    ax.plot(x, pdf(mean, var), color=C_FILTER, lw=2.4, label=t(f"갱신 뒤 ({mean:.2f}, 오차 0.10)", f"after update ({mean:.2f}, error 0.10)"))
    ax.axvline(STEP1_TRUE, color=C_TRUTH, lw=1.4, linestyle=":")
    ax.text(STEP1_TRUE - 0.04, 3.25, t("진짜 1.02", "true 1.02"), ha="right", fontsize=10)
    ax.text(1.75, 2.0, t(f"K = {K:.2f}\n센서를 거의\n믿지 않습니다", f"K = {K:.2f}\nthe sensor is\nalmost ignored"), fontsize=10,
            color=nf.MUTED, ha="left")
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 4.6)
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    nf.style(ax, t("위치 (m)", "position (m)"), t("얼마나 그럴듯한가", "how plausible"))


@nf.figure("trust-grows", size=(7.5, 3.3), kind="plot")
def trust_grows(ax, t):
    steps = ["1", "2", "3", "4", "5", "50"]
    K = [0.04, 0.07, 0.10, 0.12, 0.14, 0.18]
    pred_err = [0.10, 0.14, 0.17, 0.19, 0.20, 0.24]
    xs = np.arange(6)
    ax.plot(xs, K, marker="o", color=C_FILTER, lw=2.4, label=t("K (센서를 믿는 정도)", "K (trust in the sensor)"))
    for x, k in zip(xs, K):
        ax.text(x, k + 0.012, f"{k:.2f}", ha="center", fontsize=9.5, color=C_FILTER)
    ax.plot(xs, pred_err, marker="s", color=C_WHEEL, lw=2, linestyle="--", label=t("예측의 오차 (m)", "error of the prediction (m)"))
    for x, e in zip(xs, pred_err):
        ax.text(x, e + 0.012, f"{e:.2f}", ha="center", fontsize=9.5, color=C_WHEEL)
    ax.set_xticks(xs, steps)
    ax.set_ylim(0, 0.32)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, t("걸음", "step"), None)


@nf.figure("three-methods", size=(7.5, 3.5), kind="plot")
def three_methods(ax, t):
    names = t(["추측 항법\n(바퀴만)", "센서만", "칼만 필터"], ["dead reckoning\n(wheels only)", "sensor alone", "Kalman filter"])
    mean = [0.73, 0.35, 0.11]
    final = [1.38, 0.58, 0.18]
    cols = [C_WHEEL, C_SENSOR, C_FILTER]
    xs = np.arange(3)
    for i in range(3):
        ax.bar(xs[i] - 0.19, mean[i], 0.36, color=cols[i])
        ax.bar(xs[i] + 0.19, final[i], 0.36, color=cols[i], alpha=0.45, hatch="//", edgecolor="white")
        ax.text(xs[i] - 0.19, mean[i] + 0.03, f"{mean[i]:.2f}", ha="center", fontsize=9.5)
        ax.text(xs[i] + 0.19, final[i] + 0.03, f"{final[i]:.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(xs, names)
    ax.set_ylim(0, 1.9)
    ax.text(1.0, 1.75, t("왼쪽 막대 = 평균 오차, 빗금 막대 = 마지막 오차", "solid bar = mean error, hatched bar = final error"),
            ha="center", fontsize=10, color=nf.MUTED)
    nf.style(ax, None, t("오차 (m)", "error (m)"))


@nf.figure("particle-steps", size=(9, 3.4))
def particle_steps(ax, t):
    rng = np.random.default_rng(7)
    n = 30
    truth = np.array([0.0, 0.0])
    cloud = np.clip(rng.normal([-1.8, -0.7], 2.0, size=(n, 2)), -4.6, 4.6)              # a wide cloud of guesses
    moved = np.clip(cloud + np.array([1.8, 0.7]), -4.6, 4.6)                            # every guess moves by the wheel reading
    dist = np.hypot(*(moved - truth).T)
    w = np.exp(-dist ** 2 / (2 * 1.3 ** 2))                         # how well each guess fits the measurement
    w = w / w.sum()
    idx = rng.choice(n, size=n, p=w)                                # good guesses are copied, bad ones vanish
    new = np.clip(moved[idx] + rng.normal(0, 0.12, size=(n, 2)), -4.6, 4.6)
    heads = t(["1  움직이기", "2  점수 매기기", "3  다시 뽑기"], ["1  move", "2  score", "3  resample"])
    notes = t(["모두 바퀴 읽기값만큼 이동", "측정과 잘 맞을수록 크게", "큰 것은 복사, 작은 것은 사라짐"],
              ["all move by the wheel reading", "bigger = fits the measurement better", "big ones copied, small ones vanish"])
    centres = [17, 50, 83]

    def place(x0, pts, sizes=None, col=C_PARTICLE):
        for k, (px, py) in enumerate(pts):
            r = 0.9 if sizes is None else 0.4 + 1.7 * sizes[k] / sizes.max()
            ax.add_patch(Circle((x0 + px * 2.6, 18.5 + py * 2.3), r, facecolor=col, edgecolor="none", alpha=0.8, zorder=3))
    for x0, h, s in zip(centres, heads, notes):
        ax.add_patch(Rectangle((x0 - 15.5, 6.5), 31, 24, facecolor=nf.WHITE, edgecolor=nf.LINE, linewidth=1.2, zorder=1))
        nf.text(ax, x0, 33.0, h, bold=True, fs=10.5)
        nf.note(ax, x0, 3.2, s, fs=9)
        ax.plot([x0], [18.5], marker="*", color=C_TRUTH, markersize=11, zorder=4)
    place(centres[0], cloud)
    place(centres[1], moved, sizes=w)
    place(centres[2], new)
    nf.note(ax, 50, 36.4, t("검정 별 = 진짜 위치, 초록 점 = 추측(파티클)", "black star = true place, green dot = guess (particle)"), fs=9.5)

# ---------------------------------------------------------------- section 4

@nf.figure("grid-beam", size=(8, 3.8))
def grid_beam(ax, t):
    x0, top, cell = 22, 41, 7
    rows, cols = 5, 6
    vals = [[""] * cols for _ in range(rows)]
    for j in range(5):
        vals[2][j] = "−0.4"
    vals[2][5] = "+0.85"

    def colour(i, j, v):
        if i == 2 and j < 5:
            return nf.GREEN_SOFT
        if i == 2 and j == 5:
            return nf.RED_SOFT
        return nf.GRAY_SOFT if j == 5 else None
    c = nf.grid(ax, x0, top, vals, cell=cell, colors=colour, fs=9.5)
    nf.robot(ax, 10, c[2][0][1], s=9)
    nf.arrow(ax, (x0 - 1.5, c[2][0][1] - 2.7), (x0 + 5 * cell - 1.5, c[2][0][1] - 2.7), color=nf.INDIGO, lw=1.8, gap=0)
    nf.note(ax, x0 + cell * 3, top + 3.2, t("위에서 내려다본 방, 칸 하나는 0.2 m", "the room from above, one cell is 0.2 m"))
    nf.text(ax, x0 + 5.5 * cell, 4.6, t("벽", "wall"), fs=10, color=nf.MUTED)
    nf.text(ax, 10, c[2][0][1] - 8, t("로봇", "robot"), fs=9.5)
    sw = [(nf.GREEN_SOFT, nf.GREEN, t("빔이 지나간 칸: −0.4", "beam passed: −0.4"), t("아마 비어 있음", "probably free")),
          (nf.RED_SOFT, nf.RED, t("빔이 멈춘 칸: +0.85", "beam stopped: +0.85"), t("아마 막혀 있음", "probably blocked")),
          (nf.WHITE, nf.LINE, t("아무 빔도 안 닿은 칸: 0", "no beam: 0"), t("모름", "unknown"))]
    for k, (fc, ec, a, b) in enumerate(sw):
        yy = 33 - k * 11
        ax.add_patch(Rectangle((68, yy - 2.5), 5, 5, facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2))
        nf.text(ax, 75, yy + 1.6, a, fs=9.5, ha="left", bold=True)
        nf.text(ax, 75, yy - 2.1, b, fs=9.5, ha="left", color=nf.MUTED)


@nf.figure("score-adds-up", size=(8, 3.1))
def score_adds_up(ax, t):
    xs = [10, 22, 34, 46, 58]
    for k, x in enumerate(xs):
        hit = k < 3
        nf.box(ax, x, 26, 10, 9, "+0.85" if hit else "−0.4", fc=nf.RED_SOFT if hit else nf.GREEN_SOFT,
               ec=nf.RED if hit else nf.GREEN, fs=10.5, bold=True)
    nf.text(ax, 28, 35.5, t("멈춤 3번", "stopped 3 times"), fs=10, color=nf.RED, bold=True)
    nf.text(ax, 52, 35.5, t("지나감 2번", "passed 2 times"), fs=10, color=nf.GREEN, bold=True)
    nf.text(ax, 67, 26, "=", fs=16, bold=True)
    res = nf.box(ax, 82, 26, 26, 11, t("점수 1.75", "score 1.75"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=11, bold=True)
    nf.text(ax, 30, 12.5, "3 × 0.85 + 2 × (−0.4) = 2.55 − 0.8 = 1.75", fs=10.5)
    nf.arrow(ax, res, (82, 6.5), color=nf.AMBER, lw=1.6)
    nf.text(ax, 82, 3.2, t("막혀 있을 확률 약 0.85", "chance of blocked ≈ 0.85"), fs=10, bold=True, color="#b26a00")
    nf.note(ax, 30, 4.2, t("순서는 상관없이 점수는 그냥 더해집니다", "the order does not matter: the votes just add up"))


@nf.figure("log-odds-curve", size=(7.5, 3.7), kind="plot")
def log_odds_curve(ax, t):
    x = np.linspace(-6.5, 11, 300)
    ax.plot(x, 1 / (1 + np.exp(-x)), color=nf.INDIGO, lw=2.4)
    pts = [(9.8, 1.0, t("안쪽 벽", "inner wall"), (-5.2, 0.12), "right"),
           (-4.8, 0.008, t("빈 바닥", "open floor"), (0.5, 0.0), None),
           (-0.3, 0.426, t("상자의 가장자리", "edge of the box"), (-3.0, 0.4), None),
           (0.0, 0.5, t("상자 안쪽", "inside the box"), (-3.0, 0.7), None),
           (1.75, 0.852, t("예: 점수 1.75", "example: score 1.75"), (3.2, 0.62), None)]
    for px, py, label, _, _ in pts:
        ax.scatter([px], [py], color=nf.AMBER, edgecolor=nf.INK, zorder=4, s=46)
    ax.annotate(t("안쪽 벽 (9.80)", "inner wall (9.80)"), xy=(9.8, 1.0), xytext=(7.0, 0.80), fontsize=9.5, ha="center",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("빈 바닥 (−4.80)", "open floor (−4.80)"), xy=(-4.8, 0.008), xytext=(-3.3, 0.16), fontsize=9.5, ha="left",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("상자의 가장자리 (−0.30)", "edge of the box (−0.30)"), xy=(-0.3, 0.426), xytext=(-5.9, 0.36), fontsize=9.5,
                ha="left", arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("상자 안쪽 (0.00)", "inside the box (0.00)"), xy=(0.0, 0.5), xytext=(-5.9, 0.64), fontsize=9.5, ha="left",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("예: 점수 1.75", "example: 1.75"), xy=(1.75, 0.852), xytext=(2.3, 0.45), fontsize=9.5, ha="left",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_ylim(-0.05, 1.08)
    nf.style(ax, t("점수 (로그 오즈)", "score (log-odds)"), t("막혔을 확률", "chance of blocked"))


# ---------------------------------------------------------------- section 5

@nf.figure("chicken-egg", size=(8, 3.3))
def chicken_egg(ax, t):
    a = nf.box(ax, 20, 21, 30, 13, t("나는 어디에 있나?\n(위치 추정)", "where am I?\n(localization)"), fc=nf.BLUE_SOFT, ec=nf.BLUE,
               fs=10.5)
    b = nf.box(ax, 80, 21, 30, 13, t("주변은 어떻게 생겼나?\n(지도 작성)", "what is around me?\n(mapping)"), fc=nf.AMBER_SOFT,
               ec=nf.AMBER, fs=10.5)
    nf.arrow(ax, a, b, color=nf.INK, rad=-0.35, lw=1.8)
    nf.arrow(ax, b, a, color=nf.INK, rad=-0.35, lw=1.8)
    nf.text(ax, 50, 33.5, t("위치를 알아야 지도를 그릴 수 있고", "I need my place to draw the map"), fs=10)
    nf.text(ax, 50, 9, t("지도가 있어야 위치를 알 수 있습니다", "I need the map to know my place"), fs=10)
    nf.text(ax, 50, 21, "SLAM", fs=11, bold=True, color=nf.GREEN)
    nf.note(ax, 50, 3.2, t("그래서 둘을 한꺼번에 풉니다", "so the two are solved together"), fs=9.5)


def _room_points(n_steps=54, per_step=8, size=10.0):
    """Wall points of a square room walked once in n_steps; step k sees the stretch k of the perimeter."""
    pts = []
    total = 4 * size
    for k in range(n_steps):
        for j in range(per_step):
            u = (k + j / per_step) / n_steps * total
            side, off = divmod(u, size)
            x, y = [(off, 0), (size, off), (size - off, size), (0, size - off)][int(side) % 4]
            pts.append((k, x - size / 2, y - size / 2))
    return pts


@nf.figure("drift-map", size=(8.5, 3.9))
def drift_map(ax, t):
    pts = _room_points()
    scale = 2.5
    for x0, drift in ((24, False), (76, True)):
        cy = 24
        ax.add_patch(Rectangle((x0 - 5 * scale, cy - 5 * scale), 10 * scale, 10 * scale, fill=False, edgecolor=nf.LINE,
                               linestyle="--", linewidth=1.2, zorder=1))
        xs, ys = [], []
        for k, px, py in pts:
            a = 0.006 * k if drift else 0.0                     # the heading error grows by 0.006 rad per step
            xs.append(x0 + scale * (px * math.cos(a) - py * math.sin(a)))
            ys.append(cy + scale * (px * math.sin(a) + py * math.cos(a)))
        ax.scatter(xs, ys, s=7, color=nf.RED if drift else nf.INK, zorder=3)
    nf.text(ax, 24, 41, t("진짜 위치로 만든 지도", "map from the true positions"), bold=True, fs=10.5)
    nf.text(ax, 76, 41, t("어긋나는 위치로 만든 지도", "map from the drifting positions"), bold=True, fs=10.5)
    nf.text(ax, 24, 3.6, t("진짜 세계와 99.0% 일치", "matches the true world: 99.0%"), fs=10, color=nf.GREEN, bold=True)
    nf.text(ax, 76, 3.6, t("진짜 세계와 85.9% 일치", "matches the true world: 85.9%"), fs=10, color=nf.RED, bold=True)
    nf.note(ax, 50, 22, "", fs=9)


@nf.figure("pose-graph", size=(8.5, 4.2))
def pose_graph(ax, t):
    n = 8
    for x0, closed in ((25, False), (75, True)):
        pts = []
        for k in range(n):
            ang = math.radians(90 - 45 * k)
            r = 13.5 if closed else 13.5 + 0.9 * k             # before: the error grows, the ring does not meet
            pts.append((x0 + r * math.cos(ang), 27 + r * math.sin(ang)))
        nodes = [nf.node(ax, x, y, str(k + 1), r=2.6, fc=nf.INDIGO, fs=9.5) for k, (x, y) in enumerate(pts)]
        for a, b in zip(nodes, nodes[1:]):
            nf.line(ax, a, b, color=nf.INDIGO, lw=1.8)
        if closed:
            nf.line(ax, nodes[-1], nodes[0], color=nf.GREEN, lw=2.2, dashed=True)
        else:
            nf.line(ax, nodes[-1], nodes[0], color=nf.RED, lw=2.0, dashed=True)
    nf.text(ax, 25, 46, t("루프 폐쇄 전", "before loop closure"), bold=True, fs=10.5)
    nf.text(ax, 75, 46, t("루프 폐쇄 뒤", "after loop closure"), bold=True, fs=10.5)
    nf.note(ax, 25, 3.2, t("1번 자리에 돌아왔는데 8번이 어긋나 있음", "back at place 1, but node 8 is off"), fs=9.5, color=nf.RED)
    nf.note(ax, 75, 3.2, t("같은 장소임을 알아보고 오차를 고르게 나눔", "same place recognised, error shared out"), fs=9.5, color=nf.GREEN)
    nf.note(ax, 50, 27, t("점 = 자세\n선 = 움직임", "dot = pose\nline = move"), fs=9.5)


nf.run(__file__)
