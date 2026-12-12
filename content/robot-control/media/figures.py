# Concept pictures for the notes of "Planning, control and ROS 2".
#   python3 content/robot-control/media/figures.py              draw every picture (Korean and English)
#   python3 content/robot-control/media/figures.py astar-grid   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (map_plan_follow.out, pid_control.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

KP, KI, KD = 10, 2, 3                       # the gains of the hand calculation in the notes
SLOPE = 0.5                                 # the constant force against the motor in pid_control.py


def poly(ax, pts, color, lw=2.2, dashed=False, z=3):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, linestyle="--" if dashed else "-", zorder=z, solid_capstyle="round")


# ---------------------------------------------------------------- section 0

@nf.figure("story-governor-timeline", size=(8, 2.9))
def story_governor_timeline(ax, t):
    ax.plot([5, 95], [12, 12], color=nf.MUTED, lw=2, zorder=1)
    items = [(17, t("17세기", "17th century"),
              t("풍차와 물레방아를 조절하는\n같은 원리의 장치", "a device with the same\nprinciple regulates\nwindmills and water mills")),
             (50, t("1788년", "1788"),
              t("와트가 증기 기관에\n원심 조속기를 달았다", "Watt fits a centrifugal\ngovernor to a steam\nengine")),
             (83, t("1868년", "1868"),
              t("맥스웰 「조속기에 관하여」:\n흔들림이 잦아들어야 안정", "Maxwell, \"On Governors\":\nstable means the wobble\ndies down"))]
    for k, (x, year, what) in enumerate(items):
        nf.node(ax, x, 12, r=1.6, fc=nf.AMBER if k == 1 else nf.INDIGO)
        nf.text(ax, x, 6.3, year, bold=True)
        nf.box(ax, x, 25, 30, 14, what, fc=nf.AMBER_SOFT if k == 1 else nf.WHITE,
               ec=nf.AMBER if k == 1 else nf.INDIGO, fs=10)
        nf.line(ax, (x, 18), (x, 10.5), color=nf.LINE, lw=1.2, gap=0)


@nf.figure("plan-vs-control", size=(8, 3.6))
def plan_vs_control(ax, t):
    nf.text(ax, 23, 41, t("계획: 어느 길로 갈까", "Planning: which way to go"), bold=True)
    ax.add_patch(Rectangle((4, 8), 38, 28, facecolor=nf.WHITE, edgecolor=nf.LINE, linewidth=1.2, zorder=1))
    ax.add_patch(Rectangle((19, 8), 5, 17, facecolor=nf.LINE, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((29, 19), 5, 17, facecolor=nf.LINE, edgecolor="none", zorder=2))
    route = [(11.3, 14), (21.5, 14), (21.5, 29), (31.5, 29), (31.5, 14), (35.7, 14)]
    poly(ax, route, nf.BLUE)
    nf.node(ax, 9, 14, "S", r=2.3, fc=nf.GREEN, fs=9)
    nf.node(ax, 38, 14, "G", r=2.3, fc=nf.AMBER, tc=nf.INK, fs=9)
    nf.note(ax, 23, 3.5, t("지도 위에서 길을 찾는다", "find a route on the map"))

    nf.arrow(ax, (46, 22), (56, 22), t("경로", "route"), color=nf.MUTED, lw=2, off=3)

    nf.text(ax, 77, 41, t("제어: 그 길을 벗어나지 않게", "Control: stay on that route"), bold=True)
    x = np.linspace(60, 96, 80)
    poly(ax, list(zip(x, [22] * 80)), nf.BLUE)
    poly(ax, list(zip(x, 22 + 3.2 * np.sin((x - 60) / 4.2) * np.exp(-(x - 60) / 40))), nf.RED, lw=1.8, dashed=True)
    nf.robot(ax, 66, 31, s=8, label=None)
    nf.arrow(ax, (66, 26), (66, 23.8), color=nf.RED, lw=1.6, gap=0)
    nf.note(ax, 77, 13, t("벗어나면 모터를 조금씩 고쳐 돌린다", "when it drifts, adjust the motors a little"))
    nf.note(ax, 77, 3.5, t("파랑 = 계획한 길, 빨강 점선 = 실제로 가는 길", "blue = planned route, red dashed = actual path"))


# ---------------------------------------------------------------- section 1

@nf.figure("inflation", size=(8, 3.8))
def inflation(ax, t):
    nf.text(ax, 32, 44, t("팽창 전: 둥근 로봇", "Before: a round robot"), bold=True)
    ax.add_patch(Rectangle((40, 8), 6, 31, facecolor=nf.LINE, edgecolor=nf.MUTED, linewidth=1.2, zorder=2))
    nf.text(ax, 43, 23.5, t("벽", "wall"), fs=10, color=nf.MUTED)
    ax.add_patch(Circle((32, 23.5), 8, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INDIGO, linewidth=1.6, zorder=2))
    nf.node(ax, 32, 23.5, r=0.9, fc=nf.INDIGO)
    nf.arrow(ax, (32, 23.5), (39.4, 23.5), head=False, color=nf.INDIGO, lw=1.4, gap=0)
    nf.text(ax, 31, 33.5, t("반지름 0.3 m", "radius 0.3 m"), fs=10)

    nf.arrow(ax, (50, 23.5), (72, 23.5), t("팽창", "inflate"), color=nf.MUTED, lw=2, off=3)

    nf.text(ax, 88, 44, t("팽창 후: 점 하나", "After: a single point"), bold=True)
    ax.add_patch(Rectangle((84, 8), 8, 31, facecolor=nf.RED_SOFT, edgecolor=nf.RED, linewidth=1.2, linestyle="--",
                           zorder=1))
    ax.add_patch(Rectangle((92, 8), 6, 31, facecolor=nf.LINE, edgecolor=nf.MUTED, linewidth=1.2, zorder=2))
    nf.node(ax, 84, 23.5, r=1.4, fc=nf.AMBER)
    nf.text(ax, 95, 23.5, t("벽", "wall"), fs=10, color=nf.MUTED)
    nf.text(ax, 69, 35, t("0.3 m 뚱뚱해진 벽", "wall grown by 0.3 m"), fs=9.5, color=nf.RED)
    nf.arrow(ax, (75, 33), (83, 30), color=nf.RED, lw=1.2, gap=0)
    nf.note(ax, 70, 12, t("로봇의 중심", "robot's centre"))
    nf.arrow(ax, (72, 14.5), (82.8, 22), color=nf.AMBER, lw=1.4)
    nf.note(ax, 50, 3.2, t("칸 하나 0.2 m, 0.3 m는 칸 2개  ·  막힌 칸 403개가 1104개로 늘어난다",
                           "one cell is 0.2 m, so 0.3 m is 2 cells  ·  blocked cells grow from 403 to 1104"))


@nf.figure("astar-grid", size=(8, 3.8))
def astar_grid(ax, t):
    cell, x0, y0 = 9, 7, 36
    vals = [["", "", "", "", ""], ["S", "4.00", "#", "", "G"], ["", "", "", "", ""]]
    f = {(0, 0): "5.12", (2, 0): "5.12", (0, 1): "5.16", (2, 1): "5.16", (1, 1): "4.00"}
    for (i, j), s in f.items():
        vals[i][j] = s
    vals[1][0] = "S"

    def col(i, j, v):
        if v == "#":
            return nf.LINE
        if (i, j) == (1, 0):
            return nf.GREEN_SOFT
        if (i, j) == (1, 4):
            return nf.AMBER_SOFT
        if (i, j) == (1, 1):
            return nf.AMBER_SOFT
        if v:
            return nf.BLUE_SOFT
        return None
    nf.grid(ax, x0, y0, vals, cell=cell, rows=["0", "1", "2"], cols=["0", "1", "2", "3", "4"], colors=col, fs=10,
            bold={(1, 1), (1, 0), (1, 4)})
    nf.note(ax, 30, 6.5, t("칸 안의 숫자 = f = g + h\nS 출발  G 목표  # 벽", "number in a cell = f = g + h\nS start  G goal  # wall"))
    steps = [(t("출발점 (1,0)을 펼침: f = 0 + 4 = 4", "expand the start (1,0): f = 0 + 4 = 4"), nf.WHITE),
             (t("(1,1): g = 1, h = 3.00, f = 4.00\n가장 작은 f, 먼저 펼침", "(1,1): g = 1, h = 3.00, f = 4.00\nsmallest f, expanded first"), nf.AMBER_SOFT),
             (t("그다음 (1,2)는 벽\n새 후보의 f는 5.12 ~ 5.16으로 올라감", "next (1,2) is a wall\nnew candidates have f of 5.12 to 5.16"), nf.RED_SOFT)]
    prev = None
    for k, (s, fc) in enumerate(steps):
        b = nf.box(ax, 77, 33.5 - k * 13.5, 40, 10.5, s, fc=fc, fs=10, ec=nf.RED if k == 2 else nf.INDIGO)
        nf.badge(ax, 54.5, 33.5 - k * 13.5, k + 1)
        if prev:
            nf.arrow(ax, prev, b, color=nf.MUTED, lw=1.4, gap=0.4)
        prev = b


@nf.figure("astar-result", size=(8, 2.8), kind="plot", panels=("plot", "plot"))
def astar_result(axs, t):
    a, b = axs
    names = [t("직선 거리", "straight line"), t("A* 경로", "A* path")]
    a.barh(names, [8.0, 15.27], color=[nf.MUTED, nf.BLUE], height=0.55)
    for y, v in enumerate([8.0, 15.27]):
        a.text(v + 0.3, y, f"{v} m", va="center", fontsize=10)
    a.set_xlim(0, 19)
    nf.style(a, t("길이 (m)", "length (m)"), title=t("벽 때문에 돌아가는 길", "a detour around the walls"))
    names2 = [t("경로의 칸", "cells on the path"), t("펼친 칸", "cells expanded")]
    b.barh(names2, [62, 691], color=[nf.BLUE, nf.AMBER], height=0.55)
    for y, v in enumerate([62, 691]):
        b.text(v + 15, y, f"{v}", va="center", fontsize=10)
    b.set_xlim(0, 820)
    nf.style(b, t("칸 수", "number of cells"), title=t("찾는 데 살펴본 칸", "cells looked at while searching"))


# ---------------------------------------------------------------- section 2

@nf.figure("pid-calc", size=(8, 3.4))
def pid_calc(ax, t):
    for x, s in [(14, t("입력", "inputs")), (46, t("이득을 곱함", "times the gain")), (83, t("모두 더함", "add up"))]:
        nf.note(ax, x, 39.5, s, fs=10)
    rows = [(31, "P", t("지금 오차\n0.5", "error now\n0.5"), "10 × 0.5", "5.0", nf.BLUE),
            (20, "I", t("쌓인 오차\n0.8", "summed error\n0.8"), "2 × 0.8", "1.6", nf.AMBER),
            (9, "D", t("오차의 변화 속도\n−0.2", "error's rate of change\n−0.2"), "3 × (−0.2)", "−0.6", nf.GREEN)]
    out = nf.box(ax, 83, 20, 28, 14, t("모터 명령\n5.0 + 1.6 + (−0.6)\n= 6.0", "motor command\n5.0 + 1.6 + (−0.6)\n= 6.0"),
                 fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
    for y, letter, inp, calc, val, c in rows:
        a = nf.box(ax, 14, y, 24, 8.5, inp, fs=9.5, fc=nf.WHITE)
        b = nf.box(ax, 46, y, 24, 8.5, f"{letter}:  {calc}", fc=nf.WHITE, ec=c, fs=10.5, bold=True)
        nf.arrow(ax, a, b, color=c, lw=1.8)
        nf.arrow(ax, b, out, val, color=c, lw=1.8, off=2, tc=nf.INK, fs=10.5, pos=0.35)


@nf.figure("p-steady-error", size=(7.5, 3.6), kind="plot")
def p_steady_error(ax, t):
    e = np.linspace(0, 0.1, 50)
    ax.plot(e, KP * e, color=nf.INDIGO, lw=2.2, label=t("P 제어기의 명령 = 10 × 오차", "P command = 10 × error"))
    ax.axhline(SLOPE, color=nf.RED, lw=2, linestyle="--", label=t("경사가 뒤로 미는 힘 0.5", "slope pushing back: 0.5"))
    ax.plot([0.05, 0.05], [0, SLOPE], color=nf.AMBER, lw=1.6, linestyle=":")
    ax.plot([0.05], [SLOPE], "o", color=nf.AMBER, ms=9, zorder=5)
    ax.annotate(t("균형: 오차 0.5 / 10 = 0.05 m", "balance: error 0.5 / 10 = 0.05 m"), xy=(0.05, SLOPE),
                xytext=(0.058, 0.18), fontsize=10, color=nf.INK, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_xlim(0, 0.1)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, t("남은 오차 (m)", "remaining error (m)"), t("모터 명령의 세기", "strength of the motor command"))


@nf.figure("pid-compare", size=(8.5, 3.0), kind="plot", panels=("plot", "plot", "plot"))
def pid_compare(axs, t):
    names = ["P", "PI", "PID"]
    cols = [nf.BLUE, nf.AMBER, nf.GREEN]
    a, b, c = axs
    a.bar(names, [0.281, 0.369, 0.063], color=cols, width=0.6)
    for i, v in enumerate([0.281, 0.369, 0.063]):
        a.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=10)
    a.set_ylim(0, 0.45)
    nf.style(a, None, t("m", "m"), title=t("오버슈트", "overshoot"))
    b.bar(names, [0.050, 0.001, 0.005], color=cols, width=0.6)
    for i, s in enumerate(["+0.050", "+0.001", "−0.005"]):
        b.text(i, [0.050, 0.001, 0.005][i] + 0.003, s, ha="center", fontsize=10)
    b.set_ylim(0, 0.06)
    nf.style(b, None, t("m (부호를 뗀 크기)", "m (size, sign dropped)"), title=t("끝의 오차", "error at the end"))
    c.bar(names, [0, 4.49, 5.71], color=cols, width=0.6)
    c.text(0, 0.25, t("끝내\n안 들어옴", "never"), ha="center", fontsize=10, color=nf.RED)
    for i, v in [(1, 4.49), (2, 5.71)]:
        c.text(i, v + 0.15, f"{v} s", ha="center", fontsize=10)
    c.set_ylim(0, 7)
    nf.style(c, None, t("초", "seconds"), title=t("목표의 2% 안에 계속 머문 시점", "within 2% of target for good"))


# ---------------------------------------------------------------- section 3

@nf.figure("look-ahead", size=(8.5, 3.6))
def look_ahead(ax, t):
    def shift(pts, dx):
        return [(x + dx, y) for x, y in pts]
    path = [(2, 7), (24, 7), (24, 26)]
    titles = [t("한 걸음: 앞의 점을 겨냥", "One step: aim at a point ahead"), t("전방 주시가 짧으면", "short look-ahead"),
              t("전방 주시가 길면", "long look-ahead")]
    for k, dx in enumerate([2, 36, 70]):
        ax.add_patch(Rectangle((dx - 0.5, 4), 28.5, 28, facecolor=nf.WHITE, edgecolor=nf.LINE, linewidth=1, zorder=0))
        nf.text(ax, dx + 14, 37.5, titles[k], bold=True, fs=10)
        poly(ax, shift(path, dx), nf.BLUE)
    # panel 1: pure pursuit step
    rx, ry, R = 10, 14, 7.5
    tx = rx + math.sqrt(R * R - (ry - 7) ** 2)
    ax.add_patch(Circle((2 + rx, ry), R, facecolor="none", edgecolor=nf.AMBER, linewidth=1.4, linestyle="--", zorder=2))
    nf.robot(ax, 2 + rx, ry, s=6)
    nf.node(ax, 2 + tx, 7, r=1.2, fc=nf.AMBER)
    nf.arrow(ax, (2 + rx + 2.6, ry - 1.5), (2 + tx - 1.3, 8.2), color=nf.RED, lw=1.8, rad=0.25, gap=0)
    nf.note(ax, 16, 28, t("지금 위치에서 0.5 m 앞\n경로의 점을 고른다", "pick the route point\n0.5 m ahead"), fs=9)
    # panel 2: short -> wiggles
    xs = np.linspace(2, 24, 70)
    pts = list(zip(36 + xs, 7 + 1.3 * np.sin(xs * 1.6)))
    ys = np.linspace(7, 26, 60)
    pts += list(zip(36 + 24 + 1.3 * np.sin((ys - 7) * 1.6), ys))
    poly(ax, pts, nf.RED, lw=1.8, dashed=True)
    nf.note(ax, 50, 28, t("경로를 바짝 따르지만\n자꾸 흔들린다", "hugs the route\nbut keeps wobbling"), fs=9)
    # panel 3: long -> cuts the corner
    s_ = np.linspace(0, 1, 60)
    p0, p1, p2, p3 = (2, 7), (14, 7), (24, 13), (24, 26)
    bx = (1 - s_) ** 3 * p0[0] + 3 * (1 - s_) ** 2 * s_ * p1[0] + 3 * (1 - s_) * s_ ** 2 * p2[0] + s_ ** 3 * p3[0]
    by = (1 - s_) ** 3 * p0[1] + 3 * (1 - s_) ** 2 * s_ * p1[1] + 3 * (1 - s_) * s_ ** 2 * p2[1] + s_ ** 3 * p3[1]
    poly(ax, list(zip(70 + bx, by)), nf.RED, lw=1.8, dashed=True)
    nf.note(ax, 84, 28, t("부드럽지만\n모퉁이를 가로지른다", "smooth\nbut cuts the corner"), fs=9)
    nf.note(ax, 50, 1.5, t("파랑 = 계획한 길, 빨강 점선 = 실제로 가는 길. 개념을 보여 주는 스케치입니다.",
                           "blue = planned route, red dashed = actual path. A sketch of the idea."), fs=9)


@nf.figure("plan-follow-loop", size=(8, 3.4))
def plan_follow_loop(ax, t):
    spec = [(26, 31, t("계획", "plan"), t("A*가 지도에서 길을 짠다", "A* plans a route on the map"), nf.INDIGO_SOFT, nf.INDIGO),
            (74, 31, t("제어", "control"), t("순수 추종이 회전 속도를 정한다", "pure pursuit sets the turning speed"), nf.GREEN_SOFT, nf.GREEN),
            (74, 11, t("행동", "act"), t("모터가 움직인다", "the motors move"), nf.AMBER_SOFT, nf.AMBER),
            (26, 11, t("감지", "sense"), t("센서로 다시 위치를 잰다", "sensors measure the position again"), nf.BLUE_SOFT, nf.BLUE)]
    b = [nf.box(ax, x, y, 40, 14, f"{title}\n{sub}", fc=fc, ec=ec, fs=10.5) for x, y, title, sub, fc, ec in spec]
    for i in range(4):
        nf.arrow(ax, b[i], b[(i + 1) % 4], color=nf.MUTED, lw=2)
    for i, bb in enumerate(b):
        nf.badge(ax, bb.x - 18, bb.y + 5.5, i + 1, r=2.0, fs=9)
    nf.text(ax, 50, 21, t("되풀이", "repeat"), color=nf.MUTED, bold=True)


# ---------------------------------------------------------------- section 4

@nf.figure("pubsub", size=(8.5, 3.8))
def pubsub(ax, t):
    node_kw = dict(fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10.5)
    topic_kw = dict(fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5, bold=True)
    lidar = nf.box(ax, 14, 33, 24, 10, t("LiDAR 드라이버\n(노드)", "LiDAR driver\n(node)"), **node_kw)
    scan = nf.box(ax, 50, 33, 24, 10, "/scan\nLaserScan", **topic_kw)
    safe = nf.box(ax, 86, 33, 24, 10, "SafetyStop\n" + t("(노드)", "(node)"), **node_kw)
    cmd = nf.box(ax, 86, 11, 24, 10, "/cmd_vel\nTwist", **topic_kw)
    motor = nf.box(ax, 50, 11, 24, 10, t("모터\n(노드)", "motors\n(node)"), **node_kw)
    nf.arrow(ax, lidar, scan, t("발행", "publish"), color=nf.INDIGO, off=2.2)
    nf.arrow(ax, scan, safe, t("구독", "subscribe"), color=nf.INDIGO, off=2.2)
    nf.arrow(ax, safe, cmd, t("발행", "publish"), color=nf.INDIGO, off=-4.5)
    nf.arrow(ax, cmd, motor, t("구독", "subscribe"), color=nf.INDIGO, off=2.2)
    nf.note(ax, 50, 41.2, t("QoS: 최선 노력", "QoS: best effort"), fs=9.5, color=nf.RED)
    nf.note(ax, 86, 3.2, t("QoS: 신뢰성", "QoS: reliable"), fs=9.5, color=nf.RED)
    nf.box(ax, 5.5, 14, 5, 3.6, "", **{**node_kw})
    nf.text(ax, 10, 14, t("= 일을 맡은 프로그램", "= a program with one job"), fs=9.5, ha="left")
    nf.box(ax, 5.5, 7.5, 5, 3.6, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.text(ax, 10, 7.5, t("= 이름 붙은 게시판", "= a named message board"), fs=9.5, ha="left")


@nf.figure("nav2-mapping", size=(8, 4.2))
def nav2_mapping(ax, t):
    nf.text(ax, 26, 48, t("이 장과 앞 장의 예제", "The examples in this and the last chapter"), bold=True, fs=10.5)
    nf.text(ax, 78, 48, t("ROS 2 / Nav2", "ROS 2 / Nav2"), bold=True, fs=10.5)
    rows = [(t("점유 격자 지도\n(map_plan_follow.py)", "occupancy-grid map\n(map_plan_follow.py)"), t("지도 서버", "map server")),
            (t("파티클 필터 위치 추정\n(앞 장)", "particle-filter localization\n(last chapter)"), t("AMCL", "AMCL")),
            (t("A* 경로 계획", "A* route planning"), t("계획기 서버", "planner server")),
            (t("순수 추종", "pure pursuit"), t("제어기 서버", "controller server"))]
    for k, (l, r) in enumerate(rows):
        y = 37.5 - k * 10.5
        a = nf.box(ax, 26, y, 46, 8.5, l, fc=nf.WHITE, fs=10)
        b = nf.box(ax, 78, y, 36, 8.5, r, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5, bold=True)
        nf.arrow(ax, a, b, both=True, color=nf.MUTED, lw=1.6)


# ---------------------------------------------------------------- section 5

@nf.figure("sim-to-real", size=(8, 3.6))
def sim_to_real(ax, t):
    nf.text(ax, 22, 41, t("시뮬레이터: 시행착오는 먼저 여기서", "Simulator: trial and error happens here first"), bold=True, fs=10)
    for k, s in enumerate([t("마찰을 바꿔 가며", "vary the friction"), t("질량을 바꿔 가며", "vary the mass"),
                           t("조명을 바꿔 가며", "vary the lighting")]):
        nf.box(ax, 22, 31 - k * 10, 34, 7.5, s, fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    nf.note(ax, 22, 3.5, t("도메인 무작위화", "domain randomization"), fs=10)
    pol = nf.robot(ax, 57, 21, s=12, label=t("학습된 정책", "learned policy"))
    nf.arrow(ax, (40, 21), (49.5, 21), color=nf.MUTED, lw=2)
    real = nf.box(ax, 88, 21, 20, 14, t("현실의\n로봇", "the real\nrobot"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.arrow(ax, (64.5, 21), real, t("격차를 건넘", "cross the gap"), color=nf.RED, lw=2, off=3, dashed=True)


# ---------------------------------------------------------------- section 6

@nf.figure("driving-stack", size=(8.5, 3.5))
def driving_stack(ax, t):
    spec = [(17, 31, t("센서 융합", "sensor fusion"), t("카메라·LiDAR·레이더", "camera, LiDAR, radar")),
            (50, 31, t("인식", "perception"), t("차선·차량·보행자·표지판", "lanes, cars, people, signs")),
            (83, 31, t("위치 추정", "localization"), t("고정밀 지도에서", "on a detailed map")),
            (83, 10, t("예측", "prediction"), t("다른 도로 이용자는?", "what will others do?")),
            (50, 10, t("계획", "planning"), t("행동 계획·동작 계획", "behaviour and motion")),
            (17, 10, t("제어", "control"), t("조향·가속·제동", "steering, throttle, brake"))]
    b = [nf.box(ax, x, y, 29, 12.5, f"{n}\n{s}", fc=nf.GREEN_SOFT if i == 5 else nf.INDIGO_SOFT,
                ec=nf.GREEN if i == 5 else nf.INDIGO, fs=10.5) for i, (x, y, n, s) in enumerate(spec)]
    for i in range(5):
        nf.arrow(ax, b[i], b[i + 1], color=nf.MUTED, lw=2)
    for i, bb in enumerate(b):
        nf.badge(ax, bb.x - 12.5, bb.y + 4.6, i + 1, r=2.0, fs=9)


@nf.figure("long-tail", size=(7.5, 3.4), kind="plot")
def long_tail(ax, t):
    k = np.arange(1, 41)
    f = 1 / k ** 1.2
    cols = [nf.INDIGO if i < 5 else nf.AMBER for i in range(40)]
    ax.bar(k, f, color=cols, width=0.8)
    ax.set_xlim(0, 41)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.annotate(t("흔한 상황: 연습할 기회가 많다", "common situations: plenty of practice"), xy=(3, 0.3), xytext=(8, 0.88),
                fontsize=10, color=nf.INDIGO, arrowprops=dict(arrowstyle="->", color=nf.INDIGO))
    ax.annotate(t("긴 꼬리: 드물어서 연습하기 어려운 특이한 상황\n(특이한 차량, 공사 구역, 예상 밖의 사람들 ...)",
                  "the long tail: rare, odd situations that are hard to practise\n(unusual vehicles, work zones, unexpected people ...)"),
                xy=(24, 0.04), xytext=(19, 0.25), fontsize=10, color=nf.AMBER, arrowprops=dict(arrowstyle="->", color=nf.AMBER))
    nf.style(ax, t("상황의 종류 (자주 일어나는 순서)", "kinds of situation (most frequent first)"),
             t("일어나는 빈도", "how often it happens"), grid=False)


nf.run(__file__)
