# Concept pictures for the notes of "Multi-agent systems and running agents".
#   python3 content/multi-agent/media/figures.py              draw every picture (Korean and English)
#   python3 content/multi-agent/media/figures.py review-loop  draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (orchestrator.out, checkpoint_recovery.out) or are computed here.
# Colours: researcher BLUE, writer INDIGO, reviewer AMBER, orchestrator INK; RED = rejected / duplicate, GREEN = ok.
import pathlib
import sys

from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

ROLE_COLOR = {"researcher": nf.BLUE, "writer": nf.INDIGO, "reviewer": nf.AMBER}

# the trace of orchestrator.py (orchestrator.out): (agent, task, status, start, end)
SPANS = [
    ("researcher", "research search", "ok", 0, 3), ("writer", "write search (try 1)", "ok", 3, 7),
    ("reviewer", "review search", "ok", 7, 9), ("researcher", "research probability", "ok", 9, 12),
    ("writer", "write probability (try 1)", "ok", 12, 16), ("reviewer", "review probability", "ok", 16, 18),
    ("researcher", "research attention", "ok", 18, 21), ("writer", "write attention (try 1)", "ok", 21, 25),
    ("reviewer", "review attention", "rejected", 25, 27), ("writer", "write attention (try 2)", "ok", 27, 31),
    ("reviewer", "review attention", "ok", 31, 33),
]
TOKENS = {"researcher": 3200, "writer": 2400, "reviewer": 1200}
STUDENTS = ["kim", "lee", "park", "choi", "jung"]


# ---------------------------------------------------------------- section 0

@nf.figure("one-or-team", size=(8, 3.8))
def one_or_team(ax, t):
    nf.text(ax, 24, 43.5, t("에이전트 하나", "One agent"), bold=True)
    nf.robot(ax, 10, 24, s=11, color=nf.INK)
    for y, s in [(35, t("문맥이 가득 참", "the context fills up")), (24, t("한 역할이 모든 일을 함", "one role does everything")),
                 (13, t("실패 한 번에 전부 멈춤", "one failure stops it all"))]:
        nf.box(ax, 33, y, 24, 7.5, s, fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    ax.plot([49, 49], [4, 42], color=nf.LINE, lw=1.4, linestyle="--")
    nf.text(ax, 76, 43.5, t("역할을 나눈 팀", "A team with split roles"), bold=True)
    orch = nf.robot(ax, 76, 31, s=11, color=nf.INK, label=t("오케스트레이터", "orchestrator"))
    for x, role, name in [(60, "researcher", t("조사자", "researcher")), (76, "writer", t("작성자", "writer")),
                          (92, "reviewer", t("검토자", "reviewer"))]:
        w = nf.robot(ax, x, 10, s=9, color=ROLE_COLOR[role], label=name)
        nf.arrow(ax, (76 + (x - 76) * 0.35, 23.5), (x, 17.5), color=nf.MUTED, lw=1.4, gap=0)


# ---------------------------------------------------------------- section 1

@nf.figure("four-patterns", size=(8.5, 4.4))
def four_patterns(ax, t):
    def worker(x, y, c=nf.INDIGO_SOFT, ec=nf.INDIGO, s=""):
        return nf.box(ax, x, y, 10, 5.5, s, fc=c, ec=ec, fs=9)
    # 1 orchestrator-worker
    nf.text(ax, 25, 49.5, t("오케스트레이터–작업자", "Orchestrator–worker"), bold=True, fs=10.5)
    o = nf.box(ax, 25, 42, 14, 5.5, t("오케스트레이터", "orchestrator"), fc=nf.GRAY_SOFT, ec=nf.INK, fs=9)
    for x in (12, 25, 38):
        nf.arrow(ax, o, worker(x, 31, s=t("작업자", "worker")), color=nf.MUTED, lw=1.3, gap=0.5)
    # 2 pipeline
    nf.text(ax, 75, 49.5, t("파이프라인", "Pipeline"), bold=True, fs=10.5)
    p = [worker(x, 38, s=s) for x, s in zip((60, 75, 90), t(["추출", "변환", "검토"], ["extract", "convert", "review"]))]
    nf.arrow(ax, p[0], p[1], color=nf.MUTED, lw=1.4, gap=0.3)
    nf.arrow(ax, p[1], p[2], color=nf.MUTED, lw=1.4, gap=0.3)
    # 3 debate
    nf.text(ax, 25, 21.5, t("토론 / 비평", "Debate / critique"), bold=True, fs=10.5)
    a = nf.box(ax, 12, 11, 15, 5.5, t("제안", "propose"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=9)
    b = nf.box(ax, 38, 11, 15, 5.5, t("비판", "criticise"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9)
    nf.arrow(ax, a, b, color=nf.MUTED, lw=1.4, both=True, gap=0.3)
    # 4 parallel
    nf.text(ax, 75, 21.5, t("병렬 분산", "Parallel split"), bold=True, fs=10.5)
    task = nf.box(ax, 62, 10.5, 12, 5.5, t("같은 과제", "one task"), fc=nf.GRAY_SOFT, ec=nf.INK, fs=9)
    parts = [worker(85, y, s=t("조각", "part")) for y in (17, 10.5, 4)]
    for q in parts:
        nf.arrow(ax, task, q, color=nf.MUTED, lw=1.3, gap=0.4)


@nf.figure("review-loop", size=(8.5, 3.9))
def review_loop(ax, t):
    nf.text(ax, 50, 43.5, t("orchestrator.py가 주제 하나를 처리하는 순서", "How orchestrator.py handles one topic"),
            bold=True, fs=10.5)
    res = nf.box(ax, 14, 32, 20, 9, t("조사자", "researcher"), fc=nf.BLUE_SOFT, ec=nf.BLUE)
    wri = nf.box(ax, 50, 32, 20, 9, t("작성자", "writer"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    rev = nf.box(ax, 86, 32, 20, 9, t("검토자", "reviewer"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.arrow(ax, res, wri, t("notes: 사실들", "notes: the facts"), lw=2, off=3.6, fs=9.5)
    nf.arrow(ax, wri, rev, t("draft: 초안", "draft"), lw=2, off=3.6, fs=9.5)
    for x, n in ((14, 1), (50, 2), (86, 3)):
        nf.badge(ax, x - 7.5, 38.7, n)
    ok = nf.box(ax, 86, 10, 24, 9, t("빠진 것 없음: 받아들임", "nothing missing: accept"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, rev, ok, color=nf.GREEN, lw=2)
    nf.badge(ax, 91, 21.5, 4, fc=nf.GREEN, tc=nf.WHITE)
    redo = nf.box(ax, 50, 10, 30, 9, t("빠진 것 있음: 반려, 다시 맡김\n(최대 세 번)", "something missing: rejected, redo\n(at most three tries)"),
                  fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)
    nf.arrow(ax, rev, redo, color=nf.RED, lw=2, rad=-0.0)
    nf.arrow(ax, redo, wri, color=nf.RED, lw=2, dashed=True)
    nf.note(ax, 17, 11, t("attention의 첫 초안은\n\"A causal mask hides future tokens.\"\n를 빠뜨려 반려되었습니다",
                          "attention's first draft left out\n\"A causal mask hides future tokens.\"\nand was rejected"), fs=9)


# ---------------------------------------------------------------- section 2

@nf.figure("version-conflict", size=(8.5, 4.2))
def version_conflict(ax, t):
    cols = [26, 56, 86]
    heads = t(["1. 둘 다 읽음", "2. A가 씀", "3. B가 쓰려 함"], ["1. both read", "2. A writes", "3. B tries to write"])
    for x, h in zip(cols, heads):
        nf.text(ax, x, 46.5, h, bold=True, fs=10.5)
    nf.text(ax, 1.5, 36, t("보드", "board"), fs=10, color=nf.MUTED, ha="left", bold=True)
    nf.text(ax, 1.5, 22, t("작성자 A", "writer A"), fs=10, color=nf.INDIGO, ha="left", bold=True)
    nf.text(ax, 1.5, 8, t("작성자 B", "writer B"), fs=10, color=nf.INDIGO, ha="left", bold=True)
    board = [nf.box(ax, x, 36, 25, 8, v, fc=fc, ec=nf.INK, fs=10) for x, v, fc in zip(
        cols, t(["\"demo\": 버전 0", "\"demo\": 버전 0 → 1", "\"demo\": 이미 버전 1"],
                ["\"demo\": version 0", "\"demo\": version 0 → 1", "\"demo\": already version 1"]),
        [nf.WHITE, nf.GREEN_SOFT, nf.WHITE])]
    a1 = nf.box(ax, 26, 22, 25, 8, t("읽었다: 버전 0", "read: version 0"), fc=nf.INDIGO_SOFT, fs=10)
    a2 = nf.box(ax, 56, 22, 25, 9, t("버전 0을 근거로 씀\n성공", "writes from version 0\naccepted"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    b1 = nf.box(ax, 26, 8, 25, 8, t("읽었다: 버전 0", "read: version 0"), fc=nf.INDIGO_SOFT, fs=10)
    b3 = nf.box(ax, 86, 8, 25, 9, t("버전 0을 근거로 씀\n거부: 충돌", "writes from version 0\nrejected: conflict"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, a1, a2, color=nf.MUTED, lw=1.5)
    nf.arrow(ax, b1, b3, t("A가 쓰는 동안 기다림", "waits while A writes"), color=nf.MUTED, lw=1.5, off=2.4)
    nf.arrow(ax, board[2], b3, "0 ≠ 1", color=nf.RED, lw=1.6, dashed=True, off=3)
    nf.note(ax, 56, 1.5, "conflict on 'demo': writer B wrote from an old version", fs=9.5)


@nf.figure("blackboard-rules", size=(8, 3.5))
def blackboard_rules(ax, t):
    ax.add_patch(Rectangle((33, 4), 34, 36, facecolor="#2f5d4a", edgecolor="#8a5a2b", linewidth=3, zorder=1))
    nf.text(ax, 50, 36.2, t("블랙보드", "blackboard"), color=nf.WHITE, bold=True, fs=10.5)
    for y, name in ((26, "notes"), (12.5, "draft")):
        nf.box(ax, 50, y, 26, 9.5, name, fc=nf.WHITE, ec=nf.LINE, bold=True, fs=10.5)
    # three rules point at the entries
    r = [nf.box(ax, 15.5, y, 29, 8, s, fc=c, ec=e, fs=9.5) for y, s, c, e in
         [(33, t("소유권: 누가 쓸 수 있나", "ownership: who may write"), nf.BLUE_SOFT, nf.BLUE),
          (20, t("버전: 몇 번 쓰였나", "version: how often written"), nf.AMBER_SOFT, nf.AMBER),
          (7, t("출처: 누가 어떤 입력으로", "provenance: by whom, from what"), nf.GREEN_SOFT, nf.GREEN)]]
    for q, y, c in zip(r, (33, 20, 7), (nf.BLUE, nf.AMBER, nf.GREEN)):
        nf.arrow(ax, q, (32.5, y), color=c, lw=1.6, gap=0.5)
    nf.box(ax, 87, 33, 20, 7, t("조사자: 쓴다", "researcher: writes"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=9.5)
    nf.box(ax, 87, 18, 20, 7, t("작성자: 쓴다", "writer: writes"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=9.5)
    nf.arrow(ax, (77, 31), (63.8, 26.5), color=nf.BLUE, lw=1.6, gap=0)
    nf.arrow(ax, (77, 17), (63.8, 13.5), color=nf.INDIGO, lw=1.6, gap=0)
    nf.arrow(ax, (67.5, 6), (76.5, 6), color=nf.AMBER, lw=1.6, gap=0)
    nf.box(ax, 87, 6, 20, 6, t("검토자: 읽는다", "reviewer: reads"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)


@nf.figure("hand-offs", size=(8, 3.1))
def hand_offs(ax, t):
    xs = [14, 50, 86]
    names = t(["에이전트 1", "에이전트 2", "에이전트 3"], ["agent 1", "agent 2", "agent 3"])
    bs = [nf.box(ax, x, 17, 22, 9, n, fc=nf.INDIGO_SOFT) for x, n in zip(xs, names)]
    for a, b in ((0, 1), (1, 2)):
        nf.arrow(ax, bs[a], bs[b], t("넘겨줌", "hand-off"), lw=2, off=3.4)
    for x, wide, s in zip(xs, (22, 13, 6), t(["문맥", "문맥이 줄어듦", "문맥이 더 줄어듦"], ["context", "context shrinks", "shrinks further"])):
        ax.add_patch(Rectangle((x - 11, 6), wide, 2.4, facecolor=nf.BLUE, edgecolor="none", zorder=2))
        nf.text(ax, x, 2.6, s, fs=9.5, color=nf.MUTED)
    for x, s in zip(xs, t(["오류 하나가 생김", "다음 입력이 됨", "계속 퍼짐"], ["an error appears", "becomes the next input", "keeps spreading"])):
        nf.node(ax, x, 28.5, "!", r=2.6, fc=nf.RED, fs=11)
        nf.text(ax, x, 34.5, s, color=nf.RED, fs=9.5)


# ---------------------------------------------------------------- section 3

@nf.figure("crash-journal", size=(8.5, 4.2))
def crash_journal(ax, t):
    x0, y0, cw, ch = 14, 41, 17, 5.8
    nf.text(ax, x0 + cw / 2, y0 + 3.4, t("채점", "grade"), bold=True, fs=10.5, color=nf.MUTED)
    nf.text(ax, x0 + 1.5 * cw, y0 + 3.4, t("메일", "email"), bold=True, fs=10.5, color=nf.MUTED)
    vals = [[f"grade:{s}", f"email:{s}"] for s in STUDENTS]
    col = {}
    for i in range(5):
        for j in range(2):
            n = 2 * i + j
            col[(i, j)] = nf.GREEN_SOFT if n < 5 else (nf.RED_SOFT if n == 5 else nf.GRAY_SOFT)
    c = nf.grid(ax, x0, y0, vals, cell=cw, cell_h=ch, rows=STUDENTS, fs=9.5, colors=col)
    ypark = c[2][1][1]
    nf.arrow(ax, (x0 + 2 * cw + 1, ypark), (x0 + 2 * cw + 8, ypark), color=nf.RED, lw=1.8, gap=0)
    nf.text(ax, x0 + 2 * cw + 10, ypark, t("메일은 나갔지만\n저널에 없음", "mail sent,\nnot in the journal"),
            color=nf.RED, bold=True, fs=10, ha="left")
    nf.text(ax, 82, 41.5, t("저널에 기록된 단계: 5개", "Steps in the journal: 5"), color=nf.GREEN, bold=True, fs=10)
    for y, fc, s in [(14, nf.GREEN_SOFT, t("끝나고 기록됨", "done and recorded")),
                     (8.5, nf.RED_SOFT, t("했지만 기록 없음", "done, not recorded")),
                     (3, nf.GRAY_SOFT, t("아직 안 함", "not yet"))]:
        nf.box(ax, 60, y, 4, 3, "", fc=fc, ec=nf.LINE, square=True)
        nf.text(ax, 63.5, y, s, ha="left", fs=9.5)
    nf.note(ax, 30, 3, t("park에게 메일을 보낸 직후 실행이 멈춥니다", "the run stops right after emailing park"))


@nf.figure("resume-compare", size=(8.5, 3.9))
def resume_compare(ax, t):
    nf.text(ax, 50, 44, t("멈춘 뒤 이어서 한 실행: 채점 2번, 메일 시도 3번, 건너뜀 5번", "The resumed run: graded 2, emails attempted 3, skipped 5"),
            bold=True, fs=10.5)
    rows = [(30, t("멱등성 키 없음", "keys off"), ["kim", "lee", "park", "park", "choi", "jung"], 3),
            (10, t("멱등성 키 있음", "keys on"), ["kim", "lee", "park", "choi", "jung"], None)]
    for y, label, names, dup in rows:
        nf.text(ax, 2, y + 8.5, label, bold=True, ha="left", fs=10.5)
        for k, n in enumerate(names):
            bad = dup is not None and k in (dup - 1, dup)
            nf.box(ax, 9 + k * 13.5, y, 11.5, 7, n, fc=nf.RED_SOFT if bad else nf.GREEN_SOFT,
                   ec=nf.RED if bad else nf.GREEN, fs=10, bold=bad)
        nf.text(ax, 9 + len(names) * 13.5 - 6, y - 6.5, t(f"실제로 배달된 메일 {len(names)}통", f"{len(names)} emails delivered"),
                fs=9.5, color=nf.MUTED, ha="right")
    nf.text(ax, 91, 30, t("park가\n두 통", "park gets\ntwo"), color=nf.RED, bold=True, fs=10)
    nf.text(ax, 91, 10, t("중복\n없음", "no\nduplicate"), color=nf.GREEN, bold=True, fs=10)


@nf.figure("intent-first", size=(8, 3.2))
def intent_first(ax, t):
    nf.text(ax, 50, 36.5, t("행동하기 전에 의도를, 행동한 뒤에 완료를 적습니다", "write the intent before acting, the completion after"),
            bold=True, fs=10.5)
    s1 = nf.box(ax, 15, 24, 24, 9, t('① 저널에\n"보내려는 중"', '1. journal:\n"about to send"'), fc=nf.INDIGO_SOFT, fs=9.5)
    s2 = nf.box(ax, 50, 24, 24, 9, t("② 메일을 보냄", "2. send the email"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    s3 = nf.box(ax, 85, 24, 24, 9, t('③ 저널에\n"끝남"', '3. journal:\n"done"'), fc=nf.INDIGO_SOFT, fs=9.5)
    nf.arrow(ax, s1, s2, lw=2)
    nf.arrow(ax, s2, s3, lw=2)
    for x in (32.5, 67.5):
        nf.arrow(ax, (x, 16.5), (x, 12.5), color=nf.RED, lw=1.4, dashed=True, gap=0)
        nf.text(ax, x, 10, t("여기서 멈추면", "if it stops here"), fs=9.5, color=nf.RED, bold=True)
        nf.text(ax, x, 4.2, t('저널에 "보내려는 중"이 남음\n→ 이미 갔는지 메일 시스템에 확인',
                              'the journal still says "about to send"\n→ ask the mail system if it went out'),
                fs=9, color=nf.INK)


# ---------------------------------------------------------------- section 4

def _span_bars(ax, spans, ypos, height=0.62):
    for (agent, task, status, a, b), y in zip(spans, ypos):
        colour = nf.RED if status == "rejected" else ROLE_COLOR[agent]
        ax.barh(y, b - a, left=a, height=height, color=colour, edgecolor="none", zorder=3)


@nf.figure("trace-timeline", size=(8.5, 4.4), kind="plot")
def trace_timeline(ax, t):
    ypos = list(range(len(SPANS)))[::-1]
    _span_bars(ax, SPANS, ypos)
    ax.set_yticks(ypos, [f"{a}  {task}" for a, task, *_ in SPANS], fontsize=9)
    for (agent, task, status, a, b), y in zip(SPANS, ypos):
        ax.text(b + 0.4, y, f"{a}–{b}", va="center", fontsize=9, color=nf.MUTED)
    ax.set_xlim(0, 37)
    ax.set_xticks(range(0, 34, 3) if False else [0, 3, 7, 9, 12, 16, 18, 21, 25, 27, 31, 33])
    ax.tick_params(axis="x", labelsize=9)
    ax.text(26.5, ypos[0] - 0.1, t("빨강: 반려된 검토", "red: a rejected review"), color=nf.RED, fontsize=10, ha="center")
    nf.style(ax, t("가상 시간 (단위)", "simulated time units"))
    ax.set_ylim(-0.7, len(SPANS) - 0.3)


@nf.figure("agent-totals", size=(8, 3.1), kind="plot", panels=("plot", "plot"))
def agent_totals(axes, t):
    busy = {}
    for agent, _, _, a, b in SPANS:
        busy[agent] = busy.get(agent, 0) + b - a
    names = ["researcher", "writer", "reviewer"]
    for ax, data, title, unit in ((axes[0], busy, t("일한 시간", "busy time"), t("가상 시간 단위", "time units")),
                                  (axes[1], TOKENS, t("토큰", "tokens"), t("토큰 수", "tokens"))):
        vals = [data[n] for n in names]
        ax.bar(names, vals, color=[ROLE_COLOR[n] for n in names], width=0.6, zorder=3)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, f"{v:,}", ha="center", fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_yticks([0, 4, 8, 12, 16] if data is busy else [0, 1000, 2000, 3000])
        ax.tick_params(axis="x", labelsize=9.5)
        nf.style(ax, None, unit, title)


@nf.figure("parallel-research", size=(8.5, 3.9), kind="plot")
def parallel_research(ax, t):
    # the three research steps do not depend on each other, so they run together (0-3);
    # the writer and reviewer steps keep their order and follow one after another from time 3
    par, clock = [], 3
    for ag, task, st, a, b in SPANS:
        if ag == "researcher":
            par.append((ag, task, st, 0, 3))
        else:
            par.append((ag, task, st, clock, clock + b - a))
            clock += b - a
    assert clock == 27
    for ag, _, st, a, b in SPANS:
        ax.barh(4.0, b - a, left=a, height=0.9, color=nf.RED if st == "rejected" else ROLE_COLOR[ag], edgecolor=nf.PAPER, zorder=3)
    r = 0
    for ag, _, st, a, b in par:
        if ag == "researcher":
            ax.barh(1.9 - r * 0.62, b - a, left=a, height=0.55, color=ROLE_COLOR[ag], edgecolor=nf.PAPER, zorder=3)
            r += 1
        else:
            ax.barh(1.28, b - a, left=a, height=0.55, color=nf.RED if st == "rejected" else ROLE_COLOR[ag],
                    edgecolor=nf.PAPER, zorder=3)
    ax.set_yticks([4.0, 1.3], [t("한 줄씩", "one after another"), t("조사만 병렬", "research in parallel")], fontsize=10)
    ax.set_xlim(0, 36)
    ax.set_xticks([0, 3, 9, 15, 21, 27, 33])
    ax.tick_params(axis="x", labelsize=9.5)
    ax.text(33.6, 4.0, "33", fontsize=11, fontweight="bold", va="center")
    ax.text(27.6, 1.28, "27", fontsize=11, fontweight="bold", va="center")
    ax.text(0.3, 3.2, t("조사 3 + 3 + 3 = 9단위", "research 3 + 3 + 3 = 9 units"), fontsize=9.5, color=nf.BLUE)
    ax.text(3.5, 1.9, t("조사 세 개를 동시에 (3단위)", "three research steps together (3 units)"), fontsize=9.5, color=nf.BLUE, va="center")
    ax.text(0.3, 0.1, t("토큰은 똑같이 6,800개", "tokens stay at 6,800"), fontsize=9.5, color=nf.MUTED)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ROLE_COLOR["researcher"], label=t("조사자", "researcher")),
                       Patch(color=ROLE_COLOR["writer"], label=t("작성자", "writer")),
                       Patch(color=ROLE_COLOR["reviewer"], label=t("검토자", "reviewer")),
                       Patch(color=nf.RED, label=t("반려", "rejected"))],
              loc="lower right", ncol=2, frameon=False, fontsize=9.5)
    nf.style(ax, t("가상 시간 (단위)", "simulated time units"))
    ax.set_ylim(-0.3, 4.7)


# ---------------------------------------------------------------- the story box: the Hearsay-II timeline

@nf.figure("story-timeline", size=(8.5, 2.9))
def story_timeline(ax, t):
    ax.plot([8, 92], [22.5, 22.5], color=nf.INK, lw=2.4, solid_capstyle="round", zorder=1)
    nf.node(ax, 8, 22.5, "", r=1.6, fc=nf.INDIGO)
    nf.node(ax, 92, 22.5, "", r=1.6, fc=nf.INDIGO)
    nf.text(ax, 8, 27.5, "1971", bold=True, fs=12)
    nf.text(ax, 92, 27.5, t("1976 (기한, 연말 시험)", "1976 (deadline, year-end test)"), bold=True, fs=11, ha="right")
    d = nf.box(ax, 18, 10.5, 30, 12, t("DARPA가 음성 이해\n연구 계획을 시작", "DARPA starts a\nspeech-understanding program"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    g = nf.box(ax, 51, 10.5, 28, 12, t("목표: 약 1,000단어,\n이해 오류 10% 아래", "goal: about 1,000 words,\nerror under 10%"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    h = nf.box(ax, 84, 10.5, 28, 12, t("Hearsay-II: 시험 문장의\n약 90%를 올바르게 해석", "Hearsay-II: about 90% of\ntest sentences understood"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, (8, 20.5), (13, 17.3), color=nf.MUTED, lw=1.3, gap=0)
    nf.arrow(ax, (92, 20.5), (88, 17.3), color=nf.MUTED, lw=1.3, gap=0)
    nf.note(ax, 50, 1.6, t("Hearsay-II는 카네기멜런 대학교에서 만든 시스템이며, 결과는 보고된 값입니다", "Hearsay-II was built at Carnegie Mellon University; the result is the reported figure"), fs=9)


nf.run(__file__)
