# Concept pictures for the notes of "Coding with AI".
#   python3 content/coding-with-ai/media/figures.py                 draw every picture (Korean and English)
#   python3 content/coding-with-ai/media/figures.py five-cases      draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (ai_median.out, property_check.out) or are computed here.
import pathlib
import sys

from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402


def buggy_median(values):          # the assistant's function of ai_median.py
    values = sorted(values)
    return values[len(values) // 2]


CASES = [[3, 1, 2], [5], [4, 1, 3, 2], [-5, -1, -3], [10, 20]]
EXPECTED = [2, 5, 2.5, -3, 15]
GOT = [buggy_median(c) for c in CASES]          # 2, 5, 3, -3, 20 (the same as ai_median.out)


def num(v):
    return str(v).replace("-", "−")


def lst(values):
    return "[" + ", ".join(num(v) for v in values) + "]"


# ---------------------------------------------------------------- section 0

@nf.figure("confident-answer", size=(8, 3.4))
def confident_answer(ax, t):
    ai = nf.robot(ax, 10, 25, s=12)
    nf.note(ax, 10, 14, t("AI 도우미", "AI assistant"), fs=9.5)
    code = nf.bubble(ax, 41, 24, 32, 14, "def median(values):\n    ...", fc=nf.WHITE, ec=nf.INDIGO, fs=10.5, tail="left")
    nf.note(ax, 41, 11.5, t("자신만만하고 그럴듯한 코드", "confident, plausible-looking code"), fs=9.5)
    right = nf.box(ax, 85, 32, 26, 9, t("맞으면: 다행", "right: lucky"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    wrong = nf.box(ax, 85, 14, 26, 9, t("틀리면: 내 책임", "wrong: my problem"), fc=nf.RED_SOFT, ec=nf.RED, bold=True)
    nf.arrow(ax, code, right, color=nf.GREEN)
    nf.arrow(ax, code, wrong, color=nf.RED)
    nf.note(ax, 66, 4, t("확인 없이 그대로 제출하면", "if I hand it in without checking"), fs=9.5)


# ---------------------------------------------------------------- section 1

@nf.figure("assistant-kinds", size=(8.5, 4.2))
def assistant_kinds(ax, t):
    cols = [(17, t("채팅 도우미", "Chat assistant"),
             [t("말로 요청", "ask in words"), t("답과 코드", "answer and code"), t("내가 복사해 씀", "I copy it")]),
            (50, t("자동 완성", "Inline completion"),
             [t("내가 입력 중", "I am typing"), t("다음 줄 제안", "next line suggested"), t("내가 받아들임", "I accept it")]),
            (83, t("코딩 에이전트", "Coding agent"),
             [t("파일 읽기", "reads files"), t("명령 실행", "runs commands"), t("프로젝트 고침", "edits the project")])]
    for k, (x, title, steps) in enumerate(cols):
        nf.text(ax, x, 45, title, bold=True)
        ys = [37, 27, 17]
        who = [nf.INDIGO_SOFT, nf.GRAY_SOFT, nf.INDIGO_SOFT]
        if k == 2:
            who = [nf.GRAY_SOFT, nf.GRAY_SOFT, nf.RED_SOFT]
        elif k == 1:
            who = [nf.INDIGO_SOFT, nf.GRAY_SOFT, nf.INDIGO_SOFT]
        bs = []
        for y, s, fc in zip(ys, steps, who):
            ec = nf.RED if fc == nf.RED_SOFT else (nf.INDIGO if fc == nf.INDIGO_SOFT else nf.MUTED)
            bs.append(nf.box(ax, x, y, 27, 7.5, s, fc=fc, ec=ec, fs=10.5))
        nf.arrow(ax, bs[0], bs[1], lw=1.4)
        nf.arrow(ax, bs[1], bs[2], lw=1.4)
    nf.arrow(ax, (8, 7.8), (92, 7.8), color=nf.AMBER, lw=2.2)
    nf.note(ax, 50, 11, t("도우미가 직접 하는 일이 점점 늘어납니다", "the assistant does more and more by itself"), fs=9.5)
    nf.box(ax, 15, 3, 3, 2.4, "", fc=nf.INDIGO_SOFT, ec=nf.INDIGO, lw=1.2)
    nf.text(ax, 17.5, 3, t("내가 하는 일", "I do this"), ha="left", fs=9.5)
    nf.box(ax, 44, 3, 3, 2.4, "", fc=nf.GRAY_SOFT, ec=nf.MUTED, lw=1.2)
    nf.text(ax, 46.5, 3, t("도우미가 하는 일", "the assistant does this"), ha="left", fs=9.5)
    nf.box(ax, 78, 3, 3, 2.4, "", fc=nf.RED_SOFT, ec=nf.RED, lw=1.2)
    nf.text(ax, 80.5, 3, t("내 파일을 바꿈", "changes my files"), ha="left", fs=9.5)


@nf.figure("next-token", size=(8, 2.8))
def next_token(ax, t):
    nf.note(ax, 36, 33, t("지금까지 쓴 조각 (토큰)", "the pieces written so far (tokens)"), fs=10)
    prev = None
    for k, s in enumerate(["def", "median", "(", "values", "):"]):
        b = nf.box(ax, 9 + k * 15, 22, 13.5, 8, s, fc=nf.WHITE, fs=10.5)
        if prev:
            nf.arrow(ax, prev, b, lw=1.1, color=nf.MUTED, gap=0.2)
        prev = b
    q = nf.box(ax, 87, 22, 14, 8, "?", fc=nf.AMBER_SOFT, ec=nf.AMBER, dashed=True, bold=True, fs=13)
    nf.arrow(ax, prev, q, lw=1.4, color=nf.AMBER, gap=0.5)
    nf.note(ax, 87, 33, t("다음 조각", "next piece"), fs=10)
    nf.box(ax, 28, 7.5, 40, 7, t("가장 그럴듯한 조각을 고름", "picks the most plausible piece"), fc=nf.INDIGO_SOFT, fs=10)
    nf.text(ax, 51, 7.5, "≠", fs=16, bold=True, color=nf.RED)
    nf.box(ax, 75, 7.5, 40, 7, t("올바른 코드", "correct code"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)


@nf.figure("agent-peas", size=(8, 3.0))
def agent_peas(ax, t):
    s = nf.box(ax, 16, 24, 26, 14, t("파일 내용\n명령 출력", "file contents\ncommand output"), fc=nf.BLUE_SOFT, ec=nf.BLUE)
    a = nf.robot(ax, 50, 26, s=12)
    nf.note(ax, 50, 14, t("코딩 에이전트", "coding agent"), fs=10)
    o = nf.box(ax, 84, 24, 26, 14, t("내 파일을\n고침", "edits my\nfiles"), fc=nf.RED_SOFT, ec=nf.RED, bold=True)
    nf.arrow(ax, s, a, t("센서", "sensor"), off=2.6, color=nf.BLUE)
    nf.arrow(ax, a, o, t("액추에이터", "actuator"), off=2.6, color=nf.RED)
    nf.note(ax, 50, 3.6, t("진짜 세계가 바뀌므로 권한과 안전장치가 중요합니다", "it changes the real world, so permissions and safeguards matter"), fs=9.5)


# ---------------------------------------------------------------- section 2

@nf.figure("prompt-compare", size=(8.5, 4.2))
def prompt_compare(ax, t):
    nf.text(ax, 13, 46, "Weak", bold=True, color=nf.RED)
    nf.box(ax, 13, 35, 22, 11, "write a median\nfunction", fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.note(ax, 13, 23, t("무엇을 원하는지\n알 수 없음", "nobody can tell\nwhat is wanted"), fs=9.5)
    nf.text(ax, 63, 46, "Better", bold=True, color=nf.GREEN)
    rows = [("Write a Python 3 function median(values) -> float", t("맥락·과제", "context, task"), nf.BLUE_SOFT, nf.BLUE),
            ("Even length: return the mean of the two middle values", t("제약", "constraint"), nf.AMBER_SOFT, nf.AMBER),
            ("Empty list: raise ValueError with a clear message", t("제약", "constraint"), nf.AMBER_SOFT, nf.AMBER),
            ("Do not modify the caller's list", t("제약", "constraint"), nf.AMBER_SOFT, nf.AMBER),
            ("Examples: [3,1,2] -> 2, [4,1,3,2] -> 2.5, [] -> ValueError", t("예시", "examples"), nf.GREEN_SOFT, nf.GREEN),
            ("Also give me pytest tests for these cases", t("테스트 요청", "ask for tests"), nf.INDIGO_SOFT, nf.INDIGO)]
    for k, (line, tag, fc, ec) in enumerate(rows):
        y = 40 - k * 6.9
        nf.box(ax, 40, y, 12.5, 5.6, tag, fc=fc, ec=ec, fs=9, bold=True)
        nf.box(ax, 75.5, y, 41, 5.6, line, fc=nf.WHITE, ec=ec, fs=9)


@nf.figure("examples-as-tests", size=(8, 3.2))
def examples_as_tests(ax, t):
    nf.text(ax, 30, 38.5, t("요청에 적은 예시", "examples written in the request"), bold=True)
    c = nf.grid(ax, 6, 29.5, [["[3, 1, 2]", "2"], ["[4, 1, 3, 2]", "2.5"], ["[]", "ValueError"]], cell=21, cell_h=7.5,
                cols=[t("입력", "input"), t("기대하는 답", "expected answer")], fs=10,
                colors={(1, 0): nf.AMBER_SOFT, (1, 1): nf.AMBER_SOFT, (2, 0): nf.AMBER_SOFT, (2, 1): nf.AMBER_SOFT})
    nf.note(ax, 30, 3.5, t("앞의 하나는 평범한 입력, 아래 둘은 경계 사례", "one ordinary input; the two below are edge cases"), fs=9.5)
    t1 = nf.box(ax, 84, 24, 24, 12, t("테스트\n(pytest)", "tests\n(pytest)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, (49, 23.5), t1, color=nf.GREEN, lw=2)
    nf.note(ax, 84, 12, t("함수를 실행해\n기대하는 답과 비교", "run the function and\ncompare with the answer"), fs=9.5)


# ---------------------------------------------------------------- section 3

@nf.figure("middle-by-hand", size=(8, 3.8))
def middle_by_hand(ax, t):
    nf.text(ax, 25, 44.5, t("도우미의 함수", "the assistant's function"), bold=True, color=nf.RED)
    nf.text(ax, 75, 44.5, t("정답", "the right answer"), bold=True, color=nf.GREEN)
    ax.plot([50, 50], [4, 46], color=nf.LINE, lw=1.2, zorder=1)
    vals = [1, 2, 3, 4]
    nf.note(ax, 25, 39.5, t("[4, 1, 3, 2]를 정렬한 뒤", "[4, 1, 3, 2] after sorting"), fs=9.5)
    nf.grid(ax, 9, 34, [vals], cell=8, cols=["0", "1", "2", "3"], colors={(0, 2): nf.RED_SOFT}, bold={(0, 2)})
    nf.text(ax, 25, 18, "4 // 2 = 2", fs=11.5)
    nf.text(ax, 25, 11, t("자리 2의 값 = 3", "the value at position 2 = 3"), fs=11, bold=True, color=nf.RED)
    nf.note(ax, 25, 4.5, t("가운데 두 값 중 위쪽만 고릅니다", "picks only the upper of the two middle values"), fs=9.5)
    nf.note(ax, 75, 39.5, t("같은 정렬된 리스트", "the same sorted list"), fs=9.5)
    nf.grid(ax, 59, 34, [vals], cell=8, cols=["0", "1", "2", "3"], colors={(0, 1): nf.GREEN_SOFT, (0, 2): nf.GREEN_SOFT})
    nf.text(ax, 75, 18, t("가운데 두 값: 2와 3", "the two middle values: 2 and 3"), fs=11)
    nf.text(ax, 75, 11, "(2 + 3) / 2 = 2.5", fs=11, bold=True, color=nf.GREEN)
    nf.note(ax, 75, 4.5, t("개수가 짝수이면 두 값의 평균", "with an even count, take their mean"), fs=9.5)


@nf.figure("five-cases", size=(8.5, 3.3))
def five_cases(ax, t):
    xs = [10.5, 30, 49.5, 69, 88.5]
    for k, x in enumerate(xs):
        ok = GOT[k] == EXPECTED[k]
        nf.box(ax, x, 17, 18, 15, f"{lst(CASES[k])}\n→ {num(GOT[k])}", fc=nf.GREEN_SOFT if ok else nf.RED_SOFT,
               ec=nf.GREEN if ok else nf.RED, fs=10, bold=not ok)
        nf.text(ax, x, 6.5, t("맞음", "right") if ok else t(f"틀림: {num(EXPECTED[k])}", f"wrong: {num(EXPECTED[k])}"),
                fs=9.5, color=nf.GREEN if ok else nf.RED)
    nf.text(ax, 10.5, 31, t("도우미가 준 테스트", "the test it came with"), fs=9.5, color=nf.INDIGO, bold=True)
    nf.arrow(ax, (10.5, 29.7), (10.5, 25.2), color=nf.INDIGO, lw=1.4, gap=0)
    nf.line(ax, (42, 28.5), (96, 28.5), color=nf.RED, lw=1.6)
    nf.text(ax, 69, 32, t("짝수 길이는 모두 틀립니다", "every even-length list is wrong"), fs=10, color=nf.RED, bold=True)
    for x in (49.5, 88.5):
        nf.arrow(ax, (x, 28.5), (x, 25.2), color=nf.RED, lw=1.4, gap=0)


@nf.figure("empty-list-error", size=(8, 3.3))
def empty_list_error(ax, t):
    nf.text(ax, 17, 37, "median([])", bold=True, fs=11.5)
    b = nf.box(ax, 17, 25, 24, 10, t("도우미의 함수", "the assistant's\nfunction"), fc=nf.GRAY_SOFT, ec=nf.MUTED)
    f = nf.box(ax, 17, 8, 24, 8, t("고친 함수", "fixed function"), fc=nf.GRAY_SOFT, ec=nf.MUTED)
    r1 = nf.box(ax, 66, 25, 56, 9, "IndexError: list index out of range", fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    r2 = nf.box(ax, 66, 8, 56, 8, "ValueError: median() of an empty list is undefined", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, b, r1, color=nf.RED)
    nf.arrow(ax, f, r2, color=nf.GREEN)
    nf.note(ax, 66, 32.5, t("진짜 문제를 알려 주지 않는 메시지", "a message that hides the real problem"), fs=9.5, color=nf.RED)
    nf.note(ax, 66, 15.5, t("빈 리스트에는 중앙값이 없다고 분명히 말해 줌", "says clearly: an empty list has no median"), fs=9.5, color=nf.GREEN)


# ---------------------------------------------------------------- section 4

@nf.figure("check-steps", size=(8.5, 3.4))
def check_steps(ax, t):
    steps = [(t("읽기", "read"), t("모든 줄을\n설명할 수 있나?", "can I explain\nevery line?")),
             (t("실행", "run"), t("요청의 예시,\n직접 고른 경계 사례", "the request's examples,\nedge cases I pick")),
             (t("성질 검사", "check properties"), t("입력이 무엇이든\n참이어야 하는 규칙", "rules that hold\nfor any input")),
             (t("기준과 비교", "compare"), "statistics.median"),
             (t("diff 읽기", "read the diff"), t("에이전트가 바꾼 것,\n특히 테스트·설정", "what an agent changed,\nespecially tests"))]
    prev = None
    for k, (title, sub) in enumerate(steps):
        x = 10.5 + k * 19.5
        b = nf.box(ax, x, 27, 17, 9, title, fc=nf.INDIGO_SOFT, fs=10.5, bold=True)
        nf.badge(ax, x - 7.2, 33.2, k + 1, r=2.2)
        nf.note(ax, x, 17.5, sub, fs=9)
        if prev:
            nf.arrow(ax, prev, b, lw=1.4, gap=0.4)
        prev = b
    nf.box(ax, 50, 4.5, 80, 5.5, t("누가 썼든 제출한 사람이 책임집니다", "whoever wrote it, the person who hands it in is responsible"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10, bold=True)


@nf.figure("counterexample-search", size=(8.5, 3.6))
def counterexample_search(ax, t):
    a = nf.box(ax, 12, 33, 20, 13, t("무작위 리스트\n최대 1000개\n(시드 7)", "random lists,\nup to 1000\n(seed 7)"), fc=nf.WHITE, fs=10)
    b = nf.box(ax, 38, 33, 22, 13, t("기준과 비교\nstatistics.median", "compare with\nstatistics.median"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    c = nf.box(ax, 80, 33, 34, 13, t("첫 실패\n", "first failure\n") + lst([-11, 5, -17, -16, 14, -14]),
               fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    d = nf.box(ax, 80, 10, 28, 11, t("줄이기\n(shrink)", "shrinking"), fc=nf.INDIGO_SOFT)
    e = nf.box(ax, 45, 10, 30, 11, t("가장 단순한 반례\n", "simplest counterexample\n") + lst([0, -1]),
               fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, a, b)
    nf.arrow(ax, b, c, t("다르면", "if different"), off=2.6, color=nf.RED)
    nf.arrow(ax, c, d)
    nf.arrow(ax, d, e)
    nf.note(ax, 12, 10, t("컴퓨터가 반례를\n찾아 줍니다", "the computer finds\nthe counterexample"), fs=9.5)


@nf.figure("shrinking-moves", size=(8.5, 3.9))
def shrinking_moves(ax, t):
    nf.text(ax, 17, 43.5, t("실패하는 리스트", "a failing list"), bold=True)
    big = [-11, 5, -17, -16, 14, -14]
    nf.grid(ax, 3, 37, [[num(v) for v in big]], cell=4.6, cell_h=6, fs=8.8, colors=lambda i, j, v: nf.RED_SOFT)
    nf.text(ax, 60, 43.5, t("셋 중 하나로 단순하게", "make it simpler in one of three ways"), bold=True)
    moves = [t("(a) 숫자 하나 빼기", "(a) remove one number"), t("(b) 숫자 둘 빼기", "(b) remove two numbers"),
             t("(c) 숫자 하나를 0 쪽으로 절반 옮기기", "(c) move one number halfway toward 0")]
    ax.plot([36.5, 36.5], [34, 16], color=nf.MUTED, lw=1.4, zorder=1)
    nf.arrow(ax, (31.5, 34), (36.5, 34), lw=1.4, gap=0, color=nf.MUTED, head=False)
    for k, s_ in enumerate(moves):
        y = 34 - k * 9
        bb = nf.box(ax, 61, y, 36, 6.5, s_, fc=nf.WHITE, fs=9.5)
        nf.arrow(ax, (36.5, y), (42.2, y), lw=1.4, gap=0, color=nf.MUTED)
    nf.box(ax, 60, 6, 46, 7, t("여전히 실패하는 가장 단순한 것을 골라 되풀이", "keep the simplest that still fails; repeat"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    nf.arrow(ax, (60, 12.6), (60, 9.8), lw=1.4, gap=0)
    nf.text(ax, 88, 43.5, t("끝에 남은 것", "what is left"), bold=True)
    nf.note(ax, 88, 39.5, t("숫자 두 개짜리 반례", "a two-number case"), fs=9.5)
    nf.grid(ax, 81, 36, [[num(0), num(-1)]], cell=7, cell_h=7, fs=11, colors=lambda i, j, v: nf.GREEN_SOFT, bold={(0, 0), (0, 1)})
    nf.arrow(ax, (84, 8), (88, 27.5), lw=1.6, color=nf.GREEN, gap=0)


@nf.figure("number-line", size=(8, 2.6))
def number_line(ax, t):
    def X(v):
        return 62 + 36 * v
    ax.plot([X(-1.6), X(0.7)], [14, 14], color=nf.MUTED, lw=1.6, zorder=1)
    for v in (-1.5, -1, -0.5, 0, 0.5):
        ax.plot([X(v), X(v)], [12.5, 15.5], color=nf.MUTED, lw=1.2, zorder=1)
        nf.text(ax, X(v), 9.5, num(v) if v else "0", fs=9.5, color=nf.MUTED)
    nf.node(ax, X(-1), 14, "", r=1.6, fc=nf.INDIGO)
    nf.node(ax, X(0), 14, "", r=1.6, fc=nf.INDIGO)
    nf.text(ax, X(-1), 18.5, t("리스트의 값 −1", "list value −1"), fs=9.5, color=nf.INDIGO)
    nf.node(ax, X(-0.5), 14, "", r=2.2, fc=nf.GREEN)
    nf.text(ax, X(-0.5) - 5, 26, t("정답 −0.5", "right answer −0.5"), fs=10.5, color=nf.GREEN, bold=True)
    nf.text(ax, X(-0.5), 22.4, t("(−1과 0의 평균)", "(mean of −1 and 0)"), fs=9.5, color=nf.GREEN)
    nf.text(ax, X(0) + 7, 26, t("함수가 돌려준 0", "the function returned 0"), fs=10.5, color=nf.RED, bold=True)
    nf.text(ax, X(0) + 7, 22.4, t("(위쪽 값)", "(the upper value)"), fs=9.5, color=nf.RED)
    nf.text(ax, 16, 28, "median([0, −1])", fs=11, bold=True, ha="center")
    nf.note(ax, 16, 22, t("정렬하면 [−1, 0]", "sorted: [−1, 0]"), fs=9.5)


@nf.figure("shuffle-property", size=(8.5, 3.6))
def shuffle_property(ax, t):
    v = [4, 1, 3, 2]
    w = [2, 4, 1, 3]                       # the same numbers, shuffled
    nf.text(ax, 12, 41, "v", fs=11.5, bold=True)
    c1 = nf.grid(ax, 4, 38, [[str(x) for x in v]], cell=5, cell_h=6, fs=10.5)
    nf.text(ax, 14, 24.5, t("섞은 v", "shuffled v"), fs=11.5, bold=True)
    c2 = nf.grid(ax, 4, 21.5, [[str(x) for x in w]], cell=5, cell_h=6, fs=10.5, colors=lambda i, j, x: nf.AMBER_SOFT)
    m = nf.box(ax, 50, 28, 24, 14, t("정렬한 뒤\n가운데 자리를 고름", "sort, then take\nthe middle spot"), fc=nf.INDIGO_SOFT, fs=10)
    nf.arrow(ax, (25, 37), m, color=nf.MUTED, gap=0.5)
    nf.arrow(ax, (25, 18.5), m, color=nf.MUTED, gap=0.5)
    r1 = nf.box(ax, 85, 38, 26, 8, "median(v) = 3", fc=nf.WHITE, fs=10)
    r2 = nf.box(ax, 85, 18, 26, 8, t("median(섞은 v) = 3", "median(shuffled v) = 3"), fc=nf.WHITE, fs=10)
    nf.arrow(ax, m, r1, color=nf.MUTED)
    nf.arrow(ax, m, r2, color=nf.MUTED)
    nf.text(ax, 85, 28, "=", fs=18, bold=True, color=nf.GREEN)
    nf.note(ax, 50, 6.5, t("버그가 있어도 매번 똑같이 틀리므로 섞기 검사는 통과합니다 (정답은 2.5)",
                           "the bug is wrong in the same way every time, so the shuffle check passes (the answer is 2.5)"), fs=9.5)


# ---------------------------------------------------------------- section 5

@nf.figure("ai-use-log", size=(8, 3.8))
def ai_use_log(ax, t):
    rows = [(t("도구", "tool"), t("채팅 도우미", "chat assistant")),
            (t("요청", "request"), t("회문 판별 함수와 테스트", "a palindrome checker with tests")),
            (t("받아들인 것", "kept"), t("함수의 뼈대", "the skeleton of the function")),
            (t("바꾼 것", "changed"), t("공백과 대문자를 무시하도록 한 줄 추가", "added one line to ignore spaces and capitals")),
            (t("이유", "reason"), t("'A man a plan'처럼 공백이 있는 입력에서 실패", "failed on input with spaces such as 'A man a plan'"))]
    fcs = [nf.GRAY_SOFT, nf.BLUE_SOFT, nf.GREEN_SOFT, nf.AMBER_SOFT, nf.RED_SOFT]
    ecs = [nf.MUTED, nf.BLUE, nf.GREEN, nf.AMBER, nf.RED]
    nf.text(ax, 50, 44, t("AI 사용 기록 한 줄의 예", "one entry of an AI-use log"), bold=True)
    for k, ((lab, val), fc, ec) in enumerate(zip(rows, fcs, ecs)):
        y = 36 - k * 7.5
        nf.box(ax, 16, y, 22, 6, lab, fc=fc, ec=ec, bold=True, fs=10)
        nf.box(ax, 64, y, 66, 6, val, fc=nf.WHITE, ec=ec, fs=10)


@nf.figure("ai-use-rules", size=(8, 3.2))
def ai_use_rules(ax, t):
    nf.text(ax, 25, 35, t("해도 되는 것", "allowed"), bold=True, color=nf.GREEN)
    nf.text(ax, 75, 35, t("붙여 넣지 않는 것", "never paste in"), bold=True, color=nf.RED)
    for k, s in enumerate([t("코딩에 AI 도우미 쓰기\n(과제에 달리 없다면)", "using an AI assistant for coding\n(unless the task says otherwise)"),
                           t("AI 사용 기록 남기기", "keeping an AI-use log"),
                           t("모든 줄을 설명할 수 있기", "being able to explain every line")]):
        nf.box(ax, 25, 26 - k * 9.5, 42, 8, s, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    for k, s in enumerate([t("시험 문제", "exam questions"), t("다른 학생의 작업", "another student's work"),
                           t("개인 정보", "personal information")]):
        nf.box(ax, 75, 26 - k * 9.5, 42, 8, s, fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    ax.plot([50, 50], [3, 38], color=nf.LINE, lw=1.2, zorder=1)


# ---------------------------------------------------------------- story

@nf.figure("story-numbers", size=(8, 3.4))
def story_numbers(ax, t):
    def bars(x0, title, items, top, maxv, unit_label):
        nf.text(ax, x0 + 18, 38, title, bold=True, fs=10.5)
        for k, (label, v, col, shown) in enumerate(items):
            y = 27 - k * 12
            nf.text(ax, x0, y + 5.2, label, ha="left", fs=9.5, color=nf.MUTED)
            w = 28 * v / maxv
            ax.add_patch(Rectangle((x0, y - 3), w, 6.5, facecolor=col[0], edgecolor=col[1], linewidth=1.4, zorder=2))
            nf.text(ax, x0 + w + 1.2, y + 0.2, shown, ha="left", bold=True, fs=10.5)
    bars(3, t("걸린 시간", "time it took"),
         [(t("계획", "planned"), 0.5, (nf.AMBER_SOFT, nf.AMBER), t("6개월", "6 months")),
          (t("실제", "actual"), 3, (nf.INDIGO_SOFT, nf.INDIGO), t("약 3년", "about 3 years"))], 3, 3, "")
    bars(56, t("같은 문제를 풀 명령 수", "instructions for one problem"),
         [(t("손으로 쓰면 (많게는)", "by hand (at most)"), 1000, (nf.RED_SOFT, nf.RED), t("1000개", "1000")),
          ("FORTRAN", 47, (nf.GREEN_SOFT, nf.GREEN), t("47개", "47"))], 3, 1000, "")
    nf.note(ax, 50, 5, t("막대 길이는 각 숫자에 비례합니다", "bar lengths are proportional to the numbers"), fs=9.5)


nf.run(__file__)
