# Concept pictures for the notes of "Prompts and context design".
#   python3 content/prompting/media/figures.py              draw every picture (Korean and English)
#   python3 content/prompting/media/figures.py chat-flatten draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (chat_template.out, few_shot.out, structured_output.out).
import pathlib
import sys

from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# few_shot.out: accuracy on 12 new questions
SHOTS = [("예시 0개", "0 examples", 0.00), ("예시 3개", "3 examples", 0.50), ("예시 6개", "6 examples", 0.83),
         ("예시 9개", "9 examples", 0.92), ("예시 9개, 하나의 라벨이 틀림", "9 examples, one label wrong", 0.83),
         ("같은 9개를 거꾸로 놓음", "same 9, reversed order", 1.00)]
# structured_output.out: up to N attempts
ATTEMPTS = [1, 2, 3]
VALID = [66.7, 95.7, 99.4]
CALLS = [1.00, 1.32, 1.38]
# chat_template.out: the context budget
TOTAL = 61
BUDGETS = [(4000, 61, 1356, 1), (1000, 42, 941, 11), (400, 15, 344, 24)]   # budget, kept, tokens, earliest question


# ---------------------------------------------------------------- section 0

@nf.figure("vague-vs-clear", size=(8, 3.4))
def vague_vs_clear(ax, t):
    rows = [(30, t("막연한 부탁", "A vague request"), t("맛있는 거 해 줘", "Make something tasty"),
             t("엉뚱한 결과", "an off-target dish"), nf.RED_SOFT, nf.RED),
            (10, t("빠짐없는 부탁", "A complete request"),
             t("4인분, 매운 것은 빼고,\n30분 안에, 이런 느낌으로", "For 4, nothing spicy,\nwithin 30 minutes, like this"),
             t("원하는 결과", "the dish you wanted"), nf.GREEN_SOFT, nf.GREEN)]
    for y, head, ask, result, fc, ec in rows:
        nf.text(ax, 3, y + 11, head, bold=True, ha="left", fs=10.5)
        p = nf.person(ax, 6, y - 4, s=9, color=nf.INDIGO)
        b = nf.bubble(ax, 33, y, 36, 10, ask, fs=10, tail=None)
        c = nf.box(ax, 62, y, 17, 10, t("요리사", "the cook"), fs=10, fc=nf.WHITE)
        r = nf.box(ax, 86, y, 22, 10, result, fs=10, fc=fc, ec=ec, bold=True)
        nf.arrow(ax, b, c, color=nf.MUTED)
        nf.arrow(ax, c, r, color=nf.MUTED)
    nf.note(ax, 50, 1.2, t("개념을 보여 주는 스케치입니다.", "A sketch of the idea."), fs=9)


@nf.figure("three-facts", size=(8.5, 2.6))
def three_facts(ax, t):
    facts = [(t("모델은 다음 토큰을\n예측한다", "The model predicts\nthe next token"),
              t("예시와 단계가 이어 쓸 글을\n이끈다", "examples and steps\nguide what comes next")),
             (t("특정한 대화 형식으로\n파인튜닝되었다", "It was fine-tuned for\na chat format"),
              t("그 형식(채팅 템플릿)에\n맞춰 준다", "we match that format\n(the chat template)")),
             (t("문맥은 유한하고\n메모리를 먹는다", "Context is finite\nand uses memory"),
              t("문맥을 관리한다", "we manage the context"))]
    for i, (fact, tip) in enumerate(facts):
        x = 17 + i * 33
        a = nf.box(ax, x, 22, 29, 11, fact, fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10.5)
        b = nf.box(ax, x, 6.5, 29, 9, tip, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
        nf.arrow(ax, a, b, color=nf.MUTED)


# ---------------------------------------------------------------- section 1

@nf.figure("chat-flatten", size=(8.5, 5.0))
def chat_flatten(ax, t):
    nf.text(ax, 18, 55.5, t("채팅 API가 받는 것: 메시지 목록", "What the chat API gets: messages"),
            bold=True, fs=10)
    nf.text(ax, 70, 55.5, t("모델이 읽는 것: 토큰 한 줄", "What the model reads: one token stream"),
            bold=True, fs=10)
    msgs = [("system", "You are a teaching assistant…", nf.AMBER_SOFT, nf.AMBER),
            ("user", "What is a KV cache?", nf.INDIGO_SOFT, nf.INDIGO),
            ("assistant", "It stores the attention keys…", nf.GREEN_SOFT, nf.GREEN),
            ("user", "Why does it use so much memory?", nf.INDIGO_SOFT, nf.INDIGO)]
    ys = [47, 37, 27, 17]
    for (role, body, fc, ec), y in zip(msgs, ys):
        a = nf.box(ax, 18, y, 31, 8, f"{role}\n{body}", fc=fc, ec=ec, fs=9)
        end = "" if role in ("system",) else ""
        b = nf.box(ax, 71, y, 46, 8, f"<|im_start|>{role}\n{body}<|im_end|>", fc=fc, ec=ec, fs=9)
        nf.arrow(ax, a, b, color=nf.MUTED)
    last = nf.box(ax, 71, 7, 46, 6.5, "<|im_start|>assistant", fc=nf.WHITE, ec=nf.RED, fs=9.5, bold=True, lw=2)
    nf.text(ax, 18, 7, t("생성 프롬프트: 모델은\n여기서부터 이어 씁니다", "generation prompt: the model\ncontinues from here"),
            fs=9.5, color=nf.RED)
    nf.arrow(ax, (33, 7), last, color=nf.RED)


@nf.figure("token-count", size=(8, 3.5))
def token_count(ax, t):
    nf.text(ax, 3, 38.5, t('"What is a KV cache?" 를 손으로 세면', 'Counting "What is a KV cache?" by hand'),
            bold=True, ha="left", fs=10.5)
    toks = ["What", "is", "a", "KV", "cache", "?"]
    for i, w in enumerate(toks):
        nf.box(ax, 10 + i * 11.5, 28.5, 10.2, 6.5, w, fc=nf.WHITE, fs=10, bold=True)
    nf.text(ax, 82, 28.5, t("= 6토큰", "= 6 tokens"), bold=True, color=nf.GREEN, fs=12, ha="left")
    nf.text(ax, 3, 17.5, t("예제의 대화 전체: 75토큰", "The whole example conversation: 75 tokens"), bold=True,
            ha="left", fs=10.5)
    unit = 94 / 75
    for y, part, label, col in [(10.5, 20, t("시스템 메시지 20", "system message 20"), nf.AMBER),
                                (3.2, 9, t("특수 표지 9", "special tokens 9"), nf.RED)]:
        ax.add_patch(Rectangle((3, y - 2.2), 75 * unit, 4.4, facecolor=nf.GRAY_SOFT, edgecolor=nf.LINE, zorder=2))
        ax.add_patch(Rectangle((3, y - 2.2), part * unit, 4.4, facecolor=col, edgecolor="none", zorder=3))
        nf.text(ax, 3 + part * unit + 1.2, y, label, ha="left", fs=9.5)
    nf.note(ax, 94, 10.5, t("매 요청마다 반복", "repeated in every request"), ha="right", fs=9)


# ---------------------------------------------------------------- section 2

@nf.figure("few-shot-prompt", size=(8, 4.4))
def few_shot_prompt(ax, t):
    ins = "Label each question as\nlogistics, concept or code."
    nf.text(ax, 20, 52.5, t("제로샷: 16단어", "Zero-shot: 16 words"), bold=True, fs=10.5)
    nf.text(ax, 69, 52.5, t("퓨샷(예시 3개): 41단어", "Three-shot: 41 words"), bold=True, fs=10.5)
    nf.box(ax, 20, 44, 34, 8, ins, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9)
    nf.box(ax, 20, 27, 34, 15, "", fc="none", ec=nf.LINE, dashed=True)
    nf.note(ax, 20, 27, t("예시 없음", "no examples"))
    nf.box(ax, 20, 10, 34, 9, "Question: what time does the lab open\nLabel:", fc=nf.WHITE, fs=8.8)
    nf.box(ax, 69, 44, 52, 7, "Label each question as logistics, concept or code.", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9)
    for y, q, lab in [(36.5, "when is the midterm exam", "logistics"), (29.5, "what does overfitting mean", "concept"),
                      (22.5, "my python loop raises an index error", "code")]:
        nf.box(ax, 69, y, 52, 6, f"Question: {q}  Label: {lab}", fc=nf.INDIGO_SOFT, fs=8.8)
    nf.box(ax, 69, 10, 52, 9, "Question: what time does the lab open\nLabel:", fc=nf.WHITE, fs=8.8)
    for cx in (20, 69):
        ax.add_patch(Rectangle((cx + 4.2, 7.3), 6, 2.2, facecolor=nf.WHITE, edgecolor=nf.RED, linewidth=1.4, zorder=4))
    nf.note(ax, 69, 2.6, t("모델의 일은 빈칸 채우기", "the model's job: fill the blank"), color=nf.RED, fs=9.5)
    nf.note(ax, 20, 2.6, t("빈칸 채우기", "fill the blank"), fs=9.5)


@nf.figure("few-shot-accuracy", size=(8, 3.8), kind="plot")
def few_shot_accuracy(ax, t):
    labels = [t(k, e) for k, e, _ in SHOTS]
    vals = [v for _, _, v in SHOTS]
    cols = [nf.INDIGO] * 4 + [nf.RED, nf.AMBER]
    ys = list(range(len(vals)))[::-1]
    ax.barh(ys, vals, color=cols, height=0.62, zorder=3)
    for y, v in zip(ys, vals):
        ax.text(v + 0.015, y, f"{v:.2f}", va="center", fontsize=10, color=nf.INK, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, 1.12)
    nf.style(ax, t("정확도 (새 질문 12개)", "accuracy (12 new questions)"))
    ax.grid(False, axis="y")


@nf.figure("chain-of-thought", size=(8, 3.6))
def chain_of_thought(ax, t):
    q = nf.box(ax, 50, 39, 94, 8, t("사과 3개는 1,200원, 배는 사과 1개보다 100원 비쌉니다. 배 2개는 얼마?",
                                    "3 apples cost 1,200 won; a pear costs 100 won more than an apple. 2 pears?"),
               fc=nf.WHITE, fs=10)
    steps = [(t("1. 사과 1개의 값", "1. one apple"), "1,200 ÷ 3 = 400", t("400원", "400 won"), nf.INDIGO_SOFT, nf.INDIGO),
             (t("2. 배 1개의 값", "2. one pear"), "400 + 100 = 500", t("500원", "500 won"), nf.INDIGO_SOFT, nf.INDIGO),
             (t("3. 배 2개의 값", "3. two pears"), "500 × 2 = 1,000", t("1,000원", "1,000 won"), nf.GREEN_SOFT, nf.GREEN)]
    boxes = []
    for i, (head, calc, res, fc, ec) in enumerate(steps):
        boxes.append(nf.box(ax, 17 + i * 33, 20, 28, 17, f"{head}\n{calc}\n→ {res}", fc=fc, ec=ec, fs=10.5))
    nf.arrow(ax, (17, 35), boxes[0].T, color=nf.MUTED)
    nf.arrow(ax, boxes[0], boxes[1], color=nf.INDIGO, lw=2)
    nf.arrow(ax, boxes[1], boxes[2], color=nf.INDIGO, lw=2)
    nf.note(ax, 50, 5, t("쓴 단계가 다음 단계의 문맥이 됩니다", "each step written becomes context for the next one"),
            fs=10)


# ---------------------------------------------------------------- section 3

@nf.figure("slots", size=(8, 3.2))
def slots(ax, t):
    nf.text(ax, 24, 35, t("사람에게는 이 말이면 충분", "People understand this"), bold=True, fs=10.5)
    nf.bubble(ax, 24, 24, 40, 11, t("대략 45분쯤 걸리는\n중간 난이도 수업이에요", "A medium-level class,\nabout 45 minutes"),
              fs=10.5, tail=None)
    nf.text(ax, 76, 35, t("프로그램에는 정해진 칸이 필요", "A program needs fixed slots"), bold=True, fs=10.5)
    rows = [("title", '"Gradient descent"', nf.WHITE), ("difficulty", '"medium"', nf.WHITE), ("minutes", "45", nf.AMBER_SOFT)]
    c = nf.grid(ax, 56, 31, [[k, v] for k, v, _ in rows], cell=19, cell_h=6.4, fs=9.5,
                colors=lambda i, j, v: nf.AMBER_SOFT if i == 2 else (nf.GRAY_SOFT if j == 0 else None))
    nf.arrow(ax, (45, 24), (55.2, 24.5), color=nf.MUTED)
    nf.note(ax, 76, 5.5, t('minutes 칸에는 숫자 45 (글자 "forty-five"는 안 됨)',
                            'minutes holds the number 45, not "forty-five"'), fs=9.5)
    nf.note(ax, 24, 5.5, t("은행 서류의 이름 칸, 금액 칸과 같습니다", "like the name and amount boxes of a bank form"), fs=9.5)


@nf.figure("validate-retry", size=(8.5, 4.0))
def validate_retry(ax, t):
    ans = nf.box(ax, 12, 32, 18, 9, t("모델의 답", "model's answer"), fc=nf.WHITE, fs=10)
    chk = nf.box(ax, 45, 32, 24, 11, t("파싱, 스키마 검증", "parse, validate"), fc=nf.INDIGO_SOFT, fs=10.5, bold=True)
    ok = nf.box(ax, 86, 32, 22, 9, t("올바른 결과", "valid result"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
    err = nf.box(ax, 45, 10, 30, 11, t("정확한 오류 메시지와 함께\n고쳐 달라고 요청", "send back the exact error\nand ask for a fix"),
                 fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    stop = nf.box(ax, 86, 10, 22, 11, t("분명한 실패로 보고", "report a clear failure"), fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)
    nf.arrow(ax, ans, chk, color=nf.INDIGO, lw=2)
    nf.arrow(ax, chk, ok, t("통과", "pass"), color=nf.GREEN, lw=2, tc=nf.GREEN, off=2.4)
    nf.arrow(ax, chk, err, t("실패", "fail"), color=nf.AMBER, lw=2, tc=nf.INK, off=-3.0)
    nf.arrow(ax, err, ans, color=nf.AMBER, lw=2, rad=-0.25)
    nf.arrow(ax, err, stop, t("횟수 한도", "limit reached"), color=nf.RED, lw=2, tc=nf.RED, off=2.6)
    nf.badge(ax, 31.5, 38.5, 1)
    nf.badge(ax, 37.5, 38.5, 2)
    nf.badge(ax, 31, 15, 3)
    nf.badge(ax, 75.5, 15, 4, fc=nf.RED, tc=nf.WHITE)


@nf.figure("error-messages", size=(8.5, 4.6))
def error_messages(ax, t):
    nf.text(ax, 21, 51.5, t("모델이 틀린 모양", "What the model got wrong"), bold=True, fs=10.5)
    nf.text(ax, 70, 51.5, t("검증기가 돌려주는 말 (예제의 출력)", "What the validator says (example output)"),
            bold=True, fs=10.5)
    rows = [(t("JSON 대신 설명 글만 씀", "prose instead of JSON"), "No JSON object found. Reply with only a JSON object."),
            (t("끝에 쉼표를 하나 더 찍음", "an extra comma at the end"), "Invalid JSON: Illegal trailing comma before end of array at position 86."),
            (t('숫자를 글자로 씀 ("forty-five")', 'a number written as a word ("forty-five")'), "Field 'minutes' must be of type int, got str."),
            (t('허용되지 않은 값 "Medium"', 'a value that is not allowed: "Medium"'), "Field 'difficulty' has an invalid value: 'Medium'."),
            (t("필드를 빼먹음", "a missing field"), "Missing field 'difficulty.'")]
    rows[4] = (rows[4][0], "Missing field 'difficulty'.")
    for i, (bad, msg) in enumerate(rows):
        y = 43.5 - i * 8.6
        a = nf.box(ax, 21, y, 34, 6.6, bad, fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)
        b = nf.box(ax, 71, y, 52, 6.6, msg, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=8.8)
        nf.arrow(ax, a, b, color=nf.MUTED)
    nf.note(ax, 50, 2.6, t("이 메시지가 모델에게 되돌려 줄 단서입니다", "these messages are the clues sent back to the model"), fs=10)


@nf.figure("attempts", size=(8, 3.4), panels=("plot", "plot"))
def attempts(axes, t):
    a, b = axes
    x = range(len(ATTEMPTS))
    bars = a.bar(x, VALID, color=[nf.INDIGO, nf.GREEN, nf.GREEN], width=0.6, zorder=3)
    for i, v in enumerate(VALID):
        a.text(i, v + 1.5, f"{v}%", ha="center", fontsize=10, zorder=4)
    a.set_xticks(list(x))
    a.set_xticklabels([str(n) for n in ATTEMPTS])
    a.set_ylim(0, 112)
    nf.style(a, t("허용 시도 횟수", "attempts allowed"), t("올바른 결과 (%)", "valid results (%)"))
    b.bar(x, CALLS, color=nf.AMBER, width=0.6, zorder=3)
    for i, v in enumerate(CALLS):
        b.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=10, zorder=4)
    b.set_xticks(list(x))
    b.set_xticklabels([str(n) for n in ATTEMPTS])
    b.set_ylim(0, 1.7)
    nf.style(b, t("허용 시도 횟수", "attempts allowed"), t("요청당 모델 호출 (평균)", "model calls per request (average)"))


# ---------------------------------------------------------------- section 4

@nf.figure("context-budget", size=(8.5, 4.0))
def context_budget(ax, t):
    nf.text(ax, 3, 43, t("61개 메시지 (왼쪽이 가장 오래됨)", "61 messages (oldest on the left)"), bold=True,
            ha="left", fs=10.5)
    cw = 0.9
    x0 = 18
    for r, (budget, kept, tokens, q) in enumerate(BUDGETS):
        y = 33 - r * 9.5
        nf.text(ax, 3, y, t(f"예산 {budget:,}", f"budget {budget:,}"), ha="left", fs=10, bold=True)
        dropped = TOTAL - kept
        for i in range(TOTAL):
            if i == 0:
                col = nf.AMBER
            elif i <= dropped:
                col = nf.LINE
            else:
                col = nf.INDIGO
            ax.add_patch(Rectangle((x0 + i * cw, y - 2.6), cw - 0.22, 5.2, facecolor=col, edgecolor="none", zorder=2))
        xr = x0 + TOTAL * cw + 1.5
        nf.text(ax, xr, y + 3.0, t(f"{kept}개 남음", f"{kept} kept"), ha="left", fs=9.5, bold=True)
        nf.text(ax, xr, y, t(f"{tokens:,}토큰", f"{tokens:,} tokens"), ha="left", fs=9, color=nf.MUTED)
        nf.text(ax, xr, y - 3.0, t(f"보이는 첫 질문: Question {q}", f"first question seen: Question {q}"),
                ha="left", fs=8.8, color=nf.MUTED)
    for x, col, lab in [(20, nf.AMBER, t("시스템 메시지", "system message")), (46, nf.LINE, t("버려진 메시지", "dropped")),
                        (68, nf.INDIGO, t("남은 최근 메시지", "kept (most recent)"))]:
        ax.add_patch(Rectangle((x, 2.7), 2.6, 2.6, facecolor=col, edgecolor="none"))
        nf.text(ax, x + 3.6, 4.0, lab, ha="left", fs=9.5)


@nf.figure("four-remedies", size=(8.5, 3.3))
def four_remedies(ax, t):
    titles = [t("잘라 내기", "Truncation"), t("요약", "Summarisation"), t("검색", "Retrieval"), t("기억", "Memory")]
    notes = [t("싸지만 정보를 잃음", "cheap, loses information"), t("오래된 차례를 짧은 글로", "old turns, short text"),
             t("필요한 조각만 넣음", "only what is needed"), t("오래 남길 사실을 덧붙임", "a lasting fact is added")]
    for i in range(4):
        cx = 12.5 + i * 25
        nf.box(ax, cx, 18, 23, 31, "", fc=nf.WHITE, ec=nf.LINE)
        nf.text(ax, cx, 30, titles[i], bold=True, fs=10.5)
        nf.note(ax, cx, 6.5, notes[i], fs=9)

    def c(cx, y, col, w=2.8):
        ax.add_patch(Rectangle((cx - w / 2, y - 2), w, 4, facecolor=col, edgecolor="none", zorder=3))
    # truncation: the oldest turns are dropped
    for k in range(6):
        c(12.5 - 8.5 + k * 3.4, 19, nf.LINE if k < 3 else nf.INDIGO)
    nf.note(ax, 7.5, 14.5, t("버림", "dropped"), fs=8.8)
    nf.note(ax, 17.5, 14.5, t("남김", "kept"), fs=8.8)
    # summarisation: several cells -> one short one
    for k in range(4):
        c(37.5 - 5.1 + k * 3.4, 23, nf.LINE)
    nf.text(ax, 37.5, 18.5, "↓", fs=11, color=nf.MUTED)
    c(37.5, 14, nf.AMBER, 6)
    # retrieval: storage -> one piece into the window
    nf.cylinder(ax, 57.5, 19, w=8, h=10)
    nf.arrow(ax, (62, 19), (66, 19), color=nf.INDIGO)
    c(70, 19, nf.AMBER, 4)
    nf.note(ax, 57.5, 11.5, t("문맥 밖 저장소", "store"), fs=8.8)
    nf.note(ax, 70, 14.5, t("문맥", "context"), fs=8.8)
    # memory: a stored fact is appended to later prompts
    nf.box(ax, 87.5, 23.5, 19, 6.5, t("사용자는 한국어를\n선호함", "user prefers\nKorean"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=8.8)
    nf.text(ax, 87.5, 18.2, "↓", fs=11, color=nf.MUTED)
    for k in range(4):
        c(87.5 - 5.1 + k * 3.4, 13.5, nf.INDIGO if k < 3 else nf.AMBER)


# ---------------------------------------------------------------- story

@nf.figure("story-card-to-prompt", size=(8, 3.9))
def story_card_to_prompt(ax, t):
    nf.text(ax, 24, 44.5, t("코메디아 델라르테", "Commedia dell'arte"), bold=True, fs=10.5)
    nf.text(ax, 76, 44.5, t("프롬프트", "A prompt"), bold=True, fs=10.5)
    rows = [(t("줄거리 카드\n(누가 언제 나오는가)", "scenario card\n(who enters, when)"), t("상황과 원하는 모양", "the situation and the shape wanted")),
            (t("배역\n(예: 아를레키노)", "role\n(e.g. Arlecchino)"), t("역할", "the role")),
            (t("공연마다 다른\n즉흥 대사", "improvised lines,\ndifferent each show"), t("모델의 답", "the model's answer"))]
    for i, (left, right) in enumerate(rows):
        y = 34 - i * 11
        fc, ec = (nf.GREEN_SOFT, nf.GREEN) if i == 2 else (nf.INDIGO_SOFT, nf.INDIGO)
        a = nf.box(ax, 24, y, 36, 9.5, left, fc=nf.WHITE if i < 2 else nf.GREEN_SOFT, ec=ec, fs=10)
        b = nf.box(ax, 76, y, 36, 9.5, right, fc=fc, ec=ec, fs=10.5, bold=True)
        nf.arrow(ax, a, b, t("에 해당", "is like"), color=nf.MUTED, both=True, off=2.0, fs=9.5)
    nf.note(ax, 50, 2.8, t("프롬프트는 대본이 아니라 줄거리 카드입니다", "a prompt is a scenario card, not a script"), fs=10)


nf.run(__file__)
