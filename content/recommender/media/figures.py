# Concept pictures for the notes of "Recommender systems".
#   python3 content/recommender/media/figures.py              draw every picture (Korean and English)
#   python3 content/recommender/media/figures.py ratings-matrix    draw one
# t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (collaborative_filtering.out, content_based.out,
# matrix_factorization.out). Colours: AMBER = Mina / the thing in focus, GREEN = similar / result / liked,
# RED = dissimilar / wrong / warning, INDIGO = ordinary items, BLUE = new things.
import pathlib
import sys

from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

COURSES = ["Python", "Databases", "AI", "Deep\nLearning", "Robotics", "Design", "Marketing", "Statistics"]
TABLE = [["Mina", 5, 4, 5, "?", 4, 1, "?", 4],
         ["Joon", 4, 5, 4, 5, "?", "?", 1, 5],
         ["Hana", 4, 4, "?", 4, 4, 2, "?", 4],
         ["Leo", 1, 2, "?", 1, 1, 5, 5, 2]]


def hbar(ax, x0, y, w, h, color, ec="none"):
    ax.add_patch(Rectangle((x0, y - h / 2), w, h, facecolor=color, edgecolor=ec, linewidth=1.2, zorder=2))


# ---------------------------------------------------------------- section 0

@nf.figure("bookshop-to-millions", size=(8, 2.9))
def bookshop_to_millions(ax, t):
    nf.person(ax, 10, 8, s=14, color=nf.AMBER, label=t("책방 주인", "bookshop owner"))
    nf.person(ax, 29, 8, s=14, color=nf.INDIGO, label=t("손님 한 명", "one customer"))
    nf.bubble(ax, 20, 29, 30, 8, t("이 책도 좋아하실 거예요", "You will like this book too"), fs=9.5, tail="left")
    nf.note(ax, 20, 2.0, t("한 사람에게 권하기", "recommending to one person"))
    nf.arrow(ax, (40, 14), (51, 14), lw=2.4, color=nf.MUTED)
    nf.robot(ax, 64, 9, s=14, color=nf.INDIGO, label=t("추천 시스템", "recommender system"))
    for k in range(8):
        nf.person(ax, 82 + (k % 4) * 5.2, 17 - (k // 4) * 9.5, s=7.5, color=nf.INDIGO if k % 3 else nf.BLUE)
    nf.arrow(ax, (72, 16), (79, 18), lw=1.8, color=nf.MUTED, gap=0)
    nf.arrow(ax, (72, 12), (79, 10), lw=1.8, color=nf.MUTED, gap=0)
    nf.note(ax, 88, 29, t("수백만 명에게 동시에", "to millions at the same time"))


# ---------------------------------------------------------------- section 1

@nf.figure("ratings-matrix", size=(8.5, 3.7))
def ratings_matrix(ax, t):
    x0, top, cell, ch = 17, 30, 9.6, 5.6
    vals = [row[1:] for row in TABLE]

    def col(i, j, v):
        if i == 0 and j == 3:
            return nf.AMBER
        return nf.GRAY_SOFT if v == "?" else nf.INDIGO_SOFT
    nf.grid(ax, x0, top, vals, cell=cell, cell_h=ch, colors=col, fs=11, bold={(0, 3)},
            rows=[r[0] for r in TABLE], cols=COURSES)
    nf.text(ax, x0 + 8 * cell / 2, top + 10.5, t("강의 (열)", "courses (columns)"), bold=True, fs=10)
    nf.text(ax, 5, top - 2 * ch, t("학생\n(행)", "students\n(rows)"), bold=True, fs=10, ha="center")
    nf.box(ax, 8, 3.4, 5, 3.6, "", fc=nf.AMBER, ec=nf.AMBER)
    nf.text(ax, 12, 3.4, t("채워야 할 칸: Mina 와 Deep Learning", "the blank to fill: Mina and Deep Learning"), fs=10, ha="left")
    nf.box(ax, 60, 3.4, 5, 3.6, "", fc=nf.GRAY_SOFT, ec=nf.LINE)
    nf.text(ax, 64, 3.4, t("? = 아직 듣지 않아 점수 없음", "? = not taken yet, no score"), fs=10, ha="left")


@nf.figure("feedback-kinds", size=(8, 2.9))
def feedback_kinds(ax, t):
    nf.box(ax, 26, 17.5, 46, 30, fc=nf.WHITE, ec=nf.INDIGO)
    nf.text(ax, 26, 28, t("명시적 피드백", "Explicit feedback"), bold=True)
    nf.box(ax, 15.5, 19.5, 17, 7, t("별점", "star rating"), fc=nf.INDIGO_SOFT, fs=10)
    nf.box(ax, 36.5, 19.5, 17, 7, t("좋아요", "like"), fc=nf.INDIGO_SOFT, fs=10)
    nf.note(ax, 26, 8, t("사용자가 직접 밝힘: 분명하지만 드묾", "stated by the user: clear but rare"))
    nf.box(ax, 74, 17.5, 46, 30, fc=nf.WHITE, ec=nf.BLUE)
    nf.text(ax, 74, 28, t("암묵적 피드백", "Implicit feedback"), bold=True)
    for x, lab in [(60.5, t("클릭", "click")), (74, t("구매", "purchase")), (87.5, t("시청 시간", "watch time"))]:
        nf.box(ax, x, 21, 12.5, 6, lab, fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=9.5)
    nf.badge(ax, 56, 13.5, "?", r=2.2, fc=nf.RED, tc=nf.WHITE)
    nf.text(ax, 59.5, 13.5, t("클릭 안 함 = 관심 없음? 못 봤음?", "no click = not interested? not seen?"), fs=9.2, color=nf.RED, ha="left")
    nf.note(ax, 74, 6.8, t("행동에서 읽음: 풍부하지만 모호", "read from behaviour: plentiful but vague"))


# ---------------------------------------------------------------- section 2

@nf.figure("taste-profile", size=(8.5, 3.0))
def taste_profile(ax, t):
    cols = t(["기술적", "창의적", "수학 비중", "경영"], ["technical", "creative", "maths", "business"])
    vals = [[0.9, 0.2, 0.4, 0.0], [0.8, 0.5, 0.6, 0.0], [0.85, 0.35, 0.5, 0.0]]
    x0, top, cell = 22, 24, 9.5
    nf.grid(ax, x0, top, vals, cell=cell, cell_h=6.5, fs=10.5, cols=cols,
            rows=["Python", "Robotics", t("프로필", "profile")],
            colors=lambda i, j, v: nf.GREEN_SOFT if i == 2 else nf.INDIGO_SOFT, bold={(2, 0), (2, 1), (2, 2), (2, 3)})
    nf.text(ax, x0 + 2 * cell, 3.0, t("학생이 좋아한 두 강의를 평균 → 취향 프로필", "average the two liked courses → taste profile"),
            color=nf.MUTED, fs=9.5)
    nf.box(ax, 80, 15.5, 34, 24, "", fc=nf.WHITE, ec=nf.LINE)
    nf.text(ax, 80, 24, t("칸마다 평균", "average per column"), bold=True, fs=10)
    for k, s in enumerate(["(0.9 + 0.8) ÷ 2 = 0.85", "(0.2 + 0.5) ÷ 2 = 0.35", "(0.4 + 0.6) ÷ 2 = 0.5", "(0.0 + 0.0) ÷ 2 = 0.0"]):
        nf.text(ax, 80, 19 - k * 3.8, s, fs=9.5)


@nf.figure("content-ranking", size=(8, 3.8))
def content_ranking(ax, t):
    rows = [("Deep Learning", 0.978, True), ("AI", 0.965, False), ("Databases", 0.876, False),
            ("Statistics", 0.742, False), ("Design", 0.406, False), ("Marketing", 0.192, False)]
    x0, top, step, scale = 24, 38.5, 5.6, 50
    nf.text(ax, x0 + 22, 44.5, t("프로필과의 코사인 유사도", "cosine similarity to the profile"), fs=10, color=nf.MUTED)
    for i, (name, v, new) in enumerate(rows):
        y = top - i * step
        nf.text(ax, x0 - 1.5, y, name, ha="right", fs=10)
        hbar(ax, x0, y, v * scale, 4, nf.BLUE if new else (nf.INDIGO if v > 0.7 else nf.LINE))
        nf.text(ax, x0 + v * scale + 1.2, y, f"{v:.3f}", ha="left", fs=10, bold=new)
    nf.note(ax, 91.5, 38.5, t("새 강의:\n점수 없이도\n순위에 오름", "new course:\nranked with\nno ratings"), fs=9.5, color=nf.BLUE)
    nf.note(ax, 50, 4.2, t("아래쪽(Design, Marketing)은 프로필과 달라 낮은 점수를 받습니다", "Design and Marketing differ from the profile, so they score low"))


# ---------------------------------------------------------------- section 3

@nf.figure("user-based-steps", size=(8.5, 3.7))
def user_based_steps(ax, t):
    H = nf.height(ax)
    xs = [17, 50, 83]
    heads = [t("평균 빼기", "subtract the mean"), t("유사도 재기", "measure similarity"), t("가중 평균", "weighted average")]
    bodies = [t("Mina 평균\n23 ÷ 6 ≈ 3.83\n\nHana +0.33\nSara +1.33", "Mina's mean\n23 ÷ 6 ≈ 3.83\n\nHana +0.33\nSara +1.33"),
              t("Hana 0.96\nSara 0.94\nJoon 0.14\n\n→ 이웃 셋", "Hana 0.96\nSara 0.94\nJoon 0.14\n\n→ three neighbours"),
              t("분자 ≈ 1.71\n분모 = 2.04\n1.71 ÷ 2.04 ≈ 0.84\n\n3.83 + 0.84", "top ≈ 1.71\nbottom = 2.04\n1.71 ÷ 2.04 ≈ 0.84\n\n3.83 + 0.84")]
    b = []
    for k, x in enumerate(xs):
        nf.text(ax, x, H - 4, heads[k], bold=True, fs=10.5)
        b.append(nf.box(ax, x, H - 20, 29, 22, bodies[k], fc=nf.WHITE, fs=11.5))
        nf.badge(ax, x - 12.5, H - 4, k + 1)
    nf.arrow(ax, b[0], b[1], color=nf.MUTED, lw=2)
    nf.arrow(ax, b[1], b[2], color=nf.MUTED, lw=2)
    res = nf.box(ax, 76, 5, 44, 7, t("Mina 의 Deep Learning 예측 = 4.67", "Mina's prediction for Deep Learning = 4.67"),
                 fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
    nf.arrow(ax, b[2], res, color=nf.GREEN, lw=2)


@nf.figure("neighbour-similarity", size=(8, 3.9))
def neighbour_similarity(ax, t):
    rows = [("Hana", 0.96, "+0.33"), ("Sara", 0.94, "+1.33"), ("Joon", 0.14, "+1.00"),
            ("Omar", -0.77, "-1.50"), ("Tom", -0.87, "+0.00"), ("Leo", -0.91, "-1.43")]
    zero, scale, top, step = 46, 22, 36, 5.4
    nf.text(ax, zero, 46, t("Mina 와의 유사도", "similarity to Mina"), fs=10, color=nf.MUTED)
    nf.text(ax, 90, 46, t("Deep Learning 상대 점수", "Deep Learning, relative"), fs=9.5, color=nf.MUTED)
    ax.plot([zero, zero], [top - 5.5 * step + 3, top + 3], color=nf.MUTED, lw=1.2, zorder=1)
    for i, (name, v, rel) in enumerate(rows):
        y = top - i * step
        nf.text(ax, 12, y, name, ha="right", fs=10)
        neighbour = i < 3
        hbar(ax, zero if v >= 0 else zero + v * scale, y, abs(v) * scale, 3.8, nf.GREEN if v > 0.5 else (nf.AMBER if neighbour else nf.RED))
        nf.text(ax, zero + v * scale + (1.2 if v >= 0 else -1.2), y, f"{v:.2f}".replace("-", "−"),
                ha="left" if v >= 0 else "right", fs=9.5)
        nf.text(ax, 90, y, rel.replace("-", "−"), fs=10, bold=neighbour)
    ax.add_patch(Rectangle((2, top - 2 * step - 3), 96, 3 * step + 0.4, facecolor="none", edgecolor=nf.GREEN,
                           linestyle="--", linewidth=1.3, zorder=1))
    nf.note(ax, 50, 3.2, t("점선 안: 가장 비슷한 세 명(이웃). 유사도가 음수인 학생은 취향이 정반대입니다", "dashed box: the three most similar students (neighbours). Negative similarity means opposite taste"))


@nf.figure("item-based", size=(8, 3.8))
def item_based(ax, t):
    dl = nf.box(ax, 50, 24.5, 22, 11, "Deep Learning", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    for k, (name, sim) in enumerate([("Databases", "0.91"), ("Robotics", "0.89"), ("Statistics", "0.85")]):
        y = 37 - k * 12.5
        c = nf.box(ax, 14, y, 22, 9, f"{name}\n" + t("Mina 의 점수 4", "Mina's score 4"), fc=nf.WHITE, fs=9.5)
        nf.arrow(ax, c, dl, t(f"비슷함 {sim}", f"similar {sim}"), color=nf.INDIGO, tc=nf.INDIGO, off=3.4 if k != 1 else 2.4, fs=9.5, pos=0.45)
    res = nf.node(ax, 88, 24.5, "4.00", r=6, fc=nf.GREEN, fs=12)
    nf.arrow(ax, dl, res, t("예측", "prediction"), color=nf.GREEN, lw=2, tc=nf.GREEN, off=2.4)
    nf.note(ax, 50, 2.8, t("강의 사이의 닮은 정도를 쓰고, 점수는 Mina 본인의 것을 씁니다 (사용자 기반은 4.67)",
                           "similarity between courses, but the scores are Mina's own (user-based gave 4.67)"))


@nf.figure("cold-start", size=(8, 3.9))
def cold_start(ax, t):
    H = nf.height(ax)
    for panel, x0 in enumerate([7, 57]):
        new_row = panel == 0
        vals = [[""] * 5 for _ in range(4)]

        def col(i, j, v, new_row=new_row):
            if (new_row and i == 3) or (not new_row and j == 4):
                return nf.RED_SOFT
            return nf.INDIGO_SOFT
        cells = nf.grid(ax, x0, H - 10, vals, cell=8, cell_h=4.8, colors=col)
        nf.text(ax, x0 + 20, H - 3.5, t("새 사용자 (맨 아래 행)", "A new user (bottom row)") if new_row else t("새 항목 (맨 오른쪽 열)", "A new item (right column)"), bold=True)
        nf.text(ax, x0 + 20, 16.5, t("↑ 점수가 한 칸도 없음", "↑ no scores at all") if new_row else t("↑ 점수가 한 칸도 없음", "↑ no scores at all"),
                color=nf.RED, fs=9.5)
        nf.note(ax, x0 + 20, 11.2, t("비교할 이웃을 찾을 수 없습니다", "no neighbour to compare with") if new_row else t("다른 항목과 비교할 수 없습니다", "cannot be compared with other items"))
    nf.note(ax, 50, 3.0, t("대책: 인기 항목 먼저 보여 주기 · 몇 가지 물어보기 · 새 항목에는 콘텐츠 기반 섞기",
                           "remedies: show popular items first, ask a few questions, mix in content-based for new items"))


# ---------------------------------------------------------------- section 4

@nf.figure("dot-product-prediction", size=(8.5, 4.4))
def dot_product_prediction(ax, t):
    H = nf.height(ax)
    nf.text(ax, 13, H - 2.5, t("사용자의 취향 p", "user taste p"), fs=10, bold=True)
    nf.grid(ax, 4, H - 9, [[1.0, "−0.5"]], cell=9, cell_h=6, cols=t(["기술적", "창의적"], ["technical", "creative"]),
            colors={(0, 0): nf.GREEN_SOFT, (0, 1): nf.RED_SOFT}, fs=11)
    nf.text(ax, 38, H - 2.5, t("항목의 성질 q", "item property q"), fs=10, bold=True)
    nf.grid(ax, 29, H - 9, [[0.8, 0.4]], cell=9, cell_h=6, cols=t(["기술적", "창의적"], ["technical", "creative"]),
            colors={(0, 0): nf.GREEN_SOFT, (0, 1): nf.GREEN_SOFT}, fs=11)
    d = nf.box(ax, 78, H - 12, 36, 9, "p · q = 1.0×0.8 + (−0.5)×0.4\n= 0.8 − 0.2 = 0.6", fc=nf.WHITE, fs=10, bold=True)
    nf.arrow(ax, (50, H - 12), d, color=nf.MUTED, lw=2)
    y = 14
    terms = [("μ", "3.2", t("전체 평균", "global mean")), ("b_u", "0.3", t("사용자 편향", "user bias")),
             ("b_i", "−0.1", t("항목 편향", "item bias")), ("p · q", "0.6", t("취향 × 성질", "taste × property"))]
    for k, (sym, v, label) in enumerate(terms):
        x = 11 + k * 19
        nf.box(ax, x, y, 13, 9, f"{sym}\n{v}", fc=nf.AMBER_SOFT if k == 3 else nf.INDIGO_SOFT, ec=nf.AMBER if k == 3 else nf.INDIGO, fs=10.5, bold=True)
        nf.note(ax, x, y - 7.8, label, fs=9)
        if k < 3:
            nf.text(ax, x + 9.5, y, "+", fs=14, bold=True)
    nf.text(ax, 87, y, "=", fs=14, bold=True)
    nf.node(ax, 95, y, "4.0", r=4.4, fc=nf.GREEN, fs=11)
    nf.arrow(ax, d.B, (x - 0.0, y + 4.8), color=nf.AMBER, lw=1.8, gap=0.4, rad=-0.25)
    nf.note(ax, 53, 2.3, t("실제로 준 점수가 4.5이면 오차는 4.5 − 4.0 = 0.5", "if the real rating is 4.5, the error is 4.5 − 4.0 = 0.5"), color=nf.RED, fs=9.5)


@nf.figure("sgd-step", size=(8, 3.1))
def sgd_step(ax, t):
    H = nf.height(ax)
    nf.text(ax, 36, H - 3.5, t("한 걸음 고치기 (학습률 0.1, 규제 0.05)", "one small correction (learning rate 0.1, regularisation 0.05)"), bold=True, fs=10.5)
    for x, h in [(26, "p"), (46, "q"), (64, t("예측", "prediction"))]:
        nf.text(ax, x, H - 8.5, h, fs=10, color=nf.MUTED)
    rows = [(t("전", "before"), "(1.0, −0.5)", "(0.8, 0.4)", "4.00"), (t("후", "after"), "(1.035, −0.478)", "(0.846, 0.373)", "4.197")]
    sh = []
    for i, r in enumerate(rows):
        y = H - 15 - i * 10
        nf.text(ax, 4, y, r[0], bold=True, fs=10, ha="left")
        sh.append([nf.box(ax, 26, y, 19, 6.5, r[1], fc=nf.WHITE, fs=9.5), nf.box(ax, 46, y, 19, 6.5, r[2], fc=nf.WHITE, fs=9.5),
                   nf.box(ax, 64, y, 11, 6.5, r[3], fc=nf.GREEN_SOFT if i else nf.INDIGO_SOFT, ec=nf.GREEN if i else nf.INDIGO, fs=10, bold=True)])
    for k in range(2):
        nf.arrow(ax, sh[0][k], sh[1][k], color=nf.AMBER, lw=1.8, gap=0.4)
    nf.note(ax, 36, 3.5, t("오차가 양수라서 p 와 q 가 서로 가까워지는 쪽으로 움직입니다", "the error is positive, so p and q move closer together"), fs=9.5)
    lo, hi, X0, X1, yl = 3.9, 4.6, 79, 96, H - 21
    nf.note(ax, 88, H - 8.5, t("예측이 실제에 가까워짐", "prediction moves\ntoward the real"), fs=9.5)

    def px(v):
        return X0 + (v - lo) / (hi - lo) * (X1 - X0)
    ax.plot([X0, X1], [yl, yl], color=nf.MUTED, lw=1.6, zorder=1)
    for v, col, lab, dy in [(4.0, nf.INDIGO, "4.00", -4.5), (4.197, nf.GREEN, "4.197", 4.0), (4.5, nf.RED, t("실제 4.5", "real 4.5"), -4.5)]:
        ax.add_patch(Circle((px(v), yl), 1.4, facecolor=col, edgecolor="none", zorder=3))
        nf.text(ax, px(v), yl + dy, lab, fs=9.5, color=nf.INK)


@nf.figure("rmse-bars", size=(8, 3.9))
def rmse_bars(ax, t):
    rows = [(t("전체 평균 찍기", "global mean"), 0.986, nf.LINE), (t("항목별 평균", "item average"), 0.920, nf.LINE),
            ("k = 1", 0.835, nf.INDIGO), ("k = 3", 0.431, nf.GREEN), ("k = 10", 0.501, nf.INDIGO), ("k = 30", 0.527, nf.INDIGO)]
    x0, top, step, scale = 22, 39, 5.6, 58
    nf.text(ax, x0 + 30, 46.5, t("시험 RMSE (낮을수록 좋음)", "test RMSE (lower is better)"), fs=10, color=nf.MUTED)
    for i, (name, v, c) in enumerate(rows):
        y = top - i * step
        nf.text(ax, x0 - 1.5, y, name, ha="right", fs=10)
        hbar(ax, x0, y, v * scale, 4, c)
        nf.text(ax, x0 + v * scale + 1.2, y, f"{v:.3f}", ha="left", fs=10, bold=(i == 3))
    ax.plot([x0, x0], [top - 5 * step - 3, top + 3], color=nf.MUTED, lw=1.2, zorder=1)
    nf.note(ax, 50, 3.5, t("k 는 숨은 요인의 수입니다. 진짜 요인 수인 3에서 가장 낮고, 더 키우면 다시 나빠집니다",
                           "k is the number of hidden factors: lowest at the true number, 3, and worse again beyond"))


# ---------------------------------------------------------------- section 5

@nf.figure("precision-at-k", size=(8, 3.3))
def precision_at_k(ax, t):
    H = nf.height(ax)
    for r, (liked, label, y) in enumerate([({1, 3}, t("목록 A", "list A"), 24), ({4, 5}, t("목록 B", "list B"), 11)]):
        nf.text(ax, 6, y, label, bold=True, fs=10.5, ha="left")
        for pos in range(1, 6):
            nf.box(ax, 27 + (pos - 1) * 11.5, y, 10, 9, f"#{pos}", fc=nf.GREEN_SOFT if pos in liked else nf.GRAY_SOFT,
                   ec=nf.GREEN if pos in liked else nf.LINE, fs=10, bold=pos in liked)
        nf.text(ax, 91, y, "2 ÷ 5 = 0.4", fs=10, bold=True)
    nf.text(ax, 50, H - 3.5, t("상위 5개 중 사용자가 좋아한 것(초록) 2개", "2 liked items (green) among the top 5"), fs=10, color=nf.MUTED)
    nf.note(ax, 50, 3.0, t("precision@5는 둘 다 0.4이지만, 좋아한 것이 위에 있는 목록 A가 NDCG는 더 높습니다",
                           "precision@5 is 0.4 for both, but list A, with liked items higher up, scores better on NDCG"))


@nf.figure("ab-test", size=(8, 3.0))
def ab_test(ax, t):
    for k in range(8):
        nf.person(ax, 7 + (k % 4) * 6, 22 - (k // 4) * 11, s=8, color=nf.MUTED)
    nf.note(ax, 17, 3.5, t("사용자", "users"))
    a = nf.box(ax, 58, 28, 24, 8, t("그룹 A: 추천 방법 1", "group A: method 1"), fc=nf.INDIGO_SOFT, fs=9.5)
    b = nf.box(ax, 58, 11, 24, 8, t("그룹 B: 추천 방법 2", "group B: method 2"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    nf.arrow(ax, (31, 22), a, t("무작위", "at random"), color=nf.MUTED, tc=nf.MUTED, off=2.4, fs=9.5)
    nf.arrow(ax, (31, 17), b, color=nf.MUTED)
    r = nf.box(ax, 88, 19.5, 20, 12, t("실제 반응\n비교", "compare real\nreactions"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, a, r, color=nf.GREEN)
    nf.arrow(ax, b, r, color=nf.GREEN)


@nf.figure("popularity-loop", size=(8.5, 3.9))
def popularity_loop(ax, t):
    steps = [(14, 34, t("인기 항목은\n점수가 많음", "popular items\nget many ratings")), (46, 34, t("모델이 더\n잘 배움", "the model\nlearns them better")),
             (46, 9, t("더 자주\n추천됨", "recommended\nmore often")), (14, 9, t("더 인기가\n높아짐", "even more\npopular"))]
    b = [nf.box(ax, x, y, 25, 12, s, fc=nf.AMBER_SOFT if i == 3 else nf.WHITE, ec=nf.AMBER if i == 3 else nf.INDIGO, fs=9.5)
         for i, (x, y, s) in enumerate(steps)]
    for i in range(4):
        nf.arrow(ax, b[i], b[(i + 1) % 4], color=nf.INDIGO, lw=2)
    nf.text(ax, 30, 21.5, t("부익부", "rich get richer"), fs=10, color=nf.RED, bold=True)
    # the example's numbers: 50% against about 20%
    base = 5.5
    nf.text(ax, 82, 44, t("상위 10개 추천 중 가장 인기 있는\n20% 항목에서 나온 비율", "share of top-10 picks from the\n20% most popular items"), fs=9.5)
    for x, v, c, lab in [(74, 50, nf.RED, t("예제", "example")), (90, 20, nf.LINE, t("인기를 무시하면", "ignoring\npopularity"))]:
        h = v * 0.5
        ax.add_patch(Rectangle((x - 5, base + 5.5), 10, h, facecolor=c, edgecolor="none", zorder=2))
        nf.text(ax, x, base + 5.5 + h + 2.2, f"{v}%" if v == 50 else t("약 20%", "about 20%"), fs=10, bold=True)
        nf.text(ax, x, 5.5, lab, fs=9.5)


@nf.figure("filter-bubble", size=(8, 3.1))
def filter_bubble(ax, t):
    H = nf.height(ax)
    ax.add_patch(Circle((27, 18), 15, facecolor=nf.GRAY_SOFT, edgecolor=nf.LINE, linewidth=1.4, zorder=1))
    ax.add_patch(Circle((22, 16), 6.5, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, linewidth=1.6, zorder=2))
    nf.text(ax, 22, 16, t("내가\n보는 것", "what I\nsee"), fs=9, bold=True)
    nf.text(ax, 33.5, 25.5, t("있지만 안 보이는 것", "out there, unseen"), fs=9, color=nf.MUTED)
    nf.note(ax, 27, 1.8, t("지난 행동과 맞는 것만 보여 주면", "showing only what fits past behaviour"))
    nf.arrow(ax, (45, 18), (56, 18), t("반복", "repeat"), color=nf.MUTED, lw=2, off=2.4)
    ax.add_patch(Circle((79, 18), 15, facecolor=nf.GRAY_SOFT, edgecolor=nf.LINE, linewidth=1.4, zorder=1))
    ax.add_patch(Circle((76, 16.5), 3.6, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, linewidth=1.6, zorder=2))
    nf.text(ax, 76, 16.5, t("보는 것", "I see"), fs=8.6)
    nf.note(ax, 79, 1.8, t("보는 세상이 점점 좁아집니다", "the world I see keeps shrinking"))
    nf.text(ax, 79, H - 2.0, t("필터 버블", "filter bubble"), bold=True, fs=10.5, color=nf.RED)


# ---------------------------------------------------------------- story

@nf.figure("story-timeline", size=(8.5, 3.5))
def story_timeline(ax, t):
    ax.plot([5, 95], [20.5, 20.5], color=nf.MUTED, lw=2, zorder=1)
    events = [(10, "1992", t("제록스 PARC\n'태피스트리'\n협업 필터링의 시작", "Xerox PARC\n'Tapestry'\nstart of collaborative\nfiltering"), nf.INDIGO, 1),
              (42, t("2006년 10월", "Oct 2006"), t("넷플릭스 대회 시작\n평점 1억 건 공개\n상금 100만 달러", "Netflix Prize starts\n100 million ratings\n$1 million prize"), nf.AMBER, -1),
              (72, t("2009년 6월 26일", "26 Jun 2009"), t("BellKor's Pragmatic\nChaos 가 10% 를 넘김", "BellKor's Pragmatic\nChaos passes 10%"), nf.GREEN, 1),
              (91, t("2009년 7월", "Jul 2009"), t("마감: 두 팀 점수가\n거의 같음\n20분 먼저 낸 팀이 승리", "deadline: scores almost\nequal; the team that\nsubmitted 20 min\nearlier wins"), nf.RED, -1)]
    for x, d, s, c, side in events:
        ax.add_patch(Circle((x, 20.5), 1.8, facecolor=c, edgecolor="none", zorder=3))
        nf.text(ax, x, 20.5 + side * 5, d, bold=True, fs=10)
        nf.text(ax, x, 20.5 + side * 12.5, s, fs=9)
    nf.note(ax, 26, 24.5, t("14년", "14 years"), fs=9.5)
    nf.note(ax, 57, 16.5, t("2년 8개월", "about 2 years 8 months"), fs=9.5, color=nf.MUTED)


nf.run(__file__)
