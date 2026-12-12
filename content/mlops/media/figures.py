# Concept pictures for the notes of "Deploying and running ML models (MLOps)".
#   python3 content/mlops/media/figures.py              draw every picture (Korean and English)
#   python3 content/mlops/media/figures.py lifecycle-loop   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (train_and_serve.out, drift_monitor.out) or are computed here.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the hand-made PSI table of drift_monitor.py (section 4)
BINS_E = [0.5, 0.3, 0.2]
BINS_A = [0.3, 0.3, 0.4]
PSI_TERMS = [0.1022, 0.0, 0.1386]
# months 1..12 of drift_monitor.out
PSI_X0 = [0.012, 0.007, 0.122, 0.371, 0.730, 1.316, 1.937, 2.051, 2.158, 1.983, 1.965, 2.025]
ACCURACY = [0.780, 0.775, 0.781, 0.792, 0.798, 0.789, 0.791, 0.344, 0.336, 0.324, 0.337, 0.320]


# ---------------------------------------------------------------- section 0

@nf.figure("ml-code-small", size=(8, 3.4))
def ml_code_small(ax, t):
    nf.text(ax, 50, 36, t("모델을 실제로 쓰는 시스템", "A system that really uses a model"), bold=True)
    top = [t("데이터 수집", "data collection"), t("검증", "validation"), t("특징 추출", "feature extraction")]
    for x, s in zip((17, 50, 83), top):
        nf.box(ax, x, 27, 28, 8, s, fc=nf.GRAY_SOFT, ec=nf.MUTED)
    nf.box(ax, 17, 14, 28, 8, t("서빙 인프라", "serving infrastructure"), fc=nf.GRAY_SOFT, ec=nf.MUTED)
    nf.box(ax, 83, 14, 28, 8, t("모니터링", "monitoring"), fc=nf.GRAY_SOFT, ec=nf.MUTED)
    ml = nf.box(ax, 50, 14, 16, 8, t("ML 코드", "ML code"), fc=nf.INDIGO, ec=nf.INDIGO, tc=nf.WHITE, bold=True)
    nf.note(ax, 50, 4, t("가운데 작은 상자가 학습 코드입니다. 둘레의 큰 상자들이 일의 대부분입니다.",
                         "The small box in the middle is the training code; the big boxes around it are most of the work."))


@nf.figure("kitchen-vs-restaurant", size=(8, 3.4))
def kitchen_vs_restaurant(ax, t):
    nf.text(ax, 24, 36, t("노트북: 한 번 성공", "Notebook: it worked once"), bold=True)
    a = nf.box(ax, 24, 22, 34, 10, t("정확도 94%", "accuracy 94%"), fc=nf.WHITE, fs=12, bold=True)
    nf.note(ax, 24, 10, t("요리를 한 번 만들어 본 것", "like cooking one good dish"))
    nf.text(ax, 76, 36, t("서비스: 매일 믿고 쓰기", "Service: trusted every day"), bold=True)
    items = [t("기록", "records"), t("검수", "checks"), t("창구", "front desk"), t("점검", "monitoring"), t("교체", "swap")]
    for k, s in enumerate(items):
        x = 56 + k * 17 if k < 3 else 64.5 + (k - 3) * 17
        y = 26 if k < 3 else 15
        nf.box(ax, x, y, 15, 8, s, fc=nf.INDIGO_SOFT, fs=10)
    nf.note(ax, 76, 5, t("식당을 열어 매일 같은 맛을 내는 것 — MLOps", "like running a restaurant — MLOps"))
    nf.arrow(ax, (42, 22), (46, 22), lw=2, color=nf.AMBER)


# ---------------------------------------------------------------- section 1

@nf.figure("lifecycle-loop", size=(8.5, 3.9))
def lifecycle_loop(ax, t):
    names = [t("데이터", "data"), t("특징", "features"), t("학습", "training"), t("평가", "evaluation"),
             t("등록", "register"), t("배포", "deploy"), t("서빙", "serve"), t("감시", "monitor")]
    pos = [(13, 36), (38, 36), (62, 36), (87, 36), (87, 13), (62, 13), (38, 13), (13, 13)]
    fcs = [nf.INDIGO_SOFT] * 4 + [nf.AMBER_SOFT] * 1 + [nf.GREEN_SOFT] * 2 + [nf.BLUE_SOFT]
    boxes = []
    for i, (s, (x, y)) in enumerate(zip(names, pos)):
        boxes.append(nf.box(ax, x, y, 18, 9, s, fc=fcs[i], bold=True))
        nf.badge(ax, x - 7.5, y + 6, i + 1, r=2.1, fs=9)
    for i in range(7):
        nf.arrow(ax, boxes[i], boxes[i + 1], lw=1.8)
    nf.arrow(ax, boxes[7], boxes[0], t("재학습 (5절)", "retrain (§5)"), color=nf.AMBER, tc="#b26a00", lw=2.2, off=-6.5)
    for i, s in [(4, t("2절", "§2")), (5, t("3절", "§3")), (6, t("3절", "§3")), (7, t("4절", "§4"))]:
        nf.note(ax, pos[i][0], 5.5, s)
    nf.note(ax, 50, 25, t("한 바퀴 돌고 처음으로 돌아옵니다", "one lap, then back to the start"))


# ---------------------------------------------------------------- section 2

@nf.figure("run-record", size=(8, 3.8))
def run_record(ax, t):
    m = nf.robot(ax, 14, 24, s=12, label=t("학습된 모델", "trained model"))
    card = nf.box(ax, 66, 26, 56, 36, fc=nf.WHITE, ec=nf.INDIGO)
    nf.text(ax, 66, 41.5, t("만들 때의 기록 (꼬리표)", "record of how it was made (tag)"), bold=True)
    rows = [t("코드 버전 (git 커밋)", "code version (git commit)"),
            t("하이퍼파라미터, 난수 시드", "hyperparameters, random seed"),
            t("학습 데이터의 지문 (해시)", "fingerprint (hash) of the data"),
            t("라이브러리와 환경 버전", "library and environment versions"),
            t("평가 지표", "evaluation metrics")]
    for k, s in enumerate(rows):
        nf.box(ax, 66, 35 - k * 5.8, 50, 4.6, s, fc=nf.INDIGO_SOFT, fs=10.5)
    nf.arrow(ax, (27, 24), (37.5, 24), t("붙임", "attach"), color=nf.AMBER, lw=2.2, off=2.6)
    nf.note(ax, 50, 3, t("몇 달 뒤 \"어느 모델이 답했나요?\"에 답할 수 있습니다", "months later, you can answer \"which model replied?\""))


@nf.figure("registry-folder", size=(8, 3.4))
def registry_folder(ax, t):
    f1 = nf.box(ax, 15, 28, 24, 8, "model_registry/", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    f2 = nf.box(ax, 42, 28, 20, 8, "cancer-rf/", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    f3 = nf.box(ax, 66, 28, 14, 8, "v1/", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    nf.arrow(ax, f1, f2, lw=1.6)
    nf.arrow(ax, f2, f3, lw=1.6)
    a = nf.box(ax, 90, 33, 17, 8, "model.joblib", fc=nf.INDIGO_SOFT, fs=9.5)
    b = nf.box(ax, 90, 22, 17, 8, "meta.json", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, f3, a, lw=1.4)
    nf.arrow(ax, f3, b, lw=1.4)
    nf.text(ax, 42, 18.5, t("모델 이름", "model name"), fs=10, color=nf.MUTED)
    nf.text(ax, 66, 18.5, t("버전", "version"), fs=10, color=nf.MUTED)
    nf.text(ax, 90, 13.5, t("모델 카드", "model card"), fs=10, color=nf.GREEN)
    nf.note(ax, 38, 5, t("폴더 이름만 읽어도 \"cancer-rf 모델의 v1\"임을 알 수 있습니다",
                         "the folder names alone say: model cancer-rf, version v1"))


@nf.figure("train-test-split", size=(8, 3.4))
def train_test_split(ax, t):
    nf.text(ax, 50, 36, t("유방 종양 데이터 569행", "breast-tumour data: 569 rows"), bold=True)
    w = 92.0
    tr = w * 426 / 569
    nf.box(ax, 4 + tr / 2, 27, tr, 7, t("학습 426행", "train 426 rows"), fc=nf.INDIGO_SOFT, fs=10.5)
    nf.box(ax, 4 + tr + (w - tr) / 2, 27, w - tr, 7, t("시험 143행", "test 143"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.arrow(ax, (4 + tr + (w - tr) / 2, 22.5), (62, 15.5), color=nf.AMBER, lw=1.6)
    right = w * 0 + 134 / 143 * 60
    nf.box(ax, 20 + right / 2, 11, right, 7, t("맞힘 134", "right 134"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.box(ax, 20 + right + (60 - right) / 2, 11, 60 - right, 7, "9", fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.text(ax, 10, 11, t("143명 중", "of 143"), fs=10, color=nf.MUTED)
    nf.note(ax, 50, 3.2, t("정확도 134 ÷ 143 = 0.9371. 시험용 143행은 학습에 쓰지 않고 숨겨 둡니다.",
                           "accuracy 134 ÷ 143 = 0.9371. The 143 test rows are hidden from training."))


@nf.figure("model-card", size=(8.5, 4.6))
def model_card(ax, t):
    nf.text(ax, 50, 51, t("meta.json (모델 카드)", "meta.json (model card)"), bold=True)
    rows = [("name, version", "cancer-rf, v1", t("어느 모델이 답했나?", "which model replied?")),
            ("data_sha256", "4f495f3299ab5d6b", t("같은 데이터로 학습했나?", "trained on the same data?")),
            ("feature_ranges", "worst area: 223.6 ~ 4254.0", t("본 적 있는 범위의 입력인가?", "an input the model has seen?")),
            ("metrics", "test_accuracy 0.9371", t("배포할 때 성능은?", "how good at deployment?")),
            ("versions", "Python, scikit-learn", t("이 환경이어야 열리나?", "needs this environment?"))]
    for k, (key, val, q) in enumerate(rows):
        y = 42 - k * 8
        nf.box(ax, 15, y, 24, 6, key, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
        nf.box(ax, 49, y, 38, 6, val, fc=nf.WHITE, fs=10)
        nf.text(ax, 71, y, "→", color=nf.MUTED)
        nf.text(ax, 74, y, q, ha="left", fs=10)
    nf.note(ax, 50, 3, t("카드의 한 칸마다 나중에 던질 질문이 하나씩 있습니다", "each entry answers a question someone will ask later"))



# ---------------------------------------------------------------- section 3

@nf.figure("serve-steps", size=(8.5, 3.2))
def serve_steps(ax, t):
    req = nf.box(ax, 9.5, 26, 15, 9, t("요청", "request"), fc=nf.WHITE, bold=True)
    names = [t("입력 검증", "validate input"), t("학습 때와 같은 변환", "same transform"),
             t("예측", "predict"), t("답 + 모델 버전", "answer + version")]
    fcs = [nf.AMBER_SOFT, nf.INDIGO_SOFT, nf.INDIGO_SOFT, nf.GREEN_SOFT]
    prev = req
    boxes = []
    for k, (s, fc) in enumerate(zip(names, fcs)):
        b = nf.box(ax, 29.5 + k * 20, 26, 16.5, 12, s, fc=fc, fs=10)
        nf.badge(ax, 29.5 + k * 20 - 6.5, 33.5, k + 1, r=2.1, fs=9)
        nf.arrow(ax, prev, b, lw=1.8)
        prev = b
        boxes.append(b)
    err = nf.box(ax, 29.5, 8, 22, 8, t("오류로 거절 / 경고", "reject with error / warning"), fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)
    nf.arrow(ax, boxes[0], err, color=nf.RED, lw=1.8)
    nf.note(ax, 70, 8, t("모델은 한 번만 불러오고, 요청마다 이 네 단계를 거칩니다",
                          "the model is loaded once; every request goes through these four steps"))


@nf.figure("three-requests", size=(8.5, 4.4))
def three_requests(ax, t):
    reqs = [(t("시험 데이터의 첫 행 (정상)", "first test row (normal)"), "prediction: benign\nconfidence: 0.88\nmodel: cancer-rf:v1",
             nf.GREEN_SOFT, nf.GREEN),
            (t("mean radius만 보냄", "only mean radius sent"), "error: missing features\n(" + t("4개 빠짐", "4 missing") + ")",
             nf.RED_SOFT, nf.RED),
            (t("worst area를 9000으로", "worst area set to 9000"),
             "benign, confidence: 0.55\nwarning: outside the training range:\n['worst area']", nf.AMBER_SOFT, nf.AMBER)]
    nf.note(ax, 24, 47.5, t("요청", "request"), fs=10)
    nf.note(ax, 70, 47.5, t("서비스의 답", "the service's answer"), fs=10)
    for k, (q, a, fc, ec) in enumerate(reqs):
        y = 38 - k * 14
        badge = nf.badge(ax, 4.5, y, k + 1, r=2.1, fs=9)
        r = nf.box(ax, 24, y, 33, 9, q, fc=nf.WHITE, fs=10)
        ans = nf.box(ax, 70, y, 50, 12, a, fc=fc, ec=ec, fs=10)
        nf.arrow(ax, r, ans, lw=1.8)


@nf.figure("batch-vs-online", size=(8.5, 4.2))
def batch_vs_online(ax, t):
    for cx, head, steps, note, tint in [
            (25, t("배치", "batch"), [t("표 전체", "the whole table"), t("모델", "model"), t("예측을 저장", "save the predictions")],
             t("정해진 시간에 한꺼번에 (예: 야간 위험 점수)", "at a set time, all at once (e.g. nightly risk scores)"), nf.BLUE_SOFT),
            (75, t("온라인", "online"), [t("요청 1건", "one request"), t("모델", "model"), t("바로 답", "answer right away")],
             t("밀리초 안에 (예: 결제 시점의 부정 거래 검사)", "within milliseconds (e.g. fraud check at payment)"), nf.GREEN_SOFT)]:
        nf.text(ax, cx, 46.5, head, bold=True, fs=12)
        prev = None
        for k, s in enumerate(steps):
            b = nf.box(ax, cx, 39 - k * 13, 32, 8, s, fc=tint if k != 1 else nf.INDIGO_SOFT, fs=10.5)
            if prev:
                nf.arrow(ax, prev, b, lw=1.8)
            prev = b
        nf.note(ax, cx, 5, note, fs=9)
    ax.plot([50, 50], [4, 52], color=nf.LINE, lw=1.2)


@nf.figure("safe-rollout", size=(8.5, 4.4))
def safe_rollout(ax, t):
    old, new = nf.INDIGO_SOFT, nf.AMBER_SOFT
    rows = [(t("섀도", "shadow"), 41), (t("카나리", "canary"), 25), ("A/B", 9)]
    for s, y in rows:
        nf.text(ax, 2, y, s, ha="left", bold=True, fs=11)
    # shadow: old answers, new only records
    nf.box(ax, 37, 41, 34, 8, t("옛 모델이 답함", "old model answers"), fc=old, fs=10.5)
    nf.box(ax, 80, 41, 32, 8, t("새 모델: 기록만", "new model: only logged"), fc=nf.WHITE, ec=nf.AMBER, dashed=True, fs=10)
    nf.arrow(ax, (55, 41), (63, 41), color=nf.AMBER, dashed=True, lw=1.6)
    nf.text(ax, 37, 33.5, t("사용자에게는 옛 모델의 답만 보입니다", "users only see the old model's answer"), fs=9.5, color=nf.MUTED)
    # canary: 95 / 5
    wtot = 64.0
    nf.box(ax, 20 + wtot * 0.95 / 2, 25, wtot * 0.95, 8, t("옛 모델 95%", "old model 95%"), fc=old, fs=10.5)
    nf.box(ax, 20 + wtot * 0.975, 25, wtot * 0.05 - 0.4, 8, "", fc=nf.AMBER, ec=nf.AMBER)
    nf.text(ax, 90, 31.5, t("새 모델 5%", "new model 5%"), fs=10, color="#b26a00", bold=True)
    nf.text(ax, 52, 17.5, t("(예: 트래픽의 5%만 새 모델로)", "(e.g. only 5% of the traffic to the new model)"), fs=9.5, color=nf.MUTED)
    # A/B: two groups
    nf.box(ax, 36, 9, 31.5, 8, t("무리 A: 옛 모델", "group A: old model"), fc=old, fs=10.5)
    nf.box(ax, 68.5, 9, 31.5, 8, t("무리 B: 새 모델", "group B: new model"), fc=new, ec=nf.AMBER, fs=10.5)
    nf.text(ax, 52, 1.8, t("두 무리의 결과를 비교합니다", "compare how the two groups do"), fs=9.5, color=nf.MUTED)


# ---------------------------------------------------------------- section 4

@nf.figure("drift-two-kinds", size=(8.5, 4.0))
def drift_two_kinds(ax, t):
    nf.text(ax, 25, 43, t("데이터 드리프트", "Data drift"), bold=True)
    x = np.linspace(4, 46, 120)

    def bell(c, h=19, w=4.6):
        return 11 + h * np.exp(-((x - c) ** 2) / (2 * w * w))
    ax.fill_between(x, 11, bell(18), color=nf.BLUE_SOFT, zorder=1)
    ax.plot(x, bell(18), color=nf.BLUE, lw=2, zorder=2)
    ax.fill_between(x, 11, bell(32), color=nf.AMBER_SOFT, alpha=0.7, zorder=1)
    ax.plot(x, bell(32), color=nf.AMBER, lw=2, zorder=2)
    ax.plot([3, 47], [11, 11], color=nf.MUTED, lw=1.2)
    nf.text(ax, 13, 33.5, t("학습 때", "training time"), color=nf.BLUE, fs=10)
    nf.text(ax, 38, 33.5, t("지금", "now"), color="#b26a00", fs=10)
    nf.arrow(ax, (20, 25), (31, 25), lw=1.6, color=nf.MUTED)
    nf.note(ax, 25, 6, t("입력의 분포가 옮겨 갑니다", "the distribution of the inputs moves"))
    nf.text(ax, 75, 43, t("개념 드리프트", "Concept drift"), bold=True)
    xs = [58 + k * 5.5 for k in range(6)]
    nf.text(ax, 54, 31, t("학습 때", "training time"), fs=10, ha="right")
    nf.text(ax, 54, 19, t("지금", "now"), fs=10, ha="right")
    for k, xx in enumerate(xs):
        left = k < 3
        nf.node(ax, xx, 31, r=2.1, fc=nf.BLUE if left else nf.AMBER)
        nf.node(ax, xx, 19, r=2.1, fc=nf.AMBER if left else nf.BLUE)
    nf.text(ax, 82, 25, t("같은 입력", "same inputs"), fs=9.5, color=nf.MUTED, ha="left")
    nf.arrow(ax, (77, 28), (77, 22), lw=1.5, color=nf.RED)
    nf.node(ax, 62, 11.5, r=1.6, fc=nf.BLUE)
    nf.text(ax, 65, 11.5, t("정답 A", "answer A"), fs=9.5, ha="left")
    nf.node(ax, 80, 11.5, r=1.6, fc=nf.AMBER)
    nf.text(ax, 83, 11.5, t("정답 B", "answer B"), fs=9.5, ha="left")
    nf.note(ax, 75, 6, t("입력은 그대로, 정답이 달라집니다", "the inputs stay, the right answer changes"))
    ax.plot([50, 50], [4, 46], color=nf.LINE, lw=1.2)


@nf.figure("psi-by-hand", size=(7.5, 3.9), kind="plot")
def psi_by_hand(ax, t):
    xs = np.arange(3)
    ax.bar(xs - 0.2, BINS_E, 0.38, color=nf.INDIGO, label=t("학습 때 비율 (e)", "share at training (e)"))
    ax.bar(xs + 0.2, BINS_A, 0.38, color=nf.AMBER, label=t("지금 비율 (a)", "share now (a)"))
    ax.set_xticks(xs, t(["작음", "보통", "큼"], ["small", "medium", "large"]))
    ax.set_ylim(0, 0.78)
    for k, term in enumerate(PSI_TERMS):
        ax.text(k, max(BINS_E[k], BINS_A[k]) + 0.04, t("항 ", "term ") + f"{term:.4f}", ha="center", fontsize=10,
                color=nf.RED if term else nf.MUTED, fontweight="bold")
    ax.text(0.99, 0.97, "PSI = 0.1022 + 0 + 0.1386 = 0.2408", transform=ax.transAxes, ha="right", va="top",
            fontsize=11, color=nf.INK, fontweight="bold")
    nf.style(ax, t("구간", "bin"), t("비율", "share"))
    ax.legend(loc="upper center", frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.9))


@nf.figure("psi-scale", size=(8.5, 3.0))
def psi_scale(ax, t):
    k = 88 / 0.5
    x0, y, h = 6, 13, 7
    zones = [(0, 0.1, nf.GREEN_SOFT, nf.GREEN, t("안정", "stable")), (0.1, 0.25, nf.AMBER_SOFT, nf.AMBER, t("주시", "watch")),
             (0.25, 0.5, nf.RED_SOFT, nf.RED, t("조치", "act"))]
    for a, b, fc, ec, s in zones:
        nf.box(ax, x0 + (a + b) / 2 * k, y, (b - a) * k, h, s, fc=fc, ec=ec, square=True, fs=10.5, bold=True)
    for v in (0, 0.1, 0.25, 0.5):
        nf.text(ax, x0 + v * k, 6, str(v), fs=10, color=nf.MUTED)
    marks = [(0.007, t("2달째\n0.007", "month 2\n0.007"), 0), (0.122, t("3달째\n0.122", "month 3\n0.122"), 0),
             (0.2408, t("손계산\n0.2408", "by hand\n0.2408"), 0), (0.371, t("4달째\n0.371", "month 4\n0.371"), 0)]
    for v, s, shift in marks:
        xx = x0 + v * k
        col = nf.RED if v == 0.2408 else nf.INK
        nf.arrow(ax, (xx, 25), (xx, 18.2), color=col, lw=1.8, gap=0)
        nf.text(ax, xx + shift, 29.5, s, fs=9.5, color=col, bold=v == 0.2408)
    nf.arrow(ax, (91, 25), (94, 17.2), color=nf.INK, lw=1.8, gap=0)
    nf.text(ax, 88, 29.5, t("7달째 1.937\n(눈금 밖)", "month 7: 1.937\n(off the scale)"), fs=9.5)


@nf.figure("twelve-months", size=(9, 3.7), panels=("plot", "plot"))
def twelve_months(axes, t):
    a, b = axes
    months = np.arange(1, 13)
    a.plot(months, PSI_X0, color=nf.INDIGO, lw=2, marker="o", ms=4)
    a.axhline(0.25, color=nf.RED, lw=1, ls="--")
    a.text(12.2, 0.25, "0.25", color=nf.RED, fontsize=9, va="bottom", ha="right")
    a.axvline(3, color=nf.AMBER, lw=1.2, ls=":")
    a.axvline(8, color=nf.RED, lw=1.2, ls=":")
    a.text(3.15, 2.05, t("3달째:\nx0가 움직임", "month 3:\nx0 starts to move"), fontsize=9, color="#b26a00", va="top")
    a.set_ylim(0, 2.4)
    a.set_xticks(months)
    nf.style(a, t("달", "month"), "PSI(x0)")
    b.plot(months, ACCURACY, color=nf.GREEN, lw=2, marker="o", ms=4)
    b.axhline(0.788, color=nf.MUTED, lw=1, ls="--")
    b.text(12.2, 0.8, t("배포 때 0.788", "at deployment 0.788"), color=nf.MUTED, fontsize=9, va="bottom", ha="right")
    b.axvline(3, color=nf.AMBER, lw=1.2, ls=":")
    b.axvline(8, color=nf.RED, lw=1.2, ls=":")
    b.text(7.6, 0.5, t("8달째: 정답의 규칙이 뒤집힘", "month 8: the rule flips"), fontsize=9, color=nf.RED, ha="right", va="center")
    b.set_ylim(0.2, 0.95)
    b.set_xticks(months)
    nf.style(b, t("달", "month"), t("정확도", "accuracy"))


# ---------------------------------------------------------------- section 5

@nf.figure("retrain-decision", size=(8.5, 3.9))
def retrain_decision(ax, t):
    al = nf.box(ax, 12, 38, 19, 9, t("감시 경보", "monitoring alarm"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    rt = nf.box(ax, 38, 38, 24, 9, t("같은 파이프라인으로 재학습", "retrain, same pipeline"), fc=nf.INDIGO_SOFT, fs=10)
    cp = nf.box(ax, 73, 38, 30, 9, t("최근 데이터에서 새 모델 vs 현재 모델", "recent data: new vs current model"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.arrow(ax, al, rt, lw=1.8)
    nf.arrow(ax, rt, cp, lw=1.8)
    reg = nf.box(ax, 13, 12, 24, 9, t("레지스트리: 이전 버전 보관", "registry keeps the old version"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=9.5)
    rep = nf.box(ax, 53, 12, 24, 9, t("새 모델로 교체", "replace with the new one"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    keep = nf.box(ax, 84, 12, 24, 9, t("현재 모델 유지", "keep the current model"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    nf.arrow(ax, cp, rep, t("더 좋을 때만", "only if better"), color=nf.GREEN, lw=1.8, off=3, tc=nf.GREEN)
    nf.arrow(ax, cp, keep, t("아니면", "otherwise"), color=nf.BLUE, lw=1.8, off=-3, tc=nf.BLUE)
    nf.arrow(ax, rep, reg, t("이상하면 롤백", "odd? roll back"), color=nf.RED, lw=1.8, off=3.6, tc=nf.RED)


@nf.figure("feedback-loop", size=(8, 3.8))
def feedback_loop(ax, t):
    b = [nf.box(ax, 24, 34, 38, 10, t("추천이 인기 있는\n영상만 보여 줌", "the recommender shows\nonly popular videos"), fc=nf.INDIGO_SOFT, fs=10),
         nf.box(ax, 76, 34, 38, 10, t("사람들이\n그것만 봄", "people watch\nonly those"), fc=nf.INDIGO_SOFT, fs=10),
         nf.box(ax, 76, 11, 38, 10, t("그 시청 기록으로\n모델을 학습", "the model learns\nfrom those views"), fc=nf.INDIGO_SOFT, fs=10),
         nf.box(ax, 24, 11, 38, 10, t("\"그 영상이 더 인기 있다\"\n고 판단", "\"those videos are even\nmore popular\""), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)]
    for i in range(4):
        nf.arrow(ax, b[i], b[(i + 1) % 4], lw=2, color=nf.RED)
    nf.text(ax, 50, 22.5, t("자기 실수를\n강화하는 고리", "a loop that\nreinforces its own mistake"), fs=10.5, color=nf.RED, bold=True)


# ---------------------------------------------------------------- story box

@nf.figure("story-timeline", size=(8.5, 3.8))
def story_timeline(ax, t):
    cards = [(16, t("장이 열리기 전", "before the market opened"), "97", t("자동 경고 메일", "automated warning e-mails"),
              t("아무도 조치하지 않았다는 지적", "nobody acted, it was pointed out"), nf.AMBER_SOFT, nf.AMBER),
             (50, t("장이 열린 뒤 약 45분", "about 45 minutes after the open"), t("400만+", "4 million+"),
              t("나간 주문", "orders sent"), t("고객 주문은 212건뿐", "for just 212 customer orders"), nf.RED_SOFT, nf.RED),
             (84, t("그 결과", "the result"), t("4억 6천만 달러+", "$460 million+"), t("손실", "lost"),
              t("주가 폭락, 다른 회사에 인수", "share price collapsed, taken over"), nf.GRAY_SOFT, nf.MUTED)]
    boxes = []
    for x, head, big, mid, small, fc, ec in cards:
        nf.text(ax, x, 43, head, bold=True, fs=10.5)
        boxes.append(nf.box(ax, x, 23, 28, 28, fc=fc, ec=ec))
        nf.text(ax, x, 31, big, fs=15, bold=True)
        nf.text(ax, x, 23, mid, fs=10.5)
        nf.text(ax, x, 14.5, small, fs=9.5, color=nf.MUTED)
    nf.arrow(ax, boxes[0], boxes[1], lw=2)
    nf.arrow(ax, boxes[1], boxes[2], lw=2)
    nf.note(ax, 50, 3, t("3억 9천 7백만 주가 넘게 거래되었습니다",
                         "over 397 million shares were traded"))


nf.run(__file__)
