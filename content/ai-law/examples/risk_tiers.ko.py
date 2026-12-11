# 법 위험 등급 분류기 (가르치기 위한 단순화)
# EU AI Act는 AI 시스템을 해를 끼칠 수 있는 정도에 따라 등급으로 나누고,
# 한국 AI 기본법은 "고영향" AI와 생성형 AI에 의무를 더합니다.
# 이 장난감 분류기는 예시로 든 AI 활용에 예/아니오 질문 몇 개를 던집니다.
# 배우기 위한 단순화일 뿐 법률 자문이 아닙니다. 실제 법에는 이 코드보다
# 훨씬 많은 정의와 예외와 세부 규칙이 있습니다.

# %%
from datetime import date

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북이 아닌 곳에서 실행할 때 그림을 파일로 저장하도록 합니다
import matplotlib.pyplot as plt

# 두 법의 주요 목록을 단순화한 것.
EU_BANNED = {"social scoring", "exploiting vulnerable people", "untargeted face scraping",
             "emotion recognition at work or school"}
EU_HIGH_RISK_AREAS = {"hiring", "school exams", "credit", "essential services",
                      "law enforcement", "migration", "justice"}  # (EU 부속서 III의 분야)
# 한국의 목록은 AI 기본법 제2조 제4호를 줄인 것입니다. 예를 들어 법에서 "학생 평가"는
# 유아교육, 초등교육, 중등교육에 한정됩니다.
KR_HIGH_IMPACT_AREAS = {"energy", "drinking water", "healthcare", "nuclear", "transport",
                        "hiring", "credit", "school exams", "public decisions",
                        "criminal biometrics"}


# AI 활용 하나를 몇 가지 사실로 나타냅니다. 적지 않은 항목에는 기본값이 들어갑니다.
def ai_use(name, area="other", practice=None, product_safety=False, talks=False, generates=False):
    return {"name": name, "area": area, "practice": practice, "product_safety": product_safety,
            "talks": talks, "generates": generates}


uses = [
    ai_use("CV screening at a bank", area="hiring"),
    ai_use("credit scoring for loans", area="credit"),
    ai_use("grading school exams", area="school exams"),
    ai_use("medical image reader (a medical device)", area="healthcare", product_safety=True),
    ai_use("reading employees' emotions at work", practice="emotion recognition at work or school"),
    ai_use("city-wide social scoring", area="public decisions", practice="social scoring"),
    ai_use("customer-service chatbot", talks=True, generates=True),
    ai_use("AI image generator", generates=True),
    ai_use("spam filter"),
    ai_use("opponent in a video game"),
]


# %%
# EU AI Act: 가장 심각한 등급부터 아래로 순서대로 질문합니다.
def eu_tier(u):
    if u["practice"] in EU_BANNED:
        return "banned", date(2025, 2, 2)
    if u["area"] in EU_HIGH_RISK_AREAS:
        return "high risk", date(2027, 12, 2)  # 부속서 III, 2026년 연기 이후
    if u["product_safety"]:
        return "high risk (product)", date(2028, 8, 2)  # 부속서 I, 2026년 연기 이후
    if u["talks"]:
        return "transparency", date(2026, 8, 2)  # 사람이 AI와 대화 중임을 알려야 함
    if u["generates"]:
        return "transparency", date(2026, 12, 2)  # AI가 만든 콘텐츠임을 표시해야 함
    return "minimal", None


# 한국 AI 기본법(2026년 1월 22일 시행)도 마찬가지로 단순화했습니다.
# "-"는 단순화한 두 범주에 해당하지 않는다는 뜻이지, 무엇이든 허용된다는 뜻이 아닙니다.
def kr_duties(u):
    duties = []
    if u["area"] in KR_HIGH_IMPACT_AREAS:
        duties.append("high-impact AI")
    if u["generates"]:
        duties.append("generative AI: notice + label")
    return ", ".join(duties) if duties else "-"


# AI 활용마다 한 줄씩 출력합니다. EU 등급, EU 의무 시작일, 한국의 의무.
print(f"{'AI use':42s} {'EU AI Act tier':20s} {'EU duties from':15s} Korea AI Basic Act")
for u in uses:
    tier, start = eu_tier(u)
    print(f"{u['name']:42s} {tier:20s} {str(start) if start else '-':15s} {kr_duties(u)}")

# %%
# 시간표. AS_OF는 이 장을 쓴 날입니다. 오늘 날짜로 바꿔 보세요.
AS_OF = date(2026, 12, 11)
# 이정표는 (날짜, 법, 시작되는 것)입니다. 값은 두 법의 공식 일정에서 가져왔습니다.
milestones = [
    (date(2024, 8, 1), "EU", "AI Act enters into force"),
    (date(2025, 2, 2), "EU", "banned practices"),
    (date(2025, 8, 2), "EU", "general-purpose AI models"),
    (date(2026, 1, 22), "Korea", "AI Basic Act takes effect"),
    (date(2026, 7, 27), "EU", "AI Omnibus in force"),
    (date(2026, 8, 2), "EU", "transparency (Art. 50)"),
    (date(2026, 12, 2), "EU", "marking AI content (Art. 50(2))"),
    (date(2027, 12, 2), "EU", "high risk: Annex III areas"),
    (date(2028, 8, 2), "EU", "high risk: Annex I products"),
]
# 이정표마다 이미 적용 중인지, 아니면 며칠 남았는지 말해 줍니다.
for day, law, what in milestones:
    status = "applies" if day <= AS_OF else f"in {(day - AS_OF).days} days"
    print(f"{day}  {law:5s}  {what:34s} {status}")

# %%
# 이정표를 시간선 위에 그립니다.
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.axhline(0, color="gray", lw=1)
for i, (day, law, what) in enumerate(milestones):
    color = "tab:blue" if law == "EU" else "tab:red"
    height = [1.0, -1.0, 0.55, -0.55][i % 4]
    ax.plot([day, day], [0, height], color=color, lw=1)
    ax.plot(day, 0, "o", color=color)
    # 2026-12-02 이정표의 글자는 이웃 글자와 겹치지 않게 줄기에서 시작합니다
    ax.text(day, height, f"{day:%Y-%m-%d}\n{law}: {what}", ha="left" if i == 6 else "center",
            va="bottom" if height > 0 else "top", fontsize=7.5, color=color)
ax.plot([AS_OF, AS_OF], [-1.5, 0.3], color="black", linestyle="--", lw=1)  # "오늘" 선
ax.text(AS_OF, -1.55, f"as of {AS_OF}", ha="center", va="top", fontsize=8)
ax.set_ylim(-1.9, 1.7)
ax.set_yticks([])
ax.set_xlim(date(2024, 3, 1), date(2029, 3, 1))
for side in ("left", "right", "top"):
    ax.spines[side].set_visible(False)
ax.set_title("EU AI Act (blue) and Korea's AI Basic Act (red): when duties start")
fig.tight_layout()
fig.savefig("ai_law_timeline.png", dpi=100)  # script-only

# %%
# 해 보기: 직접 AI 활용 사례(숙제 도우미? 자율주행 셔틀?)를 하나 넣어 분류해 보세요.
# 어디서 추측해야 했나요? 변호사와 규제 기관이 다투는 지점이
# 바로 그 추측입니다.
