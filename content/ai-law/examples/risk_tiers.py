# Sorting AI uses into risk tiers (a teaching simplification)
# The EU AI Act sorts AI systems into tiers by how much harm they could do, and
# Korea's AI Basic Act adds duties for "high-impact" and generative AI. This toy
# sorter asks a few yes/no questions about example uses. It is a simplification
# for learning, NOT legal advice: the real laws have far more definitions,
# exceptions and details than this code.

# %%
from datetime import date

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt

# Simplified versions of the laws' main lists.
EU_BANNED = {"social scoring", "exploiting vulnerable people", "untargeted face scraping",
             "emotion recognition at work or school"}
EU_HIGH_RISK_AREAS = {"hiring", "school exams", "credit", "essential services",
                      "law enforcement", "migration", "justice"}          # Annex III areas
# Korea's list is Article 2(4) of the AI Basic Act, shortened. For example, the Act says
# "evaluation of students" in early-childhood, primary and secondary education only.
KR_HIGH_IMPACT_AREAS = {"energy", "drinking water", "healthcare", "nuclear", "transport",
                        "hiring", "credit", "school exams", "public decisions",
                        "criminal biometrics"}


# One AI use, described by a few facts. Anything we leave out gets the default.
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
# EU AI Act: ask the questions in order, from the most serious tier down.
def eu_tier(u):
    if u["practice"] in EU_BANNED:
        return "banned", date(2025, 2, 2)
    if u["area"] in EU_HIGH_RISK_AREAS:
        return "high risk", date(2027, 12, 2)            # Annex III, after the 2026 delay
    if u["product_safety"]:
        return "high risk (product)", date(2028, 8, 2)   # Annex I, after the 2026 delay
    if u["talks"]:
        return "transparency", date(2026, 8, 2)          # tell people they talk to an AI
    if u["generates"]:
        return "transparency", date(2026, 12, 2)         # mark AI-generated content
    return "minimal", None


# Korea's AI Basic Act (in force since 22 January 2026), just as simplified.
# "-" means neither simplified category matched -- not that anything is allowed.
def kr_duties(u):
    duties = []
    if u["area"] in KR_HIGH_IMPACT_AREAS:
        duties.append("high-impact AI")
    if u["generates"]:
        duties.append("generative AI: notice + label")
    return ", ".join(duties) if duties else "-"


# Print one row per AI use: its EU tier, the date the EU duties start, and Korea's duties.
print(f"{'AI use':42s} {'EU AI Act tier':20s} {'EU duties from':15s} Korea AI Basic Act")
for u in uses:
    tier, start = eu_tier(u)
    print(f"{u['name']:42s} {tier:20s} {str(start) if start else '-':15s} {kr_duties(u)}")

# %%
# The timeline. AS_OF is the day this chapter was written: change it to today.
AS_OF = date(2026, 12, 11)
# Each milestone is (date, law, what starts). The data comes from the laws' own timetables.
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
# For each milestone say whether it already applies, or how many days are left.
for day, law, what in milestones:
    status = "applies" if day <= AS_OF else f"in {(day - AS_OF).days} days"
    print(f"{day}  {law:5s}  {what:34s} {status}")

# %%
# Draw the milestones on a time line.
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.axhline(0, color="gray", lw=1)
for i, (day, law, what) in enumerate(milestones):
    color = "tab:blue" if law == "EU" else "tab:red"
    height = [1.0, -1.0, 0.55, -0.55][i % 4]
    ax.plot([day, day], [0, height], color=color, lw=1)
    ax.plot(day, 0, "o", color=color)
    # the label of the 2026-12-02 milestone starts at its stem so it does not run into its neighbours
    ax.text(day, height, f"{day:%Y-%m-%d}\n{law}: {what}", ha="left" if i == 6 else "center",
            va="bottom" if height > 0 else "top", fontsize=7.5, color=color)
ax.plot([AS_OF, AS_OF], [-1.5, 0.3], color="black", linestyle="--", lw=1)   # "today" line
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
# Try: add an AI use of your own (a homework helper? a self-driving shuttle?)
# and sort it. Where did you have to guess? Those guesses are what lawyers and
# regulators argue about.
