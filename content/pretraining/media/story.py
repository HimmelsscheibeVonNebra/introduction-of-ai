# Story figure: Shannon's guessing game (1951), played by a small model instead of people.
# Shannon asked people to guess the next letter of a text (27 symbols: A-Z and space) and counted guesses.
# Here a tiny model does the guessing: it counts which letter followed each pair of letters in a short
# practice text (written below), ranks the 27 symbols by those counts and "guesses" in that order.
# The guess counts in the picture are computed by this script; they are not Shannon's data.
import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"          # 27 symbols, as in Shannon's game

PRACTICE = """
the children walked to the school in the morning and the teacher was waiting at the door. she said that
the lesson would start soon and asked them to put their books on the table. there was a map on the wall and
a clock above the window. one boy read a story about a boat that sailed across the sea. the other children
listened to the story and then wrote a few lines about the weather. in the afternoon they went out to the
garden to look at the plants and the birds. the teacher told them that the rain had been good for the
flowers. when the day was over they went home and told their parents about the lessons. the town was quiet
and the road was wet after the rain. a man with a red coat walked along the river and watched the water.
the evening was cool and the lights in the houses were turned on one after another. the old woman at the
corner shop said that the weather would stay fine for the rest of the week. people said that it was a
good time to work in the garden. the train to the city left at noon and the station was full of people
with bags and boxes. she read the letter twice and put it in the drawer with the other papers.
"""


def clean(text):
    text = text.upper()
    return " ".join("".join(ch for ch in text if ch in ALPHABET).split())


def build(text):
    pair = collections.defaultdict(collections.Counter)
    single = collections.defaultdict(collections.Counter)
    uni = collections.Counter(text)
    for i in range(2, len(text)):
        pair[text[i - 2:i]][text[i]] += 1
        single[text[i - 1]][text[i]] += 1
    return pair, single, uni


def guesses_for(sentence, model):
    pair, single, uni = model
    out = []
    for i, ch in enumerate(sentence):
        ctx2 = sentence[max(0, i - 2):i]
        score = collections.Counter()
        # blend: pair context first, then single letter, then overall letter counts
        for sym in ALPHABET:
            score[sym] = (1000 * pair.get(ctx2, {}).get(sym, 0) + 10 * single.get(ctx2[-1:], {}).get(sym, 0)
                          + uni.get(sym, 0) / 1000.0)
        order = sorted(ALPHABET, key=lambda s: (-score[s], s))
        out.append(order.index(ch) + 1)
    return out


def draw(fig, ax, t):
    model = build(clean(PRACTICE))
    sentence = clean("The farmer looked at the sky and said that the rain would come soon")
    g = guesses_for(sentence, model)
    first = sum(1 for v in g if v == 1)
    mean = sum(g) / len(g)

    ax.set_xlim(0, 23.2)
    ax.set_ylim(-1.0, 8.2)
    ax.axis("off")
    ax.set_title(t("섀넌의 추측 게임을 작은 모델이 한다면 (추측 횟수는 이 스크립트가 계산)",
                   "Shannon's guessing game, played by a small model (guess counts computed by this script)"),
                 fontsize=11.5)
    per_row = 23
    words = sentence
    rows = [words[i:i + per_row] for i in range(0, len(words), per_row)]
    gi = 0
    y = 6.4
    for row in rows:
        for j, ch in enumerate(row):
            n = g[gi]
            gi += 1
            fc = sf.AMBER_SOFT if n == 1 else "white"
            ec = sf.GREEN if n == 1 else (sf.AMBER if n <= 3 else sf.RED)
            ax.add_patch(Rectangle((j + 0.05, y), 0.9, 0.9, fc=fc, ec=ec, lw=1.4))
            ax.text(j + 0.5, y + 0.45, "·" if ch == " " else ch, ha="center", va="center", fontsize=11,
                    fontweight="bold")
            ax.text(j + 0.5, y - 0.4, str(n), ha="center", va="center", fontsize=10.5,
                    color=sf.GREEN if n == 1 else (sf.INK if n <= 3 else sf.RED), fontweight="bold")
        y -= 1.9
    ax.text(0.0, 1.0, t("위: 맞혀야 할 글자 ( · 는 띄어쓰기 )   아래 숫자: 맞힐 때까지 걸린 추측 횟수",
                         "top: the letter to guess ( · is a space)   number below: guesses needed"),
            fontsize=9.5, color=sf.MUTED)
    ax.text(0.0, 0.0, t(f"{len(g)}글자 중 {first}글자는 첫 추측에 맞음 · 평균 {mean:.1f}번",
                        f"{first} of {len(g)} letters right on the first guess · average {mean:.1f} guesses"),
            fontsize=11, fontweight="bold")
    ax.text(0.0, -0.9, t("아무 정보 없이 순서 없이 찍으면 평균 14번 (27가지 중 하나)",
                        "guessing blindly would take 14 on average (one of 27 symbols)"),
            fontsize=10, color=sf.MUTED)


sf.make(__file__, draw, size=(9.8, 4.4))
