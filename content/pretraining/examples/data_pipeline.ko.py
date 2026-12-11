# (장난감) 웹 크롤을 사전학습용으로 정제하기
# LLM은 웹에서 모은 글로 사전학습하는데, 날것의 웹 글에는 복사본, 거의 같은 글, 스팸, 메뉴, 조각 글이 가득합니다.
# 여기서는 작은 가짜 "크롤"을 만들고 고전적인 정제 단계를 차례로 돌립니다. 정확한 중복 제거, MinHash로 거의 같은 글 제거,
# 품질 규칙, 언어 필터이고, 단계마다 무엇이 얼마나 빠지는지 셉니다.

# %%
import hashlib
import random
import re
from collections import Counter

# 난수 씨앗을 고정해서, 실행할 때마다 똑같은 가짜 크롤이 만들어지게 합니다.
random.seed(0)

# %%
# 가짜 뉴스 기사의 재료: 한 문장은 "주어 + 동사 + 목적어 + 덧붙임"입니다.
subjects = ["The robot", "Our team", "The new model", "A student", "The city council", "The library"]
verbs = ["announced", "tested", "described", "improved", "reviewed", "opened"]
objects = ["a faster battery", "the evening timetable", "a reading programme", "its safety rules",
           "a public dataset", "the parking system", "an online course", "the river path"]
extras = ["after months of work.", "with help from volunteers.", "earlier than planned.",
          "despite the rain.", "for the first time.", "at a small cost."]


# 기사는 무작위 문장 4~9개를 공백으로 이은 것입니다. random.choice는 목록에서 하나를 뽑습니다.
def article():
    return " ".join(f"{random.choice(subjects)} {random.choice(verbs)} {random.choice(objects)} "
                    f"{random.choice(extras)}" for _ in range(random.randint(4, 9)))


# 함께 늘어나는 목록 두 개: 문서마다의 글, 그리고 그 문서의 진짜 종류(나중에 정제가 맞았는지 확인할 때만 씁니다).
docs = []
kinds = []


def add(text, kind):
    docs.append(text)
    kinds.append(kind)


# %%
# 크롤 채우기: 좋은 기사 300개, 그리고 실제 크롤에 들어 있는 쓰레기들.
for _ in range(300):
    add(article(), "good")
for i in range(60):                                         # 똑같은 복사본(미러 사이트, 퍼 나르기)
    add(docs[i], "exact duplicate")
for i in range(60, 120):                                    # 거의 같은 복사본: 한 단어를 바꾸고 안내 문구를 덧붙임
    add(docs[i].replace(" the ", " this ", 1) + " Subscribe to our newsletter! Cookies policy.", "near duplicate")
for _ in range(40):                                         # 키워드 스팸: 몇 단어만 계속 반복
    add(" ".join(random.choices(["cheap", "deal", "free", "click", "best", "price"], k=60)), "spam")
for _ in range(30):                                         # 조각 글: 메뉴와 버튼
    add(random.choice(["Home | About | Contact", "Login", "Next page >>", "Share this"]), "fragment")
for _ in range(30):                                         # 다른 언어(여기서는 영어만 남기려고 합니다)
    ko = ["오늘 도서관은 새로운 온라인 강좌를 열었습니다.", "많은 학생들이 참여했습니다.",
          "시청은 저녁 시간표를 바꾸었습니다.", "연구팀은 더 빠른 배터리를 시험했습니다.",
          "비가 왔지만 행사는 예정대로 진행되었습니다.", "자원봉사자들이 큰 도움을 주었습니다.",
          "새 모델은 안전 규칙을 개선했습니다.", "강변 산책로가 다시 열렸습니다."]
    add(" ".join(random.choices(ko, k=random.randint(8, 14))), "non-English")
print(f"raw crawl: {len(docs)} documents ({Counter(kinds)})")


# %%
# 1단계: 정확한 중복 제거. 글을 정돈하고(소문자로, 단어 사이는 공백 하나로), 짧은 "지문"(해시: 같은 글은 늘 같은 지문)으로
# 바꾼 다음, 지문이 처음 보는 것일 때만 문서를 남깁니다.
def normalise(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


seen = set()
keep = []
for i, d in enumerate(docs):
    h = hashlib.sha256(normalise(d).encode()).hexdigest()
    if h not in seen:
        seen.add(h)
        keep.append(i)
print(f"\nafter exact dedup:     {len(keep)} documents")


# %%
# 2단계: 거의 같은 글 제거. "싱글"은 k개 단어가 이어진 조각입니다. 비슷한 문서는 싱글을 대부분 함께 갖고 있습니다.
# 먼저 짧은 문장 두 개와 3단어 싱글로 아이디어를 손으로 봅니다.
def shingles(text, k=5):
    w = normalise(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


s1 = shingles("the cat sat on the mat", k=3)
s2 = shingles("the cat sat on the rug", k=3)
print("shingles of sentence 1:", sorted(s1))
print("shared:", len(s1 & s2), " all different shingles:", len(s1 | s2), " -> Jaccard similarity", len(s1 & s2) / len(s1 | s2))

# %%
# 문서 쌍을 모두 비교하는 것은 실제 크롤에서는 너무 느립니다. MinHash는 지름길입니다. 해시 함수로 싱글마다 무작위처럼 보이는
# 숫자를 주고, 문서마다 가장 작은 숫자 하나만 남깁니다. 두 문서의 가장 작은 숫자가 같을 확률은 두 문서의 자카드 유사도와 같습니다.
# 해시 함수를 64개 쓰면 64번 시도해 보는 셈이므로, 일치한 시도의 비율이 유사도의 추정값입니다.
N_HASH = 64
salts = [random.getrandbits(32) for _ in range(N_HASH)]


def minhash(sh):
    return [min(int(hashlib.md5(f"{s}:{x}".encode()).hexdigest()[:8], 16) for x in sh) for s in salts]


sigs = {i: minhash(shingles(docs[i])) for i in keep}
a, b = 60, 300 + 60                                         # 원본 기사 하나와 그 거의 같은 복사본
true_j = len(shingles(docs[a]) & shingles(docs[b])) / len(shingles(docs[a]) | shingles(docs[b]))
est_j = sum(x == y for x, y in zip(sigs[a], sigs[b])) / N_HASH
print(f"one near-duplicate pair: true Jaccard {true_j:.2f}, MinHash estimate {est_j:.2f}")

# 이미 남긴 모든 문서와 50% 미만으로 닮았을 때만 문서를 남깁니다.
kept2 = []
for i in keep:
    if all(sum(x == y for x, y in zip(sigs[i], sigs[j])) / N_HASH < 0.5 for j in kept2):
        kept2.append(i)
print(f"after near-dup removal: {len(kept2)} documents")


# %%
# 3단계: 품질 규칙. 실제 필터에서 쓰는 규칙의 간단한 버전입니다.
def quality_ok(text):
    words = text.split()
    if len(words) < 20:                                     # 진짜 글이라고 하기에는 너무 짧음
        return False
    if len(set(words)) / len(words) < 0.3:                  # 너무 반복적임(키워드 도배)
        return False
    return sum(ch.isalpha() for ch in text) / len(text) > 0.6   # 기호가 아니라 대부분 글자여야 함


kept3 = [i for i in kept2 if quality_ok(docs[i])]
print(f"after quality filters:  {len(kept3)} documents")


# 4단계: 언어 필터. 거친 검사입니다. 거의 모든 글자가 평범한 ASCII 글자인가? (실제 파이프라인은 학습된 분류기를 씁니다.)
def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) > 0.9


kept4 = [i for i in kept3 if is_english(docs[i])]
print(f"after language filter:  {len(kept4)} documents")

# %%
# 성적표: 무엇이 살아남았고 무엇이 버려졌는지, 진짜 종류별로 셉니다.
print("\nwhat survived:", Counter(kinds[i] for i in kept4))
print("what was removed:", Counter(kinds[i] for i in range(len(docs)) if i not in set(kept4)))

# %%
# 해 보기: MinHash 문턱값 0.5를 0.2로 낮춰 보세요. 서로 다른 좋은 기사가 지워지나요?
# 모든 규칙은 모델이 무엇을 배울지에 대한 선택입니다. 언어 필터는 한국어 글을 모두 버리고, 길이 규칙은 짧은 시를 버리며,
# 백과사전 글로 학습한 "품질" 분류기는 한 가지 문체를 선호합니다.
# 중복은 사생활과도 관련이 있습니다. 여러 번 나오는 글은 그대로 외워서 되풀이할 가능성이 더 큽니다.
