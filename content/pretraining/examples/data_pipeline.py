# Cleaning a (toy) web crawl for pretraining
# LLMs are pretrained on text scraped from the web, and raw web text is full of
# copies, near-copies, spam, boilerplate and fragments. Every serious training
# pipeline filters it. Here we generate a small synthetic "crawl" and run the
# classic stages: exact deduplication, near-duplicate removal with MinHash,
# quality heuristics and language filtering -- counting what each removes.

# %%
import hashlib
import random
import re
from collections import Counter

random.seed(0)
subjects = ["The robot", "Our team", "The new model", "A student", "The city council", "The library"]
verbs = ["announced", "tested", "described", "improved", "reviewed", "opened"]
objects = ["a faster battery", "the evening timetable", "a reading programme", "its safety rules",
           "a public dataset", "the parking system", "an online course", "the river path"]
extras = ["after months of work.", "with help from volunteers.", "earlier than planned.",
          "despite the rain.", "for the first time.", "at a small cost."]


def article():
    return " ".join(f"{random.choice(subjects)} {random.choice(verbs)} {random.choice(objects)} "
                    f"{random.choice(extras)}" for _ in range(random.randint(4, 9)))


docs, kinds = [], []
def add(text, kind):
    docs.append(text); kinds.append(kind)

for _ in range(300):
    add(article(), "good")
for i in range(60):                                         # exact copies (mirrors, reposts)
    add(docs[i], "exact duplicate")
for i in range(60, 120):                                    # near copies: boilerplate added, small edits
    add(docs[i].replace(" the ", " this ", 1) + " Subscribe to our newsletter! Cookies policy.", "near duplicate")
for _ in range(40):                                         # keyword spam
    add(" ".join(random.choices(["cheap", "deal", "free", "click", "best", "price"], k=60)), "spam")
for _ in range(30):                                         # fragments: menus, buttons
    add(random.choice(["Home | About | Contact", "Login", "Next page >>", "Share this"]), "fragment")
for _ in range(30):                                         # another language (keep only English here)
    ko = ["오늘 도서관은 새로운 온라인 강좌를 열었습니다.", "많은 학생들이 참여했습니다.",
          "시청은 저녁 시간표를 바꾸었습니다.", "연구팀은 더 빠른 배터리를 시험했습니다.",
          "비가 왔지만 행사는 예정대로 진행되었습니다.", "자원봉사자들이 큰 도움을 주었습니다.",
          "새 모델은 안전 규칙을 개선했습니다.", "강변 산책로가 다시 열렸습니다."]
    add(" ".join(random.choices(ko, k=random.randint(8, 14))), "non-English")
print(f"raw crawl: {len(docs)} documents ({Counter(kinds)})")

# %%
# Stage 1: exact deduplication by hashing normalised text.
def normalise(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


seen, keep = set(), []
for i, d in enumerate(docs):
    h = hashlib.sha256(normalise(d).encode()).hexdigest()
    if h not in seen:
        seen.add(h); keep.append(i)
print(f"\nafter exact dedup:     {len(keep)} documents")

# %%
# Stage 2: near-duplicate removal. Represent each document by its set of
# 5-word "shingles"; similar documents share most shingles (Jaccard similarity).
# MinHash estimates Jaccard cheaply: for many random hash functions, the
# chance that two sets have the same MINIMUM hash equals their Jaccard similarity.
def shingles(text, k=5):
    w = normalise(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


N_HASH = 64
salts = [random.getrandbits(32) for _ in range(N_HASH)]


def minhash(sh):
    return [min(int(hashlib.md5(f"{s}:{x}".encode()).hexdigest()[:8], 16) for x in sh) for s in salts]


sigs = {i: minhash(shingles(docs[i])) for i in keep}
a, b = 60, 300 + 60                                         # an original and its near copy
true_j = len(shingles(docs[a]) & shingles(docs[b])) / len(shingles(docs[a]) | shingles(docs[b]))
est_j = sum(x == y for x, y in zip(sigs[a], sigs[b])) / N_HASH
print(f"one near-duplicate pair: true Jaccard {true_j:.2f}, MinHash estimate {est_j:.2f}")

kept2 = []
for i in keep:
    if all(sum(x == y for x, y in zip(sigs[i], sigs[j])) / N_HASH < 0.5 for j in kept2):
        kept2.append(i)
print(f"after near-dup removal: {len(kept2)} documents")

# %%
# Stage 3: quality heuristics, the kind used in real filters.
def quality_ok(text):
    words = text.split()
    if len(words) < 20:                                     # too short to be real prose
        return False
    if len(set(words)) / len(words) < 0.3:                  # too repetitive (keyword stuffing)
        return False
    return sum(ch.isalpha() for ch in text) / len(text) > 0.6


kept3 = [i for i in kept2 if quality_ok(docs[i])]
print(f"after quality filters:  {len(kept3)} documents")

# Stage 4: language filter -- a crude script-based check (real pipelines use a classifier).
def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) > 0.9


kept4 = [i for i in kept3 if is_english(docs[i])]
print(f"after language filter:  {len(kept4)} documents")
print("\nwhat survived:", Counter(kinds[i] for i in kept4))
print("what was removed:", Counter(kinds[i] for i in range(len(docs)) if i not in set(kept4)))

# %%
# Every rule is a choice about what the model will learn. The language filter
# here throws away all Korean text; the length rule throws away short poems
# and code; "quality" classifiers trained on encyclopaedia-like text prefer
# one kind of writing. Try: lower the MinHash threshold from 0.5 to 0.2 --
# do any good, distinct articles get removed? Duplicates also matter for
# privacy and memorisation: text that appears many times is more likely to be
# reproduced word for word.
