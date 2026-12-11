# Cleaning a (toy) web crawl for pretraining
# LLMs are pretrained on text collected from the web, and raw web text is full of copies, near-copies, spam, menus and
# fragments. Here we make a small fake "crawl" and run the classic cleaning stages: exact deduplication, near-duplicate
# removal with MinHash, quality rules and a language filter, counting what each stage removes.

# %%
import hashlib
import random
import re
from collections import Counter

# Fix the random seed so that every run makes exactly the same fake crawl.
random.seed(0)

# %%
# Building blocks for fake news articles: a sentence is "subject + verb + object + extra".
subjects = ["The robot", "Our team", "The new model", "A student", "The city council", "The library"]
verbs = ["announced", "tested", "described", "improved", "reviewed", "opened"]
objects = ["a faster battery", "the evening timetable", "a reading programme", "its safety rules",
           "a public dataset", "the parking system", "an online course", "the river path"]
extras = ["after months of work.", "with help from volunteers.", "earlier than planned.",
          "despite the rain.", "for the first time.", "at a small cost."]


# An article is 4 to 9 random sentences joined by spaces. random.choice picks one item from a list.
def article():
    return " ".join(f"{random.choice(subjects)} {random.choice(verbs)} {random.choice(objects)} "
                    f"{random.choice(extras)}" for _ in range(random.randint(4, 9)))


# Two lists that grow together: the text of each document, and its true kind (used only to check our cleaning later).
docs = []
kinds = []


def add(text, kind):
    docs.append(text)
    kinds.append(kind)


# %%
# Fill the crawl: 300 good articles, then the kinds of rubbish a real crawl contains.
for _ in range(300):
    add(article(), "good")
for i in range(60):                                         # exact copies (mirror sites, reposts)
    add(docs[i], "exact duplicate")
for i in range(60, 120):                                    # near copies: one word changed and boilerplate added
    add(docs[i].replace(" the ", " this ", 1) + " Subscribe to our newsletter! Cookies policy.", "near duplicate")
for _ in range(40):                                         # keyword spam: the same few words over and over
    add(" ".join(random.choices(["cheap", "deal", "free", "click", "best", "price"], k=60)), "spam")
for _ in range(30):                                         # fragments: menus and buttons
    add(random.choice(["Home | About | Contact", "Login", "Next page >>", "Share this"]), "fragment")
for _ in range(30):                                         # another language (we want to keep only English here)
    ko = ["오늘 도서관은 새로운 온라인 강좌를 열었습니다.", "많은 학생들이 참여했습니다.",
          "시청은 저녁 시간표를 바꾸었습니다.", "연구팀은 더 빠른 배터리를 시험했습니다.",
          "비가 왔지만 행사는 예정대로 진행되었습니다.", "자원봉사자들이 큰 도움을 주었습니다.",
          "새 모델은 안전 규칙을 개선했습니다.", "강변 산책로가 다시 열렸습니다."]
    add(" ".join(random.choices(ko, k=random.randint(8, 14))), "non-English")
print(f"raw crawl: {len(docs)} documents ({Counter(kinds)})")


# %%
# Stage 1: exact deduplication. Tidy the text (lower case, one space between words), turn it into a short "fingerprint"
# (a hash: the same text always gives the same fingerprint), and keep a document only if its fingerprint is new.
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
# Stage 2: near-duplicate removal. A "shingle" is a run of k words. Similar documents share most of their shingles.
# First, the idea by hand with two short sentences and shingles of 3 words.
def shingles(text, k=5):
    w = normalise(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


s1 = shingles("the cat sat on the mat", k=3)
s2 = shingles("the cat sat on the rug", k=3)
print("shingles of sentence 1:", sorted(s1))
print("shared:", len(s1 & s2), " all different shingles:", len(s1 | s2), " -> Jaccard similarity", len(s1 & s2) / len(s1 | s2))

# %%
# Comparing every pair of documents is too slow on a real crawl. MinHash is a shortcut: give every shingle a random-looking
# number with a hash function and keep only the smallest number of a document. The chance that two documents have the
# same smallest number equals their Jaccard similarity. Using 64 different hash functions gives 64 tries, so the share of
# matching tries is an estimate of the similarity.
N_HASH = 64
salts = [random.getrandbits(32) for _ in range(N_HASH)]


def minhash(sh):
    return [min(int(hashlib.md5(f"{s}:{x}".encode()).hexdigest()[:8], 16) for x in sh) for s in salts]


sigs = {i: minhash(shingles(docs[i])) for i in keep}
a, b = 60, 300 + 60                                         # an original article and its near copy
true_j = len(shingles(docs[a]) & shingles(docs[b])) / len(shingles(docs[a]) | shingles(docs[b]))
est_j = sum(x == y for x, y in zip(sigs[a], sigs[b])) / N_HASH
print(f"one near-duplicate pair: true Jaccard {true_j:.2f}, MinHash estimate {est_j:.2f}")

# Keep a document only if it is less than 50% similar to every document we have already kept.
kept2 = []
for i in keep:
    if all(sum(x == y for x, y in zip(sigs[i], sigs[j])) / N_HASH < 0.5 for j in kept2):
        kept2.append(i)
print(f"after near-dup removal: {len(kept2)} documents")


# %%
# Stage 3: quality rules, simple versions of those used in real filters.
def quality_ok(text):
    words = text.split()
    if len(words) < 20:                                     # too short to be real prose
        return False
    if len(set(words)) / len(words) < 0.3:                  # too repetitive (keyword stuffing)
        return False
    return sum(ch.isalpha() for ch in text) / len(text) > 0.6   # mostly letters, not symbols


kept3 = [i for i in kept2 if quality_ok(docs[i])]
print(f"after quality filters:  {len(kept3)} documents")


# Stage 4: language filter. A crude check: is almost every letter an ordinary ASCII letter? (Real pipelines use a trained classifier.)
def is_english(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) > 0.9


kept4 = [i for i in kept3 if is_english(docs[i])]
print(f"after language filter:  {len(kept4)} documents")

# %%
# The report card: what survived, and what was thrown away, by true kind.
print("\nwhat survived:", Counter(kinds[i] for i in kept4))
print("what was removed:", Counter(kinds[i] for i in range(len(docs)) if i not in set(kept4)))

# %%
# Try: lower the MinHash threshold 0.5 to 0.2. Do any good, different articles get removed?
# Every rule is a choice about what the model will learn: the language filter throws away all Korean text, the length rule
# throws away short poems, and a "quality" classifier trained on encyclopaedia text prefers one style of writing.
# Duplicates also matter for privacy: text that appears many times is more likely to be reproduced word for word.
