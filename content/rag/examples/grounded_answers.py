# When does a retrieved passage count as evidence?
# A RAG system should answer only what its sources support. Here a stand-in "generator"
# proposes answers, each with a citation and a quoted span of evidence. It is a SCRIPTED
# list, not a real language model, written to contain the typical mistakes. A checker
# accepts an answer only if
#   1. the cited passage was actually retrieved for this question,
#   2. the quote appears word for word in that passage, and
#   3. every number and name in the answer also appears in the quote.
# If retrieval finds nothing relevant, the system should say so.

# %%
import math
import re
from collections import Counter

# The collection: six short passages, each with an id (P1 to P6).
PASSAGES = {
    "P1": "The Dartmouth workshop was held in the summer of 1956. John McCarthy coined the term artificial intelligence in the proposal for it.",
    "P2": "Minsky and Papert published Perceptrons in 1969 and showed that a single-layer perceptron cannot learn the XOR function.",
    "P3": "AlexNet won the ImageNet competition in 2012 by a large margin and started the deep-learning boom.",
    "P4": "The transformer architecture was introduced in 2017 in the paper Attention Is All You Need.",
    "P5": "Deep Blue defeated the world chess champion Garry Kasparov in 1997 using search rather than learning.",
    "P6": "AlphaGo beat Lee Sedol at Go in 2016 by combining deep neural networks with Monte Carlo tree search.",
}
# Words to ignore when searching, and a helper that splits text into lowercase words.
STOP = set("a an the of and or to in is it was were by for with who what when which did how at on that".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


# Prepare for BM25 keyword search (the same formula as in the retrieval example): word lists,
# the average length, and how many passages contain each word.
doc_tokens = {k: tokens(v) for k, v in PASSAGES.items()}
avg_len = sum(map(len, doc_tokens.values())) / len(doc_tokens)
df = Counter(w for t in doc_tokens.values() for w in set(t))


# Score every passage for a query and return them from best to worst.
def bm25(query, k1=1.5, b=0.75):
    N = len(PASSAGES)
    scores = {}
    for pid, t in doc_tokens.items():
        tf, s = Counter(t), 0.0
        for w in tokens(query):
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg_len))
        scores[pid] = s
    return sorted(scores.items(), key=lambda kv: -kv[1])


# Retrieve: the top k passages, but only those scoring at least min_score. A weak match is
# not good enough, which lets the system say "nothing found".
def retrieve(query, k=2, min_score=2.0):
    return [(pid, s) for pid, s in bm25(query)[:k] if s >= min_score]


# %%
# Make text comparable: lowercase it and keep only letters and digits, so differences in
# capital letters and punctuation do not matter.
def normalise(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


# By hand: a quote with different capitals and punctuation still matches the passage.
print("quote found in P2 despite different capitals:",
      normalise("MINSKY and Papert published Perceptrons in 1969") in normalise(PASSAGES["P2"]))


# The evidence check. It returns (accepted?, reason). Three tests, in order: the citation was
# retrieved; the quote is really in the cited passage; every year and name in the answer
# is in the quote. The reason says which test failed.
def check(answer, retrieved_ids):
    pid, quote, text = answer["cite"], answer["quote"], answer["text"]
    if pid not in retrieved_ids:
        return False, f"cites {pid}, which was not retrieved for this question"
    if normalise(quote) not in normalise(PASSAGES[pid]):
        return False, f"quote not found in {pid}"
    claims = set(re.findall(r"\b\d{3,4}\b|\b[A-Z][a-z]+\b", text)) - {"The", "It", "A"}
    missing = [c for c in claims if c.lower() not in normalise(quote)]
    if missing:
        return False, f"answer states {missing}, which the quote does not support"
    return True, "supported"


# Stand-in generator output: what a model MIGHT say. Scripted on purpose. Each case is a
# question and an answer with its text, the passage it cites, and the quote it offers.
CASES = [
    ("When was the Dartmouth workshop?",
     {"text": "It was held in 1956.", "cite": "P1", "quote": "was held in the summer of 1956"}),
    ("Who showed that perceptrons cannot learn XOR?",
     {"text": "Minsky and Papert showed it in 1969.", "cite": "P2", "quote": "Minsky and Papert published Perceptrons in 1969"}),
    ("When did AlexNet win ImageNet?",
     {"text": "AlexNet won in 2014.", "cite": "P3", "quote": "AlexNet won the ImageNet competition in 2012"}),
    ("When was the transformer introduced?",
     {"text": "In 2017.", "cite": "P4", "quote": "introduced in 2017 by researchers at Google Brain"}),
    ("Who did Deep Blue defeat?",
     {"text": "Deep Blue defeated Kasparov.", "cite": "P6", "quote": "defeated the world chess champion Garry Kasparov"}),
    ("Who did AlphaGo beat in 2016?",
     {"text": "AlphaGo beat Lee Sedol.", "cite": "P6", "quote": "AlphaGo beat Lee Sedol at Go in 2016"}),
    ("Did AlphaGo rely on search rather than learning?",
     {"text": "It relied on search rather than learning.", "cite": "P5", "quote": "using search rather than learning"}),
    ("Who invented backpropagation?",
     {"text": "Geoffrey Hinton invented it in 1986.", "cite": "P2", "quote": "single-layer perceptron"}),
]

# %%
# Run every case: retrieve passages, say what was found, and (if something was found) check
# the proposed answer. If nothing was found the system abstains instead of guessing.
accepted = 0
for question, answer in CASES:
    hits = retrieve(question)
    ids = [pid for pid, _ in hits]
    print(f"Q: {question}")
    print(f"   retrieved: {', '.join(f'{p} ({s:.1f})' for p, s in hits) or 'nothing above threshold'}")
    if not hits:
        print("   -> ABSTAIN: the collection has no passage about this.\n")
        continue
    ok, reason = check(answer, ids)
    accepted += ok
    print(f"   model says: {answer['text']!r} [{answer['cite']}]")
    print(f"   -> {'ACCEPT' if ok else 'REJECT'}: {reason}\n")

print(f"{accepted} of {len(CASES)} proposed answers passed the evidence check")

# %%
# The rejected answers show the classic failures: a wrong number next to a real quote (2014
# vs 2012), a fabricated quote (the "Google Brain" phrase is not in P4), a citation to the
# wrong passage (Kasparov is in P5, not P6). The last question is not covered by the
# collection at all, so the honest output is "I don't know", whatever the generator proposed.
#
# Now look at the AlphaGo answer that was ACCEPTED. P5 was retrieved and the quote is real,
# but P5 is about Deep Blue, and the claim about AlphaGo is false (P6 says it combined neural
# networks WITH search). A passage can be retrieved, quoted exactly and still not be evidence
# for the claim. String checks catch fabrication; they cannot check meaning. Real systems
# add an entailment model or an LLM judge, and then must evaluate that judge too (see the
# evaluation and trust chapter).
# Try: extend check() so that the subject of the question ("AlphaGo") must appear in the
# quoted passage. Which answers change?
