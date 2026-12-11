# Is the model copying? Measuring verbatim overlap
# Courts and researchers ask whether a model's output copies its training text
# word for word. We measure that with n-grams (runs of n words in a row), then
# train two tiny "language models" and see which one memorises a rare passage.
# Every text here was made up for this course.

# %%
from collections import Counter, defaultdict

# Training text: ordinary sentences that share many words, plus one rare
# passage -- an invented song -- that appears only once.
common = [
    "the river runs past the old mill and the children play by the water",
    "the old mill stands at the edge of the town and the wind turns its wheel",
    "in the morning the baker opens the shop and the town wakes up",
    "the children walk to school along the river and count the boats",
    "at night the town is quiet and the river sings under the bridge",
    "the teacher reads a story about the sea and the children listen",
    "the wind brings rain from the hills and the river rises",
    "the boats come home in the evening and the town lights its lamps",
]
song = ("the lantern keeper climbs the hill at night and sings to the sleeping town "
        "a quiet song of salt and silver that only the gulls remember")
# Put everything into one list of training sentences and look at its size.
# (len() counts the items in a list; .split() cuts a sentence into words.)
training = common + [song]
print(f"training text: {len(training)} sentences, the song has {len(song.split())} words")

# %%
# n-grams: every run of n words in a row. A 3-gram of "the river runs past" is
# ("the", "river", "runs"), then ("river", "runs", "past"). Copying shows up as
# many shared n-grams, and the longer the n, the less likely it is by chance.
def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


print("3-grams of 'the river runs past':", ngrams("the river runs past".split(), 3))


def overlap(output, source, n):
    # share of the output's n-grams that also appear somewhere in the source
    out = ngrams(output.split(), n)
    src = set(ngrams(source.split(), n))
    return sum(g in src for g in out) / len(out)


def longest_run(output, source):
    # the longest stretch of words that appears in both texts, in the same order
    a, b = output.split(), source.split()
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best


# %%
# By hand first: a source and an output that differ in the last word only.
# The output has four 3-grams and three of them are also in the source: 3/4 = 75%.
# The longest shared run is "the old mill by the" = 5 words.
tiny_source = "the old mill by the river"
tiny_output = "the old mill by the sea"
print(f"tiny example: 3-gram overlap {overlap(tiny_output, tiny_source, 3):.0%}, "
      f"longest run {longest_run(tiny_output, tiny_source)} words")

# %%
# Three possible model outputs, compared with the song. For each one we print
# the share of its n-grams found in the song, for n = 1, 2, 4 and 8, and the
# longest shared run. Copying keeps high shares even for long n-grams.
candidates = {
    "copied (1 word changed)": song.replace("silver", "gold"),
    "paraphrased": ("every night the man who keeps the lamps walks up the hill and softly sings "
                    "over the town about the sea and its treasures which only the birds recall"),
    "unrelated": "at night the town is quiet and the children sleep while the river runs past the mill",
}
print(f"{'candidate':24s} {'1-gram':>7s} {'2-gram':>7s} {'4-gram':>7s} {'8-gram':>7s} {'longest run':>13s}")
for name, text in candidates.items():
    shares = [overlap(text, song, n) for n in (1, 2, 4, 8)]
    print(f"{name:24s} " + " ".join(f"{s:7.0%}" for s in shares) + f" {longest_run(text, song):6d} words")

# %%
# Two tiny language models. Each one counts which word follows each context of
# k words in the training text, then always picks the most common next word.
def train(sentences, k):
    model = defaultdict(Counter)
    for sentence in sentences:
        words = sentence.split()
        for i in range(len(words) - k):
            context = tuple(words[i:i + k])
            model[context][words[i + k]] += 1
    return model


def generate(model, prompt, k, max_words=25):
    words = prompt.split()
    for _ in range(max_words):
        followers = model.get(tuple(words[-k:]))
        if not followers:                        # never saw this context: stop
            break
        words.append(followers.most_common(1)[0][0])
    return " ".join(words)


# %%
# An extraction test: prompt each model with the first words of the song and
# check whether it continues the song word for word. A model that remembers
# only one word of context (k = 1) cannot tell the song apart from the common
# sentences, but a model that looks back three words (k = 3) can.
for k in (1, 2, 3):
    model = train(training, k)
    prompt = " ".join(song.split()[:k])
    text = generate(model, prompt, k)
    continuation = " ".join(text.split()[k:])
    print(f"\nmodel with {k}-word context ({len(model)} contexts), prompt '{prompt}':")
    print("  " + text)
    print(f"  longest run copied from the song (words): {longest_run(continuation, song)}, "
          f"4-gram overlap: {overlap(continuation, song, 4):.0%}")

# %%
# Try: add a second copy of the song to the training text, or a common sentence
# that contains "at night and". Which model still repeats the song? Why?
