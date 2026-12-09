# ELIZA in 40 lines
# Joseph Weizenbaum's ELIZA (1966) imitated a psychotherapist with nothing
# more than pattern matching and pronoun swapping. People still felt
# understood. Read the rules, then judge: is this program intelligent?

# %%
import re

# (pattern, responses). {0} is filled with the text the pattern captured.
RULES = [
    (r"i need (.*)", ["Why do you need {0}?", "Would it really help you to get {0}?"]),
    (r"i am (.*)", ["How long have you been {0}?", "Why do you think you are {0}?"]),
    (r"i feel (.*)", ["Tell me more about feeling {0}.", "Do you often feel {0}?"]),
    (r".*\bmother\b.*", ["Tell me more about your family."]),
    (r".*\bbecause\b(.*)", ["Is that the real reason?"]),
    (r"(.*)\?", ["Why do you ask that?", "What do you think?"]),
    (r"(.*)", ["Please go on.", "I see. And what does that tell you?"]),
]

# Swap first and second person so "my exam" becomes "your exam".
REFLECT = {"i": "you", "me": "you", "my": "your", "am": "are",
           "you": "I", "your": "my", "myself": "yourself"}


def reflect(text):
    return " ".join(REFLECT.get(word, word) for word in text.lower().split())


def respond(sentence, turn):
    sentence = sentence.lower().strip(".! ")
    for pattern, answers in RULES:
        match = re.fullmatch(pattern, sentence)
        if match:
            captured = [reflect(g) for g in match.groups()]
            # Rotate through the answers so it does not repeat itself.
            return answers[turn % len(answers)].format(*captured)


# %%
conversation = [
    "I am worried about my AI exam.",
    "I need more time to study.",
    "Because my mother wants me to get an A.",
    "I feel nobody understands me.",
    "Do you understand me?",
    "The weather is nice today.",
]

for turn, line in enumerate(conversation):
    print("You:  ", line)
    print("ELIZA:", respond(line, turn))
    print()

# %%
# Try it: add a rule for sentences that start with "i can't", and a rule
# that notices the word "computer". Which inputs make ELIZA look foolish?
