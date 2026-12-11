# A small knowledge graph: facts as (subject, relation, object) triples
# A knowledge graph stores facts as edges between things ("entities"). A
# question becomes a graph query: follow one edge, or chain several ("multi-hop").
# This is structured knowledge in a form that scales to millions of facts
# (Wikidata holds hundreds of millions) and that graph-based retrieval for
# language models uses.

# %%
from collections import defaultdict, deque

# Each fact is a triple: (subject, relation, object), kept as a tuple of three
# strings. The whole knowledge graph is a list of such triples.
triples = [
    ("Alan Turing", "born_in", "London"),
    ("Alan Turing", "worked_at", "University of Manchester"),
    ("Alan Turing", "proposed", "Turing test"),
    ("John McCarthy", "coined", "artificial intelligence"),
    ("John McCarthy", "organised", "Dartmouth workshop"),
    ("Dartmouth workshop", "held_in", "1956"),
    ("Frank Rosenblatt", "invented", "perceptron"),
    ("Marvin Minsky", "co-authored", "Perceptrons (book)"),
    ("Perceptrons (book)", "criticised", "perceptron"),
    ("Marvin Minsky", "attended", "Dartmouth workshop"),
    ("Geoffrey Hinton", "popularised", "backpropagation"),
    ("backpropagation", "trains", "neural network"),
    ("perceptron", "is_a", "neural network"),
    ("transformer", "is_a", "neural network"),
    ("GPT", "is_a", "transformer"),
    ("London", "located_in", "United Kingdom"),
    ("University of Manchester", "located_in", "Manchester"),
    ("Manchester", "located_in", "United Kingdom"),
]

# Two indexes for fast lookup. A defaultdict is a dictionary that starts with an
# empty list for any new key. out_edges["Alan Turing"] lists the facts that start
# at Turing; in_edges["London"] lists the facts that end at London.
out_edges = defaultdict(list)
in_edges = defaultdict(list)
for s, r, o in triples:
    out_edges[s].append((r, o))
    in_edges[o].append((r, s))
# A set keeps each name once; "|" joins two sets. These are all the entities.
entities = set(out_edges) | set(in_edges)
print(f"{len(triples)} facts about {len(entities)} entities")

# %%
# One-hop queries: keep the triples that match every part we gave. A part left
# as None matches anything, so query(subject="Alan Turing") means "all facts about Turing".
def query(subject=None, relation=None, obj=None):
    return [(s, r, o) for s, r, o in triples
            if (subject is None or s == subject) and (relation is None or r == relation)
            and (obj is None or o == obj)]


print("\nWhat did Alan Turing do?")
for _, r, o in query(subject="Alan Turing"):
    print(f"  {r} -> {o}")
print("Who attended or organised the Dartmouth workshop?",
      [s for s, r, o in query(obj="Dartmouth workshop")])

# %%
# Transitive reasoning: if GPT is_a transformer and a transformer is_a neural
# network, then GPT is_a neural network. chain() keeps following one relation
# from node to node until there is nothing new to follow.
def chain(start, relation):
    result, frontier = [], [start]
    while frontier:
        node = frontier.pop()
        for r, o in out_edges[node]:
            if r == relation and o not in result:
                result.append(o)
                frontier.append(o)
    return result


print("\nGPT is a ...", chain("GPT", "is_a"))
print("University of Manchester is located in ...", chain("University of Manchester", "located_in"))

# %%
# How are two entities connected? Breadth-first search (the search chapter)
# over edges in both directions finds the shortest explanation path: visit all
# neighbours first, then their neighbours, and remember where each node came from.
def explain(a, b):
    parent = {a: None}
    q = deque([a])
    while q:
        node = q.popleft()
        if node == b:
            break
        for r, o in out_edges[node]:
            if o not in parent:
                parent[o] = (node, r, "->")
                q.append(o)
        for r, s in in_edges[node]:
            if s not in parent:
                parent[s] = (node, r, "<-")
                q.append(s)
    if b not in parent:
        return None
    steps, node = [], b
    while parent[node] is not None:
        prev, r, d = parent[node]
        steps.append(f"{prev} -{r}-> {node}" if d == "->" else f"{node} -{r}-> {prev}")
        node = prev
    return steps[::-1]


for a, b in [("Frank Rosenblatt", "Marvin Minsky"), ("GPT", "Geoffrey Hinton")]:
    print(f"\nHow is {a} connected to {b}?")
    for step in explain(a, b):
        print("  ", step)

# %%
# Every answer comes with its evidence path, which a language model's free-text
# answer does not give you. The weakness: the graph only knows what was put
# into it, so missing edges mean missing answers.

# %%
# Try: ask how "Alan Turing" is connected to "GPT". What edge would you add?
