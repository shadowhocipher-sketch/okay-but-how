# Grow the Tree: a decision tree grown by counting, in plain Python (no packages needed).
# Practice for lesson 8 of "Okay, But How?". All plants are made up.
# Run it from this folder:  python 3_tree_lab.py
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = [  # (name, question, how to answer it). When two questions tie, the one listed first wins.
    ("sunny", "Sunny window?", lambda p: p["sunny_window"] == "yes"),
    ("watered", "Watered every week?", lambda p: p["watered_weekly"] == "yes"),
    ("red pot", "Red pot?", lambda p: p["pot"] == "red"),
]

def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))

def majority(pile, fallback):
    thrived = sum(p["result"] == "thrived" for p in pile)
    died = len(pile) - thrived
    if thrived > died: return "thrived"
    if died > thrived: return "died"
    return fallback                                   # a tie: the pile one step up decides

def odd_out(pile):                                    # plants that ended differently from the majority
    thrived = sum(p["result"] == "thrived" for p in pile)
    return min(thrived, len(pile) - thrived)

def grow(pile, used=(), depth=0, max_depth=None, fallback=None):
    answer = majority(pile, fallback)
    if odd_out(pile) == 0 or (max_depth is not None and depth == max_depth):
        return {"leaf": answer, "pile": pile}         # pure, or we told it to stop
    best = None
    for name, text, ask in QUESTIONS:
        if name in used: continue
        yes = [p for p in pile if ask(p)]
        no = [p for p in pile if not ask(p)]
        score = odd_out(yes) + odd_out(no)
        if best is None or score < best[0]:
            best = (score, name, text, ask, yes, no)
    if best is None:
        return {"leaf": answer, "pile": pile}         # no questions left
    _, name, text, ask, yes, no = best
    return {"question": text, "ask": ask,
            "yes": grow(yes, used + (name,), depth + 1, max_depth, answer),
            "no": grow(no, used + (name,), depth + 1, max_depth, answer)}

def predict(tree, plant):
    while "leaf" not in tree:                          # follow the answers down to a leaf
        tree = tree["yes"] if tree["ask"](plant) else tree["no"]
    return tree["leaf"]

def show(tree, indent=""):
    if "leaf" in tree:
        t = sum(p["result"] == "thrived" for p in tree["pile"])
        tie = "  a tie, so the pile one step up decides" if 2 * t == len(tree["pile"]) else ""
        print(f"{indent}-> {tree['leaf'] or 'no answer'}  ({t} thrived, {len(tree['pile']) - t} died){tie}")
        return
    print(f"{indent}{tree['question']}")
    for side in ("yes", "no"):
        print(f"{indent}  {side}:")
        show(tree[side], indent + "    ")

def right(tree, plants):
    return sum(predict(tree, p) == p["result"] for p in plants)

mia, new = load("plants.csv"), load("new_plants.csv")

# Experiment 1: the first question. Which one leaves the fewest odd plants out?
for name, text, ask in QUESTIONS:
    yes = [p for p in mia if ask(p)]; no = [p for p in mia if not ask(p)]
    print(f"{text:22} odd plants out: {odd_out(yes)} + {odd_out(no)} = {odd_out(yes) + odd_out(no)}")

# Experiment 2: stop after one question, after two, or never (grow until every leaf is pure).
for max_depth in (1, 2, None):
    tree = grow(mia, max_depth=max_depth)
    print(f"\n=== stop after {max_depth} question(s) ===" if max_depth else "\n=== grown to the end ===")
    show(tree)
    print(f"right on Mia's 16 plants: {right(tree, mia)} of 16 | right on the 8 new plants: {right(tree, new)} of 8")

# Experiment 3 (try it): move ("red pot", ...) to the top of QUESTIONS and run again.
# Does the first question change? Why, or why not? What happens deeper down, where questions tie?
