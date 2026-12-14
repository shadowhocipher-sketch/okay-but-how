"""Tree lab: lesson 9 of "Okay, But How?" (entropy, Gini and pruning).

Optional, for the curious. Needs Python 3 and numpy (pip install numpy).
scikit-learn is optional (pip install scikit-learn): the last experiment uses it if it is there.
Run it from anywhere:  python 3_tree_lab.py

The data is invented: thirty cakes from a made-up baking class in Vienna,
the same cakes as in 1_Prune_the_Tree.html. The tree grows on twenty of them;
the other ten are kept aside to check it.
"""
from pathlib import Path
import numpy as np

# ---- 1. Load the cakes ----
data = np.loadtxt(Path(__file__).with_name("cakes.csv"), delimiter=",", skiprows=1, dtype=int)
QUESTIONS = ["oven fully heated?", "fresh baking powder?", "green bowl?"]
old, new = data[data[:, 0] == 0, 1:], data[data[:, 0] == 1, 1:]   # columns: 3 answers, then rose (1) or flopped (0)
print(f"{len(old)} cakes to grow on ({old[:, 3].sum()} rose), {len(new)} kept aside ({new[:, 3].sum()} rose)")


# ---- 2. Two rulers for "how mixed is this pile?" ----
def entropy(rose):
    """0 for a pure pile, 1 for fifty-fifty."""
    if len(rose) == 0: return 0.0
    p = rose.mean()
    if p in (0, 1): return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def gini(rose):
    """The chance that two cakes picked from the pile (the first put back) differ: 0 pure, 0.5 fifty-fifty."""
    if len(rose) == 0: return 0.0
    p = rose.mean()
    return 2 * p * (1 - p)


def after(rows, q, ruler):
    """The score after asking question q: the two piles averaged, the bigger pile counting for more."""
    yes, no = rows[rows[:, q] == 1, 3], rows[rows[:, q] == 0, 3]
    return (len(yes) * ruler(yes) + len(no) * ruler(no)) / len(rows)


# ---- 3. Experiment 1: which first question gives the biggest drop? ----
print("\nExperiment 1: score every first question with both rulers")
for name, ruler in (("entropy", entropy), ("Gini", gini)):
    before = ruler(old[:, 3])
    print(f"  {name}: before any question {before:.2f}")
    for q, text in enumerate(QUESTIONS):
        a = after(old, q, ruler)
        print(f"    {text:22s} after {a:.2f}   drop {before - a:.2f}")
print("  On the entropy ruler the drop is called the information gain.")


# ---- 4. Grow a tree: keep asking the question with the biggest drop ----
def grow(rows, depth, min_leaf, ruler=entropy):
    rose = rows[:, 3]
    node = {"rose": int(rose.sum()), "n": len(rows)}
    if depth == 0 or rose.min() == rose.max():          # no questions left, or the pile is pure
        return node
    best = None
    for q in range(3):
        yes, no = rows[rows[:, q] == 1], rows[rows[:, q] == 0]
        if len(yes) < min_leaf or len(no) < min_leaf:   # a leaf would get too few cakes
            continue
        a = after(rows, q, ruler)
        if a < ruler(rose) - 1e-12 and (best is None or a < best[0] - 1e-12):
            best = (a, q, yes, no)
    if best is None:
        return node
    node["q"] = best[1]
    node["yes"] = grow(best[2], depth - 1, min_leaf, ruler)
    node["no"] = grow(best[3], depth - 1, min_leaf, ruler)
    return node


def says(node, cake):
    while "q" in node:
        node = node["yes"] if cake[node["q"]] == 1 else node["no"]
    return 1 if 2 * node["rose"] > node["n"] else 0


def right(node, rows):
    return sum(says(node, c) == c[3] for c in rows)


def show(node, indent="  "):
    if "q" not in node:
        verdict = "rose" if 2 * node["rose"] > node["n"] else "flopped"
        print(f"{indent}leaf: says {verdict} ({node['rose']} rose, {node['n'] - node['rose']} flopped)")
        return
    print(f"{indent}{QUESTIONS[node['q']]}")
    for branch in ("yes", "no"):
        print(f"{indent}  {branch}:")
        show(node[branch], indent + "    ")


full = grow(old, depth=3, min_leaf=1)
print("\nExperiment 2: the tree that keeps asking until every leaf is pure")
show(full)
print(f"  old cakes right: {right(full, old)} of {len(old)}   new cakes right: {right(full, new)} of {len(new)}")

# ---- 5. Experiment 3: stop early, and choose the setting on the kept-aside cakes ----
print("\nExperiment 3: stop early in two ways")
print("  questions in a row | fewest in a leaf | old right | new right")
for depth in (1, 2, 3):
    for min_leaf in (1, 2, 3, 4, 5):
        t = grow(old, depth, min_leaf)
        print(f"  {depth:18d} | {min_leaf:16d} | {right(t, old):5d}/20  | {right(t, new):5d}/10")
print("  Pick by the new-cake column: the old-cake column always favours the biggest tree.")

# ---- 6. Experiment 4 (optional): the same with scikit-learn ----
try:
    from sklearn.tree import DecisionTreeClassifier, export_text
except ImportError:
    print("\nExperiment 4 skipped: scikit-learn is not installed.")
else:
    print("\nExperiment 4: scikit-learn's DecisionTreeClassifier, both rulers")
    for criterion in ("entropy", "gini"):
        for depth, min_leaf in ((None, 1), (1, 1), (2, 1), (None, 2)):
            m = DecisionTreeClassifier(criterion=criterion, max_depth=depth, min_samples_leaf=min_leaf, random_state=0)
            m.fit(old[:, :3], old[:, 3])
            o = int((m.predict(old[:, :3]) == old[:, 3]).sum()); v = int((m.predict(new[:, :3]) == new[:, 3]).sum())
            print(f"  {criterion:7s} max_depth={str(depth):4s} min_samples_leaf={min_leaf}:  old {o}/20  new {v}/10")
    m = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(old[:, :3], old[:, 3])
    print("\n  The full tree, as scikit-learn prints it:")
    print(export_text(m, feature_names=["oven_fully_heated", "fresh_baking_powder", "green_bowl"]))
