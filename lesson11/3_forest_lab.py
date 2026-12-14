# Grow a Forest: lesson 11 of "Okay, But How?", the optional Python part.
# A random forest from scratch, on Mia's made-up plant club (club.csv, next to this file).
# Plain Python 3, no packages needed. Run:  python 3_forest_lab.py   (takes about half a minute)
import csv, os, random

FEATURES = ["sunlight", "watering", "drainage holes", "near a heater", "pot colour", "has a name"]

def load():
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "club.csv"), encoding="utf-8")))
    yes = lambda v: 1 if v == "yes" else 0
    X = [[int(r["sun_hours"]), int(r["water_every_days"]), yes(r["drainage_holes"]), yes(r["near_heater"]),
          1 if r["pot_colour"] == "blue" else 0, yes(r["has_name"])] for r in rows]
    y = [1 if r["result"] == "thrived" else 0 for r in rows]
    part = {p: [i for i, r in enumerate(rows) if r["part"] == p] for p in ("learn", "validation", "test")}
    return X, y, part

def gini(p, n):                      # how mixed a pile is: 0 when pure, 0.5 when half and half
    t = p + n
    return 0 if t == 0 else 2 * (p / t) * (n / t)

def grow(X, y, idx, offer, depth, rnd, credit, d=0):
    """One tree. idx: the plants it learns from (may repeat). offer: features each question may choose from."""
    p = sum(y[i] for i in idx); n = len(idx) - p
    if p == 0 or n == 0 or (depth and d >= depth):
        return {"p": p, "n": n}                                   # a leaf
    feats = rnd.sample(range(6), 6)                               # a random order; the question only sees the first `offer`
    best = None
    for k, f in enumerate(feats):
        if k >= offer and best:                                   # (if none of them can split, it may look further)
            break
        counts = {}
        for i in idx:
            c = counts.setdefault(X[i][f], [0, 0]); c[y[i]] += 1
        vals = sorted(counts)
        lp = ln = 0
        for a, b in zip(vals, vals[1:]):                          # every cut between two values
            ln += counts[a][0]; lp += counts[a][1]
            mixed = (lp + ln) * gini(lp, ln) + (p - lp + n - ln) * gini(p - lp, n - ln)
            if best is None or mixed < best[0] - 1e-12:
                best = (mixed, f, (a + b) / 2)
    if best is None:
        return {"p": p, "n": n}
    mixed, f, cut = best
    credit[f] += len(idx) * gini(p, n) - mixed                     # how much this question un-mixed the pile
    left = [i for i in idx if X[i][f] <= cut]; right = [i for i in idx if X[i][f] > cut]
    return {"f": f, "cut": cut, "yes": grow(X, y, left, offer, depth, rnd, credit, d + 1),
            "no": grow(X, y, right, offer, depth, rnd, credit, d + 1)}

def answer(tree, x):
    while "f" in tree:
        tree = tree["yes"] if x[tree["f"]] <= tree["cut"] else tree["no"]
    return 1 if tree["p"] >= tree["n"] else 0

def forest(X, y, learn, trees=100, offer=2, depth=0, seed=1, draw=True):
    rnd = random.Random(seed); F = []; ranking = [0.0] * 6
    for _ in range(trees):
        pile = [rnd.choice(learn) for _ in learn] if draw else list(learn)   # same size, putting each plant back
        credit = [0.0] * 6
        F.append(grow(X, y, pile, offer, depth, rnd, credit))
        s = sum(credit)
        ranking = [r + (c / s if s else 0) for r, c in zip(ranking, credit)]
    s = sum(ranking)
    return F, [r / s for r in ranking]

def vote(F, x):
    yes = sum(answer(T, x) for T in F)
    return 1 if yes * 2 >= len(F) else 0

def right(predict, rows, X, y):
    return sum(predict(X[i]) == y[i] for i in rows)

X, y, part = load()
learn, val, test = part["learn"], part["validation"], part["test"]
print(f"The club: {len(X)} plants (made up). Learn from {len(learn)}, try settings on {len(val)}, test on {len(test)} once.")
print("Your numbers can differ a little from the video and the web page: the random draws differ.\n")

# 1. One deep tree against a forest
deep = grow(X, y, learn, 6, 0, random.Random(2), [0.0] * 6)
print("1. One deep tree (all 300 plants, all 6 features, grown to the end)")
print(f"   right on the 300 it learned from: {right(lambda x: answer(deep, x), learn, X, y)}")
print(f"   right on the 100 validation plants: {right(lambda x: answer(deep, x), val, X, y)}")
F, ranking = forest(X, y, learn, trees=100, offer=2, seed=6)
print(f"   a forest of 100 trees, 2 features per question: {right(lambda x: vote(F, x), val, X, y)} validation plants right\n")

# 2. How many features each question may choose from
print("2. Features per question (100 trees each)")
for offer in (1, 2, 3, 6):
    F2, _ = forest(X, y, learn, trees=100, offer=offer, seed=6)
    roots = sum(1 for T in F2 if T.get("f") == 0)
    print(f"   {offer} feature{'s' if offer > 1 else ' '}: {right(lambda x: vote(F2, x), val, X, y)} right, {roots} of 100 trees ask about sunlight first")
same, _ = forest(X, y, learn, trees=100, offer=6, seed=6, draw=False)
print(f"   100 trees with no random draw and all 6 features: {right(lambda x: vote(same, x), val, X, y)} right (one tree, a hundred times)\n")

# 3. How many trees, and how deep
print("3. How many trees, and how deep (2 features per question)")
for trees in (1, 10, 100):
    for depth in (2, 4, 0):
        F3, _ = forest(X, y, learn, trees=trees, offer=2, depth=depth, seed=6)
        print(f"   {trees:>3} tree{'s' if trees > 1 else ' '}, depth {depth or 'to the end'}: {right(lambda x: vote(F3, x), val, X, y)} right")
print()

# 4. The forest's ranking of the features
print("4. Ranking (forest of 100 trees, 2 features per question)")
for share, name in sorted(zip(ranking, FEATURES), reverse=True):
    print(f"   {name:<15} {'#' * round(share * 60)} {share:.0%}")
print("   Useful for predicting here. Not proof that a feature causes anything.\n")

# 5. The test set, once, with the settings you chose on the validation plants
best = forest(X, y, learn, trees=100, offer=2, depth=4, seed=6)[0]
print("5. Test set, used once (100 trees, 2 features, depth 4, chosen on validation)")
print(f"   forest: {right(lambda x: vote(best, x), test, X, y)} of 100 right; one deep tree: {right(lambda x: answer(deep, x), test, X, y)} of 100 right")

# Try it yourself: change seed=6 to another number. Do the forests still beat the single tree?
# Have scikit-learn? The same forest in two lines:
#   from sklearn.ensemble import RandomForestClassifier
#   RandomForestClassifier(n_estimators=100, max_features="sqrt").fit([X[i] for i in learn], [y[i] for i in learn])
