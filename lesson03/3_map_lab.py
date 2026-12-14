"""Map lab: one table, three questions, three kinds of tool. The idea of lesson 3 in about 110 lines of Python.
Optional, no packages needed. All the listeners in listeners.csv are made up.

Run it in this folder:   python 3_map_lab.py
Then try the three experiments at the bottom.
"""
import csv
import random

SEED = 7          # <- experiment 2: decides which listeners go into training, validation and the locked test set
K = 3             # <- experiment 1: how many groups clustering looks for
PEEK = False      # <- experiment 3: set to True to choose the tool on the test set instead (don't do this for real)


def load(path="listeners.csv"):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("hours_week", "months", "jazz", "workout", "kids", "hours_next_week"):
            r[k] = float(r[k])
    return rows


def split(rows, seed):
    """Training data, validation data (held back from training, just for choosing), and the locked test set."""
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    return rows[:36], rows[36:48], rows[48:]


# ---- Question 1: will this listener cancel? Answers exist, and each one is a category -> classification
def nearest_average(train):
    """Tool A: compare a listener with the average 'cancelled' listener and the average 'stayed' listener."""
    avg = {}
    for lab in ("yes", "no"):
        group = [r for r in train if r["cancelled"] == lab]
        avg[lab] = (sum(r["hours_week"] for r in group) / len(group), sum(r["months"] for r in group) / len(group))
    def predict(r):
        dist = {lab: ((r["hours_week"] - h) / 10) ** 2 + ((r["months"] - m) / 12) ** 2 for lab, (h, m) in avg.items()}
        return min(dist, key=dist.get)
    return predict


def rule_of_thumb(train):
    """Tool B: no learning at all. 'Anyone who joined less than six months ago will cancel.'"""
    return lambda r: "yes" if r["months"] < 6 else "no"


def accuracy(predict, rows):
    return sum(predict(r) == r["cancelled"] for r in rows) / len(rows)


# ---- Question 2: how many hours next week? Answers exist, and each one is a number -> regression
def straight_line(train):
    """Linear regression with one feature: the line that misses this week -> next week by the least."""
    xs, ys = [r["hours_week"] for r in train], [r["hours_next_week"] for r in train]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return slope, my - slope * mx


# ---- Question 3: who has the same taste? No answers at all -> clustering
def k_means(points, k, rounds=20):
    """K-means: start with k far-apart listeners as centres, then repeat: join the nearest centre, move each centre to its group's middle."""
    d2 = lambda a, b: sum((x - y) ** 2 for x, y in zip(a, b))
    centres = [points[0]]
    while len(centres) < k:
        centres.append(max(points, key=lambda p: min(d2(p, c) for c in centres)))
    for _ in range(rounds):
        groups = [[] for _ in centres]
        for p in points:
            groups[min(range(k), key=lambda i: d2(p, centres[i]))].append(p)
        centres = [tuple(sum(v) / len(g) for v in zip(*g)) if g else c for g, c in zip(groups, centres)]
    return groups, centres


def main():
    rows = load()
    print(f"Read {len(rows)} made-up listeners. Same table, three questions.\n")
    train, val, test = split(rows, SEED)

    print("1. Will they cancel? (yes/no: a category -> classification)")
    tools = {"nearest average": nearest_average(train), "rule of thumb": rule_of_thumb(train)}
    judge, name = (test, "test set") if PEEK else (val, "validation data")
    for t, f in tools.items():
        print(f"   {t:16s} right on {accuracy(f, judge):.0%} of the {name}")
    best = max(tools, key=lambda t: accuracy(tools[t], judge))
    print(f"   chosen: {best}. Now unlock the test set, once: right on {accuracy(tools[best], test):.0%}")
    if PEEK:
        print("   (you chose on the test set, so this score is no longer a fair surprise)")

    print("\n2. Hours next week? (a number -> regression)")
    slope, start = straight_line(train + val)
    miss = sum(abs(r["hours_next_week"] - (slope * r["hours_week"] + start)) for r in test) / len(test)
    print(f"   line: next week = {slope:.2f} x this week + {start:.1f} hours")
    print(f"   average miss on the test set: {miss:.1f} hours")

    print(f"\n3. Who has the same taste? (no answers -> clustering, K = {K})")
    points = [(r["jazz"], r["workout"], r["kids"]) for r in rows]
    groups, centres = k_means(points, K)
    for i, (g, c) in enumerate(zip(groups, centres), 1):
        print(f"   group {i}: {len(g):2d} listeners, on average {c[0]:.0%} jazz, {c[1]:.0%} workout, {c[2]:.0%} kids' songs")
    print("   The machine only says who goes together. Naming the groups is your job.")


if __name__ == "__main__":
    main()

# Experiments
# 1. Set K = 4. Clustering still finds groups, but now it has to split one of them. Which one, and is the split useful?
# 2. Change SEED to a few other numbers. The chosen tool and the scores move a little: small data sets are noisy.
# 3. Set PEEK = True. You now choose on the test set. Why is the "test" score afterwards not a fair surprise any more?
