"""AdaBoost from scratch on Mia's sixteen made-up plants, in plain Python (no packages to install).

Practice for "Okay, But How?", lesson 13: Boosting, step by step.
Run it next to plants.csv:   python 3_adaboost_by_hand.py
It prints the same numbers as the video: the three rounds, the halves, the vote for one plant,
and what one wrong label in the notebook does after many rounds.
"""
import csv, math
from fractions import Fraction
from pathlib import Path

# ---- the plants: (hours of sun a day, waterings a month), and +1 thrived / -1 died ----
rows = list(csv.DictReader(open(Path(__file__).with_name("plants.csv"), encoding="utf-8")))
X = [(int(r["sun_hours"]), int(r["waterings_per_month"])) for r in rows]
Y = [1 if r["thrived"] == "1" else -1 for r in rows]
N = len(X)

# ---- the members: trees with one question. (feature, t, p): "more than t?" yes -> p, no -> -p ----
FEATURES = ["hours of sun a day", "waterings a month"]
QUESTIONS = [(f, t, p) for f in (0, 1) for t in range(12) for p in (1, -1)]

def answer(q, x):
    f, t, p = q
    return p if x[f] > t else -p

def describe(q):
    f, t, p = q
    return f"more than {t} {FEATURES[f]}? yes -> {'thrives' if p == 1 else 'dies'}"

def missed(q, labels):
    return [i for i in range(N) if answer(q, X[i]) != labels[i]]

def weighted_error(q, w, labels):
    return sum((w[i] for i in missed(q, labels)), 0 * w[0])     # the total weight of the plants it gets wrong

def best_question(w, labels):
    return min(QUESTIONS, key=lambda q: (weighted_error(q, w, labels), q))

def say(e):
    return 0.5 * math.log((1 - e) / e)    # smaller error, bigger say; e = 1/2 (a coin flip) gives 0

def show(fr):
    return f"{fr.numerator}/{fr.denominator} = {100 * fr.numerator / fr.denominator:.1f}%"

# ---- three rounds with exact fractions ----
print("THREE ROUNDS, EXACT\n")
w = [Fraction(1, N)] * N
team = []
for k in range(1, 4):
    q = best_question(w, Y)
    miss = missed(q, Y)
    e = weighted_error(q, w, Y)
    a = say(float(e))
    print(f"Round {k}: {describe(q)}")
    print(f"  gets {N - len(miss)} of {N} right; misses plants {[i + 1 for i in miss]}")
    print(f"  weighted error = {show(e)}   say = {a:.4f} (about {a:.1f})")
    # missed plants x e^say, the others x e^-say, then scale back up to 1.
    # Written with fractions, that is the same as: missed w / (2e), others w / (2(1 - e)).
    print(f"  missed x {math.exp(a):.3f}, others x {math.exp(-a):.3f}; the bar then adds up to {2 * math.sqrt(float(e) * (1 - float(e))):.4f}, so scale back to 1")
    w = [wi / (2 * e) if i in miss else wi / (2 * (1 - e)) for i, wi in enumerate(w)]
    held = sum(w[i] for i in miss)
    assert held == Fraction(1, 2)
    print(f"  after: the plants it missed hold {held} of the weight; their weights: {sorted(set(str(w[i]) for i in miss))}")
    print(f"  on the new weights, this same question has error {weighted_error(q, w, Y)}: a coin flip, no say\n")
    team.append((q, a))

def vote(x, members):
    return sum(a * answer(q, x) for q, a in members)

# ---- the vote for one plant: 8 hours of sun, watered 6 times a month, it thrived ----
print("THE VOTE FOR PLANT 1 (8 hours of sun, watered 6 times a month, thrived)")
thrives = dies = 0.0
for k, (q, a) in enumerate(team, 1):
    v = answer(q, X[0])
    print(f"  member {k}: {describe(q):45s} votes {'thrives' if v > 0 else 'dies':7s} with a say of {a:.2f}")
    thrives += a if v > 0 else 0
    dies += a if v < 0 else 0
print(f"  thrives {thrives:.2f} against dies {dies:.2f}: {'thrives' if thrives > dies else 'dies'} wins\n")

right = sum((vote(x, team) > 0) == (y > 0) for x, y in zip(X, Y))
best_alone = max(N - len(missed(q, Y)) for q in QUESTIONS)
print(f"The team of three gets {right} of {N} right. The best single question gets {best_alone}.\n")

# ---- one wrong label in the notebook, many rounds (floating point: exact fractions grow too long) ----
NEW = [(s, m) for s in range(13) for m in range(13)]                      # one new plant at every spot of the chart
NEW_Y = [1 if (s > 3 and m <= 7) or s > 9 else -1 for s, m in NEW]        # labelled with the same made-up pattern

def many_rounds(labels, rounds):
    w = [1.0 / N] * N
    members, out = [], []
    for k in range(1, rounds + 1):
        q = best_question(w, labels)
        e = weighted_error(q, w, labels)
        a = say(e)
        members.append((q, a))
        w = [wi * math.exp(-a * labels[i] * answer(q, X[i])) for i, wi in enumerate(w)]
        total = sum(w)
        w = [v / total for v in w]
        wrong_16 = sum((vote(x, members) > 0) != (y > 0) for x, y in zip(X, labels))
        wrong_new = sum((vote(x, members) > 0) != (y > 0) for x, y in zip(NEW, NEW_Y))
        out.append((k, wrong_16, wrong_new, w))
    return out

notebook = list(Y)
notebook[4] = -1                                                          # plant 5 thrived, the notebook says died
print("ONE WRONG LABEL: plant 5 thrived (8 hours of sun, watered 4 times a month), the notebook says died")
print(" round   wrong on the 16 (by the notebook)   wrong on 169 new plants   plant 5's share of the weight")
for k, w16, wn, w in many_rounds(notebook, 12):
    mark = "   <- in the video" if k in (3, 5, 11) else ""
    print(f"  {k:3d}   {w16:2d} of 16{'':26s}{wn:3d} = {100 * wn / len(NEW):4.1f}%{'':13s}{w[4]:.3f}{mark}")
print("\nThe team ends up agreeing with the wrong label, and more new plants come out wrong.")
print("That's why the number of rounds is chosen on validation data.")
