"""Neighbors lab: the idea of lesson 5 in about 90 lines of Python. Optional, no packages needed.

Run it in this folder:   python 3_neighbors_lab.py
Then try the four experiments at the bottom.
"""
import csv
import math

SCALING = "none"      # <- experiment 1: "none", "minmax" or "standard"
DISTANCE = "straight" # <- experiment 2: "straight" or "city"
K = 3                 # <- experiment 2: how many neighbors vote
ADD_VICTOR = False    # <- experiment 3: one customer earning $1,000,000
PEEK = False          # <- experiment 4: the wrong way, scaling numbers from training AND test customers

# 1. Read the customers (all invented). Income is in plain dollars, the way a computer would get it.
with open("customers.csv", encoding="utf-8") as f:
    rows = [dict(r, age=float(r["age"]), income=float(r["income"])) for r in csv.DictReader(f)]
train = [r for r in rows if r["set"] == "train"]
test = [r for r in rows if r["set"] == "test"]
anna = next(r for r in rows if r["set"] == "new")
if ADD_VICTOR:
    train.append({"name": "Victor", "age": 44.0, "income": 1_000_000.0, "holiday": "City break", "set": "train"})
print(f"{len(train)} training customers, {len(test)} test customers, and Anna (new).")


# 2. The scaling numbers: youngest, oldest, average and typical spread of each feature.
def ruler(values):
    avg = sum(values) / len(values)
    spread = math.sqrt(sum((v - avg) ** 2 for v in values) / len(values))   # the standard deviation
    return {"low": min(values), "high": max(values), "avg": avg, "spread": spread}


source = train + test if PEEK else train          # the right way: training customers only
R = {feat: ruler([r[feat] for r in source]) for feat in ("age", "income")}
for feat, s in R.items():
    print(f"  {feat:6}  lowest {s['low']:>9,.0f}  highest {s['high']:>9,.0f}  average {s['avg']:>9,.1f}  typical spread {s['spread']:>9,.1f}")


def scale(person):
    out = []
    for feat in ("age", "income"):
        v, s = person[feat], R[feat]
        if SCALING == "minmax":
            v = (v - s["low"]) / (s["high"] - s["low"])     # lowest -> 0, highest -> 1
        elif SCALING == "standard":
            v = (v - s["avg"]) / s["spread"]                # how many typical spreads from the average
        out.append(v)
    return out


# 3. Distance: straight line (across, up, then the shortcut) or city block (across plus up)
def distance(p, q):
    across, up = abs(p[0] - q[0]), abs(p[1] - q[1])
    return math.hypot(across, up) if DISTANCE == "straight" else across + up


# 4. K nearest neighbors vote (lesson 4)
def suggest(person):
    me = scale(person)
    ranked = sorted(train, key=lambda c: distance(me, scale(c)))
    near = ranked[:K]
    votes = {}
    for c in near:
        votes[c["holiday"]] = votes.get(c["holiday"], 0) + 1
    order = [c["holiday"] for c in near]
    winner = max(votes, key=lambda h: (votes[h], -order.index(h)))   # a tie goes to the holiday of the nearer neighbor
    tie = sum(1 for h in votes if votes[h] == votes[winner]) > 1
    return near, winner, f"{votes[winner]} of {K} votes" + (", a tie: the nearer neighbor decides" if tie else ""), me


print(f"\nScaling: {SCALING}   distance: {DISTANCE}   K = {K}")
for person in [anna] + test:
    near, winner, how, me = suggest(person)
    shown = ", ".join(f"{v:.2f}" if SCALING != "none" else f"{v:,.0f}" for v in me)
    print(f"\n{person['name']} ({person['age']:.0f}, ${person['income']:,.0f}) scaled to ({shown})")
    for c in near:
        print(f"   {c['name']:8} {c['age']:>4.0f}  ${c['income']:>9,.0f}  {c['holiday']:10}  distance {distance(me, scale(c)):,.3f}")
    print(f"   -> suggestion: {winner} ({how})")

# Experiments
# 1. Set SCALING = "minmax", then "standard". Who are Anna's neighbors now? Why did Ben and Rosa disappear?
# 2. With scaling on, set DISTANCE = "city" and K = 5. Does Anna's suggestion change?
# 3. Set ADD_VICTOR = True with SCALING = "minmax". Look at the income ruler: who drops out of Anna's top 3?
# 4. Set PEEK = True. Which scaling numbers change? Even if the answers stay the same, why is this a peek?
