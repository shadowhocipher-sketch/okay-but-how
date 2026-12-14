"""House lab: the idea of lesson 2 in about 80 lines of Python. Optional, no packages needed.

Run it in this folder:   python 3_house_lab.py
Then try the three experiments at the bottom.
"""
import csv
import random

SEED = 2                   # <- experiment 1: decides which houses go into the locked test set
SQFT_PER_M2 = 10.764
SOLD_IN = 2026

# 1. Get data
with open("houses.csv", encoding="utf-8") as f:
    raw = list(csv.DictReader(f))
print(f"Read {len(raw)} rows from houses.csv")

# 2. Preprocess: no copies, one unit, nothing missing
houses, seen = [], set()
for r in raw:
    row = tuple(r.values())
    if row in seen:                              # the same sale, written down twice
        print(f"  deleted a copy of {r['address']}")
        continue
    seen.add(row)
    size = float(r["size"])
    if r["unit"] == "m2":                        # <- experiment 2: put # in front of this line and the next
        size = round(size * SQFT_PER_M2)
    if r["bedrooms"] == "":                      # missing value: drop the house (or fill in a sensible guess)
        print(f"  dropped {r['address']}: bedrooms missing")
        continue
    # 3. Feature engineering: leave out the door colour, turn the year built into an age
    houses.append({"address": r["address"], "size": size, "bedrooms": int(r["bedrooms"]),
                   "age": SOLD_IN - int(r["year_built"]), "price": int(r["price"])})
print(f"{len(houses)} clean houses\n")

# Split BEFORE training. The test houses stay locked until the very end.
random.Random(SEED).shuffle(houses)
cut = round(len(houses) * 0.75)
train, test = houses[:cut], houses[cut:]


# 4. Train two models
def fit_line(rows):
    """Least squares: the line whose misses, squared and added up, are as small as possible."""
    n = len(rows)
    mean_size = sum(h["size"] for h in rows) / n
    mean_price = sum(h["price"] for h in rows) / n
    slope = (sum((h["size"] - mean_size) * (h["price"] - mean_price) for h in rows)
             / sum((h["size"] - mean_size) ** 2 for h in rows))
    return slope, mean_price - slope * mean_size


per_sqft, start = fit_line(train)                # <- experiment 3: fit_line(train + test)


def line(h):
    return per_sqft * h["size"] + start          # the model: so many dollars per sq ft, plus a start


memory = {h["address"]: h["price"] for h in train}
average = sum(h["price"] for h in train) / len(train)


def memorizer(h):
    """Knows every training house by heart. For any other house it guesses the average price."""
    return memory.get(h["address"], average)


# 5. Evaluate: the average miss in dollars, on the studied houses and on the locked ones
def miss(model, rows):
    return sum(abs(model(h) - h["price"]) for h in rows) / len(rows)


def money(v):
    return f"${v:,.0f}"


print(f"Training set: {len(train)} houses. Test set: {len(test)} houses, unlocked only now:")
print("  " + ", ".join(h["address"] for h in test))
print(f"\nBest line: {money(per_sqft)} per sq ft plus {money(start)}\n")
print(f"{'model':<12}{'training miss':>15}{'test miss':>12}")
for name, model in [("line", line), ("memorizer", memorizer)]:
    print(f"{name:<12}{money(miss(model, train)):>15}{money(miss(model, test)):>12}")

# Experiments
# 1. Change SEED to 3, 4, 5 ... Which houses land in the test set? How much do the misses move?
#    With only 15 houses, luck matters. That is one reason real projects use far more data.
# 2. Skip the unit fix (see experiment 2 above). What happens to the line and to both misses?
# 3. Cheat: train the line on train + test, then measure it on the test again.
#    The test miss usually looks better. Why can't you trust that number?
