"""Spam lab: the idea of lesson 1 in about 60 lines of Python. Optional, no packages needed.

Run it in this folder:   python 3_spam_lab.py
Then do the three experiments at the bottom.
"""
import csv
import math
import re
from collections import Counter

MY_RULES = ["4u", "free"]          # <- experiment 1: your own rules

with open("messages.csv", encoding="utf-8") as f:
    mail = [dict(day=int(r["day"]), hour=int(r["hour"]), spam=int(r["spam"]), text=r["text"]) for r in csv.DictReader(f)]


def clues(m):
    """Turn one message into a set of clues. These are the features."""
    found = set(re.findall(r"[a-z0-9][a-z0-9-]*", m["text"].lower()))
    if m["hour"] < 6:              # <- experiment 2: delete these two lines
        found.add("sent before 6 am")
    return found


def rules(m):
    return any(r in m["text"].lower() for r in MY_RULES)


def train(examples):
    """Training = counting how often each clue shows up in spam and in normal mail."""
    count = {1: Counter(), 0: Counter()}
    total = Counter(m["spam"] for m in examples)
    for m in examples:
        count[m["spam"]].update(clues(m))
    return {c: math.log((count[1][c] + 0.5) / (total[1] + 1)) - math.log((count[0][c] + 0.5) / (total[0] + 1))
            for c in set(count[1]) | set(count[0])}          # this table of weights is the model


def predict(model, m):
    return sum(model.get(c, 0) for c in clues(m)) > 0


def right(judge, day):
    return sum(judge(m) == bool(m["spam"]) for m in mail if m["day"] == day)


print("day   my rules   trained filter   (out of 16)")
for day in (2, 3, 4):
    model = train([m for m in mail if m["day"] < day])        # it only studies the past
    print(f"{day:>3}   {right(rules, day):>8}   {right(lambda m: predict(model, m), day):>14}")

print("\nStrongest signs of spam after day 3:")
seen = Counter(c for m in mail if m["day"] < 4 for c in clues(m))      # skip clues that appeared only a few times
for clue, weight in sorted(((c, w) for c, w in model.items() if seen[c] > 3), key=lambda x: -x[1])[:8]:
    print(f"  {clue:<18} {weight:5.2f}")

# Experiments
# 1. Change MY_RULES. Can you beat the filter on all three days without touching the rules in between?
# 2. Remove the hour clue. What changes, and on which day?
# 3. Train on day 1 only, then test on day 4. Why does the score change?
