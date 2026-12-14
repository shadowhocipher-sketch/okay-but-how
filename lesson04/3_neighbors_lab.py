"""Neighbors lab: the idea of lesson 4 in about 70 lines of Python. Optional, no packages needed.

Run it in this folder:   python 3_neighbors_lab.py
Then try the three experiments at the bottom.
All scene counts and the ten set-aside movies are made up.
"""
import csv
import math

NEW_MOVIE = (24, 16)        # <- experiment 1: funny scenes, fights of the new movie (24, 16 is Rush Hour)
TIE_RULE = "nearest"        # <- experiment 2: "nearest" or "smaller_k"
FIGHT_SCALE = 1             # <- experiment 3: count fights in bigger numbers, e.g. 100

# Read the movies: twelve on the map, ten set aside for the tryout
with open("movies.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
def point(r):
    return (float(r["funny_scenes"]), float(r["fights"]) * FIGHT_SCALE)
MAP = [(r["title"], point(r), r["genre"]) for r in rows if r["set"] == "map"]
TRYOUT = [(r["title"], point(r), r["genre"]) for r in rows if r["set"] == "tryout"]
print(f"{len(MAP)} movies on the map, {len(TRYOUT)} set aside for the tryout")


def distance(a, b):
    """The straight line between two dots on the map."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def predict(new, k, tie_rule=TIE_RULE):
    # Steps 1 and 2: measure the distance to every movie, then sort, closest first
    ranked = sorted(MAP, key=lambda m: (distance(new, m[1]), m[0]))
    # Step 3: keep the top K
    top = ranked[:k]
    # Steps 4 and 5: count the genres; the most votes wins
    votes = {}
    for title, p, genre in top:
        votes[genre] = votes.get(genre, 0) + 1
    most = max(votes.values())
    tied = [g for g in votes if votes[g] == most]
    if len(tied) == 1:
        return tied[0], top
    if tie_rule == "smaller_k" and k > 1:
        return predict(new, k - 1, tie_rule)[0], top       # ask one neighbor fewer
    for title, p, genre in top:                             # the closest movie among the tied genres decides
        if genre in tied:
            return genre, top


# 1. One new movie, every K
new = (NEW_MOVIE[0], NEW_MOVIE[1] * FIGHT_SCALE)
print(f"\nNew movie at {NEW_MOVIE}. Its five closest movies:")
for title, p, genre in predict(new, 5)[1]:
    print(f"  {title:<14} {genre:<8} distance {distance(new, p):6.1f}")
print("\nWhat the vote says for each K:")
for k in range(1, len(MAP) + 1):
    print(f"  K = {k:>2}: {predict(new, k)[0]}")

# 2. The tryout: score every K on the set-aside movies
print("\nTryout on the ten set-aside movies:")
scores = {}
for k in range(1, len(MAP) + 1):
    scores[k] = sum(predict(p, k)[0] == genre for title, p, genre in TRYOUT)
    print(f"  K = {k:>2}: {scores[k]:>2} of 10  " + "#" * scores[k])
best = max(scores, key=lambda k: (scores[k], -k))
print(f"Best K: {best}, with {scores[best]} of 10. (The test set would stay locked until the very end.)")

# Experiments
# 1. Change NEW_MOVIE to (16, 11), Mr. and Mrs. Smith. Look at K = 3: one vote for each genre.
#    Which movie breaks the tie?
# 2. Set TIE_RULE = "smaller_k". Does the answer for (16, 11) with K = 3 change? Does the best K change?
# 3. Set FIGHT_SCALE = 100, as if fights were counted in hundredths. Now funny scenes hardly
#    matter, because the fight numbers are so much bigger. Watch the five closest movies and the
#    tryout scores change. That's the topic of lesson 5: measuring distance and feature scaling.
