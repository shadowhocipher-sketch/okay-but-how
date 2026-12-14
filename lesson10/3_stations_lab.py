"""Place the Stations: K-means in plain Python.
Practice for lesson 10 of "Okay, But How?". Run it with:  python 3_stations_lab.py
Python 3.8 or newer, no packages needed. All breakdowns in breakdowns.csv are made up."""
import csv
import math
import random
from pathlib import Path


def load(name="breakdowns.csv"):
    with open(Path(__file__).with_name(name), newline="") as f:
        return [(float(r["east_km"]), float(r["north_km"])) for r in csv.DictReader(f)]


def dist2(p, c):                      # squared distance, in square kilometers
    return (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2


def assign(points, centers):
    """Move 1: every dot joins its nearest center (the number of that center)."""
    return [min(range(len(centers)), key=lambda k: dist2(p, centers[k])) for p in points]


def move(points, groups, centers):
    """Move 2: every center goes to the average of its dots. A center with no dots stays put."""
    new = []
    for k, c in enumerate(centers):
        mine = [p for p, g in zip(points, groups) if g == k]
        new.append((sum(p[0] for p in mine) / len(mine), sum(p[1] for p in mine) / len(mine)) if mine else c)
    return new


def spread(points, groups, centers):
    """Each dot's distance to its center, squared, all added up. Smaller = tighter groups."""
    return sum(dist2(p, centers[g]) for p, g in zip(points, groups))


def kmeans(points, centers, show=False):
    groups = None
    for rnd in range(1, 101):
        new = assign(points, centers)
        if new == groups:                                   # nothing changed: done
            if show:
                print(f"  round {rnd}: assign changes nothing, so we stop")
            break
        switched = len(points) if groups is None else sum(a != b for a, b in zip(new, groups))
        groups, old = new, centers
        centers = move(points, groups, centers)
        if show:
            far = max(math.dist(a, b) for a, b in zip(old, centers))
            print(f"  round {rnd}: {switched:2d} dots joined a new center, centers moved up to {far:.1f} km,"
                  f" spread {spread(points, groups, centers):.1f}")
    return groups, centers, spread(points, groups, centers)


def random_start(points, k, rng):
    return [points[i] for i in rng.sample(range(len(points)), k)]


def best_of(points, k, starts, rng):
    runs = [kmeans(points, random_start(points, k, rng)) for _ in range(starts)]
    return min(runs, key=lambda r: r[2]), [r[2] for r in runs]


P = load()
show = lambda cs: ", ".join(f"({c[0]:.1f}, {c[1]:.1f})" for c in cs)

print("1. The start from the video: breakdowns 7, 2 and 11 in the file")
groups, centers, s = kmeans(P, [P[6], P[1], P[10]], show=True)
print(f"  stations at {show(centers)}\n")

print("2. The same city from ten random starts (K = 3)")
rng = random.Random(27)
(groups, centers, s), all_s = best_of(P, 3, 10, rng)
print("  spreads:", " ".join(f"{x:.0f}" for x in all_s))
print(f"  keep the smallest: {s:.1f}, stations at {show(centers)}\n")

print("3. How many stations? The best of ten starts for each K")
for k in range(1, 7):
    (_, _, s), _ = best_of(P, k, 10, rng)
    print(f"  K = {k}: spread {s:6.1f}  " + "#" * round(s / 8))
print("  Where do the bars stop dropping fast? That bend is the elbow.\n")

print("4. One extreme dot: a breakdown out at the airport, at (11.6, 0.6)")
_, before, _ = kmeans(P, [P[6], P[1], P[10]])
_, after, _ = kmeans(P + [(11.6, 0.6)], [P[6], P[1], P[10]])
moved = max(math.dist(a, b) for a, b in zip(before, after))
print(f"  without it: {show(before)}\n  with it:    {show(after)}\n  one station moved {moved:.1f} km toward the airport")

# Try this:
#  - change random.Random(27) to another number: do some of the ten runs get stuck?
#  - in part 4, use a different start, or K = 4: does the airport get a station of its own?
#  - multiply every east_km by 1000 (meters!) before running: what happens to the groups?
