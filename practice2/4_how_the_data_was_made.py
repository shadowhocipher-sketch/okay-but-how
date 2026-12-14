"""How the made-up Cloudberry Air table was made. Not needed for the lesson: just for the curious.

Practice pack for "Okay, But How?" with Sam & Mia, practice lesson 2.
Everything here is invented. Each member is drawn at random from one of five hidden kinds of
traveler, with plenty of noise, and six extreme members are added who fly every few days.
The seed is fixed, so the table comes out the same every time.

Run it from this folder (needs numpy):
    python 4_how_the_data_was_made.py
It writes remade_members.csv (the same rows as cloudberry_members.csv, so you can check)
and remade_members_kinds.txt: the hidden kind of every row, in the same order.
K-means never sees the kinds. Compare them with the groups if you like (worksheet, bonus exercise).
"""
import os, csv
from datetime import date, timedelta
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # write next to this script
SEED = 1                         # the seed used for cloudberry_members.csv
TODAY = date(2026, 12, 1)        # the day the table was "taken"
rng = np.random.default_rng(SEED)


def clip(a, lo, hi=None):
    """Keep numbers at or above lo (and at or below hi, if given)."""
    return np.clip(a, lo, hi if hi is not None else np.inf)


# The hidden kinds and their share of the 4,000 ordinary members. The names are the
# generator's own; K-means is never told them.
KINDS = {
    "frequent": 0.12,   # fly very often, short and medium trips, almost full fare
    "bargain":  0.26,   # fly fairly often, short trips, big discounts
    "far_home": 0.18,   # two to six long trips (often a return trip home), small discounts
    "lapsing":  0.24,   # long-time members whose last flight was a year or more ago
    "new":      0.20,   # joined less than a year ago, a few trips so far
}
N = 4000


def draw(kind, n):
    """Draw n members of one kind: years as a member, months since the last flight,
    flights and km in the last two years, usual discount in percent."""
    if kind == "frequent":
        years = rng.uniform(3, 15, n)
        months = clip(rng.exponential(0.6, n), 0.03, 3)
        flights = np.round(clip(rng.normal(46, 11, n), 22))
        km_per_flight = clip(rng.normal(1300, 350, n), 400)
        disc = clip(rng.normal(6, 4, n), 0, 30)
    elif kind == "bargain":
        years = rng.uniform(1, 9, n)
        months = rng.uniform(0.2, 5, n)
        flights = np.round(clip(rng.normal(14, 4, n), 5))
        km_per_flight = clip(rng.normal(800, 220, n), 250)
        disc = clip(rng.normal(44, 8, n), 20, 75)
    elif kind == "far_home":
        years = rng.uniform(2, 14, n)
        months = clip(rng.normal(6, 2.5, n), 1, 13)
        flights = 2 * np.round(clip(rng.normal(2.2, 0.8, n), 1))    # there and back again
        km_per_flight = clip(rng.normal(8200, 1800, n), 4500)
        disc = clip(rng.normal(14, 6, n), 0, 40)
    elif kind == "lapsing":
        years = rng.uniform(4, 16, n)
        months = clip(rng.normal(17, 3, n), 11, 23.5)
        flights = np.round(clip(rng.normal(3, 1.5, n), 1))
        km_per_flight = clip(rng.normal(1300, 500, n), 300)
        disc = clip(rng.normal(24, 9, n), 0, 60)
    else:  # "new"
        years = rng.uniform(0.05, 1, n)
        months = np.minimum(rng.uniform(0, 3, n), years * 12 * 0.9)  # last flight after joining
        flights = np.round(clip(rng.normal(3, 1.5, n), 1))
        km_per_flight = clip(rng.normal(1300, 500, n), 300)
        disc = clip(rng.normal(28, 10, n), 0, 60)
    km = np.round(flights * km_per_flight)
    return years, months, flights, km, np.round(disc)


rows = []
for kind, share in KINDS.items():
    n = int(round(N * share))
    y, m, f, k, d = draw(kind, n)
    for i in range(n):
        rows.append([kind, y[i], m[i], f[i], k[i], d[i]])

# Six extreme members: a flight every few days, huge distances, full fare.
for i in range(6):
    rows.append(["extreme", rng.uniform(8, 20), rng.uniform(0.03, 0.5), float(rng.integers(150, 260)),
                 float(round(rng.uniform(380000, 720000), -2)), float(rng.integers(0, 4))])

# Shuffle, then turn years and months back into dates, and add two columns that are pure
# noise (they do not depend on the kind): home region and age.
rows = [rows[i] for i in rng.permutation(len(rows))]
REGIONS = ["Europe", "Asia", "North America", "South America", "Africa", "Oceania", "Middle East"]
REGION_SHARE = [0.28, 0.30, 0.16, 0.07, 0.07, 0.05, 0.07]
table, kinds = [], []
for j, (kind, y, mo, f, k, d) in enumerate(rows):
    joined = TODAY - timedelta(days=int(round(y * 365)))
    last = max(TODAY - timedelta(days=int(round(mo * 30.4))), joined)
    age = int(clip(rng.normal(44, 13), 19, 85))
    region = rng.choice(REGIONS, p=REGION_SHARE)
    table.append({"member_id": 100001 + j, "joined": joined.isoformat(), "home_region": region, "age": age,
                  "last_flight": last.isoformat(), "flights": int(f), "km": int(k), "discount": int(d)})
    kinds.append(kind)

with open("remade_members.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
with open("remade_members_kinds.txt", "w") as fh:
    fh.write("\n".join(kinds))
print(len(table), "members written to remade_members.csv")
