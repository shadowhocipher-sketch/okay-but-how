"""How the made-up match data was made (Practice 3 of "Okay, But How?"). Not needed for anything else.

Everything here is made up from scratch: no real game, no real players, no real match data.
A battle-royale video game: a hundred players drop onto an island, and the last one still in the game wins.
For each player we write down what they did in one match, and where they finished:
    finish = 0 for the first player out, 1 for the winner (the 100 players of a match are spread evenly in between).

Each player gets a hidden skill and a hidden bit of luck; together they decide the finishing order.
Everything else (distance, items, healing, knockouts, minutes) is drawn from that, with plenty of noise.
The forest never sees skill or luck: that is the point of a made-up table.

Usage:  python 4_make_matches.py            -> rewrites matches.csv (seed 1: exactly the file in this pack)
        python 4_make_matches.py 7 new.csv  -> new matches with seed 7, written to new.csv
Only numpy is needed (pandas and scikit-learn install it anyway). Same seed, same file.
"""
import os
import sys
import numpy as np

N_MATCHES, N_PLAYERS, N_ODD = 60, 100, 18
COLUMNS = "match,walked_km,driven_km,items_found,healing_used,knockouts,minutes_survived,finish"


def make(seed, speed=(0.04, 0.20)):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(1, N_MATCHES + 1):
        length = rng.uniform(28, 32)                         # minutes until the last opponent is out
        skill = rng.normal(0, 1, N_PLAYERS)                  # hidden: how good each player is
        luck = rng.normal(0, 1, N_PLAYERS)                   # hidden: landing spot, who they meet ...
        place = np.argsort(np.argsort(skill + luck))         # 0 = first out ... 99 = winner
        out_at = np.sort(((np.arange(N_PLAYERS - 1) + rng.uniform(0, 1, N_PLAYERS - 1)) / (N_PLAYERS - 1)) ** 1.7)
        out_at = out_at / out_at[-1] * length                # many players are out in the first minutes
        for i in range(N_PLAYERS):
            r = place[i]
            minutes = out_at[min(r, N_PLAYERS - 2)] + 0.3    # the winner lasts as long as the last one out
            finish = r / (N_PLAYERS - 1)
            ground = minutes * rng.uniform(*speed) * rng.lognormal(0, 0.25)   # ground covered grows with time
            if minutes < 0.45 and rng.random() < 0.3:
                ground = 0.0                                 # out the moment they landed
            share = rng.uniform(0.3, 0.8) if rng.random() < 0.4 else 0.0     # some of it in a vehicle
            driven, walked = ground * share, ground * (1 - share)
            items = rng.poisson(2 + 6 * (1 - np.exp(-minutes / 6)) + 0.8 * max(skill[i], 0))
            healing = rng.poisson(0.2 * minutes * (1 + 0.25 * max(skill[i], 0)))
            knockouts = rng.poisson(np.exp(0.55 * skill[i] - 1.0) * minutes / 9)
            rows.append([m, walked, driven, items, healing, knockouts, minutes, finish])
    data = np.array(rows, dtype=float)
    # a few impossible rows: never moved at all, yet several opponents out (in real data: cheats or glitches)
    first = np.where((data[:, 0] == 1) & (data[:, 7] > 0.85))[0][0]
    data[[2, first]] = data[[first, 2]]                      # one of them sits in the first five rows
    cand = np.setdiff1d(np.where(data[:, 7] > 0.7)[0], [2])
    odd = np.concatenate([[2], rng.choice(cand, N_ODD - 1, replace=False)])
    data[odd, 1] = 0
    data[odd, 2] = 0
    data[odd, 5] = rng.integers(4, 10, N_ODD)
    return data


def lines(data):
    yield COLUMNS
    for m, w, dr, it, h, k, mi, fi in data:
        yield f"{int(m)},{w:.2f},{dr:.2f},{int(it)},{int(h)},{int(k)},{mi:.1f},{fi:.2f}"


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out = sys.argv[2] if len(sys.argv) > 2 else "matches.csv"
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # write next to this script
    data = make(seed)
    with open(out, "w", newline="") as f:
        f.write("\n".join(lines(data)) + "\n")
    print("wrote", out, len(data), "rows")
