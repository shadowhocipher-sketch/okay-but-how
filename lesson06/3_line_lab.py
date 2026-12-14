"""Line lab: lesson 6 of "Okay, But How?" (linear regression: the model and the cost).

Optional, for the curious. Needs Python 3 and numpy (pip install numpy).
Run it from anywhere:  python 3_line_lab.py

The data is invented: twelve days at a made-up juice stand on a beach in Lisbon,
the same twelve days as in 1_Draw_the_Best_Line.html.
"""
from pathlib import Path
import numpy as np

# ---- 1. Load the days: temperature across, cups sold up ----
data = np.loadtxt(Path(__file__).with_name("juice.csv"), delimiter=",", skiprows=1)
temp, cups = data[:, 0], data[:, 1]
print(f"{len(temp)} days, from {temp.min():.0f} to {temp.max():.0f} degrees")


# ---- 2. A line is two numbers: a starting amount, plus so much for every degree ----
def predict(start, per_degree, t):
    return start + per_degree * t


def cost(start, per_degree, t=temp, y=cups):
    """The cost of a line: the average of the squared gaps."""
    gaps = y - predict(start, per_degree, t)
    return np.mean(gaps ** 2)


# ---- 3. Experiment 1: score three lines ----
lines = {
    "flat line, 149 cups every day": (149, 0),
    "Line A, hits two days exactly": (126, 2),
    "Line B, close to all twelve": (30, 5),
}
print("\nExperiment 1: three lines and their costs")
for name, (s, p) in lines.items():
    hits = int(np.sum(cups == predict(s, p, temp)))
    print(f"  {name:32s} cost {cost(s, p):7,.0f}   hits {hits} days exactly")

# ---- 4. Experiment 2: why not just add the gaps up? ----
gaps = cups - predict(149, 0, temp)
print("\nExperiment 2: the flat line at 149 cups")
print(f"  gaps added up plainly: {gaps.sum():+.0f}   (looks perfect!)")
print(f"  average squared gap:   {np.mean(gaps ** 2):,.0f}   (it is not)")

# ---- 5. Experiment 3: hunt for the cheapest line by trying lots of them ----
starts = np.arange(0, 101, 1)            # starting amounts 0, 1, ..., 100
slopes = np.arange(0, 10.01, 0.1)        # so much per degree: 0.0, 0.1, ..., 10.0
best = min((cost(s, p), s, p) for s in starts for p in slopes)
print("\nExperiment 3: try every line on a grid and keep the cheapest")
print(f"  tried {len(starts) * len(slopes):,} lines")
print(f"  cheapest: starts at {best[1]:.0f} cups, plus {best[2]:.1f} cups per degree, cost {best[0]:,.0f}")
print(f"  typical miss: about {np.sqrt(best[0]):.0f} cups a day")

# The shortcut: numpy can find the best line directly (lesson 7 explains how).
per_degree, start = np.polyfit(temp, cups, 1)
print(f"  numpy's shortcut says: starts at {start:.1f}, plus {per_degree:.2f} per degree")
try:
    from sklearn.linear_model import LinearRegression
    m = LinearRegression().fit(temp.reshape(-1, 1), cups)
    print(f"  scikit-learn says:     starts at {m.intercept_:.1f}, plus {m.coef_[0]:.2f} per degree")
except ImportError:
    pass

# ---- 6. Experiment 4: one stormy day ----
# A storm hits on a warm day: 25 degrees, but only 20 cups sold. Add it and hunt again.
t2, y2 = np.append(temp, 25), np.append(cups, 20)
best2 = min((cost(s, p, t2, y2), s, p) for s in starts for p in slopes)
print("\nExperiment 4: add one stormy day (25 degrees, 20 cups)")
print(f"  cheapest line now: starts at {best2[1]:.0f}, plus {best2[2]:.1f} per degree, cost {best2[0]:,.0f}")
print("  One big miss, squared, pulls the whole line toward it.")

print("\nYour turn: change the numbers in Experiment 1 and find a line that beats Line B.")
