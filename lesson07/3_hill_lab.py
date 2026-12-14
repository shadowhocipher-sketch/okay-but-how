"""Hill lab: the walk downhill from lesson 7, in about 70 lines of Python. Optional.

Needs numpy and scikit-learn.   Run it in this folder:   python 3_hill_lab.py
Then try the three experiments at the bottom.

The data is the made-up lemonade stand from the activity: 12 days, hours of sunshine
and cups sold. As in the activity, every line starts at zero cups, so the only thing to
find is the slope: how many more cups for every extra hour of sunshine.
"""
import numpy as np
from sklearn.linear_model import LinearRegression

STEP_SIZE = 3      # <- experiment 1: try 0.5, 16, 22. Same dial as the activity.
STEPS = 30
BATCH = 12         # <- experiment 2: days looked at before each step. 12 = all of them (batch), 1 = one random day
SEED = 7           # which random days get picked when BATCH is smaller than 12

data = np.genfromtxt("lemonade.csv", delimiter=",", skip_header=1)
x, y = data[:, 1], data[:, 2]
print(f"Read {len(x)} days from lemonade.csv\n")


def cost(m, xs=x, ys=y):
    """The average of the squared gaps between the dots and the line cups = m * hours."""
    return np.mean((m * xs - ys) ** 2)


def slope_of_ground(m, xs=x, ys=y):
    """How steep the hill is under your feet: positive means the ground rises to the right."""
    return 2 * np.mean(xs * (m * xs - ys))


# The formula way: least squares jumps straight to the bottom of the hill.
best = np.sum(x * y) / np.sum(x * x)
check = LinearRegression(fit_intercept=False).fit(x.reshape(-1, 1), y).coef_[0]
print(f"Least squares: best slope {best:.2f} cups per sunny hour, lowest cost {cost(best):.1f}")
print(f"scikit-learn agrees:     {check:.2f}\n")

# The walking way: gradient descent, starting from the flat line (slope 0).
steep = 2 * np.mean(x * x)                 # scales the dial so its numbers match the activity
learning_rate = 0.1 * STEP_SIZE / steep
rng = np.random.default_rng(SEED)
m = 0.0
print(f"Walking with step size {STEP_SIZE}, looking at {BATCH} day(s) before each step")
print(" step   slope    cost")
print(f"{0:5d} {m:7.2f} {cost(m):8.1f}")
for step in range(1, STEPS + 1):
    days = rng.choice(len(x), size=BATCH, replace=False)   # with BATCH = 12 this is every day
    m = m - learning_rate * slope_of_ground(m, x[days], y[days])
    if step <= 10 or step % 5 == 0:
        print(f"{step:5d} {m:7.2f} {cost(m):8.1f}")
    if abs(m - best) > 9:                      # the same edge of the map as in the activity
        print("The walker jumped out of the valley. The step size is far too big.")
        break

print(f"\nAfter the walk: slope {m:.2f}. The formula said {best:.2f}.")
if abs(m - best) <= 0.2:
    print("At the bottom: the walk found the same line as the formula.")
elif abs(m - best) > 9:
    pass
elif BATCH < len(x) and abs(m - best) < 1:
    print("Near the bottom, but it keeps jumping around it: a few random days at a time are a noisy guide.")
elif cost(m) < cost(0):
    print("Still on the way down. More steps, or a bigger step size, would help.")

# Experiments
# 1. Set STEP_SIZE to 0.5, then 16, then 22. Which one crawls, which one zigzags but
#    still gets there, and which one climbs out of the valley? Watch the cost column.
# 2. Set BATCH to 1 (one random day per step, stochastic) and then 4 (a mini-batch).
#    With STEP_SIZE 3, does the slope settle on one value, or keep jumping around it?
# 3. With BATCH = 1, change SEED a few times. The walk changes every time, because each
#    step listens to a different random day. Does it still end up near the formula's answer?
