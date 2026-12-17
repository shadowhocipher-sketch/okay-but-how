# %% [markdown]
# # Lesson 7 practice: Training it, least squares and gradient descent
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.
#
# The data is the one from the video: 731 days of the bike share in Washington, D.C. (Bike Sharing Dataset by Hadi Fanaee-T and Joao Gama, UCI Machine Learning Repository, CC BY 4.0).

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

DATA = "bike_day.csv"
if not os.path.exists(DATA):   # in Colab, fetch the copy that sits next to this notebook
    DATA = "https://raw.githubusercontent.com/shadowhocipher-sketch/okay-but-how/main/lesson07/bike_day.csv"
bikes = pd.read_csv(DATA)

# The table stores temperature on a 0 to 1 scale. We turn it back into degrees Celsius
# with -8 + 47 x temp: the conversion that gives the video's numbers.
bikes["temp_c"] = -8 + 47 * bikes["temp"]
bikes["humidity"] = bikes["hum"] * 100          # humidity in percent
bikes["wind"] = bikes["windspeed"] * 67         # the table divided wind speed by 67
y = bikes["cnt"].values                         # rides that day: the number we want to predict
print("Days:", len(bikes))

# %% [markdown]
# ## Task 1: The formula
# Least squares is a formula that jumps straight to the line with the smallest cost. Written with numpy it fits on one line. You do not need to follow the algebra: it takes all the days at once and returns the starting amount and the "so much per degree". The column of ones is what lets it find the starting amount.
#
# Then we ask scikit-learn's `LinearRegression`, which also solves least squares directly, without walking.
#
# **Predict:** will the formula and `LinearRegression` give the same line?

# %%
clues = ["temp_c"]

X = np.column_stack([np.ones(len(bikes)), bikes[clues]])   # a column of ones, then the clues
best = np.linalg.inv(X.T @ X) @ X.T @ y                     # least squares: straight to the best line
print("Formula | starting amount:", round(best[0]), "| so much per step:", np.round(best[1:], 1))

line = LinearRegression().fit(bikes[clues], y)
print("LinearRegression | starting amount:", round(line.intercept_), "| so much per step:", np.round(line.coef_, 1))

lowest_cost = mean_squared_error(y, line.predict(bikes[clues]))
print("Lowest possible cost:", round(lowest_cost / 1e6, 2), "million squared rides")

# %% [markdown]
# **Change it:** give the formula more clues: `clues = ["temp_c", "humidity", "wind"]`, then run it again.
#
# <details><summary>What you should see</summary>
#
# With temperature alone both give the same line: about 2,345 rides to start, plus about 141.3 per degree, with a cost of about 2.27 million. With three clues they still agree: about 141 per degree, about 31 fewer rides per percent of humidity, about 72 fewer per step of wind, and the cost drops to about 2.02 million. With a few clues the formula is instant. With hundreds of thousands it would crawl, and that is when walking pays off.
#
# </details>

# %% [markdown]
# ## Task 2: A tiny hill by hand
# Before the real data, a hill small enough to follow every number. Its height (the cost) is position times position, so the bottom is at 0. The slope under your feet is 2 times the position. Each step: new position = old position minus learning rate times slope. That is gradient descent.
#
# **Predict:** you start at 100 with a learning rate of 0.4. Where are you after one step?

# %%
learning_rate = 0.4        # the size of each step: you choose it
position = 100.0           # start far from the bottom, which is at 0
hill_costs = [position ** 2]

for step in range(1, 11):
    slope = 2 * position                             # how steep the ground is under your feet
    position = position - learning_rate * slope      # step against the slope: downhill
    hill_costs.append(position ** 2)
    print("step", step, "| position:", round(position, 2), "| cost:", round(position ** 2, 2))

plt.plot(hill_costs, marker="o")
plt.xlabel("step")
plt.ylabel("cost")
plt.title("Cost after each step")
plt.show()

# %% [markdown]
# **Change it:** change `learning_rate = 0.4` to `0.1` and run it. Then try `1.1`.
#
# <details><summary>What you should see</summary>
#
# With 0.4 the slope at 100 is 200, so the first step goes to 100 minus 80, which is 20. Then 4, then 0.8, then 0.16: the walker is at the bottom within a few steps and the cost falls to 0. With 0.1 it crawls: 80, 64, 51.2, and after ten steps it is still at about 10.74. With 1.1 every step jumps over the valley and lands higher on the other side: minus 120, then 144, then minus 172.8. After ten steps it is at about 619.17 and the cost grows instead of shrinking. Too big overshoots, too small takes forever.
#
# </details>

# %% [markdown]
# ## Task 3: Walk down the bike hill
# Now the real data. `SGDRegressor` is gradient descent in scikit-learn. It takes one small step for every day, in random order: stochastic gradient descent, from the video. One trip means one pass through all 731 days. `eta0` is its learning rate.
#
# First `StandardScaler` puts temperature on a small scale around zero. Gradient descent needs this, so that one step size suits every clue. We turn the result back into rides per degree at the end.
#
# **Predict:** after 20 trips, will the cost be close to the formula's lowest cost from Task 1?

# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(bikes[["temp_c"]])

step_size = 0.001                                    # the learning rate
walker = SGDRegressor(loss="squared_error", penalty=None, learning_rate="constant",
                      eta0=step_size, random_state=0)
rng = np.random.default_rng(0)
trip_costs = []
for trip in range(1, 21):
    order = rng.permutation(len(bikes))              # a new random order of days for every trip
    walker.partial_fit(X_scaled[order], y[order])    # one small step for each day
    trip_costs.append(mean_squared_error(y, walker.predict(X_scaled)))
    print("trip", trip, "| cost:", round(trip_costs[-1] / 1e6, 2), "million")

per_degree = walker.coef_[0] / scaler.scale_[0]      # back to rides per degree
print("So much for every degree:", round(per_degree, 1), "| the formula said:", round(line.coef_[0], 1))

plt.plot(range(1, 21), trip_costs, marker="o")
plt.xticks(range(2, 21, 2))
plt.xlabel("trip through all the days")
plt.ylabel("cost")
plt.title("The cost after each trip")
plt.show()

# %% [markdown]
# **Change it:** change `step_size = 0.001` to `0.0001` (ten times smaller) and run it. Then try `1.0`.
#
# <details><summary>What you should see</summary>
#
# With 0.001 the cost falls fast over the first few trips, then levels off at about 2.27 million, the formula's lowest cost. The slope comes out within one or two rides of the formula's 141 per degree: the walk found the same line. With 0.0001 the walk is safe but slow: after 20 trips the cost is still above 3 million. With 1.0 the steps are far too big: the cost jumps up and down, mostly to many times the lowest cost, and never settles.
#
# </details>

# %% [markdown]
# ## Task 4: Your turn
# Back to the tiny hill. How big can a step be and still reach the bottom? Change the learning rate and watch the position and the cost.

# %%
my_learning_rate = 0.4     # <-- your turn: try 0.5, 0.9, 1.0 and 1.1

position = 100.0
for step in range(1, 11):
    position = position - my_learning_rate * (2 * position)    # one step against the slope
    print("step", step, "| position:", round(position, 2), "| cost:", round(position ** 2, 2))

# %% [markdown]
# <details><summary>One solution</summary>
#
# With 0.5 one step lands exactly on the bottom: 100 minus 0.5 times 200 is 0. With 0.9 it zigzags (minus 80, then 64, then minus 51.2) but still closes in, and after ten steps it is at about 10.74, as close as the slow 0.1 walk. With 1.0 it bounces between 100 and minus 100 forever, and the cost stays at 10,000. With 1.1 it runs away. On this hill any learning rate below 1 gets there. On another problem the good values look completely different, which is why you start small and watch the cost.
#
# </details>
#
# That is how a computer finds the best line: feel which way is downhill and take a step, again and again, with steps not too big and not too small.
