# %% [markdown]
# # Lesson 6 practice: Linear regression, the model and the cost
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

DATA = "bike_day.csv"
if not os.path.exists(DATA):   # in Colab, fetch the copy that sits next to this notebook
    DATA = "https://raw.githubusercontent.com/shadowhocipher-sketch/okay-but-how/main/lesson06/bike_day.csv"
bikes = pd.read_csv(DATA)

# The table stores each day's temperature squeezed into a 0 to 1 scale.
# We turn it back into degrees Celsius with -8 + 47 x temp: the conversion that gives the video's numbers.
bikes["temp_c"] = -8 + 47 * bikes["temp"]
print("Days:", len(bikes))
print("Average rides per day:", round(bikes["cnt"].mean()))

# %% [markdown]
# ## Task 1: The line through the bikes
# Each day is one dot: the temperature across, the number of rides (the column `cnt`) up. `LinearRegression` is linear regression in scikit-learn. `fit` finds the line; `intercept_` is its starting amount and `coef_` its "so much for every degree".
#
# **Predict:** the video's line starts at about 2,300 rides and adds about 140 per degree. What will it say for a 20 degree day?

# %%
X = bikes[["temp_c"]]      # the clue: temperature
y = bikes["cnt"]           # the answer we want: rides that day

line = LinearRegression()
line.fit(X, y)             # training: find the best straight line
print("Starting amount (intercept), rides at 0 degrees:", round(line.intercept_))
print("So much for every degree (slope):", round(line.coef_[0], 1))

forecast = 20              # degrees Celsius
rides = line.predict(pd.DataFrame({"temp_c": [forecast]}))[0]
print("The line says, at", forecast, "degrees:", round(rides), "rides")

plt.scatter(bikes["temp_c"], y, s=5)
plt.plot(bikes["temp_c"], line.predict(X), color="red")
plt.xlabel("temperature (degrees Celsius)")
plt.ylabel("rides that day")
plt.title("One straight line through 731 days")
plt.show()

# %% [markdown]
# **Change it:** change `forecast = 20` to `forecast = 0`, run it, then try `forecast = 35`.
#
# <details><summary>What you should see</summary>
#
# The line starts at about 2,345 rides and adds about 141.3 per degree, so at 20 degrees it says about 5,171 rides. At 0 degrees it says the starting amount itself, about 2,345: the line's guess for a freezing day, not a normal day (the average day has about 4,504 rides). At 35 degrees it says about 7,290, but on the 12 days above 30 degrees the real average was only about 4,804. Rides drop on the hottest days, and a straight line cannot bend.
#
# </details>

# %% [markdown]
# ## Task 2: The gaps
# The line cannot be right every day. The gap between the real count and the line is the error. Here we work it out for every day, then look at the two days from the video.
#
# **Predict:** on 29 October 2012, the day Hurricane Sandy hit the region, how far off was the line?

# %%
bikes["line_says"] = line.predict(X)
bikes["gap"] = bikes["cnt"] - bikes["line_says"]     # real minus line: + means the line guessed too few

for day in ["2011-07-04", "2012-10-29"]:
    row = bikes[bikes["dteday"] == day].iloc[0]
    print(day, "| temperature", round(row["temp_c"]), "| line says", round(row["line_says"]),
          "| real", row["cnt"], "| gap", round(row["gap"]))

show_biggest = False       # set to True to list the five days with the biggest gaps
if show_biggest:
    biggest = bikes["gap"].abs().sort_values(ascending=False).index[:5]
    print(bikes.loc[biggest, ["dteday", "cnt", "line_says", "gap"]].round())

# %% [markdown]
# **Change it:** change `show_biggest = False` to `show_biggest = True` and run the cell again.
#
# <details><summary>What you should see</summary>
#
# On 4 July 2011 (26 degrees) the line said about 6,040 rides and the real count was 6,043: off by about 3. On the Sandy day it said about 4,137 and the real count was 22: off by about 4,115. The biggest gap of all is 27 August 2011, when another hurricane (Irene) passed through: off by about 4,615. Some big gaps go the other way: busy days when the line guessed far too few. All the line knows is the temperature.
#
# </details>

# %% [markdown]
# ## Task 3: Score three lines
# To give a whole line one score, square every gap and take the average: the average squared gap (mean squared error, MSE), which the video calls the cost. `mean_squared_error` does exactly that. We score the best line, a flat line that guesses the average every day, and a steep line that starts low and climbs fast.
#
# **Predict:** which line costs the most, and which costs the least?

# %%
flat_line = np.full(len(bikes), y.mean())             # the same guess every day
steep_line = -1000 + 300 * bikes["temp_c"]            # starts at -1,000, adds 300 per degree

costs = {"best line": mean_squared_error(y, bikes["line_says"]),
         "flat line": mean_squared_error(y, flat_line),
         "steep line": mean_squared_error(y, steep_line)}
for name, cost in costs.items():
    print(name, "| cost:", round(cost / 1e6, 2), "million squared rides")

typical_miss = np.sqrt(costs["best line"])            # undo the squaring
print("Best line, typical miss:", round(typical_miss), "rides")

plt.bar(list(costs.keys()), list(costs.values()))
plt.ylabel("cost (average squared gap)")
plt.title("Lower is better")
plt.show()

# %% [markdown]
# **Change it:** change the steep line to the video's rounded numbers: `steep_line = 2300 + 140 * bikes["temp_c"]`. Can it beat the best line?
#
# <details><summary>What you should see</summary>
#
# The best line costs about 2.27 million, the flat line about 3.75 million, the steep line about 4.98 million. The square root of 2.27 million is about 1,507: on a typical day the best line is off by roughly 1,500 rides. With 2,300 and 140 the cost is about 2.28 million: very close, but still higher. No straight line through these days costs less than the best line, because that is how `fit` chose it.
#
# </details>

# %% [markdown]
# ## Task 4: More clues
# Weather is not just temperature. Here the line gets three clues: temperature, humidity (in percent) and wind (the table divided wind speed by 67, so we multiply it back). Each clue gets its own "so much per step" number, and there is still one starting amount.
#
# **Predict:** will each extra percent of humidity add rides or take rides away?

# %%
bikes["humidity"] = bikes["hum"] * 100
bikes["wind"] = bikes["windspeed"] * 67

clues = ["temp_c", "humidity", "wind"]
weather_line = LinearRegression().fit(bikes[clues], y)
for clue, number in zip(clues, weather_line.coef_):
    print("so much for every step of", clue + ":", round(number, 1))
print("starting amount:", round(weather_line.intercept_))
weather_cost = mean_squared_error(y, weather_line.predict(bikes[clues]))
print("cost:", round(weather_cost / 1e6, 2), "million (temperature alone: 2.27 million)")

# %% [markdown]
# **Change it:** add the clue `"yr"` to the list: `clues = ["temp_c", "humidity", "wind", "yr"]`. The column `yr` is 0 for 2011 and 1 for 2012.
#
# <details><summary>What you should see</summary>
#
# With three clues: about 141 more rides per degree, about 31 fewer per extra percent of humidity (the video's "about thirty"), about 72 fewer per step of wind, and the cost drops from 2.27 to about 2.02 million. Adding the year brings the cost down to about 1.03 million, and the year's number is about 2,007: the bike share had about 2,000 more rides a day in its second year. A good clue lowers the cost.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn
# Check a cost you worked out by hand. Type the real counts and what the line said for a few days. The cell prints every gap, every square, and the average.
#
# Start with "By hand" question 1 on the practice page: four days where the line said 5,000, 4,000, 6,000 and 3,000 rides.

# %%
real = [5200, 3700, 6000, 3400]          # <-- your turn: the real counts
line_said = [5000, 4000, 6000, 3000]     # <-- your turn: what the line said, same order

for r, l in zip(real, line_said):
    print("gap:", r - l, "| squared:", (r - l) ** 2)
my_cost = mean_squared_error(real, line_said)
print("cost (average squared gap):", round(my_cost))
print("typical miss:", round(np.sqrt(my_cost)), "rides")

# %% [markdown]
# <details><summary>One solution</summary>
#
# As it stands, the gaps are +200, -300, 0 and +400. Squared: 40,000, 90,000, 0 and 160,000. Their total is 290,000, and the average is 72,500, the cost. The typical miss is about 269 rides. Now try two lines of your own: one that is exactly right on three days and very wrong on one (for example `line_said = [5200, 3700, 6000, 4400]`), and one that is a little off every day (`line_said = [5300, 3600, 6100, 3300]`). The first costs 250,000, the second only 10,000: staying close to all of them wins.
#
# </details>
#
# That is linear regression: a starting amount plus so much per step, and the best line has the smallest average squared gap.
