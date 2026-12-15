# %% [markdown]
# # Practice 1: Predicting bike-sharing demand
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.
#
# The five steps are the ones on the video's card: load, pick, split, train, score.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# %% [markdown]
# ## Task 1: Load and look
# One row per day, Washington, D.C., 2011 and 2012. pandas reads the whole table in one line. `info()` lists every column: its name, how many values it has, and whether it is a number or text.
#
# Then we print the very first day, as Sam did in the video. The file stores the temperature squeezed between 0 and 1; to get degrees Celsius, multiply by 47 and take away 8.
#
# **Predict:** casual plus registered on the first day: does it equal the count?

# %%
import os
DATA = "bike_day.csv"
if not os.path.exists(DATA):   # in Colab, fetch the copy that sits next to this notebook
    DATA = "https://raw.githubusercontent.com/shadowhocipher-sketch/okay-but-how/main/practice1/bike_day.csv"
bikes = pd.read_csv(DATA)

print("Days:", len(bikes), "| columns:", bikes.shape[1])
bikes.info()                       # name, number of values, number or text, for every column

day = bikes.iloc[0]                # row 0 is the first day
print(day)
print("Temperature in degrees Celsius:", round(day["temp"] * 47 - 8, 1))
print("casual + registered =", day["casual"] + day["registered"], "| cnt =", day["cnt"])
print("Do they add up on every day?", (bikes["casual"] + bikes["registered"] == bikes["cnt"]).all())

# %% [markdown]
# **Change it:** replace `bikes.iloc[0]` with `bikes.loc[bikes["cnt"].idxmax()]` (the busiest day) and run the cell again.
#
# <details><summary>What you should see</summary>
#
# 731 days and 16 columns, none of them empty. Only the date is text; everything else is a number. The first day is 1 January 2011: weekday 6 (a Saturday), weather type 2 (mist), about 8 degrees, and 331 + 654 = 985 rentals. Casual plus registered equals the count on all 731 days.
#
# The busiest day is 15 September 2012: weekday 6, weather type 1 (clear), 8,714 rentals. That is the clear Saturday in September from the start of the video.
#
# </details>

# %% [markdown]
# ## Task 2: Pick the clues and split
# The count, `cnt`, is the label. Casual and registered add up to it, so they would leak the answer. The row number and the date go too. Eleven clues (features) are left: six about the calendar, five about the weather.
#
# Then `train_test_split` shuffles the days and locks 20% of them away. It hands back four things, always in this order: training features, test features, training answers, test answers.
#
# **Predict:** 20% of 731 is 146.2. How many test days will you get?

# %%
leak = ["casual", "registered"]            # they add up to the answer
not_clues = ["instant", "dteday"]          # a row number, and the date as text
features = bikes.drop(columns=leak + not_clues + ["cnt"])   # the eleven clues
answers = bikes["cnt"]                                       # the label: what we predict
print(features.shape[1], "clues:", list(features.columns))

# Four things come back, in this order (often called X_train, X_test, y_train, y_test)
train_features, test_features, train_answers, test_answers = train_test_split(
    features, answers, test_size=0.2, random_state=42)
print("Days to learn from:", len(train_answers), "| days locked away:", len(test_answers))
print("First three test days:", list(bikes.loc[test_features.index[:3], "dteday"]))

# %% [markdown]
# **Change it:** change `random_state=42` to `random_state=7` and run the cell. Then put it back to `42` and run it once more before you go on.
#
# <details><summary>What you should see</summary>
#
# 584 days to learn from and 147 locked away: scikit-learn rounds the test set up. With 42 the first three test days are 4 December 2012, 3 February 2011 and 28 October 2011. With 7 the sizes stay the same, but different days land in the test set. `random_state` fixes the shuffle, so the same number always gives the same split.
#
# </details>

# %% [markdown]
# ## Task 3: Train
# `LinearRegression` gives every clue its own weight, plus one intercept: eleven dials and a starting point. `fit` looks at the 584 training days and finds the weights with the lowest cost, the smallest average of the squared gaps.
#
# Then we ask the model about a made-up day: a working Wednesday in July 2012, clear sky, about 25 degrees (`temp` 0.7).
#
# **Predict:** the weight of `yr` (0 for 2011, 1 for 2012): positive or negative?

# %%
model = LinearRegression()                   # an empty model
model.fit(train_features, train_answers)     # the training
print("Intercept (the starting amount):", round(model.intercept_))
for clue, weight in zip(features.columns, model.coef_):
    print("  weight of", clue + ":", round(weight))

made_up_day = pd.DataFrame([{"season": 3, "yr": 1, "mnth": 7, "holiday": 0, "weekday": 3, "workingday": 1,
                             "weathersit": 1, "temp": 0.7, "atemp": 0.65, "hum": 0.6, "windspeed": 0.15}])
print("Guess for the made-up day:", round(model.predict(made_up_day)[0]), "bikes")

# %% [markdown]
# **Change it:** in the made-up day, change `"weathersit": 1` to `"weathersit": 3` (light rain or snow) and run the cell again.
#
# <details><summary>What you should see</summary>
#
# The intercept is about 1,248, and the weight of `yr` is about +2,024: with everything else the same, a day in 2012 gets about 2,024 more bikes than a day in 2011. The system grew fast. The clear July day gets a guess of about 7,228 bikes. With weather type 3 it drops to about 5,962, about 1,266 fewer: the weight of `weathersit` is about -633, and the code went up by two steps.
#
# </details>

# %% [markdown]
# ## Task 4: Guess the test days
# Now, and only now, we unlock the test days. `predict` makes one guess for each of them. We put the real counts and the guesses side by side, back in calendar order, and draw them as two lines (a line chart).
#
# **Predict:** will any guess be exactly right?

# %%
guesses = model.predict(test_features)        # one guess per locked-away day
print("Number of guesses:", len(guesses))

results = pd.DataFrame({"date": bikes.loc[test_answers.index, "dteday"],
                        "real": test_answers, "guess": guesses.round().astype(int)}).sort_index()
print(results.head(3))

plt.plot(results["real"].values, label="real count")
plt.plot(results["guess"].values, label="model's guess")
plt.xlabel("test days, in calendar order")
plt.ylabel("bikes rented")
plt.legend()
plt.show()

results["gap"] = (results["real"] - results["guess"]).abs()   # too high or too low does not matter
print("The biggest miss:")
print(results.loc[results["gap"].idxmax()])

# %% [markdown]
# **Change it:** in the last line, change `idxmax()` to `idxmin()` to see the day it got closest.
#
# <details><summary>What you should see</summary>
#
# 147 guesses, and none exactly right. The guess line follows the real line up into summer and down into winter, and 2012 sits higher than 2011, but it misses the sudden drops. The biggest miss is 29 October 2012: 22 bikes went out and the model guessed about 4,271. Hurricane Sandy hit that day, and none of the eleven clues says "hurricane". The closest day is 28 May 2012: 6,043 real, 6,048 guessed, only 5 bikes off.
#
# </details>

# %% [markdown]
# ## Task 5: Score it
# The average miss (mean absolute error, MAE) takes every gap between a guess and the real count, ignores whether it was too high or too low, and averages them. We also print the cost, the average of the squared gaps (mean squared error, MSE), to see why nobody reports it in bikes.
#
# Is the score good? Compare it with a lazy guess: the training days' average, guessed for every test day.
#
# **Predict:** Mia guessed fifty bikes off. What do you expect now?

# %%
average_miss = mean_absolute_error(test_answers, guesses)
cost = mean_squared_error(test_answers, guesses)
print("Average miss on the test days:", round(average_miss), "bikes")
print("Average squared gap (the cost):", round(cost), "bikes squared")

average = train_answers.mean()                       # the lazy guess: one number for every day
lazy_guesses = [average] * len(test_answers)
print("Lazy guess:", round(average), "bikes every day")
print("Lazy guess, average miss:", round(mean_absolute_error(test_answers, lazy_guesses)), "bikes")

# %% [markdown]
# **Change it:** another common split locks a third of the days away. Go back to Task 2, change `test_size=0.2` to `test_size=0.33`, and run Tasks 2 to 5 again.
#
# <details><summary>What you should see</summary>
#
# An average miss of about 617 bikes, and a lazy guess of about 4,561 bikes every day that misses by about 1,712. The model cuts the lazy guess's miss by almost two thirds. The cost is about 691,000 bikes squared, a number nobody can picture, which is why we score with the average miss.
#
# With `test_size=0.33` you get 489 days to learn from and 242 locked away (731 times 0.33 is 241.23, rounded up). The average miss becomes about 643 bikes and the cost about 777,000. Different test days, a slightly different score: compare two models only on the same split.
#
# </details>

# %% [markdown]
# ## Task 6: Your turn
# Pick your own clues and watch the score. The cell uses the video's split again (20%, `random_state=42`), so every result compares with 617.

# %%
my_clues = ["temp"]        # <-- your turn: choose from the eleven clues in Task 2, for example ["temp", "yr"]

train_f, test_f, train_a, test_a = train_test_split(
    bikes[my_clues], bikes["cnt"], test_size=0.2, random_state=42)
my_model = LinearRegression().fit(train_f, train_a)
my_miss = mean_absolute_error(test_a, my_model.predict(test_f))
print("Clues:", my_clues)
print("Average miss on the test days:", round(my_miss), "bikes")

# %% [markdown]
# <details><summary>One solution</summary>
#
# Temperature alone: about 1,292 bikes off, not much better than the lazy guess. Add the year, `my_clues = ["temp", "yr"]`: about 837. All eleven clues, `my_clues = list(features.columns)`: 617, as in the video.
#
# Now try the leak: `my_clues = list(features.columns) + ["casual", "registered"]`. The average miss is 0 bikes. The model has just learned to add the two columns up, and tonight nobody knows them for tomorrow, so it is useless.
#
# </details>
#
# That is the whole recipe: give the model only clues you'd know in advance, and score it only on days it has never seen.
