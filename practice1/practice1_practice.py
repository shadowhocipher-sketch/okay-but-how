# %% [markdown]
# # Practice 1: Predicting bike-sharing demand
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.
#
# Tasks 1 to 4 are the five steps on the video's card: load, pick, split, train, score. Tasks 5 and 6 go further: where does the model miss, and can it predict a year it has never seen?

# %%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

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
# ## Task 4: Guess the test days and score
# Now, and only now, we unlock the test days. `predict` makes one guess for each of them. The average miss (mean absolute error, MAE) takes every gap between a guess and the real count, ignores whether it was too high or too low, and averages them.
#
# Is the score good? Compare it with a lazy guess: the training days' average, guessed for every test day.
#
# **Predict:** Mia guessed fifty bikes off. What do you expect now?

# %%
guesses = model.predict(test_features)               # one guess per locked-away day
print("Average miss on the", len(guesses), "test days:", round(mean_absolute_error(test_answers, guesses)), "bikes")

average = train_answers.mean()                       # the lazy guess: one number for every day
lazy_guesses = [average] * len(test_answers)
print("Lazy guess:", round(average), "bikes every day | average miss:",
      round(mean_absolute_error(test_answers, lazy_guesses)), "bikes")

# %% [markdown]
# **Change it:** make the lazy guess less lazy: the average of the training days **in the same month**. Add these two lines at the end:
#
# `month_average = train_answers.groupby(train_features["mnth"]).mean()`
#
# `print(round(mean_absolute_error(test_answers, test_features["mnth"].map(month_average))))`
#
# <details><summary>What you should see</summary>
#
# The model misses by about 617 bikes, as in the video. The lazy guess says about 4,561 bikes every day and misses by about 1,712, so the model cuts that by almost two thirds.
#
# The month average misses by about 1,353. Better than one number for the whole year, but still more than twice the model's miss. The stronger the simple guess you compare with, the more a good score means.
#
# </details>

# %% [markdown]
# ## Task 5: Where does it miss?
# 617 is an average over very different days. So look inside: put the guesses next to the real counts, and work out the average miss for each kind of weather. Weather type 1 is clear, 2 is mist, 3 is light rain or snow.
#
# **Predict:** for which weather will the model miss most?

# %%
results = pd.DataFrame({"date": bikes.loc[test_answers.index, "dteday"], "weather": test_features["weathersit"],
                        "real": test_answers, "guess": guesses.round().astype(int)})
results["gap"] = (results["real"] - results["guess"]).abs()       # too high or too low does not matter

by_weather = results.groupby("weather")["gap"].agg(["mean", "size"])
print(by_weather.round())
print("The three biggest misses:")
print(results.sort_values("gap").tail(3).to_string(index=False))

plt.bar(["clear", "mist", "light rain or snow"], by_weather["mean"])
plt.ylabel("average miss, in bikes")
plt.title("One average hides three stories")
plt.show()

# %% [markdown]
# **Change it:** replace `.tail(3)` with `.head(3)` to see the three days it got closest.
#
# <details><summary>What you should see</summary>
#
# Clear days: about 561 bikes off. Mist: about 626. Light rain or snow: about 2,269, but look at `size`: only 3 of the 147 test days are like that, and one of them is the day of Hurricane Sandy, 29 October 2012, with 22 real rentals and a guess of about 4,271. Three days are far too few to judge the model on bad weather. Always print how many days stand behind an average.
#
# The closest day is 28 May 2012: 6,043 real, 6,048 guessed, only 5 bikes off.
#
# </details>

# %% [markdown]
# ## Task 6: A harder test, predict next year
# The shuffle in Task 2 mixed the two years: for almost every test day, the model had studied days from the same month. In real life you stand at the end of 2011 and want 2012. So split by time: learn from all of 2011, then guess every day of 2012.
#
# **Predict:** will the average miss be smaller than 617, about the same, or much bigger?

# %%
is_2011 = bikes["yr"] == 0
year_model = LinearRegression().fit(features[is_2011], answers[is_2011])
guesses_2012 = year_model.predict(features[~is_2011])
real_2012 = answers[~is_2011]

print("Days to learn from:", is_2011.sum(), "| days to guess:", len(real_2012))
print("Average miss in 2012:", round(mean_absolute_error(real_2012, guesses_2012)), "bikes")
print("Share of days guessed too low:", round((guesses_2012 < real_2012).mean(), 2))
print("Average day in 2011:", round(answers[is_2011].mean()), "| in 2012:", round(real_2012.mean()))

# %% [markdown]
# **Change it:** print the weight this model gives to `yr`. Add this line at the end: `print(round(year_model.coef_[list(features.columns).index("yr")]))`
#
# <details><summary>What you should see</summary>
#
# About 2,126 bikes off, more than three times the 617, and 95% of the days are guessed too low. The system grew from about 3,406 rentals on an average day to about 5,600. In a table that holds only 2011, `yr` is always 0, so its weight is 0: the model has never seen a year make a difference, and cannot know about the growth.
#
# Both scores are honest, but they answer different questions. 617 says how well the model fills gaps inside two years it knows. 2,126 says how well it looks ahead. If you want to predict the future, test on the future.
#
# </details>

# %% [markdown]
# ## Task 7: Your turn
# Pick your own clues and watch the score. The cell uses the video's split again (20%, `random_state=42`), so every result compares with 617.

# %%
my_clues = ["temp"]        # <-- your turn: choose from the eleven clues in Task 2, for example ["temp", "yr"]

my_model = LinearRegression().fit(train_features[my_clues], train_answers)
my_miss = mean_absolute_error(test_answers, my_model.predict(test_features[my_clues]))
print("Clues:", my_clues)
print("Average miss on the test days:", round(my_miss), "bikes")

# %% [markdown]
# <details><summary>One solution</summary>
#
# Temperature alone: about 1,292 bikes off, only a little better than the month average in Task 4. Add the year, `my_clues = ["temp", "yr"]`: about 837. All eleven clues, `my_clues = list(features.columns)`: 617, as in the video.
#
# </details>
#
# That is the whole recipe: give the model only clues you'd know in advance, and score it only on days it has never seen.
