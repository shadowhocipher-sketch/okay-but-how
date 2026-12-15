# %% [markdown]
# # Lesson 11 practice: Random forests
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# %% [markdown]
# ## The plant club
# This cell makes up Mia's plant club: 500 plants with the six features from the video, and whether each one thrived (1) or died (0). The made-up rule behind it: sun helps, about six waterings a month is best, drainage holes help, and a heater next to a sunny plant hurts. Pot colour and the name play no part, but the computer is not told that.
#
# Then it splits the club as in the video: 300 plants to learn from, 100 for validation, and 100 for the test, which stay locked until the very end.

# %%
rng = np.random.default_rng(15)                     # a fixed seed: everyone gets the same club
n = 500
club = pd.DataFrame({
    "sunlight_hours": rng.integers(0, 13, n),       # hours of sun a day
    "waterings_per_month": rng.integers(1, 15, n),
    "drainage_holes": rng.integers(0, 2, n),        # 1 = yes, 0 = no
    "heater_nearby": rng.integers(0, 2, n),         # 1 = yes, 0 = no
    "blue_pot": rng.integers(0, 2, n),              # pot colour: 1 = blue, 0 = another colour
    "has_name": rng.integers(0, 2, n)})             # 1 = it has a name, like Gerald
sun, water = club["sunlight_hours"], club["waterings_per_month"]
drainage, heater = club["drainage_holes"], club["heater_nearby"]
chances = 0.55 * (sun - 5) - 0.35 * abs(water - 6) + 2 * drainage - 2.5 * heater * (sun > 6) + rng.normal(0, 1.3, n)
club["thrived"] = (chances > -0.3).astype(int)
growth = 8 + 2.5 * sun - 1.5 * abs(water - 6) + 5 * drainage - 6 * heater * (sun > 6) + rng.normal(0, 4, n)
club["height_cm"] = growth.clip(lower=1).round(1)  # how tall each plant grew, for Task 5

features = ["sunlight_hours", "waterings_per_month", "drainage_holes", "heater_nearby", "blue_pot", "has_name"]
learn, rest = train_test_split(club, test_size=200, random_state=0)
validation, test = train_test_split(rest, test_size=100, random_state=0)
print("Plants to learn from:", len(learn), "| validation:", len(validation), "| test (locked):", len(test))
learn.head()                                        # the first five plants to learn from

# %% [markdown]
# ## Task 1: One tree against a forest
# First one decision tree, grown all the way to the end, as in the video. Then a random forest of 100 trees.
#
# `RandomForestClassifier` is the forest in scikit-learn. `n_estimators` is how many trees. `max_features="sqrt"` lets each question choose from about the square root of the number of features: two of our six. `n_jobs=-1` lets the computer grow several trees at once, and `random_state=0` gives you exactly the same forest as everyone else.
#
# **Predict:** the deep tree gets nearly all of its 300 plants right. How many of the 100 new plants will it get right? And the forest?

# %%
X_learn, y_learn = learn[features], learn["thrived"]
X_validation, y_validation = validation[features], validation["thrived"]

tree = DecisionTreeClassifier(random_state=0)       # one tree, grown to the end
tree.fit(X_learn, y_learn)
print("One tree, right on its own 300 plants:", round(tree.score(X_learn, y_learn) * 300))
print("One tree, right on 100 new plants:", round(tree.score(X_validation, y_validation) * 100))

forest = RandomForestClassifier(n_estimators=100, max_features="sqrt", n_jobs=-1, random_state=0)
forest.fit(X_learn, y_learn)                        # grows 100 trees
print("Forest of", forest.n_estimators, "trees, right on 100 new plants:", round(forest.score(X_validation, y_validation) * 100))

# %% [markdown]
# **Change it:** in the line that makes the forest, change `n_estimators=100` to `n_estimators=10` and run the cell. Then try `n_estimators=500`.
#
# <details><summary>What you should see</summary>
#
# The deep tree gets 299 of its 300 plants right but only 70 of the 100 new ones: it memorised. The forest of 100 trees gets 79. With 10 trees the forest gets 74, and with 500 it gets 78, and you can feel the wait. More trees give a steadier vote, but past a hundred or so the score barely moves, and every tree costs time.
#
# </details>

# %% [markdown]
# ## Task 2: Draw with putting back
# Each tree learns from its own random draw of the plants: draw one, write it down, put it back, and draw again. `rng.choice(..., replace=True)` does exactly that ("replace" means put it back). First with ten plants, as in the video. Then 1,000 draws of 300 plants, to measure the share that is left out.
#
# The forest can use those left-out plants as a free check: each plant is scored only by the trees that never saw it. In scikit-learn that is `oob_score=True` ("out of bag" means left out of the draw).
#
# **Predict:** with ten plants and ten draws, will every plant come up at least once?

# %%
rng = np.random.default_rng(0)
plants = np.arange(1, 11)                           # plants 1 to 10
pile = rng.choice(plants, size=10, replace=True)    # ten draws, putting each plant back
print("One tree's pile:", pile)
print("Left out:", [int(p) for p in plants if p not in pile])

# 1,000 piles of 300 plants: what share of the club is left out of each pile?
left_out = [1 - len(np.unique(rng.choice(300, size=300, replace=True))) / 300 for _ in range(1000)]
print("Average share left out of a pile of 300:", round(np.mean(left_out), 2))

forest_oob = RandomForestClassifier(n_estimators=100, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=0)
forest_oob.fit(X_learn, y_learn)
print("Out-of-bag score, on the left-out plants:", round(forest_oob.oob_score_, 2))
print("Validation score, on 100 new plants:", round(forest_oob.score(X_validation, y_validation), 2))

# %% [markdown]
# **Change it:** change `default_rng(0)` to `default_rng(1)` and run the cell again.
#
# <details><summary>What you should see</summary>
#
# With seed 0 you get the video's pile: plant 1 three times, plant 9 twice, and plants 5, 8 and 10 left out. With seed 1 only plant 7 is left out. With ten plants the share jumps around, but with 300 it settles near a third: 0.37 on average.
#
# The out-of-bag score (0.8) lands close to the validation score (0.79), so the left-out plants give you a fair check without setting any plants aside.
#
# </details>

# %% [markdown]
# ## Task 3: A few features at each question
# The second kind of chance. With `max_features="sqrt"` each question may choose from two of the six features, picked at random. With `max_features=None` every question sees all six. For each forest, the cell counts the feature that each tree asks first, and scores the forest on the 100 validation plants.
#
# **Predict:** offered all six features, how many of the 100 trees will start with sunlight?

# %%
for choice in ["sqrt", None]:
    forest_try = RandomForestClassifier(n_estimators=100, max_features=choice, n_jobs=-1, random_state=0)
    forest_try.fit(X_learn, y_learn)
    first_questions = [features[t.tree_.feature[0]] for t in forest_try.estimators_]   # the top question of each tree
    print("max_features =", choice)
    print("  right on 100 new plants:", round(forest_try.score(X_validation, y_validation) * 100))
    print("  first question of the 100 trees:", pd.Series(first_questions).value_counts().to_dict())

# %% [markdown]
# **Change it:** in the line that makes `forest_try`, add `max_depth=4,` before `n_jobs=-1`, so that each tree stops four questions deep. Run it again.
#
# <details><summary>What you should see</summary>
#
# With two features per question, only 28 trees start with sunlight, and the others start with watering, drainage, the heater or even the name. With all six, all 100 trees start with sunlight: a forest of look-alikes. It gets 75 right, against 79 for the varied forest.
#
# With trees four questions deep, the varied forest gets 82, a little better, as in the video. How deep, how many trees and how many features per question are the three settings you try on the validation plants.
#
# </details>

# %% [markdown]
# ## Task 4: Read the ranking, then keep the useful features
# The forest from Task 1 has already added up the credit for every feature: `feature_importances_`. The shares add up to one. A common next step is to keep only the features above a small threshold, grow the forest again on those, and check that the score holds. At the very end you unlock the test plants, once.
#
# **Predict:** which two features will come last?

# %%
ranking = pd.DataFrame({"feature": features, "importance": forest.feature_importances_})
ranking = ranking.sort_values("importance", ascending=False)
print(ranking.round(2).to_string(index=False))
plt.bar([name.split("_")[0] for name in ranking["feature"]], ranking["importance"])
plt.ylabel("share of the credit")
plt.title("The forest's ranking")
plt.show()

threshold = 0.06                                    # keep the features above this share
keep = list(ranking[ranking["importance"] > threshold]["feature"])
smaller_forest = RandomForestClassifier(n_estimators=100, max_features="sqrt", n_jobs=-1, random_state=0)
smaller_forest.fit(learn[keep], y_learn)
print("Kept:", keep)
print("Right on 100 new plants, all six features:", round(forest.score(X_validation, y_validation) * 100))
print("Right on 100 new plants, kept features only:", round(smaller_forest.score(validation[keep], y_validation) * 100))
print("Test plants, unlocked once at the very end:", round(smaller_forest.score(test[keep], test["thrived"]) * 100))

# %% [markdown]
# **Change it:** set `threshold = 0.1` and run the cell again.
#
# <details><summary>What you should see</summary>
#
# Sunlight comes first (0.5), then watering (0.25). Drainage and the heater are far behind (0.09 and 0.08), and the pot colour and the name come last (0.04 and 0.03). They get a little credit only because deep trees also split on chance patterns. Keeping the four features above 0.06 still gets 79 right, with two features fewer, and the test plants then score 82.
#
# With a threshold of 0.1 only sunlight and watering are kept, and the score falls to 66: drainage and the heater were useful, just less. (Ignore the test line this time: you unlock the test plants once, for the forest you finally choose.) The ranking shows what helped the forest predict here. It does not prove that a feature causes anything.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn, a forest for a number
# For a number, the forest takes the average of its trees' answers. The club also measured how tall each plant grew, in centimetres. `RandomForestRegressor` is the forest for numbers. The settings here are a common starting point: 40 trees, at least 3 plants in every leaf (`min_samples_leaf=3`), and the square root of the features at each question.
#
# Describe a plant, and compare what the first five trees say, the average of all 40, and the forest's own answer.

# %%
my_plant = [8, 6, 1, 0, 1, 1]   # <-- your turn: sun hours, waterings a month, drainage, heater, blue pot, has a name (1 = yes, 0 = no)

height_forest = RandomForestRegressor(n_estimators=40, min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=0)
height_forest.fit(X_learn, learn["height_cm"])
height_tree = DecisionTreeRegressor(random_state=0).fit(X_learn, learn["height_cm"])
print("Average miss on the 100 validation plants, in cm (mean absolute error):")
print("  one deep tree:", round(mean_absolute_error(validation["height_cm"], height_tree.predict(X_validation)), 1))
print("  forest of 40: ", round(mean_absolute_error(validation["height_cm"], height_forest.predict(X_validation)), 1))

plant = pd.DataFrame([my_plant], columns=features)
answers = [t.predict(plant.values)[0] for t in height_forest.estimators_]   # each tree's own answer
print("The first five trees say:", [round(float(a), 1) for a in answers[:5]])
print("Average of all 40 trees:", round(np.mean(answers), 1), "cm")
print("The forest says:", round(height_forest.predict(plant)[0], 1), "cm")

# %% [markdown]
# <details><summary>One solution</summary>
#
# As it stands, the forest misses the new plants by about 4.4 cm on average, and one deep tree by about 5.2 cm. For the sunny plant above, the first five trees say between about 25 and 33 cm, and the average of all 40 trees is 27.8 cm: exactly the forest's answer.
#
# Now try a shady, overwatered plant without drainage: `my_plant = [2, 12, 0, 0, 0, 0]`. The forest says about 5.5 cm, again the average of its trees. Then give the sunny plant a heater, `my_plant = [8, 6, 1, 1, 1, 1]`, and it drops to about 24 cm.
#
# </details>
#
# That is a random forest: many trees, each from its own random draw of the examples, with a few random features at each question, and a vote, or an average for a number.
