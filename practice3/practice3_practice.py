# %% [markdown]
# # Practice 3: Predicting player rankings with a random forest
# From "Okay, But How?" with Sam and Mia.
#
# In a battle-royale video game, up to 100 players drop onto an island, and the last one still in the game wins. A random forest will guess where each player finished from their numbers in one match. You follow the same steps as in the video: load and look, clean, pick the features, split, train, score, and read.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

# %% [markdown]
# ## The matches
# **You do not need to read this cell.** It makes up 120 matches of a battle-royale game, with a fixed seed so everyone gets the same table. Hidden skill and luck decide the finishing order, and the other numbers follow from how long each player lasted. Like real game data, it also has a few impossible rows and one missing answer, planted on purpose. Just run it.

# %%
rng = np.random.default_rng(3)
tables = []
for match in range(1, 121):
    n = 100 if rng.random() < 0.85 else int(rng.integers(55, 96))       # most matches are full
    skill = rng.normal(0, 1, n)
    place = (-(skill + rng.normal(0, 1, n))).argsort().argsort() + 1     # 1 = the winner
    finish = (n - place) / (n - 1)                                       # 0 = first out, 1 = winner
    duration = rng.uniform(25, 35)
    knockouts = rng.poisson(np.exp(0.6 * skill) * (0.2 + finish) * 0.7 * n / 100)
    tables.append(pd.DataFrame({"match": match, "walked_km": (finish * rng.gamma(4, 0.8, n)).round(2),
        "driven_km": np.where(rng.random(n) < 0.1 + 0.3 * finish, finish * rng.exponential(4, n), 0).round(2),
        "swam_km": np.where(rng.random(n) < 0.07, rng.exponential(0.1, n), 0).round(2),
        "items_found": rng.poisson(3 + 6 * finish), "healing_used": rng.poisson(4 * finish ** 1.5),
        "boosts_used": rng.poisson(3 * finish ** 1.5), "knockouts": knockouts, "headshots": rng.binomial(knockouts, 0.2),
        "minutes_survived": (1 + finish * (duration - 1)).round(1), "finish": finish.round(4)}))
players = pd.concat(tables, ignore_index=True)
still = (players["walked_km"] + players["driven_km"]) == 0
players.loc[still, ["knockouts", "headshots"]] = 0                       # out the moment they landed
odd, many, far, missing = np.split(rng.choice(np.flatnonzero(~still), 29, replace=False), [18, 23, 28])
players.loc[odd, ["walked_km", "driven_km", "headshots"]] = 0            # planted: knockouts without moving
players.loc[odd, "knockouts"] = rng.integers(2, 7, 18)
players.loc[many, "knockouts"] = rng.integers(31, 45, 5)                 # planted: far too many knockouts
players.loc[far, "walked_km"] = rng.uniform(12, 16, 5).round(2)          # planted: far too far
players.loc[missing, "finish"] = np.nan                                  # planted: one missing answer

# %% [markdown]
# ## Task 1: Load and look
# First look at the table: its size, the first rows, and the columns. `finish` is the answer we want: 0 means first out, 1 means the winner, and 0.5 means you outlasted half the players. `knockouts` is how many opponents a player put out of the game. `healing_used` is how often they healed, and `boosts_used` how often they used a boost, such as an energy drink.
#
# Not every match has 100 players. `groupby("match")["match"].transform("count")` counts the rows of each player's match and writes the count on every row: a new column, `players_in_match`.
#
# **Predict:** how many of the 120 matches will be full, with 100 players?

# %%
print("Rows and columns:", players.shape)
print("Matches:", players["match"].nunique())
players["players_in_match"] = players.groupby("match")["match"].transform("count")
per_match = players.groupby("match")["players_in_match"].first()       # one number per match
print("Full matches (100 players):", (per_match == 100).sum(), "| smallest match:", per_match.min(), "players")
print(players.describe().round(2).T[["mean", "min", "max"]])

plt.bar(per_match.index, per_match)
plt.xlabel("match")
plt.ylabel("players in the match")
plt.show()
players.head()

# %% [markdown]
# **Change it:** just before `players.head()`, add this line and run the cell again. It counts the knockouts of the players who never moved:
# `print(players[players["walked_km"] + players["driven_km"] == 0]["knockouts"].value_counts())`
#
# <details><summary>What you should see</summary>
#
# The table has 11,426 rows, one per player, and 11 columns. 95 of the 120 matches are full; the smallest has 56 players. In the summary, look at the maximums: 43 knockouts and 14.88 km walked, while the averages are 0.68 knockouts and 1.61 km. Something is off there.
#
# 138 players never moved. 120 of them have no knockouts: they were out the moment they landed. But 18 have between 2 and 6 knockouts without moving at all. In a fair game, you can't do that.
#
# </details>

# %% [markdown]
# ## Task 2: Clean it
# Four cleaning rules, one at a time:
#
# 1. Drop the row whose answer, `finish`, is missing. A row without an answer cannot teach anything.
# 2. Add `moved`: kilometres walked plus kilometres driven. Remove every row with at least one knockout and no movement at all. In real game data such rows usually mean cheating software, or a glitch. (`&` means "and", `~` means "not".)
# 3. Look at the largest numbers before you choose a cut. Here the cell removes players with more than 30 knockouts.
# 4. The same for walking: it removes players who walked 10 km or more.
#
# **Predict:** how many odd rows, knockouts without moving, will the cell find?

# %%
print("Rows with no finish:", players["finish"].isnull().sum())
clean = players.dropna(subset=["finish"]).copy()                    # a cleaned copy, so this cell can run again

clean["moved"] = clean["walked_km"] + clean["driven_km"]
odd_rows = (clean["knockouts"] > 0) & (clean["moved"] == 0)         # knockouts, but no movement at all
print("Odd rows:", odd_rows.sum())
clean = clean[~odd_rows]

print("The 8 highest knockouts:", list(clean["knockouts"].sort_values().tail(8)))
print("The 8 longest walks, km:", list(clean["walked_km"].sort_values().tail(8)))
too_many = clean["knockouts"] > 30
too_far = clean["walked_km"] >= 10
print("More than 30 knockouts:", too_many.sum(), "| walked 10 km or more:", too_far.sum())
clean = clean[~too_many & ~too_far].copy()
print("Rows left:", len(clean))

# %% [markdown]
# **Change it:** set the knockout cut lower: change `clean["knockouts"] > 30` to `clean["knockouts"] > 8` and run the cell. Then set it back to 30 and run it again.
#
# <details><summary>What you should see</summary>
#
# One row has no finish, and 18 rows have knockouts without moving. The largest knockouts jump from 10 straight to 35 and above, and the longest walks from under 10 km to over 12 km, so the cuts at 30 knockouts and 10 km catch 5 rows each. 11,397 rows are left.
#
# With a cut at 8 knockouts, 7 rows go: the 5 impossible ones and 2 good players with 9 and 10 knockouts. There is no standard cut, but every cut changes your data, so look at the numbers first.
#
# </details>

# %% [markdown]
# ## Task 3: Build features and split
# Two new clues, built from the columns:
#
# - `healing_and_boosts`: healing used plus boosts used, two kinds of the same help in one number.
# - `knockouts_norm`: knockouts adjusted for the number of players. Ten knockouts in a 70-player match are harder than they look, so they are multiplied by (100 - 70) / 100 + 1 = 1.3, and count as 13.
#
# Then pick the features, the clues, and leave out anything that gives the answer away. Then split as in practice one: 80% of the players to learn from, 20% locked away, with `random_state=42`.
#
# **Predict:** two columns are not on the clues list on purpose. Which ones, and why?

# %%
clean["healing_and_boosts"] = clean["healing_used"] + clean["boosts_used"]
clean["knockouts_norm"] = clean["knockouts"] * ((100 - clean["players_in_match"]) / 100 + 1)

clues = ["walked_km", "driven_km", "swam_km", "moved", "items_found", "healing_used", "boosts_used",
         "healing_and_boosts", "knockouts", "headshots", "knockouts_norm", "players_in_match"]
X = clean[clues]
y = clean["finish"]
X_learn, X_test, y_learn, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Clues:", len(clues), "| players to learn from:", len(X_learn), "| test players, locked away:", len(X_test))

# %% [markdown]
# **Change it:** add `"minutes_survived"` to the end of the `clues` list. Run this cell and Task 4. Then take it out again and run both once more.
#
# <details><summary>What you should see</summary>
#
# `match` is just a number for the match, not something about the player. `minutes_survived` is a leak: sort one match's players by minutes survived, and you have the finishing order. Nobody knows it while the match is still running. With it, the forest's average miss in Task 4 drops from about 0.09 to about 0.04. Too good to be true: look for the leak.
#
# `moved` also grows the longer you are in, but it is not the order: two players out in the same minute can have moved very different distances. A leak contains the answer. A good clue only hints at it.
#
# </details>

# %% [markdown]
# ## Task 4: Train and score
# `RandomForestRegressor` is the forest for numbers: each tree learns from its own random draw of the players, each question picks from a few random clues, and the forest takes the average of its trees' answers. The settings are a common starting point: 40 trees, at least 3 players in every leaf, and the square root of the number of clues at each question.
#
# Then we score it with the average miss (mean absolute error), next to two simpler things: a lazy guess of 0.5 for everyone, and one deep tree. In a 100-player match one place is about 0.01, so a miss of 0.08 is about eight places.
#
# **Predict:** how many places off will the forest be, on average? Two, nine or twenty-five?

# %%
forest = RandomForestRegressor(n_estimators=40, min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=0)
forest.fit(X_learn, y_learn)
forest_miss = mean_absolute_error(y_test, forest.predict(X_test))

lazy_miss = mean_absolute_error(y_test, np.full(len(y_test), 0.5))      # guess the middle for everyone
tree = DecisionTreeRegressor(random_state=0).fit(X_learn, y_learn)        # one tree, grown to the end
tree_miss = mean_absolute_error(y_test, tree.predict(X_test))

for name, miss in [("Lazy guess, always 0.5", lazy_miss), ("One deep tree", tree_miss), ("Forest of 40 trees", forest_miss)]:
    print(name, "| average miss:", round(miss, 3), "| about", round(miss * 100), "places off")
print("The forest's R squared:", round(forest.score(X_test, y_test), 2))

# %% [markdown]
# **Change it:** change `n_estimators=40` to `n_estimators=10`, then to `n_estimators=200`, and run the cell each time.
#
# <details><summary>What you should see</summary>
#
# The lazy guess misses by about 0.25, about 25 places. One deep tree misses by about 0.12, and the forest by about 0.09: about nine places. The forest beats one tree by about three places on every player, because its trees make different mistakes, and in the average many of them cancel out. `score` gives the forest's R squared (0.84): 1 would be perfect, and 0 no better than always guessing the average.
#
# With 10 trees the miss is 0.092, a little bigger. With 200 trees it is 0.09, no better than with 40, and you wait longer. More trees make the average steadier, but past a point you mostly pay in time.
#
# </details>

# %% [markdown]
# ## Task 5: Read the ranking, keep the useful clues
# The forest's ranking: for each clue, its share of the credit for making the piles less mixed. The shares add up to one. Then a common next step: keep only the clues above a small threshold, grow the same forest again on those, and compare the average miss.
#
# **Predict:** which clue will come first? And will the forest get worse without the weakest clues?

# %%
ranking = pd.DataFrame({"clue": clues, "importance": forest.feature_importances_})
ranking = ranking.sort_values("importance", ascending=False)
print(ranking.round(3).to_string(index=False))
plt.bar(range(len(ranking)), ranking["importance"])
plt.xlabel("clue, from the most useful to the least")
plt.ylabel("share of the credit")
plt.show()

threshold = 0.01                                    # keep the clues above this share
keep = list(ranking[ranking["importance"] > threshold]["clue"])
smaller_forest = RandomForestRegressor(n_estimators=40, min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=0)
smaller_forest.fit(X_learn[keep], y_learn)
smaller_miss = mean_absolute_error(y_test, smaller_forest.predict(X_test[keep]))
print("Kept", len(keep), "of", len(clues), "clues")
print("Average miss with all clues:", round(forest_miss, 3), "| with the kept clues:", round(smaller_miss, 3))

# %% [markdown]
# **Change it:** set `threshold = 0.1` and run the cell again.
#
# <details><summary>What you should see</summary>
#
# The built clue `healing_and_boosts` comes first (0.27), just ahead of the walking distance (0.24) and `moved` (0.19). The number of players, headshots and swimming come last, with almost no credit. Keeping the 9 clues above 0.01 gives about the same miss, 0.091 against 0.09, with three columns fewer.
#
# With a threshold of 0.1 only four clues are kept and the miss grows to about 0.1. And remember: the ranking shows what was useful for predicting, not what causes a win. Players who last longer simply have more time to move and to heal.
#
# </details>

# %% [markdown]
# ## Task 6: Your turn, compare your own clues
# Choose your own clues and compare the average miss. The list below holds the video's four. Try at least three different lists and write down what each one scores.

# %%
my_clues = ["moved", "items_found", "healing_used", "knockouts"]   # <-- your turn: any clues from the list in Task 3

my_forest = RandomForestRegressor(n_estimators=40, min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=0)
my_forest.fit(X_learn[my_clues], y_learn)
my_miss = mean_absolute_error(y_test, my_forest.predict(X_test[my_clues]))
print("Clues:", my_clues)
print("Average miss:", round(my_miss, 3), "| about", round(my_miss * 100), "places off")

# %% [markdown]
# <details><summary>One solution</summary>
#
# The video's four clues, as they stand, miss by about 0.11, eleven places. Add the built clue, `my_clues = ["moved", "items_found", "healing_used", "knockouts", "healing_and_boosts"]`, and the miss drops to about 0.096. Keep walking and driving apart and use both built clues, `my_clues = ["walked_km", "driven_km", "items_found", "healing_and_boosts", "knockouts_norm"]`, and it is about 0.091, as good as all twelve clues. Knockouts alone, `my_clues = ["knockouts"]`, miss by about 0.21. Building good clues helps more than adding trees.
#
# </details>
#
# The forest itself is one line of code. The real work is around it: look at your data, keep out leaks, and compare with something simpler.
