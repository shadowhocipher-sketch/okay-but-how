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
# **You do not need to read this cell.** It makes up 120 matches of a battle-royale game, 100 players each, with a fixed seed so everyone gets the same table. Hidden skill and luck decide the finishing order, and the other numbers follow from how long each player lasted. Like real game data, it also has some impossible rows, planted on purpose. Just run it.

# %%
rng = np.random.default_rng(3)
tables = []
for match in range(1, 121):
    n = 100
    pace = rng.uniform(0.5, 1.6)                                         # some maps make everybody walk more
    skill = rng.normal(0, 1, n)
    place = (-(skill + rng.normal(0, 1, n))).argsort().argsort() + 1     # 1 = the winner
    finish = (n - place) / (n - 1)                                       # 0 = first out, 1 = winner
    minutes = 1 + finish * rng.uniform(24, 34)
    knockouts = rng.poisson(np.exp(0.6 * skill) * (0.2 + finish) * 0.7)
    tables.append(pd.DataFrame({"match": match, "walked_km": (pace * finish * rng.gamma(12, 0.2, n)).round(2),
        "driven_km": np.where(rng.random(n) < 0.1 + 0.3 * finish, pace * finish * rng.exponential(3, n), 0).round(2),
        "items_found": rng.poisson(3 + 6 * finish), "healing_used": rng.poisson(4 * finish ** 1.5),
        "knockouts": knockouts, "headshots": rng.binomial(knockouts, 0.2),
        "minutes_survived": minutes.round(1), "finish": finish.round(4)}))
players = pd.concat(tables, ignore_index=True)
still = (players["walked_km"] + players["driven_km"]) == 0
players.loc[still, ["knockouts", "headshots"]] = 0                       # out the moment they landed
late = np.flatnonzero(~still & (players["minutes_survived"] > 5))
odd, wrong, fast = np.split(rng.choice(late, 40, replace=False), [18, 30])
players.loc[odd, ["walked_km", "driven_km", "headshots"]] = 0            # planted: knockouts without moving
players.loc[odd, "knockouts"] = rng.integers(2, 7, 18)
players.loc[wrong, "headshots"] = players.loc[wrong, "knockouts"] + rng.integers(1, 4, 12)   # planted: cannot be
players.loc[fast, "walked_km"] = (players.loc[fast, "minutes_survived"] * rng.uniform(0.9, 1.6, 10)).round(2)  # planted: too fast

# %% [markdown]
# ## Task 1: Load and look
# First look at the table: its size, the columns, and a summary. `finish` is the answer we want: 0 means first out, 1 means the winner, and 0.5 means you outlasted half the players. `knockouts` is how many opponents a player put out of the game, and `headshots` is how many of those knockouts were hits to the head. `healing_used` is how often they healed.
#
# Then add the video's new column, `moved`: kilometres walked plus kilometres driven. The chart cuts the finishing order into ten equal slices and shows how far each slice moved on average.
#
# **Predict:** who moves further on average, the first players out or the last ones in? How many times further?

# %%
print("Rows and columns:", players.shape, "| matches:", players["match"].nunique())
print(players.describe().round(2).T[["mean", "min", "max"]])

players["moved"] = players["walked_km"] + players["driven_km"]
slices = (players["finish"] * 10).astype(int).clip(0, 9)         # 0 = the first tenth out, 9 = the last tenth in
moved_by_slice = players.groupby(slices)["moved"].median()       # median: the middle player of the slice
print(moved_by_slice.round(2).to_dict())

plt.bar(moved_by_slice.index, moved_by_slice)
plt.xticks(range(10), ["first\nout"] + [""] * 8 + ["last\nin"])
plt.xlabel("finishing order, in ten slices")
plt.ylabel("km moved by the middle player")
plt.title("Who lasts longer moves further")
plt.show()

# %% [markdown]
# **Change it:** replace `["moved"].median()` with `["healing_used"].mean()`, and run the cell again. (The label on the left of the chart will then be wrong. That is fine for a quick look.)
#
# <details><summary>What you should see</summary>
#
# 12,000 rows, one per player, from 120 matches. In the first slice out, the middle player moved 0.1 km; in the last slice in, 2.68 km: more than twenty times as far. So `moved` is a promising clue. But look at the maximum of `walked_km`: 38.24 km, on foot, in at most 35 minutes. Something is off there.
#
# Healing climbs in the same way, from 0.05 times in the first slice to 3.76 in the last.
#
# </details>

# %% [markdown]
# ## Task 2: Clean it with logic
# The video removed rows that cannot be true: knockouts without moving at all. Here are two more checks of the same kind. Each one compares two columns that must fit together.
#
# 1. **Knockouts, but no movement.** The video's check.
# 2. **More headshots than knockouts.** Every headshot here is a knockout, so there can never be more of them.
# 3. **Walking too fast.** Kilometres walked, divided by the hours survived, is a speed. Nobody runs at 30 km an hour for a whole match.
#
# (`&` means "and", `|` means "or", `~` means "not".)
#
# **Predict:** which check will find the most rows?

# %%
no_movement = (players["knockouts"] > 0) & (players["moved"] == 0)
impossible_headshots = players["headshots"] > players["knockouts"]
walking_speed = players["walked_km"] / (players["minutes_survived"] / 60)      # km per hour
too_fast = walking_speed > 30

print("Knockouts without moving:", no_movement.sum())
print("More headshots than knockouts:", impossible_headshots.sum())
print("Faster than 30 km an hour on foot:", too_fast.sum())
print("The 13 highest walking speeds:", walking_speed.sort_values().tail(13).round().astype(int).tolist())

clean = players[~(no_movement | impossible_headshots | too_fast)].copy()
print("Rows before:", len(players), "| rows left:", len(clean))

# %% [markdown]
# **Change it:** lower the speed limit from `30` to `12` and run the cell. Then set it back to 30 and run it again.
#
# <details><summary>What you should see</summary>
#
# 18 rows without movement, 12 with impossible headshots and 10 that are too fast: 40 rows go, 11,960 are left. Look at the speeds: they climb slowly to 16 km an hour, then jump to 59. A limit anywhere in that gap catches the same 10 rows.
#
# With a limit of 12 km an hour, 41 rows are called too fast. Most of them are ordinary players who ran a lot. That cut throws away good data, so look for the gap before you choose a limit.
#
# </details>

# %% [markdown]
# ## Task 3: Build a clue and split
# On some maps everybody walks a lot, on others hardly at all. So two kilometres can be far in one match and nothing in the next. The finish is a place **within one match**, so a good clue should compare a player with the others in the same match.
#
# `groupby("match")["moved"].rank(pct=True)` does that: in each match it sorts the players by `moved` and writes each one's position as a share. 1.0 moved the furthest of all, 0.5 is the middle. We call the new clue `moved_rank`.
#
# Then split as in practice one: 80% of the players to learn from, 20% locked away.
#
# **Predict:** `minutes_survived` is not on the clues list, on purpose. Why not?

# %%
clean["moved_rank"] = clean.groupby("match")["moved"].rank(pct=True)
per_match = clean.groupby("match")["moved"].mean()
print("Average km moved, calmest match:", round(per_match.min(), 2), "| busiest match:", round(per_match.max(), 2))

clues = ["moved", "items_found", "healing_used", "knockouts", "moved_rank"]    # the video's four, plus ours
X = clean[clues]
y = clean["finish"]
X_learn, X_test, y_learn, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Players to learn from:", len(X_learn), "| test players, locked away:", len(X_test))

# %% [markdown]
# **Change it:** add `"minutes_survived"` to the end of the `clues` list. Run this cell and Task 4. Then take it out again and run both once more.
#
# <details><summary>What you should see</summary>
#
# The average player moves about 0.7 km in the calmest match and about 2.8 km in the busiest, so the same distance means very different things. 9,568 players to learn from, 2,392 locked away.
#
# `minutes_survived` is a leak: sort one match's players by it, and you have the finishing order. With it, the forest's average miss in Task 4 drops from about 0.09 to about 0.04. Too good to be true: look for the leak.
#
# </details>

# %% [markdown]
# ## Task 4: Train and score
# `RandomForestRegressor` is the forest for numbers: it takes the average of its trees' answers. The settings are the video's: 100 trees, and at each question a choice from two random clues (`max_features="sqrt"`: the square root of five, rounded down).
#
# We score it with the average miss (mean absolute error), next to a lazy guess of 0.5 for everyone, one deep tree, and a forest with only the video's four clues. In a 100-player match one place is about 0.01, so a miss of 0.08 is about eight places.
#
# **Predict:** how many places will the new clue, `moved_rank`, win us?

# %%
def grow_and_score(columns, trees=100):
    """Grow a forest on these clues and return it with its average miss on the test players."""
    model = RandomForestRegressor(n_estimators=trees, max_features="sqrt", n_jobs=-1, random_state=0)
    model.fit(X_learn[columns], y_learn)
    return model, mean_absolute_error(y_test, model.predict(X_test[columns]))

lazy_miss = (y_test - 0.5).abs().mean()                                   # guess the middle for everyone
tree = DecisionTreeRegressor(random_state=0).fit(X_learn, y_learn)        # one tree, grown to the end
tree_miss = mean_absolute_error(y_test, tree.predict(X_test))
_, video_miss = grow_and_score(["moved", "items_found", "healing_used", "knockouts"])
forest, forest_miss = grow_and_score(clues)

for name, miss in [("Lazy guess, always 0.5", lazy_miss), ("One deep tree", tree_miss),
                   ("Forest, the video's four clues", video_miss), ("Forest, with moved_rank", forest_miss)]:
    print(name, "| average miss:", round(miss, 3), "| about", round(miss * 100), "places off")

# %% [markdown]
# **Change it:** in the line that makes `forest`, use `grow_and_score(clues, trees=10)`, then `trees=500`. Put it back to `grow_and_score(clues)` before you go on.
#
# <details><summary>What you should see</summary>
#
# The lazy guess is about 25 places off, one deep tree about 12, the forest with the video's clues about 10, and the forest with `moved_rank` about 9. One well-built clue takes the miss from 0.105 to 0.088. (The video's own table is a different one, so its scores differ a little.)
#
# With 10 trees the miss is about 0.093, with 500 about 0.088. Fifty times the trees win about half a place. The clue won three times as much.
#
# </details>

# %% [markdown]
# ## Task 5: Read the ranking, then test it
# The ranking gives every clue its share of the credit. But is a clue with a lot of credit also one you cannot do without? Test it: take one clue away, grow the forest again, and see how much worse it gets.
#
# **Predict:** `moved` will have the second-largest share. How much worse will the forest be without it?

# %%
results = []
for clue, share in zip(clues, forest.feature_importances_):
    others = [c for c in clues if c != clue]
    _, miss_without = grow_and_score(others)
    results.append({"clue": clue, "share": share, "worse_by": (miss_without - forest_miss) * 100})
ranking = pd.DataFrame(results).sort_values("share")
print(ranking.round(2).to_string(index=False))

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
left.barh(ranking["clue"], ranking["share"])
left.set_xlabel("share of the credit")
right.barh(ranking["clue"], ranking["worse_by"], color="tab:orange")
right.set_xlabel("places worse without it")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Change it:** take both movement clues away at once. Add this line at the end:
# `print(round(grow_and_score(["items_found", "healing_used", "knockouts"])[1], 3))`
#
# <details><summary>What you should see</summary>
#
# `moved_rank` comes first (0.45), then `moved` (0.27) and `healing_used` (0.17). But without `moved` the forest gets only about 0.4 places worse, the smallest loss of all, because `moved_rank` tells it nearly the same story. `healing_used` has less credit, and losing it costs more: about one place.
#
# Without both movement clues the miss jumps to about 0.135. So a large share means "the forest used it here", not "the forest needs it". And neither chart says what causes a win: players who last longer simply have more time to move and to heal.
#
# </details>

# %% [markdown]
# ## Task 6: Your turn, build your own clue
# Change the line marked "your turn". It already holds one idea: each player's items, compared with the others in the same match. Can you beat 0.088?

# %%
mine = clean.copy()
mine["my_clue"] = mine.groupby("match")["items_found"].rank(pct=True)     # <-- your turn

my_clues = clues + ["my_clue"]
learn_rows, test_rows = X_learn.index, X_test.index                       # the same split as before
my_forest = RandomForestRegressor(n_estimators=100, max_features="sqrt", n_jobs=-1, random_state=0)
my_forest.fit(mine.loc[learn_rows, my_clues], y_learn)
my_miss = mean_absolute_error(y_test, my_forest.predict(mine.loc[test_rows, my_clues]))
print("Average miss with your clue:", round(my_miss, 3), "| before:", round(forest_miss, 3))

# %% [markdown]
# <details><summary>One solution</summary>
#
# The items clue scores 0.087, hardly a change. Be strict with yourself here: a column of pure random numbers, `np.random.default_rng(0).random(len(mine))`, also gets 0.087. A change that small proves nothing.
#
# Better: did this player drive at all? `(mine["driven_km"] > 0).astype(int)` gets about 0.082. Better still: compare the walking alone with the others, `mine.groupby("match")["walked_km"].rank(pct=True)`, about 0.077, one more place won. Building good clues helps more than adding trees.
#
# </details>
#
# The forest itself is one line of code. The real work is around it: look at your data, keep out leaks, and compare with something simpler.
