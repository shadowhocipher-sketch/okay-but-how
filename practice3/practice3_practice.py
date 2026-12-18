# %% [markdown]
# # Practice 3: Predicting player rankings with a random forest
# From "Okay, But How?" with Sam and Mia.
#
# In a battle-royale video game, one hundred players drop onto an island, and the last one still in the game wins. A random forest guesses where each player finished, from their numbers in one match.
#
# This is the script from the video, with a plain comment on every line. Run the cells from top to bottom: click a cell, then press Shift+Enter. Nothing here can break. If you get lost, run everything again from the top.
#
# - **Part 1** is the script: load and look, clean, pick the features, split, train, score, read.
# - **Part 2** has four small experiments. Each one changes one thing.
# - **Going further** is optional, and harder.
#
# ## The made-up matches
# No real game and no real player is in this table. This cell fetches the same matches as in the video: sixty made-up matches with one hundred players each. Hidden skill and luck decide the finishing order, and the other numbers grow with the time each player lasted. Like real game data, it also has a few impossible rows, planted on purpose.

# %%
import os, urllib.request                                # tools to check for a file, and to download one
for name in ["matches.csv"]:                             # the table for this practice
    if not os.path.exists(name):                         # in Colab it is not there yet ...
        urllib.request.urlretrieve("https://raw.githubusercontent.com/shadowhocipher-sketch/okay-but-how/main/practice3/" + name, name)  # ... so fetch it
print("ready")                                           # say that the file is there

# %% [markdown]
# ## Part 1: the script from the video
# ### Load and look

# %%
import pandas as pd                                       # pandas, the best-known Python toolbox for tables
players = pd.read_csv("matches.csv")                      # read the file into a table called players
print(players.shape)                                      # rows and columns
print(players.head())                                     # the first five rows

# %% [markdown]
# You should see **(6000, 8)**: 6,000 rows, one per player, and 8 columns. `match` is which game it was. Then kilometers walked and driven, `items_found` (gear picked up), `healing_used` (how often they healed), `knockouts` (opponents they put out of the game), `minutes_survived`, and `finish`, the answer we want: 0 means first out, 1 means the winner, 0.5 means you outlasted half the players.
#
# Look at the third row: 0 km walked, 0 km driven, and 4 knockouts. In a fair game you cannot put four players out without moving.
#
# ### Remove the impossible rows

# %%
players["moved_km"] = players["walked_km"] + players["driven_km"]   # a new column: km walked plus km driven
odd = (players["knockouts"] > 0) & (players["moved_km"] == 0)       # at least one knockout and no movement at all (& means and)
print(odd.sum())                                                     # how many odd rows
players = players[~odd]                                              # keep every row that is not odd (~ means not)

# %% [markdown]
# You should see **18**. Zero movement with zero knockouts stays: those players were out the moment they landed.
#
# ### Pick the features
# `moved_km` stands in for walked and driven. `minutes_survived` stays out on purpose: sort one match by it, and you have the finishing order. It is a leak, like casual and registered in practice one.

# %%
feature_names = ["moved_km", "items_found", "healing_used", "knockouts"]   # the four clues
features = players[feature_names]                                   # the clue columns
answers = players["finish"]                                         # the answer we want

# %% [markdown]
# ### Split
# As in practice one: 80% of the players to learn from, 20% locked away.

# %%
from sklearn.model_selection import train_test_split               # the splitter, from scikit-learn
train_features, test_features, train_answers, test_answers = train_test_split(  # four things come back, in this order
    features, answers, test_size=0.2, random_state=42)             # 20% to the test set; 42 fixes the shuffle

# %% [markdown]
# ### Grow the forest
# One hundred trees, each from its own random draw of the players. Each question picks from two of the four clues, at random. For a number, the forest takes the average of its trees' answers.

# %%
from sklearn.ensemble import RandomForestRegressor                 # a forest that predicts a number
forest = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0)  # 100 trees, 2 random clues per question
import time                                                        # Python's clock
start = time.time()                                                # note the time
forest.fit(train_features, train_answers)                          # grow all 100 trees
print(round(time.time() - start, 1))                               # how many seconds passed

# %% [markdown]
# Under a second: 0.4 on Sam's computer. With millions of rows it takes much longer.
#
# ### Score
# Now, and only now, we unlock the test players. In a match of 100 players, one place is about 0.01.

# %%
guesses = forest.predict(test_features)                            # one guess per test player: the trees' average
from sklearn.metrics import mean_absolute_error                    # the average miss, as in practice one
print(round(mean_absolute_error(test_answers, guesses), 3))        # how far off, on average

# %% [markdown]
# You should see **0.08**: about eight places off. Now two simpler things, scored the same way.

# %%
lazy_guesses = [0.5] * len(test_answers)                           # the lazy guess: the middle, for every test player
print(round(mean_absolute_error(test_answers, lazy_guesses), 3))   # its average miss
from sklearn.tree import DecisionTreeRegressor                     # one tree that predicts a number
tree = DecisionTreeRegressor(random_state=0)                       # one deep tree, grown to the end
tree.fit(train_features, train_answers)                            # trained on the same players
print(round(mean_absolute_error(test_answers, tree.predict(test_features)), 3))  # its average miss

# %% [markdown]
# You should see **0.255** (about 25 places) and **0.101** (about 10 places). The forest wins by two places on every player, on average: the trees make different mistakes, and in the average many of them cancel out.
#
# ### What did it learn?
# Each clue's share of the credit: how much its questions made the piles less mixed. The shares add up to 1.

# %%
for name, share in zip(feature_names, forest.feature_importances_):  # every clue, with its share
    print(name, round(share, 2))                                   # the clue and its share, rounded

# %% [markdown]
# You should see moved_km **0.55**, items_found 0.05, healing_used 0.3 and knockouts 0.09. Moving comes first, but the ranking shows what was useful for predicting, not what causes a win. Players who last longer have more time to move, and more time to heal.
#
# ## Part 2: four small experiments
# Each cell below repeats the steps it needs. Run it once as it is: you get the video's result. Then make the one change, guess the result, and run it again.
#
# ### Experiment 1: let the leak in
# **Change:** replace `[]` with `["minutes_survived"]`.
#
# **Predict:** how far off will the forest be? Should that clue stay?

# %%
extra = []                                                         # <-- the one change: ["minutes_survived"]
my_names = feature_names + extra                                   # the four clues, plus any extra ones
my_train_features, my_test_features, my_train_answers, my_test_answers = train_test_split(  # the same split ...
    players[my_names], answers, test_size=0.2, random_state=42)    # ... with these clues
my_forest = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0)  # the video's forest
my_forest.fit(my_train_features, my_train_answers)                 # grow it
print(round(mean_absolute_error(my_test_answers, my_forest.predict(my_test_features)), 3))  # its average miss

# %% [markdown]
# <details><summary>What you should see</summary>
#
# **0.013**, about one place off. Too good to be true: minutes survived is the finish written as a time, and while a match is still running nobody knows it. When a score is too good to be true, look for the leak.
#
# </details>
#
# ### Experiment 2: fewer trees, or more
# **Change:** replace `100` with `10`. Then try `500`.
#
# **Predict:** how much does the score change? And the time?

# %%
trees = 100                                                        # <-- the one change: 10, then 500
my_forest = RandomForestRegressor(n_estimators=trees, max_features=2, random_state=0)  # this many trees
start = time.time()                                                # note the time
my_forest.fit(train_features, train_answers)                       # grow them on the video's training players
print(round(time.time() - start, 2))                               # seconds
print(round(mean_absolute_error(test_answers, my_forest.predict(test_features)), 3))  # average miss

# %% [markdown]
# <details><summary>What you should see</summary>
#
# 10 trees: **0.082**, in a blink. 500 trees: **0.08**, the same as 100. Five times the trees, about three times the wait: a little over a second on Sam's computer. More trees make the average steadier and rarely hurt, but past a hundred or so you mostly pay in time.
#
# </details>
#
# ### Experiment 3: keep the odd rows
# The cell asks the forest about a player who never moved but has 9 items, 3 healings and 4 knockouts: the third row of the table.
#
# **Change:** replace `True` with `False`, so the 18 odd rows stay in.
#
# **Predict:** where will the forest put this player?

# %%
remove_odd = True                                                  # <-- the one change: False
table = pd.read_csv("matches.csv")                                 # read the file again
table["moved_km"] = table["walked_km"] + table["driven_km"]        # the new column again
if remove_odd:                                                     # only when we clean ...
    table = table[~((table["knockouts"] > 0) & (table["moved_km"] == 0))]  # ... drop the odd rows
print(len(table))                                                  # how many rows are used
my_train_features, my_test_features, my_train_answers, my_test_answers = train_test_split(  # the video's split
    table[feature_names], table["finish"], test_size=0.2, random_state=42)  # of this table
my_forest = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0)  # the video's forest
my_forest.fit(my_train_features, my_train_answers)                 # grow it
still = pd.DataFrame([[0.0, 9, 3, 4]], columns=feature_names)      # never moved; 9 items, 3 healings, 4 knockouts
print(round(my_forest.predict(still)[0], 2))                       # where the forest thinks this player finished

# %% [markdown]
# <details><summary>What you should see</summary>
#
# Cleaned: 5,982 rows, and the forest puts this player at **0.37**, below the middle. With the odd rows in: 6,000 rows, and **0.83**, near the top. Eighteen rows out of 6,000 were enough to teach the forest that standing still can win a match.
#
# </details>
#
# ### Experiment 4: take moved_km out
# Mia's money was on knockouts.
#
# **Change:** delete `"moved_km", ` from the list in the first line.
#
# **Predict:** which clue takes the top of the ranking now? How much worse is the forest?

# %%
my_names = ["moved_km", "items_found", "healing_used", "knockouts"]  # <-- the one change: delete "moved_km",
my_forest = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0)  # the video's forest
my_forest.fit(train_features[my_names], train_answers)             # grow it on these clues only
print(round(mean_absolute_error(test_answers, my_forest.predict(test_features[my_names])), 3))  # average miss
for name, share in zip(my_names, my_forest.feature_importances_):  # every clue, with its share
    print(name, round(share, 2))                                   # the clue and its share, rounded

# %% [markdown]
# <details><summary>What you should see</summary>
#
# **0.113**, about 11 places off: three places worse. And healing_used takes the top, with **0.68**. Knockouts get only 0.17. Healing, like moving, grows with the time a player lasts, so the forest is still partly reading the clock. The ranking shows what helped, not what causes a win.
#
# </details>
#
# ## Going further (optional)
# Two harder questions. They use the variables from Part 1, so run Part 1 first.
#
# ### An extra clue, and a fair test
# The finish is a place within one match. So compare each player with the others in the same match: `rank(pct=True)` sorts each match's players by km moved and writes each one's position as a share, from near 0 (moved least) to 1.0 (moved most). Then a fair test: a fifth column of pure random numbers.
#
# **Predict:** will the new clue beat the random column by much?

# %%
players["moved_rank"] = players.groupby("match")["moved_km"].rank(pct=True)  # km moved, compared within the match
import numpy as np                                                 # random numbers
players["random"] = np.random.default_rng(0).random(len(players))  # a column of random numbers, for a fair test
for fifth in ["moved_rank", "random"]:                             # try each fifth column in turn
    five = feature_names + [fifth]                                 # the four clues plus this one
    a, b, c, d = train_test_split(players[five], answers, test_size=0.2, random_state=42)  # clues to learn from, test clues, answers, test answers
    my_forest = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0).fit(a, c)  # grow the forest
    print(fifth, round(mean_absolute_error(d, my_forest.predict(b)), 4))  # its average miss

# %% [markdown]
# <details><summary>What you should see</summary>
#
# moved_rank: **0.0775**, down from 0.0805. That looks like a third of a place. But the random column gets **0.0787**: most of the gain comes from having a fifth column at all, which changes the forest's random choices, not from what the clue says. The new clue beats pure noise by about a tenth of a place. Always compare with something simpler, even for your own ideas.
#
# </details>
#
# ### Take one clue away at a time
# The ranking gives each clue a share of the credit. But does the forest need the clues with a big share? Test it: grow the forest without one clue, and see how much worse it gets.
#
# **Predict:** moved_km and moved_rank tell nearly the same story. What happens without moved_km?

# %%
five = feature_names + ["moved_rank"]                              # the four clues plus the new one
a, b, c, d = train_test_split(players[five], answers, test_size=0.2, random_state=42)  # the same split, in the same order
full = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0).fit(a, c)  # the forest with all five
full_miss = mean_absolute_error(d, full.predict(b))                # its average miss
for name, share in zip(five, full.feature_importances_):           # take each clue away in turn
    others = [n for n in five if n != name]                        # every clue but this one
    without = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0).fit(a[others], c)  # grow it again
    worse = mean_absolute_error(d, without.predict(b[others])) - full_miss  # how much bigger the miss is
    print(name, "| share:", round(share, 2), "| places worse without it:", round(worse * 100, 2))

# %% [markdown]
# <details><summary>What you should see</summary>
#
# moved_km has the biggest share, 0.35, yet without it the forest is only 0.06 places worse: moved_rank tells it nearly the same story. healing_used has less credit, 0.22, and losing it costs 1.41 places, the most of all. A big share means "the forest used it here", not "the forest needs it". And neither number says what causes a win.
#
# </details>
#
# If you keep one sentence from today, keep this one: the forest itself is one line of code. The real work is around it: look at your data, keep out leaks, and compare with something simpler.
