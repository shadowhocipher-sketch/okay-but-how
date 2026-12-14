"""Ranking lab: predict where a player finished in a match, with a random forest.

Practice pack for "Okay, But How?" with Sam & Mia, practice lesson 3.
The code lines are exactly the ones in the video, in the same five steps as practice 1, plus one:
    1. load and look   2. pick the features   3. split the players
    4. train a forest  5. score it on the locked test players   6. read the ranking
Every line has a comment above it. A short extra part at the end repeats the other runs the video shows,
and four small experiments are waiting at the very bottom.

The game and its numbers are MADE UP for this lesson (matches.csv comes from 4_make_matches.py).
A battle-royale video game: a hundred players drop onto an island, and the last one still in the game wins.

You need Python 3 with pandas and scikit-learn (README.md shows how to install them).
Run it from this folder:
    python 1_ranking_lab.py
It should print the numbers listed in README.md: 6000 rows, 18 impossible rows, an average miss of 0.08
for the forest, 0.255 for the lazy guess, 0.101 for one deep tree, and the forest's ranking of the clues.
The seconds it takes depend on your computer.
"""
# Housekeeping, not in the video: look for matches.csv in the same folder as this script, wherever you
# start it from, and let pandas print all eight columns side by side. (In a notebook, leave these out.)
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import pandas
pandas.set_option("display.width", 200)
pandas.set_option("display.max_columns", 20)


# ======================================================================
# 1. LOAD AND LOOK: read the table, look at it, remove the impossible rows
# ======================================================================
# Bring in pandas, the best-known Python toolbox for tables. "as pd" gives it a short name, pd.
import pandas as pd
# Read the file into a table called players. One row = one player in one match.
players = pd.read_csv("matches.csv")
# The table's shape: (rows, columns). It prints (6000, 8): sixty made-up matches of a hundred players,
# and eight columns.
print(players.shape)
# The first five rows. What the eight columns mean:
#   match             which match (game) the row comes from: 1 to 60. Just a label, not a clue.
#   walked_km         kilometres the player walked
#   driven_km         kilometres the player drove, in a vehicle
#   items_found       how many items (gear) the player picked up
#   healing_used      how many times the player used healing
#   knockouts         how many opponents this player put out of the game
#   minutes_survived  how long the player stayed in the game
#   finish            where they finished: 0 = first out, 1 = the winner, 0.5 = outlasted half the players.
#                     This is the answer we want to predict (the label).
# Look at the third row (pandas numbers its rows from 0, so it is marked 2): it never moved, yet it has
# four knockouts.
print(players.head())

# A new column, moved_km: kilometres walked plus kilometres driven, for every row at once.
players["moved_km"] = players["walked_km"] + players["driven_km"]
# Mark every row with at least one knockout and no movement at all. & means "and", == means "is equal to".
# (No movement and no knockouts is fine: that player was out the moment they landed.)
# In real game data, rows like these usually mean cheating software or a glitch in the records.
# They were planted in this made-up file on purpose, because real data always has some.
odd = (players["knockouts"] > 0) & (players["moved_km"] == 0)
# How many? True counts as 1, False as 0, so the sum is the number of odd rows. It prints 18.
print(odd.sum())
# Keep every row that is NOT odd (~ means "not"). Left in, each one would teach the forest that standing
# still can win a match. 5982 rows are left.
players = players[~odd]


# ======================================================================
# 2. PICK: the features (the clues) and the label (the answer)
# ======================================================================
# Left out on purpose:
#   finish            the answer itself, so it cannot also be a clue
#   minutes_survived  a LEAK: sort one match's players by it and you get the finishing order,
#                     so it is the answer written as a time. (The video adds it once: the average miss
#                     drops to 0.013, about one place. Too good to be true.) And while a match is still
#                     running, nobody knows it yet.
#   walked_km, driven_km   moved_km stands in for the two of them together
#   match             only a label
# The four feature names (experiments 1, 2 and 4 change this list):
feature_names = ["moved_km", "items_found", "healing_used", "knockouts"]
# Those four columns from the table: our features. (feature_names is a list, so we get all four at once.)
features = players[feature_names]
# The finish column: our answers (the label).
answers = players["finish"]


# ======================================================================
# 3. SPLIT: 80% of the players to learn from, 20% locked away for the test
# ======================================================================
# Bring in scikit-learn's splitter. scikit-learn is the best-known Python toolbox for machine learning.
from sklearn.model_selection import train_test_split
# It shuffles the rows, then hands back FOUR things, in exactly this order:
#   the training features, the test features, the training answers, the test answers.
# test_size=0.2 sends 20% of the players to the test set (1197 of 5982; 4785 are left to learn from).
# random_state=42 fixes the shuffle, so you get exactly the same split as in the video.
train_features, test_features, train_answers, test_answers = train_test_split(
    features, answers, test_size=0.2, random_state=42)


# ======================================================================
# 4. TRAIN: a random forest that predicts a number
# ======================================================================
# Bring in the forest. "Regressor" because it predicts a number (regression); for categories,
# scikit-learn has RandomForestClassifier. "ensemble" means a group that works together.
from sklearn.ensemble import RandomForestRegressor
# Set up the forest:
#   n_estimators=100  a hundred trees (the last part of the video changes this number)
#   max_features=2    each question in each tree may choose from only 2 of our 4 clues, picked at random
#   random_state=0    fixes the chance (each tree's random draw of the players, and the clues offered),
#                     so you grow exactly the forest from the video
# Each tree learns from its own random draw of the training players: same size, drawn with putting back.
forest = RandomForestRegressor(n_estimators=100, max_features=2, random_state=0)
# A forest is slower than one tree, so let's time it. Bring in Python's own clock.
import time
# Note the time now, in seconds.
start = time.time()
# The training: grow all one hundred trees on the training players.
forest.fit(train_features, train_answers)
# How many seconds passed? (Depends on your computer: 0.4 seconds on the computer used for the video.)
print(round(time.time() - start, 1))


# ======================================================================
# 5. SCORE: only now do we unlock the test players
# ======================================================================
# One guess for each test player: the average of the hundred trees' answers.
guesses = forest.predict(test_features)
# Bring in the scorer.
from sklearn.metrics import mean_absolute_error
# The average miss: each gap between a guess and the real finish, too high or too low doesn't matter,
# averaged over the test players. It prints 0.08. One place in a match of a hundred is about 0.01,
# so the forest is about eight places off, on average.
print(round(mean_absolute_error(test_answers, guesses), 3))

# Is 0.08 good? Compare it with a lazy guess: always answer the middle, 0.5, for every test player.
lazy_guesses = [0.5] * len(test_answers)
# Scored the same way: it prints 0.255, about twenty-five places off.
print(round(mean_absolute_error(test_answers, lazy_guesses), 3))

# And compare it with one single tree, grown all the way to the end (no limits, no random draw).
from sklearn.tree import DecisionTreeRegressor
# Set it up; random_state=0 fixes the order in which it tries the clues when two questions are equally good.
tree = DecisionTreeRegressor(random_state=0)
# Train it on the same training players.
tree.fit(train_features, train_answers)
# Score it the same way, on the same test players: it prints 0.101, about ten places off.
print(round(mean_absolute_error(test_answers, tree.predict(test_features)), 3))


# ======================================================================
# 6. READ: the forest's ranking of the clues
# ======================================================================
# feature_importances_ gives each clue a share of the credit: how much its questions made the piles
# less mixed, added up over every question in every tree. The shares add up to 1.
# zip pairs each name with its share; the loop prints them one per line:
#   moved_km 0.55, items_found 0.05, healing_used 0.3, knockouts 0.09
# Careful: this says which clues were USEFUL FOR PREDICTING here, not what CAUSES a good finish.
# Players who last longer simply have more time to move and to heal.
for name, share in zip(feature_names, forest.feature_importances_):
    print(name, round(share, 2))


# ======================================================================
# Extra, not typed out in the video: the other runs the video shows, so you can check them.
# The same steps 2 to 5, packed into one small function, with other clues or another number of trees.
# ======================================================================
def average_miss(names, trees):
    train_f, test_f, train_a, test_a = train_test_split(
        players[names], players["finish"], test_size=0.2, random_state=42)
    clock = time.time()
    f = RandomForestRegressor(n_estimators=trees, max_features=2, random_state=0)
    f.fit(train_f, train_a)
    seconds = time.time() - clock
    return round(mean_absolute_error(test_a, f.predict(test_f)), 3), round(seconds, 2)

# The leak, added once: about one place off. It prints: with minutes_survived (0.013, ...)
print("with minutes_survived", average_miss(feature_names + ["minutes_survived"], 100))
# The number of trees: 10, then 500. It prints: 10 trees (0.082, ...) and 500 trees (0.08, ...).
# The second number is the seconds the training took (on the video's computer: 0.02 and about 1.3).
# The score barely moves past a hundred trees; the seconds grow with the number of trees.
print("10 trees", average_miss(feature_names, 10))
print("500 trees", average_miss(feature_names, 500))


# ======================================================================
# Four small experiments. Change one thing, run the script again, compare.
# Put it back afterwards. Answers are in 2_Worksheet.md.
# ======================================================================
# Experiment 1 - two parts instead of one total.
#   Make the list ["walked_km", "driven_km", "items_found", "healing_used", "knockouts"].
#   Does the average miss change? What happens to the ranking?
#
# Experiment 2 - a leak through the back door.
#   Under the line that makes moved_km, add:
#       players["items_per_minute"] = players["items_found"] / players["minutes_survived"]
#   and add "items_per_minute" to the list (minutes_survived stays OUT). What happens to the score? Why?
#
# Experiment 3 - how many clues per question?
#   Change max_features=2 to max_features=4 (every question may look at all four clues), run,
#   then to max_features=1. Watch the score AND the ranking. Is the ranking a fixed fact about the game?
#
# Experiment 4 - another shuffle.
#   Change random_state=42 in the split to 7, then to 1. How far does the forest's score move?
