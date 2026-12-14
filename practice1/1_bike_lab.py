"""Bike lab: predict how many bikes Washington, D.C. rents out in a day.

Practice pack for "Okay, But How?" with Sam & Mia, practice lesson 1.
The code lines are exactly the ones in the video, in the same five steps:
    1. load the data   2. pick the features   3. split the days
    4. train a model   5. score it on the locked test days
Every line has a comment above it. Three small experiments are waiting at the bottom.

You need Python 3 with numpy and scikit-learn (README.md shows how to install them).
Run it from this folder:
    python 1_bike_lab.py
It should print:
    731
    {'instant': '1', 'dteday': '2011-01-01', ... 'cnt': '985'}
    584 147
    617
    1712
    2012-10-29 22.0 4271

The data, bike_day.csv, is the public "Bike Sharing Dataset" by Hadi Fanaee-T and
Joao Gama (UCI Machine Learning Repository, licence CC BY 4.0). One row per day,
1 January 2011 to 31 December 2012.
"""
# Housekeeping, not in the video: look for bike_day.csv in the same folder as this script,
# wherever you start it from. (In a notebook, leave these two lines out.)
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ======================================================================
# 1. LOAD: read the file into a list of days
# ======================================================================
# Bring in Python's own reader for C S V files (tables saved as plain text, commas between the values).
import csv

# Open the file. "as f" gives the open file a short name, f.
with open("bike_day.csv") as f:
    # Read every row, keep each one as a day, and put all the days in a list called days.
    days = list(csv.DictReader(f))
# How many days are there? len means length. It prints 731: two full years.
print(len(days))

# Print the very first day: 1 January 2011. Every value is still text, in quotes.
print(days[0])
# What the sixteen columns mean:
#   instant     row number: 1, 2, 3 ...
#   dteday      the date, written as text
#   season      1 to 4 (in this file, 1 is winter: late December to late March)
#   yr          the year: 0 = 2011, 1 = 2012
#   mnth        the month, 1 to 12
#   holiday     1 if it was a public holiday, else 0
#   weekday     day of the week: 0 = Sunday ... 6 = Saturday
#   workingday  1 if it was neither a weekend nor a holiday, else 0
#   weathersit  weather type: 1 clear, 2 mist or cloud, 3 light rain or snow, 4 heavy rain or snow
#   temp        temperature, squeezed between 0 and 1 (degrees Celsius = temp * 47 - 8)
#   atemp       "feels like" temperature, squeezed between 0 and 1 (degrees Celsius = atemp * 66 - 16)
#   hum         humidity, 0 to 1
#   windspeed   wind speed, squeezed between 0 and 1
#   casual      rentals that day by riders without a membership
#   registered  rentals that day by members
#   cnt         the count: all rentals that day (casual + registered). This is what we predict.


# ======================================================================
# 2. PICK: the features (the clues) and the label (the answer)
# ======================================================================
# Left out on purpose:
#   cnt                 the answer itself, so it cannot also be a clue
#   casual, registered  they add up to the answer. A clue that already contains the answer is
#                       called a leak: tonight, nobody knows how many people will ride tomorrow.
#   instant             only a row number
#   dteday              the date as text; other columns already hold the month and the weekday
# The eleven feature names (experiments 1 and 3 change this list):
feature_names = [
    "season", "yr", "mnth", "holiday", "weekday", "workingday",  # calendar
    "weathersit", "temp", "atemp", "hum", "windspeed",           # weather
]
# For every day: read its eleven values and turn each one from text into a number (float).
# The result is a table: 731 rows, eleven numbers in each. These are our features.
features = [[float(day[name]) for name in feature_names] for day in days]
# For every day: the count, as a number. These are our answers (the label).
answers = [float(day["cnt"]) for day in days]


# ======================================================================
# 3. SPLIT: 80% of the days to learn from, 20% locked away for the test
# ======================================================================
# scikit-learn is the best-known Python toolbox for machine learning. Bring in its splitter.
from sklearn.model_selection import train_test_split

# It shuffles the days, then hands back FOUR things, in exactly this order:
#   the training features, the test features, the training answers, the test answers.
# (Many tutorials call them X_train, X_test, y_train, y_test: X for features, y for answers.)
# test_size=0.2 sends 20% of the days to the test set.
# random_state=42 fixes the shuffle, so you get the same split every time. Any number works;
# 42 is a programmers' joke from The Hitchhiker's Guide to the Galaxy. (Experiment 2 changes it.)
train_features, test_features, train_answers, test_answers = train_test_split(
    features, answers, test_size=0.2, random_state=42)
# The size of each pile: 584 days to learn from, 147 locked away.
# (20% of 731 is 146.2: scikit-learn rounds the test set up, to 147.)
print(len(train_answers), len(test_answers))


# ======================================================================
# 4. TRAIN: one weight (slope) per feature, plus one intercept
# ======================================================================
# Bring in linear regression: guess = intercept + weight * season + weight * yr + ... (eleven weights).
from sklearn.linear_model import LinearRegression

# Create an empty model.
model = LinearRegression()
# The training: on the 584 training days, find the weights with the lowest cost
# (the smallest average of the squared gaps). For this kind of model it works the answer out
# directly, in one go, instead of walking downhill step by step. Same goal, the lowest cost.
model.fit(train_features, train_answers)


# ======================================================================
# 5. SCORE: only now do we unlock the test days
# ======================================================================
# One guess for each of the 147 test days.
guesses = model.predict(test_features)
# Bring in the scorer.
from sklearn.metrics import mean_absolute_error
# The average miss: each gap between a guess and the real count, too high or too low doesn't
# matter, averaged over the test days. (Training used the cost, in bikes squared; this is in bikes.)
miss = mean_absolute_error(test_answers, guesses)
# Prints 617: on days it has never seen, the model is off by about 617 bikes on average.
print(round(miss))

# Is 617 good? Compare it with a lazy guess.
# The average count of the training days (about 4,561).
average = sum(train_answers) / len(train_answers)
# That same guess, repeated once for every test day.
lazy_guesses = [average] * len(test_answers)
# Scored the same way: prints 1712. Our model cuts that by almost two thirds.
print(round(mean_absolute_error(test_answers, lazy_guesses)))


# ======================================================================
# Extra (the video mentions it): which test day did the model miss worst?
# ======================================================================
# The position of the test day with the biggest gap.
worst = abs(guesses - test_answers).argmax()
# Where that day sits in the full table, so we can look up its date.
row = features.index(test_features[worst])
# Prints: 2012-10-29 22.0 4271. Only 22 bikes went out; the model guessed about 4,271.
# Hurricane Sandy hit the East Coast that day. None of the eleven features says "hurricane".
print(days[row]["dteday"], test_answers[worst], round(guesses[worst]))


# ======================================================================
# Three small experiments. Change one thing, run the script again, compare.
# Put it back afterwards.
# ======================================================================
# Experiment 1 - the leak.
#   Add "casual", "registered" to feature_names and run again.
#   What is the average miss now? Why would this model be useless tomorrow morning?
#
# Experiment 2 - another shuffle.
#   Change random_state=42 to 7, then to 1. Same data, same model, different test days.
#   How far does the score move? What does that tell you about one single test score?
#
# Experiment 3 - fewer clues.
#   Make the list just ["temp"] and run. Then ["temp", "yr"]. Then all eleven again.
#   How much does each step help? Why might the year matter so much?
#   To see each feature's weight (its slope), add this line at the very end:
#       print([(name, round(weight)) for name, weight in zip(feature_names, model.coef_)])
#
# Answers are in 2_Worksheet.md.
