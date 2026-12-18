# %% [markdown]
# # Practice 1: Predicting bike-sharing demand
# From "Okay, But How?" with Sam and Mia.
#
# This is the script from the video, with a plain comment on every line. Run the cells from top to bottom: click a cell, then press Shift+Enter. Nothing here can break. If you get lost, run everything again from the top.
#
# - **Part 1** is the script: load, pick the features, split, train, score.
# - **Part 2** has three small experiments. Each one changes one thing.
# - **Going further** is optional, and harder.
#
# The data is the Bike Sharing Dataset by Hadi Fanaee-T and Joao Gama, UCI Machine Learning Repository, CC BY 4.0.

# %%
import os, urllib.request                                  # tools to check for a file, and to download one
if not os.path.exists("bike_day.csv"):                     # in Colab the file is not there yet ...
    urllib.request.urlretrieve("https://raw.githubusercontent.com/shadowhocipher-sketch/okay-but-how/main/practice1/bike_day.csv",
                               "bike_day.csv")             # ... so fetch the copy that sits next to this notebook
print("bike_day.csv is ready")                             # say that the file is there

# %% [markdown]
# ## Part 1: the script from the video
# ### Load
# The file is a table saved as plain text: one line per day, with commas between the values.

# %%
import csv                                                 # Python's own CSV reader

with open("bike_day.csv") as f:                            # open the file
    days = list(csv.DictReader(f))                         # read every row, and keep it as one day, in a list called days
print(len(days))                                           # how many days

# %% [markdown]
# You should see **731**: two full years, 2011 and 2012. Now the very first day.

# %%
print(days[0])                                             # the first day, with every column

# %% [markdown]
# It is 1 January 2011. `weekday` 6 is a Saturday, `weathersit` 2 is mist, and `temp` is squeezed between 0 and 1: 0.344 times 47, minus 8, is about 8 degrees Celsius. At the end, `casual` 331 plus `registered` 654 make the count, `cnt`: 985 rentals.
#
# Notice the quotes: `'985'`. The CSV reader gives you text, not numbers.
#
# ### Pick the features
# `cnt` is the label, the answer we want. `casual` and `registered` add up to it, so they would leak the answer. `instant` is a row number and `dteday` is the date as text. Eleven columns are left: six about the calendar, five about the weather.

# %%
feature_names = [                                          # the eleven clues
    "season", "yr", "mnth", "holiday", "weekday", "workingday",  # calendar
    "weathersit", "temp", "atemp", "hum", "windspeed",           # weather
]                                                          # end of the list
features = [[float(day[name]) for name in feature_names] for day in days]  # every day's eleven clues, from text to numbers
answers = [float(day["cnt"]) for day in days]              # every day's count, from text to a number

# %% [markdown]
# ### Split
# 20% of the days are locked away for the test. The split hands back four things, always in this order: training features, test features, training answers, test answers.

# %%
from sklearn.model_selection import train_test_split      # the splitter, from scikit-learn

train_features, test_features, train_answers, test_answers = train_test_split(  # four things come back, in this order
    features, answers, test_size=0.2, random_state=42)    # 20% of the days to the test set; 42 fixes the shuffle
print(len(train_answers), len(test_answers))               # the size of each pile

# %% [markdown]
# You should see **584 147**. 20% of 731 is 146.2, and scikit-learn rounds the test set up.
#
# ### Train
# Linear regression gives each feature its own weight, plus one intercept, the starting amount. `fit` finds the weights with the lowest cost: the smallest average of the squared gaps.

# %%
from sklearn.linear_model import LinearRegression         # the straight-line model

model = LinearRegression()                                 # an empty model
model.fit(train_features, train_answers)                   # the training: it looks at the 584 training days only

# %% [markdown]
# ### Score
# Now, and only now, we unlock the test days. The average miss (mean absolute error) takes each gap between a guess and the real count, ignores whether it was too high or too low, and averages them.

# %%
guesses = model.predict(test_features)                     # one guess for each of the 147 test days
from sklearn.metrics import mean_absolute_error           # the average miss
miss = mean_absolute_error(test_answers, guesses)          # compare the guesses with the real counts
print(round(miss))                                         # the average miss, in bikes

# %% [markdown]
# You should see **617** bikes. Is that good? Compare it with a lazy guess: the training days' average, every day.

# %%
average = sum(train_answers) / len(train_answers)          # the average count of the training days
lazy_guesses = [average] * len(test_answers)               # the same guess for every test day
print(round(mean_absolute_error(test_answers, lazy_guesses)))  # scored the same way as the model

# %% [markdown]
# You should see **1712**. The model cuts that by almost two thirds.
#
# Which day did it get most wrong? These are the three extra lines from the video.

# %%
gaps = [abs(real - guess) for real, guess in zip(test_answers, guesses)]  # how far off the model was on each test day
worst = gaps.index(max(gaps))                              # the place of the biggest miss in that list
print(days[features.index(test_features[worst])]["dteday"], test_answers[worst], round(guesses[worst]))  # its date, real count, guess

# %% [markdown]
# You should see **2012-10-29 22.0 4271**: the day Hurricane Sandy hit the East Coast. Only 22 bikes went out, and the model guessed about 4,270. None of the eleven features says "hurricane".
#
# ## Part 2: three small experiments
# Each cell below repeats the script from the split to the score, in one go. Run it once as it is: you get 617 again. Then make the one change, guess the result, and run it again.
#
# ### Experiment 1: put the leak back
# **Change:** in the first line, replace `[]` with `["casual", "registered"]`.
#
# **Predict:** how far off will the model be? Would you want this model?

# %%
extra = []                                                 # <-- the one change: ["casual", "registered"]
my_names = feature_names + extra                           # the eleven clues, plus any extra ones
my_features = [[float(day[name]) for name in my_names] for day in days]  # every day's clues, as numbers
my_train_features, my_test_features, my_train_answers, my_test_answers = train_test_split(  # the same split ...
    my_features, answers, test_size=0.2, random_state=42)  # ... as in the video
my_model = LinearRegression()                              # a new, empty model
my_model.fit(my_train_features, my_train_answers)          # train it
print(round(mean_absolute_error(my_test_answers, my_model.predict(my_test_features))))  # its average miss

# %% [markdown]
# <details><summary>What you should see</summary>
#
# **0** bikes off. The model learns to add the two columns up. It is also useless: tonight nobody knows how many people will ride tomorrow, and that is the very number we want. A clue that already contains the answer is a leak.
#
# </details>
#
# ### Experiment 2: mix up the order
# **Change:** in the first line, swap the last two names, so it reads `my_train_features, my_test_features, my_test_answers, my_train_answers = ...`
#
# **Predict:** will Python stop you?

# %%
my_train_features, my_test_features, my_train_answers, my_test_answers = train_test_split(  # <-- the one change: swap the last two
    features, answers, test_size=0.2, random_state=42)    # the video's split
my_model = LinearRegression()                              # a new, empty model
my_model.fit(my_train_features, my_train_answers)          # train it
print(round(mean_absolute_error(my_test_answers, my_model.predict(my_test_features))))  # its average miss

# %% [markdown]
# <details><summary>What you should see</summary>
#
# A red error. Its last line says `ValueError: Found input variables with inconsistent numbers of samples: [584, 147]`. The model got the clues of 584 days but only 147 answers. Here Python caught the mix-up.
#
# It does not always. Swap both pairs, test before training, and there is no error at all: the model quietly learns from the 147 test days and is scored on the 584 others (682 bikes off). Features before answers, training before test.
#
# </details>
#
# ### Experiment 3: another shuffle
# **Change:** replace `42` with `7`.
#
# **Predict:** will the piles change size? Will the score change?

# %%
seed = 42                                                  # <-- the one change: 7
my_train_features, my_test_features, my_train_answers, my_test_answers = train_test_split(  # the same features and answers ...
    features, answers, test_size=0.2, random_state=seed)  # ... shuffled with another number
print(len(my_train_answers), len(my_test_answers))         # the size of each pile
my_model = LinearRegression()                              # a new, empty model
my_model.fit(my_train_features, my_train_answers)          # train it
print(round(mean_absolute_error(my_test_answers, my_model.predict(my_test_features))))  # its average miss

# %% [markdown]
# <details><summary>What you should see</summary>
#
# Still **584 147**, but **770** bikes off instead of 617. Any number works, but each number locks away different days, and some days are harder to guess than others. With 1 you get 567. So compare two models only on the same split, and use the same number as someone else to get their result.
#
# </details>
#
# ## Going further (optional)
# Two harder questions. They use the variables from Part 1, so run Part 1 first.
#
# ### Where does it miss?
# 617 is an average over very different days. Split it by weather: 1 is clear, 2 is mist, 3 is light rain or snow. `weathersit` is in position 6 of each row (Python counts from 0).
#
# **Predict:** for which weather does the model miss most? And how many test days stand behind each average?

# %%
for weather in [1, 2, 3]:                                  # clear, mist, light rain or snow
    here = [gap for gap, row in zip(gaps, test_features) if row[6] == weather]  # the misses on days with this weather
    print(weather, len(here), round(sum(here) / len(here)))  # weather type, how many test days, average miss

# %% [markdown]
# <details><summary>What you should see</summary>
#
# Clear: 96 days, 561 bikes off. Mist: 48 days, 626. Light rain or snow: 2,269, but from only 3 days, and one of them is Hurricane Sandy. Three days are too few to judge the model on bad weather. Always look at how many days stand behind an average.
#
# </details>
#
# ### Learn 2011, predict 2012
# The shuffle mixed the two years, so for almost every test day the model had studied days from the same month. In real life you stand at the end of 2011 and want 2012. So split by time instead. `yr` is in position 1: 0 for 2011, 1 for 2012.
#
# **Predict:** will the average miss be smaller than 617, about the same, or much bigger?

# %%
features_2011 = [row for row in features if row[1] == 0]   # the clues of every day in 2011
answers_2011 = [a for row, a in zip(features, answers) if row[1] == 0]  # their counts
features_2012 = [row for row in features if row[1] == 1]   # the clues of every day in 2012
answers_2012 = [a for row, a in zip(features, answers) if row[1] == 1]  # their counts, locked away
year_model = LinearRegression()                            # a new, empty model
year_model.fit(features_2011, answers_2011)                # it learns from 2011 only
guesses_2012 = year_model.predict(features_2012)           # one guess for every day of 2012
print(len(answers_2011), len(answers_2012), round(mean_absolute_error(answers_2012, guesses_2012)))  # days, days, average miss
too_low = sum(guess < real for guess, real in zip(guesses_2012, answers_2012))  # how many days it guessed too low
print(round(too_low / len(answers_2012), 2))               # as a share of all 2012 days

# %% [markdown]
# <details><summary>What you should see</summary>
#
# 365 days to learn from, 366 to guess, and **2,126** bikes off: more than three times 617. 95% of the days are guessed too low. An average day went from about 3,400 rentals in 2011 to about 5,600 in 2012, and a model that only saw 2011 cannot know that. (In 2011 `yr` is always 0, so it learns nothing from it.)
#
# Both scores are honest, but they answer different questions. 617 says how well the model fills gaps inside two years it knows. 2,126 says how well it looks ahead. If you want to predict the future, test on the future.
#
# </details>
#
# If you keep one sentence from today, keep this one: give the model only clues you'd know in advance, and score it only on days it has never seen.
