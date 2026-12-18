# %% [markdown]
# # Practice 2: Airline customer value with K-means
# From "Okay, But How?" with Sam and Mia.
#
# This is the script from the video, with a plain comment on every line. Run the cells from top to bottom: click a cell, then press Shift+Enter. Nothing here can break. If you get lost, run everything again from the top.
#
# - **Part 1** is the script: look, set the extreme members aside, build five features, scale, choose K, run, read, and check.
# - **Part 2** has four small experiments. Each one changes one thing.
# - **Going further** is optional, and harder.
#
# ## The made-up table
# Cloudberry Air is not a real airline, and no member is a real person. This cell fetches the same table as in the video: 4,006 made-up members, each drawn at random from one of five hidden kinds of traveler, with plenty of noise, plus six extreme members. (The second file holds the hidden kinds. You only need it for the last task.)

# %%
import os, urllib.request                                # tools to check for a file, and to download one
for name in ["cloudberry_members.csv", "hidden_kinds.csv"]:  # the tables for this practice
    if not os.path.exists(name):                         # in Colab it is not there yet ...
        urllib.request.urlretrieve("https://raw.githubusercontent.com/shadowhocipher-sketch/okay-but-how/main/practice2/" + name, name)  # ... so fetch it
print("ready")                                           # say that the files are there

# %% [markdown]
# ## Part 1: the script from the video
# ### Look at the table

# %%
import csv                                               # Python's own CSV reader

with open("cloudberry_members.csv") as f:                # open the file
    members = list(csv.DictReader(f))                    # read every row, and keep it as one member, in a list
print(len(members))                                      # how many members
print(members[0])                                        # the first member

# %% [markdown]
# You should see **4006** members. The first one joined on 23 July 2026, lives in North America and is 50. The last flight was on 16 November, about two weeks before the table was taken. In the last two years: 4 flights, 8,909 km, and 53% off the full fare, on average.
#
# ### Set the extreme members aside

# %%
flights = sorted(int(m["flights"]) for m in members)     # everyone's flight count, smallest first
print(flights[-8:])                                      # the eight biggest
members = [m for m in members if int(m["flights"]) < 150]  # keep only members with fewer than 150 flights
print(len(members))                                      # how many are left

# %% [markdown]
# You should see **[75, 81, 163, 185, 195, 220, 238, 256]**, then **4000**. Six people with a flight every few days are not a group to plan offers for. The airline could call them.
#
# ### Five numbers about how people fly
# The member number is a label. Home region and age describe who people are, not how they fly, so they stay out. The two dates become numbers: years as a member, and months since the last flight, both counted back from the day the table was taken.

# %%
from datetime import date                                # to work with dates

today = date(2026, 12, 1)                                # the day the table was taken
rows = []                                                # one row of five numbers per member
for m in members:                                        # go through the members one by one
    years = (today - date.fromisoformat(m["joined"])).days / 365          # years as a member
    months = (today - date.fromisoformat(m["last_flight"])).days / 30.4   # months since the last flight
    rows.append([years, months, float(m["flights"]),     # years, months, flights ...
                 float(m["km"]), float(m["discount"])])  # ... kilometers and discount, as numbers

# %% [markdown]
# Five features, and no label: nobody tells us which group anyone is in. That makes it clustering.
#
# ### First, without scaling
# `n_init=10` means ten different starts, keeping the tightest. It is written out because its default changed between versions of scikit-learn.

# %%
from sklearn.cluster import KMeans                       # K-means, from scikit-learn

raw = KMeans(n_clusters=5, n_init=10, random_state=0).fit(rows)  # five groups on the raw numbers
for center in raw.cluster_centers_:                      # each group's center ...
    print(center.round(1).tolist())                      # ... in years, months, flights, km and % off

# %% [markdown]
# Look at the fourth number, the kilometers: from about 4,300 to about 90,000. Every other number is tiny next to them. Here are the few extra lines from the video: for each group, its smallest and its biggest km.

# %%
for g in range(5):                                       # for each group
    kms = [row[3] for row, label in zip(rows, raw.labels_) if label == g]  # the km of its members (km is in position 3)
    print(g, len(kms), min(kms), max(kms))               # group, members, smallest km, biggest km
biggest = [row for row, label in zip(rows, raw.labels_) if label == 0]     # group 0, the biggest slice
print(sum(row[0] < 1 for row in biggest), sum(row[1] > 12 for row in biggest))  # joined under a year ago; no flight for over a year

# %% [markdown]
# Put the groups in order of km: 300 to 9,478, then 9,488 to 25,387, 25,528 to 47,291, 47,347 to 73,752, and 74,277 to 138,924. No overlap: every group is one unbroken slice of km. Only one number decided.
#
# Inside the biggest slice, group 0 with 2,113 members: **771** joined less than a year ago, and **905** have not flown for over a year. One group needs a welcome, the other a reason to come back.
#
# ### Scale

# %%
from sklearn.preprocessing import StandardScaler         # the standard scaler

scaler = StandardScaler()                                # an empty scaler
scaled = scaler.fit_transform(rows)                      # each number becomes steps above or below its column's average

# %% [markdown]
# There is no test set here: a test set is for checking answers, and nobody gave us any. So we scale with all 4,000 members.
#
# ### Choose K
# For each K, the spread (scikit-learn calls it inertia): every member's squared distance to its center, added up.

# %%
for k in range(1, 9):                                    # K from 1 up to 8: Python stops before the 9
    model = KMeans(n_clusters=k, n_init=10, random_state=0)  # K groups, ten starts
    model.fit(scaled)                                    # run it on the scaled numbers
    print(k, round(model.inertia_))                      # K, and the spread

# %% [markdown]
# You should see 20000, 13226, 7925, 5684, **4331**, 3873, 3484, 3165. The first drops are huge, but it keeps bending until 5, and after 5 each extra group buys very little. The use decides too: say the marketing team can run five campaigns. We take five.
#
# ### Run it, and read the groups

# %%
model = KMeans(n_clusters=5, n_init=10, random_state=0)  # five groups, ten starts, the video's random state
groups = model.fit_predict(scaled)                       # a group number, 0 to 4, for every member

centers = scaler.inverse_transform(model.cluster_centers_)  # undo the scaling: centers in real units again
for g in range(5):                                       # for each group
    print(g, sum(groups == g), centers[g].round(1).tolist())  # group, members, center

# %% [markdown]
# Each line: group, members, then years, months, flights, km and % off. The names are ours; the code only knows 0 to 4.
#
# | Group | What stands out | Name | One action |
# |---|---|---|---|
# | 0 | 1,013 members, 45% off | deal hunters (the first member is here) | an alert when seats go on sale |
# | 1 | 451 members, 47 flights, last one under three weeks ago, 6% off | regulars | priority boarding, no discounts |
# | 2 | 849 members who joined about 8 months ago | newcomers | a welcome offer for a second trip |
# | 3 | 720 members, 5 flights but about 36,000 km | long-haul visitors | offers before the holidays |
# | 4 | 967 members for 10 years, last flight 17 months ago | drifting away | a come-back offer |
#
# ### Can we trust them?
# The adjusted Rand score ignores the group numbers. It only asks who ends up together. 1.0 means the very same members, every time.

# %%
from sklearn.metrics import adjusted_rand_score          # compares two groupings

for seed in [1, 2, 3]:                                   # three other random states
    again = KMeans(n_clusters=5, n_init=10, random_state=seed)  # the same K-means, other starts
    print(adjusted_rand_score(groups, again.fit_predict(scaled)))  # 1.0: the same members together

# %% [markdown]
# You should see **1.0** three times. Every group has hundreds of members, a rerun finds the same groups, and each group leads to a different action. There is no accuracy score: nobody gave the answers. The real test comes later: do the offers work?
#
# ## Part 2: four small experiments
# Each cell below repeats the steps it needs. Run it once as it is: you get the video's result. Then make the one change, guess the result, and run it again.
#
# ### Experiment 1: keep the extreme members
# **Change:** replace `150` with `1000`, so nobody is set aside.
#
# **Predict:** what will K-means do with the six members who fly every few days?

# %%
limit = 150                                              # <-- the one change: 1000
with open("cloudberry_members.csv") as f:                # open the file again
    everyone = list(csv.DictReader(f))                   # all 4,006 members
kept = [m for m in everyone if int(m["flights"]) < limit]  # keep members with fewer flights than the limit
my_rows = [[(today - date.fromisoformat(m["joined"])).days / 365,        # years as a member
            (today - date.fromisoformat(m["last_flight"])).days / 30.4,  # months since the last flight
            float(m["flights"]), float(m["km"]), float(m["discount"])]   # flights, km and % off
           for m in kept]                                # one row for every kept member
my_scaler = StandardScaler()                             # a new scaler
my_scaled = my_scaler.fit_transform(my_rows)             # scale the new rows
my_model = KMeans(n_clusters=5, n_init=10, random_state=0)  # five groups, as in the video
my_groups = my_model.fit_predict(my_scaled)              # a group for every member
my_centers = my_scaler.inverse_transform(my_model.cluster_centers_)  # centers in real units
for g in range(5):                                       # for each group
    print(g, sum(my_groups == g), my_centers[g].round(1).tolist())  # group, members, center

# %% [markdown]
# <details><summary>What you should see</summary>
#
# One group of only **6** members, with about 210 flights and almost 490,000 km. K-means spends a whole group on them. With one group gone, the newcomers fold in with the deal hunters: a group of 1,821. Six people are not a group to plan offers for, so set them aside first.
#
# </details>
#
# ### Experiment 2: one start instead of ten
# **Change:** replace `10` with `1`.
#
# **Predict:** will one start find groups as tight as ten starts?

# %%
starts = 10                                              # <-- the one change: 1
my_model = KMeans(n_clusters=5, n_init=starts, random_state=0)  # five groups, this many starts
my_groups = my_model.fit_predict(scaled)                 # run it on the video's scaled numbers
print(round(my_model.inertia_))                          # the spread: smaller is tighter
print(sorted(int(sum(my_groups == g)) for g in range(5)))  # the group sizes, smallest first
print(round(adjusted_rand_score(groups, my_groups), 2))  # 1.0 means the same groups as the video

# %% [markdown]
# <details><summary>What you should see</summary>
#
# With ten starts: 4331, the video's groups, and 1.0. With one start: a spread of **5226**, and the sizes change. One group of 1,842 mixes the newcomers with the deal hunters, and the score drops to 0.63. A single start can get stuck. Ten starts, keeping the tightest, avoid that.
#
# </details>
#
# ### Experiment 3: four groups, or six
# **Change:** replace `5` with `4`. Then try `6`.
#
# **Predict:** which groups will merge with four? Which one will split with six?

# %%
k = 5                                                    # <-- the one change: 4, then 6
my_model = KMeans(n_clusters=k, n_init=10, random_state=0)  # k groups, ten starts
my_groups = my_model.fit_predict(scaled)                 # run it on the video's scaled numbers
my_centers = scaler.inverse_transform(my_model.cluster_centers_)  # centers in real units
for g in range(k):                                       # for each group
    print(g, sum(my_groups == g), my_centers[g].round(1).tolist())  # group, members, center

# %% [markdown]
# <details><summary>What you should see</summary>
#
# With 4, the newcomers fold in with the deal hunters: one group of 1,842, 3 years in the club and 37% off, an average of two kinds of people that fits neither. With 6, the drifting group splits in two: 484 members with about 7 years in the club and 485 with about 13, both with a last flight about 17 months ago. Another K tells another story.
#
# </details>
#
# ### Experiment 4: put age in
# Mia asked: older people surely fly differently, so why leave age out?
#
# **Change:** replace `[]` with `["age"]`, so every member gets a sixth number.
#
# **Predict:** will the groups split by age?

# %%
extra = []                                               # <-- the one change: ["age"]
my_rows = [row + [float(m[name]) for name in extra] for row, m in zip(rows, members)]  # five numbers, plus any extra ones
my_scaler = StandardScaler()                             # a new scaler
my_scaled = my_scaler.fit_transform(my_rows)             # scale the new rows
my_model = KMeans(n_clusters=5, n_init=10, random_state=0)  # five groups, as in the video
my_groups = my_model.fit_predict(my_scaled)              # a group for every member
my_centers = my_scaler.inverse_transform(my_model.cluster_centers_)  # centers in real units
for g in range(5):                                       # for each group
    print(g, sum(my_groups == g), my_centers[g].round(1).tolist())  # group, members, center
print(round(adjusted_rand_score(groups, my_groups), 2))  # 1.0 means the same groups as the video

# %% [markdown]
# <details><summary>What you should see</summary>
#
# Almost the same five groups: the score is **0.98**. The last number of each center is the average age, and it is between 43 and 45 in every group. In this made-up table age has nothing to do with flying, so it changes little. In real data it might, and then the groups could split by age instead of by flying. That is why the video leaves age out, and checks each group's ages afterwards.
#
# </details>
#
# ## Going further (optional)
# Two harder questions. They use the variables from Part 1, so run Part 1 first.
#
# ### Does the unit decide?
# Without scaling, kilometers decided everything. What if you count them in thousands instead?
#
# **Predict:** same members, same distances, only another unit. Will you get the same groups?

# %%
in_thousands = [[r[0], r[1], r[2], r[3] / 1000, r[4]] for r in rows]  # the same rows, with km counted in thousands
other = KMeans(n_clusters=5, n_init=10, random_state=0).fit(in_thousands)  # K-means without scaling, as before
print(sorted(int(sum(raw.labels_ == g)) for g in range(5)))  # group sizes with km in km
print(sorted(int(sum(other.labels_ == g)) for g in range(5)))  # group sizes with km in thousands
print(round(adjusted_rand_score(raw.labels_, other.labels_), 2))  # 1.0 would mean the same groups

# %% [markdown]
# <details><summary>What you should see</summary>
#
# Sizes 133, 361, 482, 911 and 2,113 in km, but 185, 279, 564, 1,289 and 1,683 in thousands, and a score of only 0.41. Without scaling, the unit you happen to use decides the groups. After `StandardScaler` every column has an average of 0 and a typical spread of 1, whatever its unit, so the unit no longer matters.
#
# </details>
#
# ### Did K-means find the hidden kinds?
# The table was made up from five hidden kinds, and K-means never saw them. With real customers you cannot check this. Here you can.
#
# **Predict:** out of every 100 members, how many land in a group with mostly their own kind?

# %%
from collections import Counter                          # counts things
hidden_kind = [row["kind"] for row in csv.DictReader(open("hidden_kinds.csv"))]  # every member's hidden kind, from the second file
kinds = [kind for kind in hidden_kind if kind != "extreme"]  # the hidden kind of the 4,000 members, in the same order
for g in range(5):                                       # for each of the video's five groups
    print(g, Counter(kind for kind, group in zip(kinds, groups) if group == g).most_common())  # the hidden kinds inside it

# %% [markdown]
# <details><summary>What you should see</summary>
#
# Each group is mostly one kind: group 0 holds 984 "bargain" members, group 1 all 451 of its members are "frequent", group 2 holds 772 "new", group 3 holds 687 "far home", group 4 holds 960 "lapsing". That is 3,854 of 4,000, about 96 in every 100. The rest sit near a border, like the 52 bargain hunters who look like newcomers. Real customers do not come in neat kinds, so expect less there.
#
# </details>
#
# If you keep one sentence from today, keep this one: scale first, choose K with the elbow and the use, and read the centers in real units, so every group gets a name and an action.
