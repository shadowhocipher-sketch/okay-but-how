# %% [markdown]
# # Practice 2: Airline customer value with K-means
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

# %% [markdown]
# ## Making up the members
# Cloudberry Air is not a real airline, and no member is a real person. This cell makes up its frequent-flyer club: about 4,000 members drawn at random from five hidden kinds of traveler, with plenty of noise, plus six extreme members who fly every few days. The seed is fixed, so you always get the same table. You do not need to read these two cells: just run them.

# %%
TODAY = pd.Timestamp("2026-12-01")      # the day the table was taken
REGIONS = ["Europe", "Asia", "North America", "South America", "Africa", "Oceania", "Middle East"]
# For each hidden kind: how many members, then years as a member and months since
# the last flight (lowest, highest), then flights, km per flight and percent off
# the full fare (average, typical spread).
KINDS = {"regular":     (480, (3, 15), (0, 1.5), (46, 11), (1300, 350), (6, 4)),
         "deal hunter": (1040, (1, 9), (0.2, 5), (14, 4), (800, 220), (44, 8)),
         "long haul":   (720, (2, 14), (1, 12), (5, 1.5), (7000, 1500), (14, 6)),
         "drifting":    (960, (4, 16), (11, 23), (3, 1.5), (1300, 500), (24, 9)),
         "newcomer":    (812, (0.05, 1), (0, 3), (3, 1.5), (1300, 500), (28, 10)),
         "extreme":     (6, (8, 20), (0, 0.5), (200, 30), (2600, 300), (2, 1))}

# %%
def make_members(seed=1):
    rng = np.random.default_rng(seed)
    parts = []
    for kind, (n, years, months, flights, km_each, off) in KINDS.items():
        f = np.maximum(1, rng.normal(*flights, n).round())
        parts.append(pd.DataFrame({
            "kind": kind, "years": rng.uniform(*years, n), "months": rng.uniform(*months, n), "flights": f,
            "km": (f * np.maximum(250, rng.normal(*km_each, n))).round(),
            "discount": rng.normal(*off, n).clip(0, 75).round()}))
    t = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    joined = TODAY - pd.to_timedelta((t["years"] * 365).round(), unit="D")
    last = TODAY - pd.to_timedelta((t["months"] * 30.4).round(), unit="D")
    m = pd.DataFrame({
        "member_id": np.arange(100001, 100001 + len(t)), "joined": joined,
        "home_region": rng.choice(REGIONS, len(t)),
        "age": rng.normal(44, 13, len(t)).clip(19, 85).round().astype(int),
        "last_flight": last.where(last > joined, joined),      # no flight before joining
        "flights": t["flights"].astype(int), "km": t["km"], "discount": t["discount"].astype(int)})
    m.loc[rng.choice(len(m), 12, replace=False), "km"] = np.nan     # a few rows with km missing
    return m, t["kind"]

# %% [markdown]
# ## Task 1: Look at the members
# Eight columns, one row per member: a member number, the day they joined, where they live, their age, the day of their last flight, and, for the last two years, flights, kilometers and their usual discount (the average percent off the full fare).
#
# **Predict:** the video found a few extreme members. Where will you see them?

# %%
members, hidden_kind = make_members()     # hidden_kind: K-means never sees it
print("Rows and columns:", members.shape)
print(members.head().to_string())
print()
print(members[["age", "flights", "km", "discount"]].describe().round(0))
print()
print("The eight biggest flight counts:", sorted(members["flights"])[-8:])

# %% [markdown]
# **Change it:** add a line at the end: `print(members.isna().sum())`. It counts the missing values in every column.
#
# <details><summary>What you should see</summary>
#
# 4,018 rows and 8 columns. Most members fly a few times to a few dozen times in two years, but the biggest flight counts jump from 80 to 169 and up to 286: six members who fly every few days.
#
# The new line shows that 12 members have no km recorded. Both problems get fixed in the next task.
#
# </details>

# %% [markdown]
# ## Task 2: Clean the table
# Two steps. First drop the members with a missing value: a distance needs every number. Then set aside the extreme members. Six people are not a group to plan offers for, and K-means would give them a group of their own.
#
# **Predict:** how many members will be left?

# %%
print("Members to start with:", len(members))
complete = members.dropna()                       # drop every row with a missing value
print("With nothing missing:", len(complete))

cut = 150                                         # flights in two years: about one every five days
print(complete[complete["flights"] >= cut][["member_id", "flights", "km", "discount"]])
clean = complete[complete["flights"] < cut]
print("Members to group:", len(clean))

# %% [markdown]
# **Change it:** change `cut = 150` to `cut = 60` and run it again. Then put it back to 150.
#
# <details><summary>What you should see</summary>
#
# 4,018 members, 4,006 with nothing missing, and 4,000 to group after setting aside the six who flew 169 times or more. They are customers too: someone at the airline could simply call them.
#
# With a cut at 60, 39 members are set aside: the six extreme ones and 33 ordinary frequent flyers. Look at the numbers before you choose a cut: here the gap between 80 and 169 flights makes 150 an easy choice.
#
# </details>

# %% [markdown]
# ## Task 3: Build the features
# Five numbers about how each member flies. Left out on purpose: the member number (just a label), home region and age (who they are, not how they fly). You can look at those afterwards.
#
# Two columns are dates, and a distance cannot use a date. So we count back from the day the table was taken: years as a member, and months since the last flight.
#
# **Predict:** which feature has by far the biggest numbers?

# %%
features = pd.DataFrame({
    "years": (TODAY - clean["joined"]).dt.days / 365,          # years as a member
    "months": (TODAY - clean["last_flight"]).dt.days / 30.4,   # months since the last flight
    "flights": clean["flights"],
    "km": clean["km"],
    "discount": clean["discount"]})                             # percent off the full fare
print(features.describe().round(1))

# %% [markdown]
# **Change it:** replace `features.describe().round(1)` with `features.head(3).round(1)` and compare with the first three rows printed in Task 1.
#
# <details><summary>What you should see</summary>
#
# Kilometers run into the tens of thousands, with a typical spread of about 21,000 km. The discount stops at about 70, years at 16, months at 23.
#
# The first member joined on 17 June 2026, so `years` is about 0.5; the last flight was on 21 October, so `months` is about 1.3. Every date became a plain number.
#
# </details>

# %% [markdown]
# ## Task 4: Scale first
# First K-means with five groups on the numbers just as they are. Then `StandardScaler`: for each column, find the average and the typical spread, and turn every number into steps above or below the average. The last line does the same by hand, as (value - average) / typical spread, and checks that both agree.
#
# **Predict:** without scaling, which feature will decide the groups?

# %%
raw = KMeans(n_clusters=5, n_init=10, random_state=0).fit(features)
print("Centers without scaling:")
print(pd.DataFrame(raw.cluster_centers_, columns=features.columns).round(1))
print("Group sizes:", np.bincount(raw.labels_).tolist())

scaler = StandardScaler()
scaled = scaler.fit_transform(features)          # every column in steps of its own typical spread
print("Averages after scaling:", np.abs(scaled.mean(axis=0)).round(2).tolist())
print("Typical spreads after scaling:", scaled.std(axis=0).round(2).tolist())
by_hand = (features - features.mean()) / features.std(ddof=0)
print("By hand, the same?", np.allclose(by_hand, scaled))

# %% [markdown]
# **Change it:** in the first line, change `.fit(features)` to `.fit(features / [1, 1, 1, 1000, 1])`, which counts km in thousands. Run it and look at the centers again.
#
# <details><summary>What you should see</summary>
#
# Without scaling, the five centers differ mostly in km: from about 4,500 to about 90,000. Kilometers run into the tens of thousands while the discount stops at about 70, so kilometers decide, and the groups are slices of km. The biggest one, 2,166 members, mixes about 790 who joined less than a year ago with about 860 who have not flown for over a year: two kinds of people who need very different offers.
#
# Count km in thousands and you get different groups: look at the group sizes. Without scaling, the unit you happen to use decides the groups. After `StandardScaler` every column has an average of 0 and a typical spread of 1, whatever its unit, and the hand calculation gives the same numbers.
#
# </details>

# %% [markdown]
# ## Task 5: Choose K
# Try K = 1 to 8 on the scaled numbers and print the spread of each (scikit-learn calls it `inertia_`, textbooks say SSE): every member's squared distance to its center, added up. `n_init=10` is written out on purpose: ten starts, keep the tightest.
#
# **Predict:** where does the spread stop dropping much?

# %%
ks = list(range(1, 9))                   # 1 up to 8: Python stops just before the last number
spreads = []
for k in ks:
    model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(scaled)
    spreads.append(model.inertia_)
    if k == 1:
        print("K = 1 | spread:", round(model.inertia_))
    else:
        print("K =", k, "| spread:", round(model.inertia_), "| drop:", round(spreads[-2] - spreads[-1]))

plt.plot(ks, spreads, marker="o")
plt.xlabel("K: number of groups")
plt.ylabel("spread")
plt.title("A soft bend")
plt.show()

# %% [markdown]
# **Change it:** change `n_init=10` to `n_init=1` and `random_state=0` to `random_state=3`, and run it again.
#
# <details><summary>What you should see</summary>
#
# With one group the spread is exactly 20,000: 4,000 members times 5 scaled features. Then the drops are big up to K = 3, still clear up to K = 5, and small after that, about 450 or less. The bend is soft. The use decides too: the marketing team can run about five campaigns, so we take K = 5.
#
# With a single start, some K come out worse than they should: K = 4 gives about 6,350 instead of about 5,760. That is why the video always writes `n_init=10` out.
#
# </details>

# %% [markdown]
# ## Task 6: Your turn, read the groups
# Five groups, ten starts. `inverse_transform` undoes the scaling, so the centers are back in years, months, flights, km and percent. The last line runs it again from other starts and compares: 1.0 means the very same members end up together.
#
# Give every group a name and one action. The names are yours: the computer only knows group 0 to 4. Then change the line marked "your turn".

# %%
my_k = 5                    # <-- your turn: try 4, then 6

model = KMeans(n_clusters=my_k, n_init=10, random_state=0)
groups = model.fit_predict(scaled)
centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=features.columns)
centers["members"] = pd.Series(groups).value_counts().sort_index()
print(centers.round(1))

again = KMeans(n_clusters=my_k, n_init=10, random_state=1).fit_predict(scaled)
print("Same groups on a rerun:", round(adjusted_rand_score(groups, again), 2))

# %% [markdown]
# <details><summary>One solution</summary>
#
# With `my_k = 5` (the group numbers may come out in another order):
#
# - About 460 members, about 46 flights, last flight under a month ago, 6% off: **regulars**. Priority boarding.
# - About 1,020 members, about 14 short flights, 45% off: **deal hunters**. Sale alerts.
# - About 840 members who joined about 8 months ago, with 3 or 4 flights: **newcomers**. A welcome offer.
# - About 710 members with about 6 flights and 35,000 km: **long-haul visitors**. Holiday offers.
# - About 970 members, about 10 years in the club, last flight about 17 months ago: **drifting away**. A come-back offer.
#
# The rerun gives 1.0: the groups are stable.
#
# With `my_k = 4`, the newcomers and the deal hunters share one group of about 1,850, with about 37% off: an average of two kinds of people that fits neither. With `my_k = 6`, drifting away splits into two halves of about 500, about 7 and about 13 years in the club, with everything else nearly the same. Five groups it is.
#
# </details>
#
# That is the whole job: scale first, choose K with the elbow and the use, and read the centers in real units, so every group gets a name and an action.
