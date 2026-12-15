# %% [markdown]
# # Lesson 10 practice: K-means clustering
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# %% [markdown]
# ## Task 1: The city map
# `make_blobs` makes up dots around a few spots. Here it makes a city like the one in the video: thirty bike breakdowns, ten around each of three spots, the old town, the university and the harbor. Each dot has two features: how far east and how far north it is, in kilometers.
#
# `KMeans` is K-means in scikit-learn. `n_clusters=3` is K, the number of groups. `n_init=10` runs it from ten different starts and keeps the best.
#
# **Predict:** where will the three stations go?

# %%
breakdowns, crowd = make_blobs(n_samples=[10, 10, 10], centers=[[2, 7], [7.5, 8], [5, 2]],
                               cluster_std=0.8, random_state=35)
breakdowns = breakdowns.round(1)                                     # east and north, in km
crowd_names = np.array(["old town", "university", "harbor"])[crowd]  # where each dot was made up

city = breakdowns
kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
groups = kmeans.fit_predict(city)                    # a group number, 0 to 2, for every dot
for g in range(3):
    print("Station", g, "at", kmeans.cluster_centers_[g].round(1).tolist(), "| breakdowns:", (groups == g).sum())

plt.scatter(city[:, 0], city[:, 1], c=groups)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], marker="x", s=200, c="black")
plt.xlabel("east (km)")
plt.ylabel("north (km)")
plt.title("Thirty breakdowns, three stations")
plt.show()

# %% [markdown]
# **Change it:** add one breakdown out at the airport. Change `city = breakdowns` to `city = np.vstack([breakdowns, [[12, 0]]])` and run it again. Compare the stations.
#
# <details><summary>What you should see</summary>
#
# Three stations of ten breakdowns each, one in the middle of each crowd: the university at about (7.5, 8), the harbor at about (4.6, 2.3), the old town at about (1.6, 7.2). Nobody told K-means where the crowds were.
#
# With the airport dot, the harbor group gets eleven breakdowns, and its station moves about 0.7 km toward the airport, away from everyone else. One extreme dot drags a center, like Mia's uncle in the hills.
#
# </details>

# %% [markdown]
# ## Task 2: One round by hand
# Now you do K-means yourself, one round. The start is the one from the video: two centers on dots in the old town, one on a dot at the university.
#
# 1. **Assign:** measure every dot's distance to every center (Pythagoras, from lesson five) and join the nearest.
# 2. **Move:** every center goes to the average east and the average north of its dots.
#
# Then scikit-learn does the same round, from the same start, with `max_iter=1`: one round only.
#
# **Predict:** which center will grab the harbor?

# %%
start = breakdowns[[8, 19, 5]]          # two dots in the old town, one at the university
print("Start:", start.tolist())

# Assign: distance from every dot to every center, then the nearest center
distances = np.column_stack([np.sqrt(((breakdowns - center) ** 2).sum(axis=1)) for center in start])
nearest = distances.argmin(axis=1)

# Move: every center goes to the average of its dots
moved = np.array([breakdowns[nearest == g].mean(axis=0) for g in range(3)])
for g in range(3):
    print("Center", g, "| its dots:", pd.Series(crowd_names[nearest == g]).value_counts().to_dict(),
          "| moves to", moved[g].round(2).tolist(), "| travels", round(float(np.linalg.norm(moved[g] - start[g])), 1), "km")

one_round = KMeans(n_clusters=3, init=start, n_init=1, max_iter=1).fit(breakdowns)
print("scikit-learn after one round:", one_round.cluster_centers_.round(2).tolist())
print("Rounds it ran:", one_round.n_iter_)

# %% [markdown]
# **Change it:** change `max_iter=1` to `max_iter=300` and run it again. Now scikit-learn repeats the two moves until nothing changes.
#
# <details><summary>What you should see</summary>
#
# Center 1 starts in the south of the old town. In the first assign it grabs all ten harbor dots and four old-town dots, as violet did in the video. Then it travels about 3.1 km, down toward the harbor. scikit-learn's centers after one round are the same as yours.
#
# With `max_iter=300` it runs 3 rounds and stops, because in the last one no dot changed group. The three centers end up in the middle of the three crowds, as in Task 1.
#
# </details>

# %% [markdown]
# ## Task 3: Lucky and unlucky starts
# The start matters. First the unlucky start from the video: two centers in the harbor, one in the old town. Then ten single starts on random dots, and finally the best of ten starts.
#
# The spread is every dot's squared distance to its center, added up. scikit-learn calls it `inertia_` (textbooks say SSE, the sum of squared errors). Smaller means tighter groups.
#
# **Predict:** will the unlucky start fix itself?

# %%
unlucky = breakdowns[[6, 24, 8]]        # two dots in the harbor, one in the old town
stuck = KMeans(n_clusters=3, init=unlucky, n_init=1).fit(breakdowns)
print("Unlucky start | spread:", round(stuck.inertia_), "| stations:", stuck.cluster_centers_.round(1).tolist())

spreads = []
for seed in range(10):                  # ten single starts, each on three random dots
    run = KMeans(n_clusters=3, init="random", n_init=1, random_state=seed).fit(breakdowns)
    spreads.append(round(run.inertia_))
print("Ten single random starts, spreads:", spreads)

best = KMeans(n_clusters=3, init="random", n_init=10, random_state=0).fit(breakdowns)
print("Best of ten starts | spread:", round(best.inertia_), "| stations:", best.cluster_centers_.round(1).tolist())
print("The unlucky spread is", round(stuck.inertia_ / best.inertia_, 1), "times bigger")

# %% [markdown]
# **Change it:** in the loop, change `init="random"` to `init="k-means++"`. That is scikit-learn's usual start: it picks the first center at random, then prefers dots far from the centers it already has.
#
# <details><summary>What you should see</summary>
#
# The unlucky start gets stuck: two stations in the harbor, one between the old town and the university. Its spread, about 201, is almost six times the best one, about 35. It stops because nothing changes any more, not because it is good.
#
# Eight of the ten random starts find the good grouping (spread 35), and two get stuck (spread 195). Keeping the best of ten fixes it. With `"k-means++"` all ten single starts find spread 35 here.
#
# </details>

# %% [markdown]
# ## Task 4: How many stations?
# Usually nobody tells you K. Try K = 1 to 6 and look at the spread of each.
#
# **Predict:** where is the elbow, the point where one more station stops helping much?

# %%
ks = list(range(1, 7))
spreads = []
for k in ks:
    spreads.append(KMeans(n_clusters=k, n_init=10, random_state=0).fit(breakdowns).inertia_)
    print("K =", k, "| spread:", round(spreads[-1]))

plt.plot(ks, spreads, marker="o")
plt.xlabel("K: number of stations")
plt.ylabel("spread")
plt.title("Look for the elbow")
plt.show()

# %% [markdown]
# **Change it:** change `range(1, 7)` to `range(1, 31)` and run it again. Look at the last line.
#
# <details><summary>What you should see</summary>
#
# The spread drops from about 400 to 198 to 35, then only to 24, 20 and 17. The elbow is at 3: after three stations, an extra one barely helps.
#
# With K = 30 every breakdown gets its own station and the spread is 0. More stations always shrink the spread, so the spread alone can never choose K. Look for the elbow, and think about the use: here, the city can pay for three.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn, kilometers and meters
# Lesson five said distance needs scaling. Here north is turned into meters, and east stays in kilometers. Then K-means runs again, and the table counts, for each crowd, which station its dots joined.
#
# Change the line marked "your turn" to scale both features first with `StandardScaler`: every feature in steps of its own typical spread.

# %%
in_meters = breakdowns.copy()
in_meters[:, 1] = in_meters[:, 1] * 1000          # north now in meters, east still in km

use_scaling = False         # <-- your turn: change to True

features = in_meters
if use_scaling:
    features = StandardScaler().fit_transform(in_meters)

stations = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(features)
print(pd.crosstab(crowd_names, stations, rownames=["crowd"], colnames=["station"]))

# %% [markdown]
# <details><summary>One solution</summary>
#
# With `use_scaling = False` north is now counted in thousands, so only north decides. The stations cut the map into slices from south to north: the old town and the university, which lie at about the same height, get mixed up between two stations.
#
# With `use_scaling = True` both features count in steps of their own typical spread, and each crowd gets its own station again, ten breakdowns each.
#
# </details>
#
# That is K-means: every dot joins its nearest center, every center moves to the middle of its dots, and you repeat until nothing changes.
