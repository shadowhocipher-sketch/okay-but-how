# %% [markdown]
# # Lesson 4 practice: KNN, just ask the neighbors
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# %% [markdown]
# ## Task 1: The movie map
# These are the twelve movies from the video. Each one has two features (funny scenes and fights) and one label (the genre).
#
# `KNeighborsClassifier` is KNN in scikit-learn. `fit` stores the movies. `predict` asks the neighbors.
#
# **Predict:** with one neighbor (`n_neighbors=1`), what will it call Rush Hour: 24 funny scenes, 16 fights?

# %%
movies = pd.DataFrame(
    [["Bad Boys", 20, 19, "action"], ["Ghostbusters", 33, 14, "comedy"], ["Paddington", 29, 6, "comedy"],
     ["Home Alone", 35, 10, "comedy"], ["Speed", 19, 29, "action"], ["Die Hard", 17, 32, "action"],
     ["Titanic", 7, 4, "romance"], ["The Hangover", 40, 0, "comedy"], ["Mean Girls", 45, 3, "comedy"],
     ["John Wick", 3, 40, "action"], ["The Notebook", 2, 0, "romance"], ["Casablanca", 1, 3, "romance"]],
    columns=["title", "funny_scenes", "fights", "genre"])

X = movies[["funny_scenes", "fights"]].values   # the features
y = movies["genre"].values                      # the labels
rush_hour = [[24, 16]]

knn = KNeighborsClassifier(n_neighbors=1)       # K = 1
knn.fit(X, y)                                   # "training": it just stores the twelve movies
print("K = 1 says Rush Hour is:", knn.predict(rush_hour)[0])

# Who were the neighbors? kneighbors gives their distances and their row numbers.
distances, rows = knn.kneighbors(rush_hour)
for distance, row in zip(distances[0], rows[0]):
    print("  neighbor:", movies["title"][row], "|", movies["genre"][row], "| distance", round(distance, 1))

# %% [markdown]
# **Change it:** in the cell above, change `n_neighbors=1` to `n_neighbors=5` and run it again.
#
# <details><summary>What you should see</summary>
#
# With K = 1 the only neighbor is Bad Boys, so the answer is action. With K = 5 the neighbors are Bad Boys, Ghostbusters, Paddington, Home Alone and Speed: three comedies against two action movies, so the answer is comedy. Same movie, different K, different answer.
#
# </details>

# %% [markdown]
# ## Task 2: Ask everybody
# More neighbors must be better, surely? Let all twelve movies vote on a new movie with 5 funny scenes and 38 fights. On the map it sits right next to John Wick.
#
# **Predict:** what will twelve neighbors call it?

# %%
pure_action = [[5, 38]]

knn_all = KNeighborsClassifier(n_neighbors=12).fit(X, y)
print("K = 12 says:", knn_all.predict(pure_action)[0])
print("Genres on the map:", movies["genre"].value_counts().to_dict())

# %% [markdown]
# **Change it:** change `n_neighbors=12` to `n_neighbors=3` and run it again.
#
# <details><summary>What you should see</summary>
#
# With K = 12 every movie votes, and the map holds five comedies, four action movies and three romances, so comedy wins. It wins for every new movie, wherever it sits. With K = 3 the answer is action, as it should be. Too many neighbors, and the model is too simple to notice anything: underfitting.
#
# </details>

# %% [markdown]
# ## Task 3: Choose K with a tryout
# You choose K, but you do not have to guess. Here are twenty more movies with known genres, set aside just for the tryout (they are made up). For each K we store the twelve map movies, predict the twenty tryout movies, and count how many it gets right.
#
# **Predict:** which will score best: K = 1, K = 5 or K = 12?

# %%
tryout = pd.DataFrame(
    [["Office Llama", 26, 13, "comedy"], ["Grandma Goes Viral", 46, 15, "comedy"], ["Kung Fu Karaoke", 18, 24, "comedy"],
     ["The Cake Disaster", 26, 8, "comedy"], ["Harbor Strike", 24, 27, "action"], ["Cold Steel Road", 7, 27, "action"],
     ["Crash Course Heist", 29, 22, "action"], ["Letters to Lisbon", 16, 7, "romance"], ["Rainy Tuesdays", 6, 0, "romance"],
     ["The Bodyguard's Promise", 15, 11, "romance"], ["Pizza Night Panic", 30, 6, "comedy"], ["Ninja Grandpa", 24, 19, "comedy"],
     ["Dog Show Disaster", 30, 13, "comedy"], ["Uncle Bob's Road Trip", 41, 12, "comedy"], ["Too Many Cousins", 29, 3, "comedy"],
     ["Midnight Convoy", 13, 27, "action"], ["Desert Pursuit", 8, 21, "action"], ["Rooftop Run", 19, 25, "action"],
     ["Ten Dates Later", 21, 10, "romance"], ["Paper Valentines", 21, 3, "romance"]],
    columns=["title", "funny_scenes", "fights", "genre"])
X_tryout = tryout[["funny_scenes", "fights"]].values
y_tryout = tryout["genre"].values

scores = {}
for k in range(1, 13):
    model = KNeighborsClassifier(n_neighbors=k).fit(X, y)
    scores[k] = model.score(X_tryout, y_tryout)        # share of tryout movies it gets right
    print("K =", k, "gets", round(scores[k] * 100), "% right")

plt.plot(list(scores.keys()), list(scores.values()), marker="o")
plt.xlabel("K: how many neighbors vote")
plt.ylabel("share right on the tryout movies")
plt.title("Not too few, not too many")
plt.show()

# %% [markdown]
# **Change it:** go back to Task 1, set `n_neighbors=6` and run it. Look at the six neighbors it lists.
#
# <details><summary>What you should see</summary>
#
# In the tryout, one neighbor gets 70% right, five get 85%, and all twelve only 45%. The best K sits in the middle.
#
# With K = 6 Die Hard joins the vote for Rush Hour and it splits three against three. scikit-learn still prints an answer (action), because it has its own tie-breaker. With three genres even an odd K can tie, so it helps to know a tie-breaker exists.
#
# </details>

# %% [markdown]
# ## Task 4: Real data, iris flowers
# The same few lines work on real data. The iris dataset has 150 flowers of three species, each with four measurements in centimeters. It comes with scikit-learn, so there is nothing to download.
#
# This time we do it properly, as in lesson two: split the flowers, train on one part, and score on a test set the model has never seen.
#
# **Predict:** will K = 5 get more or less than 90% of the test flowers right?

# %%
iris = load_iris()
print("Features:", iris.feature_names)
print("Species:", list(iris.target_names))

# 70% of the flowers to learn from, 30% locked away as the test set
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=0, stratify=iris.target)

flower_knn = KNeighborsClassifier(n_neighbors=5)
flower_knn.fit(X_train, y_train)
accuracy = flower_knn.score(X_test, y_test)
print("Flowers to learn from:", len(X_train), "| test flowers:", len(X_test))
print("Share of test flowers it gets right:", round(accuracy, 2))

# A new flower: sepal 5.0 by 3.4 cm, petal 1.5 by 0.2 cm
new_flower = [[5.0, 3.4, 1.5, 0.2]]
print("The new flower is a:", iris.target_names[flower_knn.predict(new_flower)[0]])

# %% [markdown]
# **Change it:** change `n_neighbors=5` to `n_neighbors=105`, so that every training flower votes, and run it again.
#
# <details><summary>What you should see</summary>
#
# With K = 5 it gets every one of the 45 test flowers right on this split. Iris is an easy dataset, which is why it is everyone's first one. With K = 105 all the training flowers vote, the three species are tied at 35 each, and the score falls to about one in three: no better than guessing. It is the "ask everybody" problem from Task 2, on real data.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn
# Put a movie you know on the map. Count roughly: how many funny scenes, how many fights? Then choose K.
#
# You can also try Mia's idea from the video: let closer neighbors count for more. In scikit-learn that is `weights="distance"`. The cell prints how the vote was shared, so you can see how close it was.

# %%
my_movie = [[10, 30]]        # <-- your turn: [funny scenes, fights] for a movie you know
my_k = 5                     # <-- your turn: how many neighbors vote
my_weights = "uniform"       # <-- your turn: "uniform" (one vote each) or "distance" (closer counts more)

my_knn = KNeighborsClassifier(n_neighbors=my_k, weights=my_weights).fit(X, y)
print("The map says:", my_knn.predict(my_movie)[0])
shares = my_knn.predict_proba(my_movie)[0]
for genre, share in zip(my_knn.classes_, shares):
    print("  share of the vote for", genre + ":", round(share, 2))

# %% [markdown]
# <details><summary>One solution</summary>
#
# Try Rush Hour again: `my_movie = [[24, 16]]`, `my_k = 5`. With `"uniform"` the vote is 0.6 for comedy and 0.4 for action. With `"distance"` it is still comedy, but only just: about 0.51 against 0.49, because Bad Boys is much closer than the others and now counts for more. Sam called Rush Hour "a bit of both", and the numbers agree.
#
# </details>
#
# That is KNN: store the examples, ask the K nearest, go with the majority.
