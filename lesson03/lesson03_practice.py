# %% [markdown]
# # Lesson 3 practice: The map of machine learning
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.
#
# Like the music app in the video, the first three tasks ask different questions of the same table: 150 iris flowers, each with four measurements in centimeters and its species. The last two use 1,797 small pictures of handwritten digits. Both come with scikit-learn, so nothing is downloaded.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.metrics import mean_absolute_error

iris = load_iris(as_frame=True)
flowers = iris.frame.drop(columns="target")
flowers["species"] = iris.target_names[iris.target]       # the answer column
measurements = list(iris.feature_names)
print(flowers.sample(5, random_state=0).to_string())

# %% [markdown]
# ## Task 1: Answers that are categories
# Every flower comes with its answer, the species, so this is supervised learning. The answer is one name from a fixed list of three, so the job is classification. The cell locks away 30% of the flowers as a test set, trains K nearest neighbors (next lesson's algorithm) on the rest, and asks about one new flower.
#
# **Predict:** how many of the 45 test flowers will it name correctly?

# %%
train_rows, test_rows = train_test_split(flowers, test_size=0.3, random_state=0)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(train_rows[measurements], train_rows["species"])
right = (knn.predict(test_rows[measurements]) == test_rows["species"]).sum()
print("Answers it can give:", list(knn.classes_))
print("Test flowers named correctly:", right, "of", len(test_rows))

new_flower = pd.DataFrame([[5.0, 3.4, 1.5, 0.2]], columns=measurements)   # sepal length, sepal width, petal length, petal width
print("The new flower is a:", knn.predict(new_flower)[0])

# %% [markdown]
# **Change it:** make the new flower a giant: change `[5.0, 3.4, 1.5, 0.2]` to `[30, 20, 40, 15]` and run it again.
#
# <details><summary>What you should see</summary>
#
# It names 44 of the 45 test flowers correctly, and the new flower is a setosa. The giant flower is nothing like any iris, yet the model still answers virginica. A classifier can only pick from the list it learned: setosa, versicolor or virginica. Set the flower back before you go on.
#
# </details>

# %% [markdown]
# ## Task 2: Same table, a number
# Now the question changes. Instead of the species, predict the petal width in centimeters from the other three measurements. The answer is a number, so the job is regression, and the tool changes to linear regression, the straight line from lesson two. Its score is the average miss (MAE), in centimeters.
#
# **Predict:** petal widths run from 0.1 to 2.5 cm. How far off will the line be, on average?

# %%
answer = "petal width (cm)"                                  # the number to predict
clues = [m for m in measurements if m != answer]             # the other three measurements

line = LinearRegression()
line.fit(train_rows[clues], train_rows[answer])
guesses = line.predict(test_rows[clues])

print("Predicting:", answer)
print("First three test flowers, real:", test_rows[answer].head(3).tolist(), "| predicted:", guesses[:3].round(1).tolist())
print("Average miss (MAE):", round(mean_absolute_error(test_rows[answer], guesses), 2), "cm")

# %% [markdown]
# **Change it:** change `answer` to `"sepal length (cm)"` and run it again.
#
# <details><summary>What you should see</summary>
#
# The predictions are numbers, not names: the first test flower is really 2.4 cm wide and the line says 1.9. On average it misses petal width by about 0.16 cm. For sepal length it misses by about 0.27 cm. Same flowers, a different question, a different tool: that is the five-second test at work. Set `answer` back before you go on.
#
# </details>

# %% [markdown]
# ## Task 3: Take the answers away
# Now pretend nobody ever wrote down the species. With no answer column, this is unsupervised learning, and the job is clustering: putting similar flowers into groups. K-means is the usual first tool. You tell it how many groups to make, and it numbers them 0, 1, 2. At the end we peek at the hidden species, which K-means never saw.
#
# **Predict:** will the three groups match the three species exactly?

# %%
kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
groups = kmeans.fit_predict(flowers[measurements])      # no species here: only the four measurements

print("Flowers in each group:", np.bincount(groups).tolist())
print(pd.crosstab(groups, flowers["species"], rownames=["group"]))   # the peek

plt.scatter(flowers["petal length (cm)"], flowers["petal width (cm)"], c=groups)
plt.xlabel("petal length (cm)")
plt.ylabel("petal width (cm)")
plt.title("Groups found without any answers")
plt.show()

# %% [markdown]
# **Change it:** change `n_clusters=3` to `n_clusters=2` and run it again.
#
# <details><summary>What you should see</summary>
#
# With three groups, one group holds exactly the 50 setosas. The other two mostly follow versicolor and virginica, but mix: one holds 48 versicolor and 14 virginica, the other 2 versicolor and 36 virginica. The machine only says "these go together". Calling a group "setosa" is our job.
#
# With two groups, the setosas plus 3 versicolor form one group and everything else the other. That is not wrong, just a different grouping. There is no single right number of groups: useful is what counts. Set it back to 3 before you go on.
#
# </details>

# %% [markdown]
# ## Task 4: A few answers, lots without
# Semi-supervised learning, like the song moods in the video. We take the digit pictures and pretend only 1 picture in 10 has a label (the rest get -1, which means "no label"). The self-trainer learns from the labeled ones, labels the pictures it is surest about, and learns again: it marks its own homework. To compare, a plain model learns from the labeled ones only.
#
# **Predict:** with 9 labels in 10 missing, will marking its own homework help or hurt?

# %%
digits = load_digits()                              # 8 by 8 pictures of the digits 0 to 9
pics_train, pics_test, digit_train, digit_test = train_test_split(digits.data, digits.target, test_size=0.25, random_state=0)

hide = 0.9                                          # share of training labels nobody wrote
rng = np.random.default_rng(0)
partial = digit_train.copy()
partial[rng.random(len(partial)) < hide] = -1       # -1 means "no label"
known = partial != -1
print("Training pictures:", len(partial), "| with a label:", known.sum())

labeled_only = KNeighborsClassifier(n_neighbors=3).fit(pics_train[known], partial[known])
self_trainer = SelfTrainingClassifier(KNeighborsClassifier(n_neighbors=3), threshold=0.9).fit(pics_train, partial)

print("Labels it wrote itself:", (self_trainer.labeled_iter_ > 0).sum())
print("Share of test pictures right, labeled ones only:", round(labeled_only.score(pics_test, digit_test), 2))
print("Share of test pictures right, self-training:   ", round(self_trainer.score(pics_test, digit_test), 2))

# %% [markdown]
# **Change it:** change `hide = 0.9` to `hide = 0.98`, so only about 1 picture in 50 keeps its label.
#
# <details><summary>What you should see</summary>
#
# Of 1,347 training pictures, 122 keep a label. The self-trainer writes labels for most of the others, and its score goes up from about 0.91 to about 0.96.
#
# With `hide = 0.98` only 27 pictures keep a label. Now the self-trainer does worse than the plain model, about 0.52 against 0.67. When the first labels it writes are wrong, it learns from its own mistakes and they spread. Marking your own homework works only when you get most of it right. Set it back to 0.9 before you go on.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn
# You have a few candidate algorithms for the digits. The cell splits the pictures three ways: 60% to train on, 20% of validation data to choose with, and 20% for the test set. Every candidate is scored on the validation data, the best one is picked, and only that one sees the test set, once. Validation data to choose, the test set to check.

# %%
my_pick = DecisionTreeClassifier(random_state=0)    # <-- your turn: try KNeighborsClassifier(n_neighbors=1) or LogisticRegression(max_iter=5000)

pics_rest, pics_final, digit_rest, digit_final = train_test_split(digits.data, digits.target, test_size=0.2, random_state=0)
pics_fit, pics_val, digit_fit, digit_val = train_test_split(pics_rest, digit_rest, test_size=0.25, random_state=0)

candidates = {"KNN, 5 neighbors": KNeighborsClassifier(n_neighbors=5), "logistic regression": LogisticRegression(max_iter=5000), "your pick": my_pick}
scores = {}
for name, model in candidates.items():
    model.fit(pics_fit, digit_fit)
    scores[name] = model.score(pics_val, digit_val)
    print(name, "| validation score:", round(scores[name], 2))

best = max(scores, key=scores.get)
print("Chosen on validation data:", best)
print("Test set, used once:", round(candidates[best].score(pics_final, digit_final), 2))

# %% [markdown]
# <details><summary>One solution</summary>
#
# As it stands: five neighbors score about 0.99 on the validation data, logistic regression about 0.96 and the decision tree about 0.84. Five neighbors are chosen, and only they see the test set: about 0.98.
#
# `my_pick = KNeighborsClassifier(n_neighbors=1)`
#
# One neighbor also scores about 0.99, a tie with five. On a tie the first one listed is kept, so the choice and the test score do not change. Whatever you try, the test set is used once, for the winner only. If you peeked at it to choose, its score would no longer be a fair surprise.
#
# </details>
#
# That is the map: look at the answers first. Are there any, and is each one a category or a number? Then try a few tools and choose on validation data.
