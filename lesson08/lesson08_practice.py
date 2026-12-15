# %% [markdown]
# # Lesson 8 practice: Decision trees
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.datasets import load_iris

# %% [markdown]
# ## Task 1: Mia's sixteen plants
# These are the sixteen plants from the video. Each one has three yes-or-no features, written as 1 for yes and 0 for no: by a sunny window, watered every week, red pot (0 means a blue pot). The label is the result: thrived or died.
#
# For each question, the cell counts the two piles it makes, the way Sam did.
#
# **Predict:** which question leaves the least mixed piles?

# %%
plants = pd.DataFrame(
    [[1, 1, 1, "thrived"], [1, 1, 1, "thrived"], [1, 1, 1, "thrived"], [1, 1, 0, "thrived"],
     [1, 1, 0, "thrived"], [1, 1, 0, "thrived"], [1, 0, 1, "thrived"],   # the cactus: sunny, dry, red pot
     [1, 0, 0, "died"], [0, 1, 0, "thrived"],                           # the fern: shade, watered, blue pot
     [0, 1, 1, "died"], [0, 1, 1, "died"], [0, 1, 1, "died"], [0, 0, 1, "died"],
     [0, 0, 0, "died"], [0, 0, 0, "died"], [0, 0, 0, "died"]],
    columns=["sunny", "watered", "red_pot", "result"])

print("All sixteen:", plants["result"].value_counts().to_dict())
for question in ["sunny", "watered", "red_pot"]:
    # one row per answer (0 = no, 1 = yes), one column per result
    print()
    print(pd.crosstab(plants[question], plants["result"]))

# %% [markdown]
# **Change it:** replace `plants[question]` with `[plants["sunny"], plants["watered"]]` and run it again. Now each row is one pair of answers: one leaf of the video's tree.
#
# <details><summary>What you should see</summary>
#
# Sunny window: 7 of 8 thrived on one side, 7 of 8 died on the other, one odd plant out in each pile. Watering: 7 of 10 and 5 of 6, so four odd plants out. Pot colour: 4 and 4 on both sides, which tells you nothing. The sunny window leaves the least mixed piles.
#
# With two questions at once you get the four leaves from the video: sunny and watered 6 thrived, 0 died; sunny and dry 1 and 1; shade and watered 1 thrived, 3 died; shade and dry 0 thrived, 4 died.
#
# </details>

# %% [markdown]
# ## Task 2: Grow the tree and ask it
# `DecisionTreeClassifier` is a decision tree in scikit-learn. `fit` grows it from the plants, `max_depth=2` stops it after two questions, and `export_text` prints it as text.
#
# scikit-learn has no setting that counts odd plants out. It measures "mixed" with a score called Gini, and the next lesson explains it.
#
# How to read the printed tree: `sunny <= 0.50` means the answer is no (0), `sunny >  0.50` means yes (1). `weights: [died, thrived]` counts the plants in each leaf.
#
# **Predict:** the basil is by a sunny window and watered every week. The hallway plant is in the shade, but watered every week. What will the tree say about each?

# %%
features = ["sunny", "watered", "red_pot"]
tree = DecisionTreeClassifier(max_depth=2, random_state=2)   # two questions, then stop
tree.fit(plants[features], plants["result"])
print(export_text(tree, feature_names=features, show_weights=True))

# The video did not say their pot colours: we gave the basil a blue pot and the hallway plant a red one.
new_plants = pd.DataFrame([[1, 1, 0], [0, 1, 1]], columns=features, index=["basil", "hallway plant"])
for name, answer in zip(new_plants.index, tree.predict(new_plants)):
    print("The tree's answer for the", name + ":", answer)
print("Plants it gets right out of 16:", int(tree.score(plants[features], plants["result"]) * 16))

# %% [markdown]
# **Change it:** change `random_state=2` to `random_state=0` and run it again. Look at the shade side (`sunny <= 0.50`).
#
# <details><summary>What you should see</summary>
#
# With `random_state=2` you get the video's tree: the sunny window at the root, then watering on both sides. The basil lands in the leaf with 0 died and 6 thrived, so it will thrive. The hallway plant starts at the root, goes to the shade side, then watered, and lands in the leaf with 3 died and 1 thrived, so it dies. The tree gets 14 of the 16 plants right.
#
# With `random_state=0` the shade side asks about the pot instead. That is not a mistake: on the shade side, watering and pot colour leave piles that are exactly as mixed (one pile of 1 thrived and 3 died, one pile of 4 died), so the library has to pick one, and `random_state` decides. Every answer stays the same. The sunny side always asks about watering.
#
# The tie leaf (1 died, 1 thrived) says "died": when the votes are even, scikit-learn takes the first name in alphabetical order.
#
# </details>

# %% [markdown]
# ## Task 3: Let it keep asking
# Remove the limit and the tree keeps asking until every leaf is pure. The only question left is the pot.
#
# **Predict:** how many of the sixteen plants will the full tree get right? Is that good news?

# %%
full_tree = DecisionTreeClassifier(random_state=2)       # no max_depth: grow until every leaf is pure
full_tree.fit(plants[features], plants["result"])
print(export_text(full_tree, feature_names=features, show_weights=True))
print("Plants it gets right out of 16:", int(full_tree.score(plants[features], plants["result"]) * 16))
print("Number of leaves:", full_tree.get_n_leaves())

# %% [markdown]
# **Change it:** change `DecisionTreeClassifier(random_state=2)` to `DecisionTreeClassifier(min_samples_leaf=2, random_state=2)`, so that every leaf must hold at least two plants, and run it again.
#
# <details><summary>What you should see</summary>
#
# The full tree gets all 16 right with 6 leaves. Look at its rules: on the sunny side a red pot means a plant thrives, in the shade a blue pot does. That is the cactus and the fern, remembered one by one. It is memorising, overfitting from lesson two.
#
# With `min_samples_leaf=2` no plant can have a leaf of its own, the pot questions disappear, and you are back to the two-question tree: 4 leaves, 14 of 16 right.
#
# </details>

# %% [markdown]
# ## Task 4: A number feature
# Now each plant has a number: hours of sun a day (made up for this notebook). A number becomes a question like "more than six hours of sun?". The computer tries a cut halfway between each pair of neighbouring values, and keeps the one that leaves the least mixed piles.
#
# **Predict:** where will the cut go?

# %%
hours = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]
results = ["died", "died", "died", "thrived", "died", "died", "thrived", "thrived", "thrived", "thrived"]
sun = pd.DataFrame({"hours": hours, "result": results})   # the plant with 3 hours is a fern

values = sorted(set(hours))
for low, high in zip(values[:-1], values[1:]):
    cut = (low + high) / 2                                   # halfway between two neighbours
    odd = 0
    for pile in [sun[sun["hours"] <= cut], sun[sun["hours"] > cut]]:
        odd += len(pile) - pile["result"].value_counts().max()   # plants not in the majority
    print("more than", cut, "hours? odd plants out:", odd)

sun_tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(sun[["hours"]], sun["result"])
print()
print(export_text(sun_tree, feature_names=["hours"], show_weights=True))

# %% [markdown]
# **Change it:** add one more plant: put `6` at the end of `hours` and `"thrived"` at the end of `results`. Run it again.
#
# <details><summary>What you should see</summary>
#
# The best cut is "more than 6 hours": only one odd plant out, the fern. scikit-learn's tree asks `hours <= 6.00`, halfway between 5 and 7.
#
# With the new plant at 6 hours, 6 and 7 are neighbours too, and the best cut moves down to 5.5: a new plant can move the question.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn, a real dataset
# The iris dataset has 150 flowers of three species, each with four measurements in centimeters. It comes with scikit-learn, so there is nothing to download.
#
# Grow a tree on it and read the questions. Change the line marked "your turn" to grow a deeper or a shallower tree.

# %%
iris = load_iris()
species = iris.target_names[iris.target]          # the species names, as text

my_depth = 2                 # <-- your turn: how many questions deep (try 1, 3 or None)

flower_tree = DecisionTreeClassifier(max_depth=my_depth, random_state=0)
flower_tree.fit(iris.data, species)
print(export_text(flower_tree, feature_names=iris.feature_names, show_weights=True))
print("Leaves:", flower_tree.get_n_leaves())
print("Share of the 150 flowers it gets right:", round(flower_tree.score(iris.data, species), 2))
print("A flower with petals 1.5 cm long and 0.2 cm wide is a:",
      flower_tree.predict([[5.0, 3.4, 1.5, 0.2]])[0])

# %% [markdown]
# <details><summary>One solution</summary>
#
# With `my_depth = 2` the root asks about petal width (0.8 cm or less): that leaf holds all 50 setosa flowers and nothing else, a pure pile. The next question asks about petal width again (1.75 cm), giving 3 leaves and about 0.96 right. The flower with small petals is a setosa.
#
# With `my_depth = 1` you get 2 leaves and only about 0.67 right: one question can split off setosa, but not the other two. With `my_depth = None` the tree keeps asking until every leaf is pure and gets all 150 right. As with Mia's pot, all right on flowers it has seen does not mean right on new ones.
#
# </details>
#
# That is a decision tree: a chain of yes-or-no questions, each one chosen because it leaves the least mixed piles.
