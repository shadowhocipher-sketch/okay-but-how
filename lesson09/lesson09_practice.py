# %% [markdown]
# # Lesson 9 practice: Entropy, Gini and pruning
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# %% [markdown]
# ## Task 1: Two rulers for "mixed"
# A pile is written as its counts, for example `[7, 1]`: seven plants thrived, one died. Each ruler turns the counts into shares first (7/8 and 1/8).
#
# - **Entropy:** for every share, multiply it by log2(1 / share), the surprise from the video, and add them up. Zero for a pure pile, one for fifty-fifty.
# - **Gini:** one minus the sum of the squared shares. That is the chance that two random picks (putting the first one back) differ. Zero for a pure pile, a half for fifty-fifty.
#
# **Predict:** which scores higher on entropy, the pile `[3, 1]` or the pile `[6, 2]`?

# %%
def entropy(counts):
    shares = np.array(counts) / sum(counts)
    shares = shares[shares > 0]                  # an empty share adds nothing
    return float((shares * np.log2(1 / shares)).sum())

def gini(counts):
    shares = np.array(counts) / sum(counts)
    return float(1 - (shares ** 2).sum())

for pile in [[8, 8], [7, 1], [3, 1], [6, 2], [8, 0]]:
    print("pile", pile, "| entropy:", round(entropy(pile), 2), "| Gini:", round(gini(pile), 2))

# %% [markdown]
# **Change it:** replace `[6, 2]` with `[600, 200]` and run it again.
#
# <details><summary>What you should see</summary>
#
# All sixteen plants, eight and eight, score 1 on entropy and 0.5 on Gini: as mixed as two kinds can get. The sunny pile `[7, 1]` scores about 0.54 and 0.22, the numbers from the video. A pure pile `[8, 0]` scores 0 on both.
#
# `[3, 1]` and `[6, 2]` score the same, about 0.81, and so does `[600, 200]`. The rulers look at the shares, not at the size of the pile.
#
# </details>

# %% [markdown]
# ## Task 2: The biggest drop
# The information gain of a question is the score before it, minus the score after it. "After" is an average of the new piles in which a bigger pile counts for more.
#
# The counts are Mia's plants from the video, written as [thrived, died].
#
# **Predict:** which question has the biggest drop? Do both rulers agree?

# %%
def gain(parent, piles, ruler):
    total = sum(parent)
    after = sum(sum(pile) / total * ruler(pile) for pile in piles)   # bigger piles count more
    return ruler(parent) - after

all_plants = [8, 8]
questions = {"sunny window": [[7, 1], [1, 7]],
             "watered weekly": [[7, 3], [1, 5]],
             "pot colour": [[4, 4], [4, 4]]}
for name, piles in questions.items():
    print(name, "| entropy drop:", round(gain(all_plants, piles, entropy), 2),
          "| Gini drop:", round(gain(all_plants, piles, gini), 2))

# %% [markdown]
# **Change it:** try the café from lesson eight. Replace `all_plants = [8, 8]` with `[11, 9]` (11 ordered cake, 9 did not) and the three questions with `{"weekend": [[9, 1], [2, 8]], "card": [[6, 4], [5, 5]]}`.
#
# <details><summary>What you should see</summary>
#
# Sunny window: entropy drop about 0.46, Gini drop about 0.28. Watering: about 0.21 and 0.13. Pot colour: 0 and 0. Both rulers pick the sunny window, as in the video.
#
# In the café, the weekend question drops entropy by about 0.40 and the card question by almost nothing (about 0.01). The weekend goes at the top, and card or cash is the café's pot colour.
#
# </details>

# %% [markdown]
# ## Task 3: Twenty cakes, two rulers
# These are the twenty made-up cakes promised in the video. For each cake: was the oven fully heated, was the baking powder fresh, and was it mixed in the green bowl (1 for yes, 0 for no)? The label: did it rise or flop?
#
# `DecisionTreeClassifier` chooses its ruler with `criterion`: `"entropy"` or `"gini"`. The cell also asks the tree for its own score of the first piles, and compares it with your function.
#
# **Predict:** which question will be at the root? Will the bowl show up in a tree two questions deep?

# %%
features = ["oven_hot", "fresh_powder", "green_bowl"]
def make_cakes(groups):        # each group: oven, powder, bowl, result, how many cakes like that
    return pd.DataFrame([g[:4] for g in groups for _ in range(g[4])], columns=features + ["result"])

cakes = make_cakes([(1, 1, 1, "rose", 3), (1, 1, 0, "rose", 5), (1, 0, 1, "rose", 1), (1, 0, 0, "flopped", 2),
                    (0, 1, 0, "rose", 1), (0, 1, 1, "flopped", 3), (0, 0, 1, "flopped", 1), (0, 0, 0, "flopped", 4)])

tree = DecisionTreeClassifier(criterion="entropy", max_depth=2, random_state=0)
tree.fit(cakes[features], cakes["result"])
print(export_text(tree, feature_names=features, show_weights=True))

hot_pile = tree.tree_.children_right[0]          # the "yes" side of the first question
print("All 20 cakes  | library:", round(tree.tree_.impurity[0], 2), "| your function:", round(entropy([10, 10]), 2))
print("Hot-oven pile | library:", round(tree.tree_.impurity[hot_pile], 2), "| your function:", round(entropy([9, 2]), 2))

# %% [markdown]
# **Change it:** change `criterion="entropy"` to `criterion="gini"`, and in the two last lines change `entropy(` to `gini(`. Run it again.
#
# <details><summary>What you should see</summary>
#
# The root asks whether the oven was fully heated, then both sides ask about the baking powder. The bowl never shows up: at the top it splits the cakes half and half, rose and flopped, on both sides, so its drop is zero.
#
# With entropy, all twenty cakes score 1 and the hot-oven pile (9 rose, 2 flopped) about 0.68, the same as your function. With Gini the scores are 0.5 and about 0.3, and the tree asks the same questions. The two rulers usually agree.
#
# </details>

# %% [markdown]
# ## Task 4: When to stop
# We kept ten new cakes aside to check the tree, as Sam did with eight new plants. They are the validation data from lesson three. The cell grows the tree one, two and three questions deep, and with no limit, and scores each tree on the old cakes and on the new ones.
#
# **Predict:** which depth will do best on the new cakes?

# %%
new_cakes = make_cakes([(1, 1, 1, "rose", 1), (1, 1, 0, "rose", 2), (1, 0, 1, "flopped", 2), (1, 0, 0, "flopped", 1),
                        (0, 1, 0, "flopped", 2), (0, 0, 1, "flopped", 1), (0, 1, 1, "rose", 1)])

for depth in [1, 2, 3, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=0)
    model.fit(cakes[features], cakes["result"])
    old_right = round(model.score(cakes[features], cakes["result"]) * 20)
    new_right = round(model.score(new_cakes[features], new_cakes["result"]) * 10)
    print("depth", depth, "| old cakes right:", old_right, "of 20 | new cakes right:", new_right, "of 10")

# %% [markdown]
# **Change it:** inside `DecisionTreeClassifier(...)`, add `min_samples_leaf=2,` before `random_state=0`, so that every leaf must hold at least two cakes. Run it again.
#
# <details><summary>What you should see</summary>
#
# One question: 17 old and 6 new right. Two questions: 18 old and 9 new. Three questions, which here is the same as no limit: all 20 old cakes right, but only 5 of the 10 new ones. The full tree uses the bowl to remember a few odd cakes one by one: a green bowl saves a cake in one place, and the other bowl in another. That is memorising, and the new cakes catch it. Two questions deep is the tree to keep.
#
# With `min_samples_leaf=2` the deep trees cannot give an odd cake a leaf of its own, so they stop at the two-question tree: 18 old and 9 new right. That is stopping early.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn, cut back afterwards
# The other way to prune: grow the whole tree first, then cut back. In scikit-learn the setting is `ccp_alpha`, a price for every extra leaf. The higher the price, the more branches it cuts, starting with the ones that help least on the old cakes. You then check each result on the new cakes, as the video said.
#
# Change the line marked "your turn", run the cell, and find the tree you would keep.

# %%
my_alpha = 0.0              # <-- your turn: try 0.05, then 0.07, then 0.1

pruned = DecisionTreeClassifier(ccp_alpha=my_alpha, random_state=0)
pruned.fit(cakes[features], cakes["result"])
print(export_text(pruned, feature_names=features, show_weights=True))
print("Leaves:", pruned.get_n_leaves())
print("Old cakes right:", round(pruned.score(cakes[features], cakes["result"]) * 20), "of 20")
print("New cakes right:", round(pruned.score(new_cakes[features], new_cakes["result"]) * 10), "of 10")

# %% [markdown]
# <details><summary>One solution</summary>
#
# With `my_alpha = 0.0` nothing is cut: 6 leaves, 20 of 20 old cakes, 5 of 10 new ones. With 0.05 the cold-oven side is cut back to a single leaf: 4 leaves, 19 old and 7 new right. With 0.07 the last bowl question goes too: 3 leaves, 18 old and 9 new right. That is the one to keep. With 0.1 only the oven question is left: 2 leaves, 17 old and 6 new right. Cut too far, and the tree misses a real rule, the baking powder.
#
# </details>
#
# That is how a tree asks the question that leaves its piles least mixed, by entropy or by Gini, and stops before it starts memorising.
