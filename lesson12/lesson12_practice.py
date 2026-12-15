# %% [markdown]
# # Lesson 12 practice: Bagging and boosting
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import numpy as np
from sklearn.ensemble import VotingClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# %% [markdown]
# ## The plants
# Mia's sixteen plants from the video, with two numbers each: hours of sun a day and waterings a month. 1 means it thrived, 0 means it died.
#
# Sixteen plants are too few to test a team on, so the cell also makes up a garden of 400 more plants of the same kind (with a fixed seed). They follow the same pattern as Mia's: enough sun helps, too much water drowns them, and very sunny plants cope. Real plants are not that tidy, so some go the other way near the edges. 300 garden plants are for learning, and 100 are kept back as new plants.

# %%
plants = np.array([[8, 6, 1], [3, 2, 0], [12, 4, 1], [7, 2, 1], [8, 4, 1], [8, 8, 0], [8, 10, 0], [8, 12, 0],
                   [6, 7, 1], [10, 12, 1], [4, 4, 1], [3, 12, 0], [1, 4, 0], [0, 6, 0], [3, 9, 0], [1, 10, 0]])
X_16, y_16 = plants[:, :2], plants[:, 2]          # [sun hours, waterings], thrived
print("Mia's plants:", len(plants), "| thrived:", y_16.sum(), "| died:", len(plants) - y_16.sum())

rng = np.random.default_rng(4)                     # a fixed seed: everyone gets the same garden
sun, water = rng.integers(0, 13, 400), rng.integers(0, 13, 400)
sun_felt = sun + rng.normal(0, 1.5, 400)           # the small surprises of real plants
water_felt = water + rng.normal(0, 1.5, 400)
thrived = (((sun_felt > 3.5) & (water_felt < 7.5)) | (sun_felt > 9.5)).astype(int)
X_garden = np.column_stack([sun, water])
X_learn, X_new, y_learn, y_new = train_test_split(X_garden, thrived, test_size=100, random_state=0)
print("Garden plants to learn from:", len(X_learn), "| new plants:", len(X_new))

# %% [markdown]
# ## Task 1: Three apps, one vote
# The video's nine plants: what really happened, and what each app said. Each app is wrong on three plants. The team says what at least two apps say.
#
# **Predict:** how many of the nine will the team get right?

# %%
truth  = np.array([1, 1, 0, 1, 1, 0, 1, 1, 0])     # plants 1 to 9: 1 = thrived, 0 = died
sprout = np.array([1, 0, 0, 1, 0, 0, 1, 1, 1])     # wrong on plants 2, 5 and 9
leafy  = np.array([0, 1, 0, 1, 0, 0, 0, 1, 0])     # wrong on plants 1, 5 and 7
bloom  = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0])     # wrong on plants 3, 6 and 8

for name, app in [("Sprout", sprout), ("Leafy", leafy), ("Bloom", bloom)]:
    print(name, "gets", (app == truth).sum(), "of 9 right")

votes_for_thrives = sprout + leafy + bloom         # 0 to 3 apps say "thrives"
team = (votes_for_thrives >= 2).astype(int)        # at least two of three
print("The team gets", (team == truth).sum(), "of 9 right")
print("The team is wrong on plant(s):", [i + 1 for i in range(9) if team[i] != truth[i]])

# %% [markdown]
# **Change it:** make three apps that learned the same way. Right after the `bloom` line, add `leafy = sprout.copy()` and `bloom = sprout.copy()`, and run the cell again.
#
# <details><summary>What you should see</summary>
#
# Each app gets six of nine right, and the team gets eight: better than any of them. On most plants only one app is wrong, and the other two outvote it. Only on plant 5 are two apps wrong, and there the team is wrong too.
#
# With three copies of Sprout, the team gets six of nine, just like Sprout. Copies make the same mistakes on the same plants, so the vote changes nothing. The trick is not more members. It is different mistakes.
#
# </details>

# %% [markdown]
# ## Task 2: A team of three models
# Now real models instead of apps, on the garden. `VotingClassifier` puts models into one team. The members are three you have met: K nearest neighbors (lesson 4), a small tree only two questions deep, and a deep tree (lesson 8). `voting="hard"` means each member gets one vote. The cell also counts, for each new plant, how many members got it wrong.
#
# **Predict:** will the team beat all three members, as Mia's apps did?

# %%
members = [("neighbors", KNeighborsClassifier(n_neighbors=5)),
           ("small tree", DecisionTreeClassifier(max_depth=2, random_state=0)),
           ("deep tree", DecisionTreeClassifier(random_state=0))]
answers = []
for name, model in members:
    model.fit(X_learn, y_learn)
    answers.append(model.predict(X_new))
    print(name, "gets", round(model.score(X_new, y_new) * 100), "of 100 new plants right")

team = VotingClassifier(members, voting="hard").fit(X_learn, y_learn)
print("The team gets", round(team.score(X_new, y_new) * 100), "right")

members_wrong = (np.array(answers) != y_new).sum(axis=0)   # 0 to 3 members wrong, per plant
print("Plants with exactly one member wrong (the vote fixes these):", (members_wrong == 1).sum())
print("Plants with two or three members wrong (the team is wrong too):", (members_wrong >= 2).sum())

# %% [markdown]
# **Change it:** change `voting="hard"` to `voting="soft"` and run it again. Soft voting averages the members' shares of the vote (as in lesson 4's last task) instead of counting one vote each.
#
# <details><summary>What you should see</summary>
#
# The members get 88, 82 and 86 right, and the team gets 89: a little better than its best member. Nineteen plants had exactly one member wrong, and the vote fixed them. But on eleven plants two or three members were wrong together, so the team was wrong too. Real models share more of their mistakes than Mia's apps, so the gain is usually smaller, as Sam said.
#
# With soft voting the team gets 86 here. Neither way always wins; you try both.
#
# </details>

# %% [markdown]
# ## Task 3: Bagging deep trees
# Bagging gives each member its own random draw of the plants, the same size, drawn with putting back, and an equal vote. `BaggingClassifier` does that. We bag deep trees, because a deep tree is jumpy. For 1, 10 and 100 trees the cell scores the team on the new plants, then builds it again from fresh draws (a different `random_state`) and counts how many answers change.
#
# Each draw leaves about a third of the plants out. `oob_score=True` scores every plant with only the trees that never saw it ("out of bag"): a free check.
#
# **Predict:** with fresh draws, will a hundred trees change more answers than one tree, or fewer?

# %%
for n_trees in [1, 10, 100]:
    first = BaggingClassifier(DecisionTreeClassifier(), n_estimators=n_trees, random_state=0).fit(X_learn, y_learn)
    again = BaggingClassifier(DecisionTreeClassifier(), n_estimators=n_trees, random_state=1).fit(X_learn, y_learn)
    changed = (first.predict(X_new) != again.predict(X_new)).sum()   # answers that differ between the two
    print(n_trees, "deep trees | right on 100 new plants:", round(first.score(X_new, y_new) * 100),
          "| answers that change with fresh draws:", changed)

bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, oob_score=True, random_state=0)
bag.fit(X_learn, y_learn)
print("Out-of-bag score of the 100 trees:", round(bag.oob_score_, 2))
print("Score on the 100 new plants:", round(bag.score(X_new, y_new), 2))

# %% [markdown]
# **Change it:** in the first line, change `[1, 10, 100]` to `[1, 10, 100, 500]` and run it again.
#
# <details><summary>What you should see</summary>
#
# With one tree, fresh draws change 13 of the 100 answers. With ten trees, 3. With a hundred, just 1. Each tree is moody, but the crowd is calm. The score moves from 86 to 87, and the out-of-bag score (0.85) lands close to the score on the new plants (0.87).
#
# With 500 trees the answers barely change at all and the score stays at 87: more bagging rarely makes things worse. It is just slower.
#
# </details>

# %% [markdown]
# ## Task 4: Boosting one-question trees
# Back to Mia's sixteen plants. Boosting builds its team one after another, with simple members: trees with just one question (`max_depth=1`). `AdaBoostClassifier` does it. The cell prints each member's question, how many plants it gets right on its own, its say (on scikit-learn's own scale), and how many the team gets right after each round. Then it bags the same one-question trees instead.
#
# **Predict:** after three rounds, how many of the sixteen will the boosted team get right? And a hundred bagged one-question trees?

# %%
names = ["hours of sun", "waterings a month"]
boost = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=3, random_state=0)
boost.fit(X_16, y_16)
for number, (member, say) in enumerate(zip(boost.estimators_, boost.estimator_weights_), start=1):
    question = names[member.tree_.feature[0]] + " more than " + str(member.tree_.threshold[0])
    print("Round", number, "|", question, "| alone:", (member.predict(X_16) == y_16).sum(), "of 16 | say:", round(say, 2))
team_after_each_round = [int((answer == y_16).sum()) for answer in boost.staged_predict(X_16)]
print("The team gets right after rounds 1, 2, 3:", team_after_each_round)

bagged_stumps = BaggingClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=100, random_state=0).fit(X_16, y_16)
missed = [i + 1 for i in range(16) if bagged_stumps.predict(X_16)[i] != y_16[i]]
print("100 bagged one-question trees get", 16 - len(missed), "of 16 right. They miss plants", missed)

# %% [markdown]
# **Change it:** change `n_estimators=100` in the bagging line to `n_estimators=1000`.
#
# <details><summary>What you should see</summary>
#
# Round one asks "more than 3.5 hours of sun?", which is the video's "more than three", since the hours are whole numbers. Round two asks about more than 7.5 waterings, round three about more than 9 hours of sun (no plant has 9, so it is the video's "more than eight"). Alone they get 13, 12 and 11 right. The team gets 13, then 12, then all 16. The third member, with the most mistakes, gets the biggest say: lesson 13 shows why.
#
# The bagged one-question trees get 13 of 16, and they miss plants 6, 7 and 8: the three that drowned. With 1,000 trees it is still 13: they keep making the same mistakes, like the apps that learned the same way.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn, one wrong label
# Say Mia's notebook is wrong about plant 5 (8 hours of sun, 4 waterings): it thrived, but she wrote down died. Boosting keeps making that plant bigger. Choose how many rounds to run, and watch what the team says about plant 5, how many plants match the notebook, and how the team does on the garden's new plants.

# %%
n_rounds = 3                     # <-- your turn: how many boosting rounds, for example 3, 12 or 50

notebook = y_16.copy()
notebook[4] = 0                  # plant 5 thrived, but the notebook says died
boost_wrong = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=n_rounds, random_state=0)
boost_wrong.fit(X_16, notebook)
plant_5 = boost_wrong.predict(X_16[[4]])[0]
print("After", n_rounds, "rounds the team says plant 5", "thrives" if plant_5 == 1 else "dies")
print("Plants that match the notebook:", (boost_wrong.predict(X_16) == notebook).sum(), "of 16")
print("Right on 100 new garden plants:", round(boost_wrong.score(X_new, y_new) * 100))

# %% [markdown]
# <details><summary>One solution</summary>
#
# Try `n_rounds = 3`, then `n_rounds = 12`. After 3 rounds the team still says plant 5 thrives: it disagrees with the notebook on that one plant (15 of 16 match) and gets 89 of the new garden plants right. From 12 rounds on, the team says plant 5 dies, all 16 match the notebook, and only 79 new plants come out right. More rounds (50, 100) do not bring it back. Boosting bent the team to fit one wrong label: it memorised. That is why the number of rounds is chosen on validation data.
#
# </details>
#
# That is a team of models: it beats its members when they make different mistakes. Bagging builds it side by side, boosting builds it one after another.
