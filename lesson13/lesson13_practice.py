# %% [markdown]
# # Lesson 13 practice: Boosting, step by step
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# Mia's sixteen made-up plants: [hours of sun a day, waterings a month], and 1 = thrived, 0 = died
plants = np.array([[8, 6, 1], [3, 2, 0], [12, 4, 1], [7, 2, 1], [8, 4, 1], [8, 8, 0], [8, 10, 0], [8, 12, 0],
                   [6, 7, 1], [10, 12, 1], [4, 4, 1], [3, 12, 0], [1, 4, 0], [0, 6, 0], [3, 9, 0], [1, 10, 0]])
X, y = plants[:, :2], plants[:, 2]
print("Plants:", len(y), "| thrived:", y.sum(), "| died:", len(y) - y.sum())

# %% [markdown]
# ## Task 1: Round one, by the numbers
# Every plant gets a weight: a slice of one bar, 1/16 each at the start. Round one asks: more than 3 hours of sun? Then it thrives.
#
# - Its **weighted error** (error rate) is the total weight of the plants it gets wrong.
# - Its **say** (classifier weight, alpha) comes from the curve in the video: the smaller the error, the bigger the say. The formula is in the code, for the curious.
# - Then the missed slices grow, the others shrink, and the bar is scaled back up to one.
#
# **Predict:** after round one, what share of the bar will the three missed plants hold? Mia guessed six sixteenths.

# %%
weights = np.full(16, 1 / 16)                     # sixteen equal slices of one bar
votes = (X[:, 0] > 3).astype(int)                 # more than 3 hours of sun? then it thrives (1)
missed = votes != y
error = weights[missed].sum()                     # weighted error: the weight of the plants it gets wrong
say = 0.5 * np.log((1 - error) / error)           # the smaller the error, the bigger the say
print("Missed plants:", missed.sum(), "| weighted error:", round(error, 3), "| say:", round(say, 2))

grow, shrink = np.exp(say), np.exp(-say)          # a bigger say means a bigger change
weights = np.where(missed, weights * grow, weights * shrink)
print("Missed slices times", round(grow, 2), "| others times", round(shrink, 2), "| the bar now adds up to", round(weights.sum(), 2))
weights = weights / weights.sum()                 # scale back up until the bar adds up to one
print("Each missed plant now weighs", round(weights[missed][0], 3), "| 1/6 is", round(1 / 6, 3))
print("Each other plant now weighs", round(weights[~missed][0], 3), "| 1/26 is", round(1 / 26, 3))
print("Share of the bar held by the missed plants:", round(weights[missed].sum(), 3))

errors = np.linspace(0.02, 0.5, 49)               # the say curve, from small errors to a coin flip
plt.plot(errors, 0.5 * np.log((1 - errors) / errors))
plt.xlabel("weighted error")
plt.ylabel("say")
plt.title("The smaller the error, the bigger the say")
plt.show()

# %% [markdown]
# **Change it:** change the question to "more than 5 hours of sun?" by editing `X[:, 0] > 3` to `X[:, 0] > 5`, and run the cell again. Then change it back.
#
# <details><summary>What you should see</summary>
#
# Round one misses three plants, so its weighted error is 3/16, about 0.19, and its say is about 0.73: the video's "about zero point seven". Each missed slice roughly doubles (times 2.08) and each other slice drops to roughly half (times 0.48). The bar then adds up to only 0.78, so everything is scaled back up. The three missed plants end up with half the bar, one sixth each, and the thirteen others share the other half, one twenty-sixth each. Six sixteenths was not enough.
#
# With "more than 5 hours", four plants are missed: the error is 0.25 and the say about 0.55. After re-weighting the four missed plants again hold exactly half the bar (one eighth each). It is not luck: the plants just missed always end up with half, so the same question would now be a coin flip, with a say of zero.
#
# </details>

# %% [markdown]
# ## Task 2: Rounds two and three
# Now the computer chooses each round's question, as in the video: it tries every one-question tree on the current weights and keeps the one with the smallest weighted error. The first cell only defines two helpers. The second runs three rounds.
#
# **Predict:** alone, round one gets 13 plants right, round two 12, round three 11. Which member will get the biggest say?

# %%
def best_question(weights, labels):
    """Try every one-question tree; keep the one with the smallest weighted error."""
    best = None
    for feature in [0, 1]:                        # 0 = hours of sun, 1 = waterings a month
        for cut in range(12):                     # the question: more than cut?
            for yes_means in [0, 1]:              # a yes means dies (0) or thrives (1)
                votes = np.where(X[:, feature] > cut, yes_means, 1 - yes_means)
                error = weights[votes != labels].sum()
                if best is None or error < best["error"] - 1e-9:
                    best = {"feature": feature, "cut": cut, "yes_means": yes_means, "votes": votes, "error": error}
    return best

def run_rounds(labels, n_rounds):
    weights = np.full(16, 1 / 16)                 # at the start every slice is the same
    team = []
    for round_number in range(n_rounds):
        member = best_question(weights, labels)
        member["say"] = 0.5 * np.log((1 - member["error"]) / member["error"])
        missed = member["votes"] != labels
        weights = np.where(missed, weights * np.exp(member["say"]), weights * np.exp(-member["say"]))
        member["weights_after"] = weights / weights.sum()
        weights = member["weights_after"]
        team.append(member)
    return team

# %%
names = ["hours of sun", "waterings a month"]
outcome = ["dies", "thrives"]
team = run_rounds(y, 3)
for number, member in enumerate(team, start=1):
    print(f"Round {number}: more than {member['cut']} {names[member['feature']]}? yes -> {outcome[member['yes_means']]}")
    print(f"   right alone: {(member['votes'] == y).sum()} of 16 | weighted error: {member['error']:.2f} | say: {member['say']:.2f}")

# %% [markdown]
# **Change it:** at the end of the `for` loop, add one more line, indented like the others: `print("   weights after:", np.round(member["weights_after"], 3))`. Run it and look at the bar after each round.
#
# <details><summary>What you should see</summary>
#
# Round two asks "more than 7 waterings a month? Then it dies." It gets the three heavy plants right but misses four light ones. Round three asks "more than 8 hours of sun? Then it thrives." It gets those four but misses five others, the most of any round.
#
# Yet the weighted errors are about 0.19, 0.15 and 0.11, so the says are about 0.73, 0.85 and 1.03: the video's 0.7, 0.9 and 1. Round three, with the most mistakes, gets the biggest say, because it missed only the lightest plants.
#
# In the weights you see the halves: after round two the four missed plants hold 0.125 each (one eighth), and the lightest plants weigh about 0.023, just over two percent.
#
# </details>

# %% [markdown]
# ## Task 3: The team's vote
# Each member votes thrives or dies, and the team adds up the says on each side. The bigger total wins. First the video's plant: 8 hours of sun, watered 6 times a month. It thrived. Then the same sums for all sixteen plants.
#
# **Predict:** the member with the biggest say votes dies. Will the team say dies too?

# %%
def member_vote(member, plant):
    yes = plant[member["feature"]] > member["cut"]
    return member["yes_means"] if yes else 1 - member["yes_means"]

def team_answer(team, plant):
    thrives = sum(m["say"] for m in team if member_vote(m, plant) == 1)
    dies = sum(m["say"] for m in team if member_vote(m, plant) == 0)
    return int(thrives > dies)                    # 1 = thrives, 0 = dies

plant = [8, 6]
for number, member in enumerate(team, start=1):
    print("Member", number, "votes", outcome[member_vote(member, plant)], "with a say of", round(member["say"], 2))
print("The team says:", outcome[team_answer(team, plant)])
right = sum(team_answer(team, p) == label for p, label in zip(X, y))
print("The team gets", right, "of 16 right")

# %% [markdown]
# **Change it:** count heads instead of says. In the two `sum(...)` lines, replace `m["say"]` with `1`, and run the cell again. Then change it back.
#
# <details><summary>What you should see</summary>
#
# The first two members vote thrives with 0.73 and 0.85: about 1.6 together. The third votes dies with 1.03. Thrives wins, and it is right: the two smaller says outvote the biggest one. The team gets all sixteen right, though alone no member got more than thirteen.
#
# Counting heads gives the same answers here, as Mia noticed: with three members, no single one can outvote the other two. With more members, or one much stronger one, the says change the result.
#
# </details>

# %% [markdown]
# ## Task 4: The same with scikit-learn
# `AdaBoostClassifier` (adaptive boosting) does all of this for you. We give it one-question trees (`DecisionTreeClassifier(max_depth=1)`) and three rounds. `estimator_errors_` holds the weighted errors and `estimator_weights_` the says. `staged_score` scores the team after each round.
#
# **Predict:** will scikit-learn pick the same three questions?

# %%
ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=3, random_state=0)
ada.fit(X, y)
for number, (tree, error, weight) in enumerate(zip(ada.estimators_, ada.estimator_errors_, ada.estimator_weights_), start=1):
    question = names[tree.tree_.feature[0]] + " more than " + str(tree.tree_.threshold[0])
    print("Round", number, "|", question, "| weighted error:", round(error, 2),
          "| library's weight:", round(weight, 2), "| half of it:", round(weight / 2, 2))
print("Plants right after each round:", [round(score * 16) for score in ada.staged_score(X, y)])

# %% [markdown]
# **Change it:** replace `max_depth=1` with `max_depth=None`, so every member is a deep tree, and run it again.
#
# <details><summary>What you should see</summary>
#
# The same three questions: more than 3.5 hours of sun is "more than 3" for whole hours, more than 7.5 waterings is "more than 7", and more than 9 hours is "more than 8", since no plant has 9. The weighted errors are the same, 0.19, 0.15 and 0.11. The library's weights are 1.47, 1.7 and 2.05: exactly double the says, because scikit-learn leaves out the one half in the formula. Doubling every say does not change which side has the bigger total, so the vote is the same. After each round the team gets 13, 12, then all 16 right.
#
# With deep trees, the first member memorises all sixteen plants in round one: its error is zero, and scikit-learn stops after that single member. Nothing is left for the next rounds to fix. That is why the members are kept simple, on purpose.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn, one wrong label
# Say Mia's notebook is wrong about plant 5 (8 hours of sun, 4 waterings): it thrived, but it is written down as died. Choose how many rounds to run. For every round the cell prints how many plants match the notebook, plant 5's share of the bar, and the share of new plants the team gets wrong. The new plants are made up: one at every spot of the chart, 0 to 12 hours of sun and 0 to 12 waterings, labelled with the pattern Mia's plants follow.

# %%
n_rounds = 11                    # <-- your turn: how many rounds, for example 3, 5 or 11

notebook = y.copy()
notebook[4] = 0                  # plant 5 thrived, but the notebook says died
new_plants = np.array([[sun, water] for sun in range(13) for water in range(13)])
new_truth = ((new_plants[:, 0] > 3) & (new_plants[:, 1] <= 7)) | (new_plants[:, 0] > 9)
team_wrong = run_rounds(notebook, n_rounds)
for k in range(1, n_rounds + 1):
    members = team_wrong[:k]                      # the team after round k
    match = sum(team_answer(members, p) == label for p, label in zip(X, notebook))
    new_wrong = np.mean([team_answer(members, p) != truth for p, truth in zip(new_plants, new_truth)])
    plant_5_share = team_wrong[k - 1]["weights_after"][4]
    print(f"After round {k}: matches the notebook on {match} of 16 | "
          f"plant 5 holds {plant_5_share:.2f} of the bar | new plants wrong: {new_wrong:.0%}")

# %% [markdown]
# <details><summary>One solution</summary>
#
# With `n_rounds = 11`: after round 3 the team gets only 3% of the new plants wrong, and plant 5 is the one plant where it disagrees with the notebook. The team keeps disagreeing there, so that slice grows heavy and stays heavy: after round 5 it holds 0.31 of the bar, almost a third. After round 11 the team agrees with the notebook on all sixteen, but its mistakes on new plants have jumped to 18%. One wrong word in the notebook, and it takes over the team.
#
# So more rounds are not always better. You choose the number of rounds on validation data and stop where new examples come out best: here, after round 3.
#
# </details>
#
# That is boosting: it gives the mistakes more weight, gives each member a say from its weighted error, and adds up the says, so simple members make a strong team.
