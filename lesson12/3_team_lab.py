# Build the Team, in Python: bagging and boosting on Mia's sixteen plants (all made up).
# Needs numpy and scikit-learn:  pip install numpy scikit-learn   then:  python 3_team_lab.py
# plants.csv: the sixteen plants from the video. new_plants.csv: forty more made-up plants the models never learn from.
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier

def load(name):
    d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=int)
    return d[:, :2], d[:, 2]          # features: hours of sun a day, times watered a month; label: 1 thrived, 0 died

X, y = load("plants.csv")
Xn, yn = load("new_plants.csv")
grid = np.array([(s, w) for w in np.arange(-0.25, 12.5, 0.5) for s in np.arange(-0.25, 12.5, 0.5)])   # 26 x 26 points over the chart

def score(model):
    return f"{(model.predict(X) == y).sum():2d}/16 on Mia's plants, {(model.predict(Xn) == yn).sum():2d}/40 on new plants"

def changes(make):
    # how jumpy is a recipe? train it twice with different luck and count how much of the chart changes
    a, b = make(1).fit(X, y).predict(grid), make(2).fit(X, y).predict(grid)
    return f"{100 * (a != b).mean():4.1f}% of the chart changes with different luck"

print("1. One deep tree, trained on a random draw of the plants (with putting back), against a vote of many")
for n in (1, 10, 100):
    make = lambda r, n=n: BaggingClassifier(DecisionTreeClassifier(), n_estimators=n, random_state=r)
    print(f"   bagging {n:3d} tree{'s' if n > 1 else ' '}: {score(make(0).fit(X, y))} | {changes(make)}")

print("\n2. Boosting one-question trees (this recipe is called AdaBoost; lesson 13 takes it apart)")
for n in (1, 2, 3, 10, 50):
    m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=n, random_state=0).fit(X, y)
    print(f"   boosting {n:2d} round{'s' if n > 1 else ' '}: {score(m)}")
m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=3, random_state=0).fit(X, y)
for k, (t, a) in enumerate(zip(m.estimators_, m.estimator_weights_), 1):
    f, cut = t.tree_.feature[0], t.tree_.threshold[0]     # sklearn cuts halfway between two values: 3.5 means "more than 3"
    bar = "#" * round(20 * a / m.estimator_weights_.max())
    print(f"   member {k}: {'hours of sun' if f == 0 else 'times watered'} more than {cut:.1f}?  its say: {bar}")

print("\n3. Bagging one-question trees instead: they all make the same mistakes")
for n in (1, 101):
    m = BaggingClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=n, random_state=0).fit(X, y)
    print(f"   bagging {n:3d} one-question tree{'s' if n > 1 else ' '}: {score(m)}")

print("\n4. A notebook mistake: the plant with 3 hours of sun, watered 9 times a month, died, but we write down 'thrived'")
yb = y.copy(); yb[(X[:, 0] == 3) & (X[:, 1] == 9)] = 1
for n in (3, 10, 20, 100, 500):
    m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=n, random_state=0).fit(X, yb)
    print(f"   boosting {n:3d} rounds:    goes along with the wrong note? {'yes' if m.predict([[3, 9]])[0] else 'no '} | "
          f"{(m.predict(Xn) == yn).sum():2d}/40 on new plants")
for n in (10, 100, 500):
    m = BaggingClassifier(DecisionTreeClassifier(), n_estimators=n, random_state=0).fit(X, yb)
    print(f"   bagging {n:3d} deep trees: goes along with the wrong note? {'yes' if m.predict([[3, 9]])[0] else 'no '} | "
          f"{(m.predict(Xn) == yn).sum():2d}/40 on new plants")
# Boosting ignores the wrong note at first, then, round after round, bends until it agrees with it, and its score on
# new plants wobbles. Bagging's deep trees memorise the note too (a deep tree memorises everything it draws), but
# adding more of them hardly changes the score: more bagging rarely hurts.

# Try next: change n_estimators, use DecisionTreeClassifier(max_depth=2) inside AdaBoost,
# or mislabel a different plant in step 4. Which recipe suffers more?
