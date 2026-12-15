# %% [markdown]
# # Lesson 5 practice: Who is nearest? Distance and feature scaling
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.

# %%
import pandas as pd
from sklearn.metrics import DistanceMetric
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

# %% [markdown]
# ## Task 1: Measure two ways
# Sam's chart from the video: age goes across, income goes up, counted in thousands of dollars. Anna is 30 and earns 50 thousand, Clara is 33 and earns 54 thousand, Ben is 60 and earns 50 thousand.
#
# `DistanceMetric` measures distances in scikit-learn. `"euclidean"` is the straight line, `"manhattan"` is the city block.
#
# **Predict:** how far is Clara from Anna by each measure? And Ben?

# %%
anna_on_chart = [[30, 50]]                  # age, income in thousands of dollars
clara_and_ben = [[33, 54], [60, 50]]

measures = {"straight line": "euclidean", "city block": "manhattan"}
for plain_name, metric_name in measures.items():
    metric = DistanceMetric.get_metric(metric_name)
    to_clara, to_ben = metric.pairwise(anna_on_chart, clara_and_ben)[0]
    print(plain_name, "| Anna to Clara:", round(to_clara, 2), "| Anna to Ben:", round(to_ben, 2))

# %% [markdown]
# **Change it:** add a third measure to the `measures` line: `"chessboard": "chebyshev"`, and run it again.
#
# <details><summary>What you should see</summary>
#
# The straight line gives 5 for Clara, the city block 7 (3 plus 4). Ben is 30 by both, because he differs from Anna in one feature only. The chessboard measure is one of the "few others" Sam mentioned: it keeps only the bigger gap, like a king in chess, so Clara is 4 and Ben is still 30.
#
# </details>

# %% [markdown]
# ## Task 2: Plain dollars
# Here are the travel site's 30 training customers (made up, but Ben and Clara are among them). The computer gets income in plain dollars. KNN from lesson 4 asks the five nearest customers which holiday they booked.
#
# **Predict:** which customers will it call nearest to Anna?

# %%
customers = pd.DataFrame(
    [["Priya", 26, 36000, "Hiking"], ["Tomas", 28, 71000, "Hiking"], ["Yuki", 30, 62000, "Hiking"], ["Omar", 31, 64000, "City break"],
     ["Lena", 32, 20000, "Hiking"], ["Kwame", 32, 92000, "City break"], ["Sofia", 33, 31000, "Hiking"], ["Mateo", 35, 96000, "City break"],
     ["Aisha", 35, 78000, "Beach"], ["Lukas", 35, 120000, "City break"], ["Mei", 37, 60000, "Beach"], ["Diego", 39, 68000, "Beach"],
     ["Fatima", 40, 47000, "City break"], ["Jonas", 40, 54000, "Beach"], ["Nia", 41, 42000, "Beach"], ["Ravi", 41, 65000, "Beach"],
     ["Elena", 42, 81000, "City break"], ["Hiro", 43, 57000, "Beach"], ["Zara", 45, 45000, "Beach"], ["Pedro", 45, 42000, "Beach"],
     ["Ingrid", 46, 46000, "Beach"], ["Kofi", 46, 78000, "Beach"], ["Marta", 47, 52000, "Beach"], ["Chen", 47, 70000, "City break"],
     ["Olga", 48, 55000, "Beach"], ["Rashid", 53, 60000, "Cruise"], ["Leo", 20, 54000, "Hiking"], ["Rosa", 70, 50000, "Cruise"],
     ["Ben", 60, 50000, "Cruise"], ["Clara", 33, 54000, "Hiking"]],
    columns=["name", "age", "income", "holiday"])
features = ["age", "income"]
anna = pd.DataFrame([[30, 50000]], columns=features)

income_unit = 1                                   # 1 means plain dollars, as the computer gets them
X = customers[features] / [1, income_unit]        # age stays in years
anna_point = anna / [1, income_unit]

knn = KNeighborsClassifier(n_neighbors=5).fit(X, customers["holiday"])
print("Suggested holiday for Anna:", knn.predict(anna_point)[0])
distances, rows = knn.kneighbors(anna_point)
for distance, row in zip(distances[0], rows[0]):
    print("  neighbor:", customers["name"][row], "|", customers["holiday"][row], "| distance", round(distance, 1))

# %% [markdown]
# **Change it:** set `income_unit = 1000`, so income is counted in thousands as on Sam's chart, and run it again.
#
# <details><summary>What you should see</summary>
#
# In plain dollars the nearest are Ben (30 away) and Rosa (40 away), both 30 or more years older than Anna, and the site suggests a cruise. The next one, Marta, is already about 2,000 away: income decides almost everything. Counted in thousands, Clara comes first, 5 away, and the suggestion becomes hiking. Same customers, different units, different answer.
#
# </details>

# %% [markdown]
# ## Task 3: Two rulers
# Feature scaling puts every feature on the same kind of ruler. Both scalers learn their numbers from the 30 training customers with `fit`, then `transform` rescales anyone with those numbers.
#
# **Predict:** after standardizing, how many steps is Ben from Anna? And Clara?

# %%
minmax = MinMaxScaler().fit(customers[features])      # learns the lowest and highest of each feature
standard = StandardScaler().fit(customers[features])  # learns the average and the typical spread
print("Min-max, age:", minmax.data_min_[0], "becomes 0 and", minmax.data_max_[0], "becomes 1")
print("Standardizing, age: average", standard.mean_[0], "| typical spread", round(standard.scale_[0], 2))
print("Standardizing, income: average", standard.mean_[1], "| typical spread", round(standard.scale_[1], 2))

people = pd.DataFrame([[30, 50000], [60, 50000], [33, 54000]], columns=features, index=["Anna", "Ben", "Clara"])
ruler = standard                                      # which ruler to measure with
scaled = pd.DataFrame(ruler.transform(people), columns=features, index=people.index)
print(scaled.round(2))

straight = DistanceMetric.get_metric("euclidean")
to_ben, to_clara = straight.pairwise(scaled.loc[["Anna"]].values, scaled.loc[["Ben", "Clara"]].values)[0]
print("Straight line from Anna to Ben:", round(to_ben, 2), "| to Clara:", round(to_clara, 2))

# %% [markdown]
# **Change it:** set `ruler = minmax` and run it again.
#
# <details><summary>What you should see</summary>
#
# Standardized, ages average 40 with a typical spread of 10, so Anna is -1 (one step below) and Ben is +2. Ben is 3 steps from Anna and Clara only 0.36: less than half a step, as in the video. With min-max, Anna's age becomes 0.2 and Ben's 0.8. The numbers are smaller, but Clara still wins by far: about 0.07 against 0.6.
#
# </details>

# %% [markdown]
# ## Task 4: Real data, wines
# The wine dataset comes with scikit-learn: 178 wines from three growers, each with 13 measurements. Some run in the hundreds, some are below 2. We split the wines as in lesson 2 and ask KNN to name the grower, first without scaling, then with `make_pipeline`, which scales first and then asks the neighbors.
#
# `fit` sees only the training wines, so the scaler learns its numbers from them alone. The test wines are scaled with those same numbers.
#
# **Predict:** will scaling make a big difference here, or a small one?

# %%
wine = load_wine()
print("Wines:", len(wine.data), "| measurements per wine:", wine.data.shape[1])
print("Proline runs from", wine.data[:, 12].min(), "to", wine.data[:, 12].max())
print("Hue runs from", wine.data[:, 10].min(), "to", wine.data[:, 10].max())

X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.2, random_state=42, stratify=wine.target)

plain_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
print("No scaling, share of test wines right:", round(plain_knn.score(X_test, y_test), 2))

scaled_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
scaled_knn.fit(X_train, y_train)                  # the ruler comes from the training wines only
print("Scaled first, share of test wines right:", round(scaled_knn.score(X_test, y_test), 2))

# %% [markdown]
# **Change it:** in the `make_pipeline` line, change `StandardScaler()` to `MinMaxScaler()` and run it again.
#
# <details><summary>What you should see</summary>
#
# Without scaling, KNN gets about 0.81 of the 36 test wines right: proline, in the hundreds and thousands, shouts over the other twelve. Standardized, it gets about 0.97. With min-max it gets every test wine right on this split. Same neighbors idea, same data: only the ruler changed.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn
# Be a new customer of the travel site. The pipeline learns its ruler from the 30 training customers only, then scales you with those same numbers and asks your five nearest neighbors.

# %%
new_customer = pd.DataFrame([[30, 50000]], columns=features)   # <-- your turn: [age, income in dollars]; this is Anna
my_scaler = StandardScaler()                                     # <-- your turn: StandardScaler() or MinMaxScaler()

travel_site = make_pipeline(my_scaler, KNeighborsClassifier(n_neighbors=5))
travel_site.fit(customers[features], customers["holiday"])     # the ruler comes from the training customers only
print("Your age and income on the ruler:", travel_site[0].transform(new_customer)[0].round(2))
print("Suggested holiday:", travel_site.predict(new_customer)[0])
shares = travel_site.predict_proba(new_customer)[0]
for holiday, share in zip(travel_site.classes_, shares):
    print("  share of the vote for", holiday + ":", round(share, 2))

# %% [markdown]
# <details><summary>One solution</summary>
#
# As it stands, Anna gets hiking, not the cruise from Task 2. Now try a customer older than anyone in training: `new_customer = pd.DataFrame([[75, 60000]], columns=features)` with `MinMaxScaler()`. His age becomes 1.1, above the oldest training customer's 1. That is fine: you keep the training ruler and never work it out again for a new customer. The site suggests a cruise, 0.6 of the vote against 0.4 for the beach.
#
# </details>
#
# That is feature scaling: before you measure distance, put every feature on the same scale, using numbers from the training data only.
