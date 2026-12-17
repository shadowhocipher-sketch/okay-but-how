# %% [markdown]
# # Lesson 2 practice: Price the houses
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.
#
# The first cell is step 1 of the workflow, get data. It makes up a town of 300 sold houses, with the three problems from the video planted on purpose. The hidden rule of this town is $200 per square foot plus a $60,000 start, plus some luck. The model will never see that line of code: it has to find the rule from the sales.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(0)                         # fixed seed: everyone gets the same town
n = 300                                                # sold houses
size = rng.choice(np.arange(900, 3001), n, replace=False)   # square feet, no two the same
size[7] = 1798                                         # this one will be written in square meters
houses = pd.DataFrame({
    "size": size,
    "unit": "sqft",
    "bedrooms": np.clip(np.round(size / 550 + rng.normal(0, 0.5, n)), 1, 6),
    "year_built": 2026 - rng.integers(1, 80, n),
    "door": rng.choice(["red", "blue", "green", "white"], n),
    "price": (60_000 + 200 * size + rng.normal(0, 20_000, n)).round(-3).astype(int),   # the hidden rule
})
houses.loc[7, ["size", "unit"]] = [167, "m2"]             # problem 1: one record in square meters
houses.loc[12, "bedrooms"] = np.nan                       # problem 2: a missing bedroom count
houses = pd.concat([houses, houses.loc[[30]]], ignore_index=True)   # problem 3: one house listed twice
print(houses.head(8))

# %% [markdown]
# ## Task 1: Clean up the table
# Step 2 is preprocessing. Each row is a sample (one sold house). The cell first counts the three problems, then fixes them: convert square meters to square feet, fill in the missing bedroom count with the middle value of all the others (the median), and delete the copy.
#
# **Predict:** after the clean-up, how many rows will be left, and what is the smallest house?

# %%
print("Rows:", len(houses))
print("Units:", houses["unit"].value_counts().to_dict())
print("Missing bedroom counts:", houses["bedrooms"].isna().sum())
print("Rows that copy another row:", houses.duplicated().sum())

clean = houses.drop_duplicates().copy()                      # delete the copy
in_m2 = clean["unit"] == "m2"
clean.loc[in_m2, "size"] = (clean.loc[in_m2, "size"] * 10.764).round().astype(int)   # 1 square meter = 10.764 sq ft
clean["unit"] = "sqft"
clean["bedrooms"] = clean["bedrooms"].fillna(clean["bedrooms"].median()).astype(int)   # fill in the blank

print("After the clean-up:", len(clean), "rows")
print("Smallest house:", clean["size"].min(), "sq ft | the converted house:", clean.loc[7, "size"], "sq ft")
print("Missing values left:", clean.isna().sum().sum())

# %% [markdown]
# **Change it:** put a `#` at the start of the line that converts square meters (the one with `10.764`) and run the cell again.
#
# <details><summary>What you should see</summary>
#
# Before the clean-up there are 301 rows: one house in square meters, one missing bedroom count and one copy. After it there are 300 rows and nothing is missing. The converted house is 1,798 sq ft (167 m2, the video's example), and the smallest house is 904 sq ft.
#
# Without the conversion, the smallest "house" is 167 sq ft, smaller than a garage, with a price for 1,800 sq ft. The model would have studied nonsense. Clean data in, usually a better model out. Remove the `#` before you go on.
#
# </details>

# %% [markdown]
# ## Task 2: Choose the clues
# Step 3 is feature engineering: keep the clues that help, drop the ones that don't, and build better ones. The cell first asks whether door color says anything about price, then turns the year built into an age.
#
# **Predict:** do houses with red doors sell for more than houses with blue ones?

# %%
print(clean.groupby("door")["price"].mean().round(-3).astype(int))   # average price for each door color

clean["age"] = 2026 - clean["year_built"]                 # a better clue than the year
print("A house built in 1994 is", 2026 - 1994, "years old")

features = clean[["size", "bedrooms", "age"]]             # the clues: door color is dropped
label = clean["price"]                                    # the answer
print("Features:", list(features.columns), "| label: price")

# %% [markdown]
# **Change it:** in the first line, change `"door"` to `"bedrooms"` and run it again.
#
# <details><summary>What you should see</summary>
#
# By door color, the average prices are all between $447,000 and $467,000. The small gap is luck, from which colors happened to land on bigger houses, so door color is dropped. A house built in 1994 is 32 years old.
#
# By bedrooms, the average price climbs at every step, from about $262,000 for one bedroom to about $617,000 for six. That is a clue worth keeping. Change it back to `"door"` before you go on.
#
# </details>

# %% [markdown]
# ## Task 3: Split, then train
# First the split, before any training: 80% of the houses to study (the training set) and 20% locked away (the test set). Then step 4, training: `LinearRegression` tries line after line through size and price and keeps the one that misses the known prices by the least.
#
# **Predict:** the town's hidden rule is $200 per square foot plus $60,000. How close will the machine get?

# %%
X_train, X_test, y_train, y_test = train_test_split(features, label, test_size=0.2, random_state=0)
print("Training houses:", len(X_train), "| test houses, locked away:", len(X_test))

line = LinearRegression()
line.fit(X_train[["size"]], y_train)                   # training: size against price
print("Dollars per square foot:", round(line.coef_[0]))
print("Starting amount:", round(line.intercept_))

new_house = pd.DataFrame({"size": [1800]})               # the Austin house: 1,800 sq ft
print("Price for", new_house["size"][0], "sq ft:", int(round(line.predict(new_house)[0], -3)))

plt.scatter(X_train["size"], y_train, s=10)
plt.plot(X_train["size"], line.predict(X_train[["size"]]), color="red")
plt.xlabel("size (sq ft)")
plt.ylabel("price ($)")
plt.title("The line the machine found")
plt.show()

# %% [markdown]
# **Change it:** change `1800` to `2400`. Work out the price by hand first, with the two numbers the cell printed.
#
# <details><summary>What you should see</summary>
#
# 240 houses to study and 60 locked away. The machine finds $199 per square foot and a start of about $59,000, very close to the hidden 200 and 60,000, without ever seeing them. Those two numbers are the model's parameters. The Austin house comes out at about $418,000, close to the video's $420,000.
#
# For 2,400 sq ft: 2,400 times 199 is $477,600, plus about $59,000, gives about $537,000. The cell prints $538,000: the real numbers have more decimals than the ones printed.
#
# </details>

# %% [markdown]
# ## Task 4: Model A or Model B?
# Step 5 is evaluation. Model A is a memorizer: for any house, it finds the single most similar house it studied and copies that price. Model B is the line from Task 3. Each one gets an average miss (MAE): how far off it is, on average, in dollars. First on the houses it studied, then on the locked test houses.
#
# **Predict:** which model has the smaller miss on the training houses? And on the test houses?

# %%
memorizer = KNeighborsRegressor(n_neighbors=1)          # Model A: copy the closest house it studied
memorizer.fit(X_train[["size"]], y_train)

for name, model in [("Model A, memorizer", memorizer), ("Model B, line", line)]:
    train_miss = mean_absolute_error(y_train, model.predict(X_train[["size"]]))
    test_miss = mean_absolute_error(y_test, model.predict(X_test[["size"]]))
    print(name, "| average miss (MAE) on training houses:", int(round(train_miss, -3)), "| on test houses:", int(round(test_miss, -3)))

misses = (y_test - line.predict(X_test[["size"]])).abs()   # how far off Model B is on each test house
print("Model B's misses on the first four test houses:", misses.head(4).round(-3).astype(int).tolist())
print("Model B's average miss over all", len(misses), "test houses:", int(round(misses.mean(), -3)))

# %% [markdown]
# **Change it:** change `n_neighbors=1` to `n_neighbors=10`, so Model A averages the ten closest houses instead of copying one. Run it again.
#
# <details><summary>What you should see</summary>
#
# Model A misses the training houses by $0 and the test houses by about $29,000. Model B misses the training houses by about $15,000 and the test houses by about $19,000. Model A memorized the answers: perfect on what it studied, worse on new houses. That is overfitting. Trust Model B.
#
# The average miss is just an average. Model B's misses on the first four test houses are about $20,000, $42,000, $30,000 and $27,000. Some houses are easy and some are not, and over all 60 test houses the average is about $19,000.
#
# With ten neighbors, Model A stops copying single houses. Its training miss jumps from $0 to about $14,000 and its test miss drops to about $21,000, close to the line. Set it back to `n_neighbors=1` before you go on.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn
# The line in Task 3 used only size. Give it more clues and see if the test miss goes down. The split stays the same, so the comparison is fair.

# %%
clues = ["size"]    # <-- your turn: try ["size", "bedrooms"], then ["size", "bedrooms", "age"]

my_line = LinearRegression().fit(X_train[clues], y_train)
print("Clues:", clues)
print("Average miss (MAE) on the test houses:", int(round(mean_absolute_error(y_test, my_line.predict(X_test[clues])), -3)))

# %% [markdown]
# <details><summary>One solution</summary>
#
# `clues = ["size", "bedrooms", "age"]`
#
# With size alone the test miss is about $19,000. Adding bedrooms, then age, leaves it at about $19,000. That is not a mistake. In this made-up town only size sets the price, and the bedroom count mostly repeats what size already says, so the extra clues add nothing new. In a real town, age would matter more. You only find out by testing on houses the model has never seen.
#
# </details>
#
# That is the whole workflow: get data, clean it, choose the clues, train, and judge the model on houses it has never seen.
