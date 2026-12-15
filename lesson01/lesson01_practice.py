# %% [markdown]
# # Lesson 1 practice: What AI really is
# From "Okay, But How?" with Sam and Mia.
#
# Run the cells from top to bottom (click a cell, then press Shift+Enter). Each task asks you to **predict** first, then run, then **change** one thing. Nothing here can break: if you get lost, run everything again from the top.
#
# The first cell loads the tools and three days of made-up mail: 36 short messages, each marked "spam" or "normal", with the hour it was sent.

# %%
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

mail_rows = [
    (1, 2, "spam", "Cheap watches, just 4U"), (1, 3, "spam", "You won a prize 4U, claim it now"), (1, 4, "spam", "Free gift card 4U, today only"),
    (1, 2, "spam", "Cheap sunglasses 4U, free shipping"), (1, 3, "spam", "A free cruise 4U, reply to claim"), (1, 1, "spam", "Lucky winner 4U, your prize is waiting"),
    (1, 9, "normal", "Meeting moved to 3 pm, same room"), (1, 18, "normal", "Are you free for dinner on Friday"), (1, 10, "normal", "Your library book is due tomorrow"),
    (1, 20, "normal", "Photos from the hike are in the shared album"), (1, 8, "normal", "Dentist reminder: Tuesday at 9"), (1, 14, "normal", "Can you send me the budget file"),
    (2, 2, "spam", "Designer bags For U, half price"), (2, 3, "spam", "Low rates on loans For U"), (2, 4, "spam", "Phone cases For U, two for one"),
    (2, 1, "spam", "New perfume samples For U"), (2, 3, "spam", "Vitamins For U, order before midnight"), (2, 2, "spam", "Running shoes For U, free delivery"),
    (2, 9, "normal", "Is the 3 pm meeting still on"), (2, 19, "normal", "Thanks for the flowers, Mum loved them"), (2, 11, "normal", "Your parcel was left with a neighbor"),
    (2, 17, "normal", "Who is bringing dessert on Friday"), (2, 15, "normal", "The school trip form is attached"), (2, 21, "normal", "Flight lands early, see you at the gate"),
    (3, 2, "spam", "Garden tools For U, order now"), (3, 4, "spam", "Hotel deals For U this weekend"), (3, 3, "spam", "Concert tickets For U, half price"),
    (3, 1, "spam", "Tablets F0R U, two for one"), (3, 3, "spam", "Car insurance F0R U"), (3, 2, "spam", "Kitchen knives F0R U, order before midnight"),
    (3, 12, "normal", "Lunch at noon on Monday"), (3, 16, "normal", "Budget looks good, sending it on"), (3, 20, "normal", "Happy birthday, the cake is in the fridge"),
    (3, 10, "normal", "Your book is ready to collect at the library"), (3, 7, "normal", "The baby is here and everyone is well"), (3, 13, "normal", "Can we move the dentist to Thursday"),
]
messages = pd.DataFrame(mail_rows, columns=["day", "hour", "label", "text"])
print(messages.groupby(["day", "label"]).size().unstack())

# %% [markdown]
# ## Task 1: Write rules, then watch the spammers switch
# This is the old way from the video: a person writes the rules. Our rule list blocks any message that contains "4u". On day 1 the spammers write "4U". On day 2 they switch to "For U". On day 3 some write "F0R U", with a zero.
#
# **Predict:** how much of day 2's spam will the rule catch?

# %%
rules = ["4u"]            # words or word parts to block, in lower case

for day in [1, 2, 3]:
    mail = messages[messages["day"] == day]
    # a message is blocked if it contains any of the rules
    blocked = mail["text"].str.lower().apply(lambda text: any(rule in text for rule in rules))
    is_spam = mail["label"] == "spam"
    print("Day", day, "| spam caught:", (blocked & is_spam).sum(), "of", is_spam.sum(),
          "| normal mail blocked:", (blocked & ~is_spam).sum())

# %% [markdown]
# **Change it:** in the cell above, change `rules = ["4u"]` to `rules = ["4u", "for u"]` and run it again.
#
# <details><summary>What you should see</summary>
#
# With only "4u", the rule catches all 6 spam messages on day 1 and none on days 2 and 3. Add "for u" and day 2 is fixed, but on day 3 only 3 of the 6 spam messages are caught: the "F0R U" ones slip through. You would have to add another rule, and another. That is the treadmill.
#
# </details>

# %% [markdown]
# ## Task 2: Let the machine learn from reported spam
# Now the new way. Nobody writes a rule. People mark mail as spam or normal, and the filter studies those examples (the data). Studying them is training, and what it works out is the model.
#
# `CountVectorizer` turns each message into counts of its words and pairs of words. `MultinomialNB` is a simple spam filter that learns which words show up more in spam. It studies days 1 and 2, then judges day 3, which it has never seen.
#
# **Predict:** no rule mentions "For U" or "F0R U". How many of the 6 spam messages on day 3 will it catch?

# %%
studied = messages[messages["day"] <= 2]     # mail people already marked
new_mail = messages[messages["day"] == 3]    # mail the filter has never seen

vectorizer = CountVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2))   # words and pairs of words
spam_filter = MultinomialNB()
spam_filter.fit(vectorizer.fit_transform(studied["text"]), studied["label"])    # training

verdicts = spam_filter.predict(vectorizer.transform(new_mail["text"]))
for text, verdict in zip(new_mail["text"], verdicts):
    print(verdict.ljust(7), "|", text)
is_spam = new_mail["label"] == "spam"
print("Day 3 spam caught:", ((verdicts == "spam") & is_spam).sum(), "of", is_spam.sum(),
      "| normal mail blocked:", ((verdicts == "spam") & ~is_spam).sum())

# %% [markdown]
# **Change it:** change `messages["day"] <= 2` to `messages["day"] <= 1`, so the filter only studies day 1, before anyone reported a "For U" message. Run it again.
#
# <details><summary>What you should see</summary>
#
# After studying days 1 and 2 it catches all 6 spam messages on day 3, even the "F0R U" ones that beat the rules, and blocks no normal mail. After studying day 1 only, it catches just 1 of the 6. It learns from examples, not reasons: once people report the new trick, it picks it up by itself. Set the line back to `<= 2` before you go on.
#
# </details>

# %% [markdown]
# ## Task 3: Look inside the filter
# The video said a trained filter can teach us something back. For every word it studied, the filter knows how much more often that word shows up in spam than in normal mail. The cell prints the six strongest signs of spam.
#
# **Predict:** which words do you expect at the top?

# %%
add_night = False    # True gives the filter one more clue: the word "night" on mail sent before 6 am

studied_mail = messages[messages["day"] <= 2]
texts = studied_mail["text"]
if add_night:
    texts = texts + np.where(studied_mail["hour"] < 6, " night", "")

inside_vectorizer = CountVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2))
inside_filter = MultinomialNB().fit(inside_vectorizer.fit_transform(texts), studied_mail["label"])

# row 1 is spam and row 0 is normal (alphabetical order): a big gap means "much more common in spam"
signs = inside_filter.feature_log_prob_[1] - inside_filter.feature_log_prob_[0]
words = inside_vectorizer.get_feature_names_out()
top_signs = [words[i] for i in np.argsort(signs)[::-1][:6]]
print("Strongest signs of spam:", top_signs)

# %% [markdown]
# **Change it:** set `add_night = True` and run it again.
#
# <details><summary>What you should see</summary>
#
# Without the hour, the top six signs are "u", "4u", "for u", "claim", "cheap" and "prize". Nobody typed "for u" in as a rule: the filter found it in the reported mail. It also found a surprise. A lonely letter "u" is the strongest sign of all, because every "For U" message contains it. That is how the filter caught "Car insurance F0R U" in Task 2: "u" is the only word in that message it had seen before.
#
# With `add_night = True`, "night" goes straight to the top, because the spam in this mail was sent in the small hours. That is the kind of surprise the video meant: a clue no person had thought to look for.
#
# </details>

# %% [markdown]
# ## Task 4: Many small sums at once
# Why is all this happening now? Part of the answer is computing power: chips that do thousands of small sums at once. Your computer can show the idea. The cell adds up the same five million numbers twice: once with a loop, one number at a time, and once with NumPy, which hands the whole job over in one go.
#
# **Predict:** which finishes first, and by how much: twice as fast, ten times, or more?

# %%
how_many = 5_000_000
numbers = np.arange(how_many)

start = time.perf_counter()
loop_total = 0
for number in range(how_many):          # one sum at a time
    loop_total += number
loop_seconds = time.perf_counter() - start

start = time.perf_counter()
numpy_total = numbers.sum()             # the whole job at once
numpy_seconds = time.perf_counter() - start

print("Same answer:", loop_total == numpy_total)
print("One at a time:", round(loop_seconds, 3), "seconds")
print("All at once:  ", round(numpy_seconds, 4), "seconds")
print("All at once was about", round(loop_seconds / numpy_seconds), "times faster")

# %% [markdown]
# **Change it:** run the cell two or three more times and watch the numbers. They change a little each run, because your computer is doing other things too.
#
# <details><summary>What you should see</summary>
#
# Both ways get the same total, but the all-at-once way is many times faster every time. NumPy is not a graphics chip, but the idea is the same one Mia put into words: a thousand painters instead of one. Training a model is millions of small sums, so chips that do them all at once are a big part of why AI took off when it did.
#
# </details>

# %% [markdown]
# ## Task 5: Your turn
# Write your own message and see what the filter from Task 2 makes of it. It also prints how sure it is, as a share between 0 and 1.

# %%
my_message = "Cheap concert tickets For U, reply now"    # <-- your turn: write any message

my_words = vectorizer.transform([my_message])
print("The filter says:", spam_filter.predict(my_words)[0])
for label, share in zip(spam_filter.classes_, spam_filter.predict_proba(my_words)[0]):
    print("  how sure it is of", label + ":", round(share, 2))

# %% [markdown]
# <details><summary>One solution</summary>
#
# The message the cell starts with is spam, and the filter is close to 1 sure. Now try a normal one:
#
# `my_message = "Are you free for lunch on Friday"`
#
# The filter says normal, about 0.99 sure.
#
# Then try to fool it. A new trick that only uses words from normal mail gets through: `"Your account needs attention, see the attached form"` comes out normal, about 0.99 sure. The filter has no examples of that trick yet. Once people report a few, it learns again.
#
# </details>
#
# That is the whole lesson in code: rules can't keep up, so let the machine learn from examples.
