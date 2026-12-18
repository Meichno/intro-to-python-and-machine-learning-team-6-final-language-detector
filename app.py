import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools import LETTERS, clean_text, letter_frequencies, load_data, make_features

st.set_page_config(page_title="Which language is this?", page_icon="🔤")


# cache_data: we load and compute the data only once, not on every click on the page
@st.cache_data
def get_data():
    data = load_data()        # table with the text pieces (text, language, topic, source)
    X = make_features(data)   # table with the share of each of the 51 letters for every piece
    return data, X


# cache_resource: we also train the models only once
@st.cache_resource
def train_models(X_train, y_train):
    # baseline: always guesses the language that is most common in the training data
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    # letter shares are very small numbers (e.g. 0.003), so we use StandardScaler first,
    # without scaling logistic regression was much worse
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logreg.fit(X_train, y_train)

    # MLP is the small neural network from class, one hidden layer with 50 neurons
    mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(50,), max_iter=1000, random_state=0))
    mlp.fit(X_train, y_train)

    return baseline, logreg, mlp


data, X = get_data()
LANGUAGES = sorted(data["language"].unique())

# We train only on Wikipedia and keep the books for a separate test (a different source of text)
wiki = data["source"] == "wikipedia"
books = data["source"] == "books"
X_wiki = X[wiki]
y_wiki = data.loc[wiki, "language"]
X_books = X[books]
y_books = data.loc[books, "language"]

# 75% of Wikipedia for training, 25% for testing. stratify makes sure every language has the same share in the test as in training.
# keras_part.ipynb must use exactly the same split (test_size=0.25, random_state=0)!
X_train, X_test, y_train, y_test = train_test_split(X_wiki, y_wiki, test_size=0.25, random_state=0, stratify=y_wiki)

baseline, logreg, mlp = train_models(X_train, y_train)

st.title("🔤 Which language is this?")
st.caption("Final project · Introduction to Python and ML · Team 6: Mikołaj, Maksym, Maciej")


# 1. QUESTION ##########################################################################
st.header("1️⃣ Our question")
st.markdown("""
**Question:** can we recognise the language of a text only from how often each letter appears?

**Why it is interesting:** translators, search engines and spam filters have to know the language of a text
first. We wanted to check if a very simple idea, just counting letters, without knowing any words, is enough.

**What we expected** (our hypothesis, written in the README on 10.12.2026, before we collected the data):
1. For 100-character pieces, logistic regression will reach about 95% accuracy (the baseline gives only 20%).
2. Most mistakes will be between Spanish and Portuguese. Polish will be the easiest language.
3. On texts from books (not Wikipedia) accuracy will drop by a few percentage points.
""")


# 2. DATA ##############################################################################
st.header("2️⃣ Our data")
st.markdown("""
We copied the texts by hand: **5 Wikipedia articles per language** (football, dog, coffee, math, moon)
and **one book per language** (Katarynka, Alice in Wonderland, Die Verwandlung, Marianela, Dom Casmurro).
`load_data()` in `tools.py` cleans the texts and cuts them into pieces of 100 characters.
""")
st.write(f"**{len(data)} pieces** in total:")
# how many pieces each language has from Wikipedia and from the books
st.dataframe(pd.crosstab(data["language"], data["source"]))

st.subheader("Problems we found and what we did")
st.markdown("""
- **Footnotes and numbers** like [12] or 1969. They are not letters, so `clean_text()` removes them (example below).
- **Foreign words** in the articles, e.g. Latin names (Canis familiaris) or English "soccer" in the German text. We didn't copy them.
- **Old spelling** in the German and Portuguese books (daß, annos, theatro). We kept it.
""")
example = "The Moon orbits Earth at around 384,400 kilometers.[2] Humans landed on it in 1969."
col1, col2 = st.columns(2)
col1.markdown("**Before**")
col1.code(example, language=None)
col2.markdown("**After `clean_text()`**")
col2.code(clean_text(example), language=None)

st.markdown("Then `letter_frequencies()` turns every piece into 51 numbers, the share of each letter:")
# we show the text, the language and the first few letters, so you can see what the numbers look like
st.dataframe(pd.concat([data[["text", "language"]], X[list("abcde")].round(3)], axis=1).head(5))


# 3. WHAT THE DATA SHOWS ###############################################################
st.header("3️⃣ What the data shows")

# average share of each letter in each language (computed only from Wikipedia)
means = X_wiki.groupby(y_wiki).mean()

# Chart 1: letter frequencies side by side, the visitor chooses the languages (this is our widget)
st.subheader("Letter frequencies of each language, side by side")
chosen = st.multiselect("Choose languages", LANGUAGES, default=LANGUAGES)
if chosen:
    fig, ax = plt.subplots(figsize=(10, 4))
    # .T flips the table, so the letters are on the x axis and every language has its own bar colour
    means.loc[chosen, list("abcdefghijklmnopqrstuvwxyz")].T.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title("Average share of each letter a to z")
    ax.set_xlabel("letter")
    ax.set_ylabel("share of all letters")
    st.pyplot(fig)
else:
    st.info("Choose at least one language.")

# Chart 2: the 5 most typical letters.
# A typical letter is one that the language uses much more often than the average of all 5 languages.
st.subheader("The 5 most typical letters of each language")
difference = means - means.mean()
top5 = {}
for lang in LANGUAGES:
    top5[lang] = list(difference.loc[lang].sort_values(ascending=False).index[:5])
st.dataframe(pd.DataFrame(top5))

language = st.selectbox("Show the typical letters of", LANGUAGES)
letters = top5[language]
# two bars side by side: this language and the average of all 5 languages
comparison = pd.DataFrame({language: means.loc[language, letters], "average of all 5 languages": means[letters].mean()})
fig, ax = plt.subplots()
comparison.plot(kind="bar", ax=ax, rot=0)
ax.set_title(f"The 5 most typical letters: {language}")
ax.set_xlabel("letter")
ax.set_ylabel("share of all letters")
st.pyplot(fig)

# descriptive statistics: mean, median, standard deviation, min and max of the chosen letter in each language
st.subheader("Descriptive statistics")
letter = st.selectbox("Choose a letter", LETTERS, index=LETTERS.index("e"))
statistics = X_wiki[letter].groupby(y_wiki).describe()
statistics = statistics[["mean", "50%", "std", "min", "max"]].rename(columns={"50%": "median"})
st.dataframe(statistics.round(4))

# Heatmap: all 51 letters and 5 languages in one picture (the darker, the more frequent)
st.subheader("Heatmap: all letters in all languages")
fig, ax = plt.subplots(figsize=(14, 3.5))
image = ax.imshow(means[LETTERS].values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(LETTERS)))
ax.set_xticklabels(LETTERS)
ax.set_yticks(range(len(means.index)))
ax.set_yticklabels(means.index)
fig.colorbar(image, ax=ax, label="share of all letters")
st.pyplot(fig)

# Letters outside a-z: some of them appear in only one language, so they give it away immediately
st.subheader("Special letters (not a-z): the strongest clues")
special = [letter for letter in LETTERS if letter not in "abcdefghijklmnopqrstuvwxyz"]
st.dataframe((means[special] * 100).round(2))
st.caption("In % of all letters. E.g. ł and ż appear only in Polish, ß only in German, ñ only in Spanish, ã and õ only in Portuguese.")

# Chi-square test: do Polish and English have the same letter distribution?
st.subheader("Chi-square test: Polish vs English")
# the test needs letter counts, not percentages, so we count every letter in the whole text of the language
counts = pd.DataFrame(index=LETTERS)
for lang in ["polish", "english"]:
    all_text = " ".join(data.loc[wiki & (data["language"] == lang), "text"]).lower()
    counts[lang] = [all_text.count(l) for l in LETTERS]
# letters that do not appear in either of the two languages are removed (the test does not work with only zeros)
counts = counts[counts.sum(axis=1) > 0]
chi2, p_value, dof, expected = stats.chi2_contingency(counts)
# the p-value is so small that Python shows 0, so we simply write "< 0.001"
p_text = "< 0.001" if p_value < 0.001 else f"{p_value:.3f}"
st.markdown(f"""
**H₀:** Polish and English use the letters in the same proportions.

chi² = **{chi2:.0f}**, p-value = **{p_text}**

**In one sentence:** the p-value is much smaller than 0.05, so we reject H₀: Polish and English really use letters in different proportions, so counting letters can help to tell the languages apart.
""")


# The same test for all 5 languages at once and for the most similar pair.
# chi² grows with the amount of data, so to compare pairs we use Cramér's V (from 0 to 1).
st.subheader("Chi-square test: all languages and the closest pair")


def chi_square_test(langs):
    counts = pd.DataFrame(index=LETTERS)
    for lang in langs:
        all_text = " ".join(data.loc[wiki & (data["language"] == lang), "text"]).lower()
        counts[lang] = [all_text.count(l) for l in LETTERS]
    counts = counts[counts.sum(axis=1) > 0]
    chi2, p_value, dof, expected = stats.chi2_contingency(counts)
    cramers_v = (chi2 / (counts.values.sum() * (min(counts.shape) - 1))) ** 0.5
    return chi2, p_value, cramers_v


tests = {"all 5 languages": LANGUAGES, "spanish vs portuguese": ["spanish", "portuguese"],
         "english vs german": ["english", "german"], "polish vs english": ["polish", "english"]}
rows = []
for name, langs in tests.items():
    chi2, p_value, cramers_v = chi_square_test(langs)
    rows.append({"test": name, "chi²": round(chi2), "p-value": "< 0.001" if p_value < 0.001 else round(p_value, 3),
                 "Cramér's V": round(cramers_v, 2)})
st.dataframe(pd.DataFrame(rows).set_index("test"))
st.markdown("""In every test p < 0.05, so the letters really depend on the language, even for Spanish and Portuguese.
**Cramér's V** says how strong the difference is (0 = no difference, 1 = totally different).
The smallest V is for Spanish vs Portuguese: they are the most similar pair, so we expect most mistakes there.""")


# 4. MODEL #############################################################################
st.header("4️⃣ Our model")
st.markdown(f"""
We train on 75% of the Wikipedia pieces ({len(X_train)}) and test on the other 25% ({len(X_test)}).

- **Baseline:** always guesses the most common language. With 5 languages that is about 20%.
- **Logistic regression:** learns a weight for every letter and language. Simple and easy to explain, so we use it as our main model.
- **MLP:** a small neural network, to see if a more complicated model is better.

**Metric: accuracy**, the share of test pieces where the model guessed the right language.
""")

baseline_acc = accuracy_score(y_test, baseline.predict(X_test))
logreg_acc = accuracy_score(y_test, logreg.predict(X_test))
mlp_acc = accuracy_score(y_test, mlp.predict(X_test))
col1, col2, col3 = st.columns(3)
col1.metric("Baseline", f"{baseline_acc:.1%}")
col2.metric("Logistic regression", f"{logreg_acc:.1%}")
col3.metric("MLP", f"{mlp_acc:.1%}")
st.markdown(f"""We expected about 95% for logistic regression, we got **{logreg_acc:.1%}**.
In practice this means that out of 100 pieces of text (100 characters each) the model gets the language wrong
in only about {100 - logreg_acc * 100:.0f}. For very short texts it is much worse (see the experiment below).""")

# Comparison with other scikit-learn models (all trained on the same data)
st.subheader("Comparing more models")


@st.cache_resource
def train_more_models(X_train, y_train):
    more = {
        # small alpha, because we give letter shares, not counts (with alpha=1 the smoothing hides the differences)
        "Naive Bayes": MultinomialNB(alpha=0.001),
        # kNN measures distances, so it also needs scaling
        "k nearest neighbours (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=0),
    }
    for model in more.values():
        model.fit(X_train, y_train)
    return more


def chi_square_distance_predict(X, profiles):
    """Our model without machine learning: we compare a piece with the average profile of each language
    using sum((observed - expected)² / expected) and choose the closest language."""
    predictions = []
    for _, row in X.iterrows():
        distances = {}
        for lang, expected in profiles.iterrows():
            expected = expected + 0.0001   # so that we never divide by 0
            distances[lang] = (((row - expected) ** 2) / expected).sum()
        predictions.append(min(distances, key=distances.get))
    return predictions


more_models = train_more_models(X_train, y_train)
profiles = X_train.groupby(y_train).mean()
all_models = {"Baseline": baseline, "Logistic regression": logreg, "MLP": mlp, **more_models}
rows = []
for name, model in all_models.items():
    rows.append({"model": name, "Wikipedia test": accuracy_score(y_test, model.predict(X_test)),
                 "books": accuracy_score(y_books, model.predict(X_books))})
rows.append({"model": "Chi-square distance (no ML)",
             "Wikipedia test": accuracy_score(y_test, chi_square_distance_predict(X_test, profiles)),
             "books": accuracy_score(y_books, chi_square_distance_predict(X_books, profiles))})
st.dataframe(pd.DataFrame(rows).set_index("model").style.format("{:.1%}"))
st.caption("All models learn only from Wikipedia. Even the simple chi-square distance, without any machine learning, works very well: letters really are enough.")

# confusion matrix: rows = true language, columns = what the model guessed
st.subheader("Which two languages are confused most often?")
predictions = logreg.predict(X_test)
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, xticks_rotation=45, colorbar=False)
ax.set_title("Confusion matrix: logistic regression")
ax.set_xlabel("predicted language")
ax.set_ylabel("true language")
st.pyplot(fig)

# we look for the pair of languages with the most mistakes (counting mistakes in both directions)
matrix = confusion_matrix(y_test, predictions, labels=logreg.classes_)
languages = list(logreg.classes_)
worst_pair, worst_count = None, 0
for i in range(len(languages)):
    for j in range(i + 1, len(languages)):
        mistakes = matrix[i, j] + matrix[j, i]
        if mistakes > worst_count:
            worst_pair, worst_count = (languages[i], languages[j]), mistakes
if worst_pair:
    st.markdown(f"Most mistakes: **{worst_pair[0]} and {worst_pair[1]}** (test pieces with a mistake: {worst_count}).")
else:
    st.markdown("The model made no mistakes on the test pieces.")

# which letters "push" logistic regression most towards each language (the biggest weights)
st.subheader("Which letters matter most for the model?")
weights = pd.DataFrame(logreg[-1].coef_, index=logreg.classes_, columns=LETTERS)
top_letters = {lang: ", ".join(weights.loc[lang].sort_values(ascending=False).index[:6]) for lang in logreg.classes_}
st.dataframe(pd.Series(top_letters, name="letters with the biggest weight"))
st.caption("Logistic regression learns one weight per letter and language. A big weight means: "
           "if this letter is frequent, the text is probably in this language.")

# test on books, a completely different source than Wikipedia
st.subheader("Does it still work on books? (a different source)")
books_acc = accuracy_score(y_books, logreg.predict(X_books))
col1, col2 = st.columns(2)
col1.metric("Wikipedia test pieces", f"{logreg_acc:.1%}")
col2.metric("Book pieces", f"{books_acc:.1%}")
# accuracy on books separately for each language
books_table = []
for lang in LANGUAGES:
    is_lang = y_books == lang
    if not is_lang.any():   # there is no book in this language yet
        continue
    books_table.append({"language": lang, "accuracy on books": accuracy_score(y_books[is_lang], logreg.predict(X_books[is_lang]))})
st.dataframe(pd.DataFrame(books_table).set_index("language").round(3))

# Experiment: we take the test pieces, cut them to 10, 20, 50 and 100 characters and check the accuracy
st.subheader("How long does the text have to be?")
test_texts = data.loc[X_test.index, "text"]
lengths = [10, 20, 50, 100]
accuracies = []
for length in lengths:
    short_texts = pd.DataFrame({"text": test_texts.str[:length]})   # .str[:10] means the first 10 characters
    X_short = make_features(short_texts)
    accuracies.append(accuracy_score(y_test, logreg.predict(X_short)))
fig, ax = plt.subplots()
ax.plot(lengths, accuracies, marker="o")
ax.set_title("Accuracy vs length of the text (logistic regression)")
ax.set_xlabel("number of characters")
ax.set_ylabel("accuracy")
ax.set_ylim(0, 1)
st.pyplot(fig)
st.dataframe(pd.DataFrame({"characters": lengths, "accuracy": accuracies}).round(3))

# Keras network results. The network is trained in keras_part.ipynb on the computer, here we only show the saved results
st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    col1, col2 = st.columns(2)
    col1.metric("Keras network: accuracy", f"{keras_results['keras_score']:.1%}")
    col2.metric(f"{keras_results['sklearn_model']}: accuracy", f"{keras_results['sklearn_score']:.1%}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")

    # which model is better and why (the assignment asks this directly)
    if keras_results["keras_score"] > keras_results["sklearn_score"]:
        st.markdown("**Which is better?** The Keras network is a bit better than logistic regression.")
    else:
        st.markdown("""**Which is better?** Logistic regression is as good or better than the Keras network.
Our data is small (about 600 training pieces) and the 51 letter shares already separate the languages well,
so a simple model is enough and a network doesn't help.""")

    # overfitting: is the validation loss at the end clearly higher than its lowest value?
    if "val_loss_min" in keras_results:
        if keras_results["val_loss_last"] > keras_results["val_loss_min"] * 1.05:
            st.markdown(f"""**Is it overfitting?** A little: the validation loss (line) was lowest in epoch
{keras_results['best_epoch']} and then goes slightly up, while the training loss (dots) keeps going down.""")
        else:
            st.markdown("""**Is it overfitting?** No: the validation loss (line) doesn't go up at the end,
it stays close to its lowest value.""")
    if Path("results/keras_confusion_matrix.png").exists():
        st.markdown("Does the network make the same mistakes as logistic regression?")
        st.image("results/keras_confusion_matrix.png")
else:
    st.warning("No Keras results yet: run keras_part.ipynb, it saves the results to the folder results/.")


# 5. TRY IT YOURSELF ###################################################################
st.header("5️⃣ Try it yourself")
user_text = st.text_area("Type a sentence in Polish, English, German, Spanish or Portuguese", "Dzień dobry, jak się masz?")
# the visitor's sentence is processed exactly like our data: cleaning and 51 numbers
features = pd.DataFrame([letter_frequencies(clean_text(user_text))], columns=LETTERS)
if features.sum(axis=1)[0] == 0:
    st.info("There are no letters in this text.")
else:
    # predict_proba gives the probability of each language
    probabilities = pd.Series(logreg.predict_proba(features)[0], index=logreg.classes_)
    probabilities = probabilities.sort_values(ascending=False)
    st.metric("The model says", probabilities.index[0])
    st.bar_chart(probabilities, x_label="language", y_label="probability")
    st.caption("Probability of each language, logistic regression.")


# 6. IS OUR RESULT REAL? ###############################################################
st.header("6️⃣ Is our result real?")

# Hypotheses from the README, checked automatically with the results computed above
st.subheader("Were our hypotheses right?")
per_language = pd.Series(matrix.diagonal() / matrix.sum(axis=1), index=languages)
easiest = ", ".join(per_language[per_language == per_language.max()].index)   # there can be a tie
books_langs = y_books.unique()
same_langs = y_test.isin(books_langs)
wiki_same = accuracy_score(y_test[same_langs], predictions[same_langs.values])
pair_text = f"{worst_pair[0]} and {worst_pair[1]}" if worst_pair else "no mistakes"
st.markdown(f"""
| Hypothesis | Result |
|---|---|
| 1. Logistic regression about 95% | **{logreg_acc:.1%}** |
| 2. Most mistakes: Spanish and Portuguese; Polish the easiest | most mistakes: **{pair_text}**; easiest: **{easiest}** ({per_language.max():.0%}) |
| 3. Books a few points worse than Wikipedia | books **{books_acc:.1%}**, Wikipedia (same languages) **{wiki_same:.1%}** |
""")
st.markdown("""
- **Limitations of our data:** only 5 articles per language, so pieces from the same article are
  in the training and in the test data. The German and Portuguese books use old spelling.
- **Limitations of our model:** it only counts letters, it doesn't know words or the order of letters.
  Short texts have too few letters to count.
- **What surprised us:** we expected Spanish and Portuguese to be confused most often, but logistic
  regression mostly confused English and Spanish. The Keras network did confuse Spanish and Portuguese,
  so the two models make different mistakes. Also the simple logistic regression was better than the
  neural network, and the Spanish book got only about 79%, much less than the other languages.
- **What the AI got wrong (and how we noticed):** without StandardScaler logistic regression got
  only about 86% and said that an English sentence was Polish. We saw it when we tested the
  "Try it yourself" box, added scaling and the accuracy went up a lot.
- **With more time we would:** add more languages, especially very similar ones like Czech and Slovak,
  count pairs of letters (like "th", "sz", "ch") and not only single letters, collect more articles and
  test on topics the model has never seen, and train the network for fewer epochs, because after
  about 40 epochs the validation loss is almost flat and at the end it slowly goes up.
""")
