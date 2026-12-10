# Which language is this? A detector built from letters

Final project · Introduction to Python and Machine Learning · Team 6 · Topic 5

## Team and roles
- **Mikołaj** – data collection and cleaning, `tools.py` (`letter_frequencies`, `load_data`)
- **Maksym** – charts, chi-square test and scikit-learn models in `app.py`
- **Maciej** – Keras network (`keras_part.ipynb`), deployment on Streamlit Cloud

Everybody reviews and can explain every part of the code.

## Question
Can we recognise the language of a text only from how often each letter appears?

## Hypothesis (written before collecting the data)
1. For 100-character pieces, logistic regression will reach about 95% accuracy
   (the baseline – always guessing one language – gives only 20% with 5 languages).
2. Most mistakes will be between Spanish and Portuguese. Polish will be the easiest language,
   because of its special letters (ą, ę, ł, ż...).
3. On texts from books (a different source than Wikipedia), accuracy will drop by a few
   percentage points, but the model will still work.

## Data plan
- **Languages (5):** Polish, English, German, Spanish, Portuguese
  (Spanish and Portuguese are a close pair on purpose – we want to see if the model confuses them).
- **Training data:** Wikipedia articles (CC BY-SA), the same topics in every language
  (e.g. Water, Football, Europe, Music, Moon), so that the model learns the language, not the topic.
- **Second test set (different source):** public-domain books – Project Gutenberg (EN, DE, ES, PT)
  and Wolne Lektury (PL).
- **Pieces:** the texts are cut into pieces of ~100 characters; at least 150 pieces per language
  from Wikipedia and 50 per language from books.
- **Raw files:** `data/raw/<language>_<source>.txt`; the clean table: `data/pieces.csv`
  (columns: `text`, `language`, `source`).

## Data collection and cleaning
TODO – after collecting: exact links, number of pieces, what we removed (footnotes like [1], numbers...).
