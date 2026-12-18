# Which language is this? A detector built from letters

Final project · Introduction to Python and Machine Learning · Team 6 · Topic 5

## Team and roles
- **Mikołaj** – data collection and cleaning, `tools.py` (`letter_frequencies`, `load_data`) deployment on Streamlit Cloud
- **Maksym** – charts, chi-square test and scikit-learn models in `app.py`
- **Maciej** – Keras network (`keras_part.ipynb`) 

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

We started collecting the data on 11.12.2026. We copied all texts by hand from Wikipedia and
saved them as .txt files (UTF-8), one file per article, in data/raw/wikipedia/. The file name
says the language and the topic, e.g. polish_football.txt. This is a bit different from the
plan (one file per language), but this way we know which article every piece comes from.

Who did what:
- Mikołaj – chose the Wikipedia articles and collected the Wikipedia texts
- Maksym – chose the books and collected the English, German and Polish books
- Maciej – collected the Spanish and Portuguese books

We collected the data together on a call, so everybody saw how the texts were chosen and cleaned.

Topics: football, dog, coffee, math, moon. In the plan we had water, Europe and music, but we
changed them. Water has a lot of chemical formulas, Europe is mostly names of countries and
cities, and the music article has a lot of English words (rock, jazz, hip-hop).

Articles we used:
- Polish: Piłka nożna, Pies domowy, Kawa, Matematyka, Księżyc
- English: Football, Dog, Coffee, Mathematics, Moon
- German: Fußball, Haushund, Kaffee, Mathematik, Mond
- Spanish: Fútbol, Perro, Café, Matemáticas, Luna
- Portuguese: Futebol, Cão, Café, Matemática, Lua

From each article we took about 3000-4000 characters, so we have around 16 000 characters per
language. After cutting into 100-character pieces that is about 150-170 pieces per language.

We also took one book per language to test the model on a different source than Wikipedia
(about 5000 characters from the first chapter, saved in data/raw/books/):
- Polish: Katarynka (Bolesław Prus), from Wolne Lektury
- English: Alice's Adventures in Wonderland (Lewis Carroll), from Project Gutenberg
- German: Die Verwandlung (Franz Kafka), from Project Gutenberg
- Spanish: Marianela (Benito Pérez Galdós), from Project Gutenberg
- Portuguese: Dom Casmurro (Machado de Assis), from Project Gutenberg

What we didn't copy: headings, image captions, lists and tables. The cleaning of the copied
texts we did with the help of Claude (AI): we pasted each text and Claude removed the footnotes
like [12], the links, and the foreign words inside sentences (for example "soccer" in the
German text or the Latin name of the dog). It also skipped the parts about where the word
comes from (etymology), because they are full of Latin, Greek or Arabic words. We checked the
results and decided ourselves which parts to keep.

The rest of the cleaning is done in tools.py (load_data): it removes footnotes, numbers and
line breaks, cuts the texts into 100-character pieces, drops pieces that are too short and
duplicates, and saves everything to data/pieces.csv. Punctuation and spaces stay in the pieces,
but letter_frequencies() skips them, because it counts only letters.

Problem we noticed: the German and the Portuguese books use old spelling (daß instead of dass,
annos instead of anos, theatro instead of teatro). We kept it, but the model may be worse on
these books because of this.
