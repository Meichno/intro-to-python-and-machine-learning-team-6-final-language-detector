"""tools.py: przygotowanie danych, używane w app.py i w keras_part.ipynb.

load_data() czyta teksty z data/raw, czyści je, tnie po 100 znaków i zapisuje do data/pieces.csv
letter_frequencies() zamienia tekst na udział każdej litery (tylko to widzi model)
make_features() robi to dla wszystkich kawałków, wychodzi tabela X z literami do modeli
"""
import re
from pathlib import Path

import pandas as pd

RAW_FOLDER = Path("data/raw")         # tu są foldery wikipedia/ i books/
PIECES_FILE = Path("data/pieces.csv")  # tu zapisujemy gotową tabelę
PIECE_LENGTH = 100                     # długość jednego kawałka tekstu

# Litery, które liczymy: zwykłe a-z i do tego specjalne litery z naszych 5 języków.
# Każda litera jest tylko raz (np. "ó" jest i w polskim, i w hiszpańskim, ale dopisaliśmy ją raz).
LETTERS = (
    list("abcdefghijklmnopqrstuvwxyz")
    + list("ąćęłńśźż")   # polskie
    + list("äöüß")       # niemieckie
    + list("áéíóúñ")     # hiszpańskie
    + list("àâãçêôõ")    # portugalskie (á, é, í, ó, ú już są wyżej)
)


def clean_text(text):
    """Czyści jeden surowy tekst."""
    # usuwamy przypisy typu [12], większość wycięliśmy przy kopiowaniu, ale gdyby jakieś zostały
    text = re.sub(r"\[\d+\]", "", text)

    # usuwamy cyfry, bo to nie litery i nic nie mówią o języku (1969, 384 399 km...)
    text = "".join(znak for znak in text if not znak.isdigit())

    # split() rozbija tekst po spacjach i enterach, a join skleja z powrotem z jedną spacją,
    # więc znikają entery i podwójne spacje
    text = " ".join(text.split())
    return text


def cut_into_pieces(text, length=PIECE_LENGTH):
    """Tnie tekst na kawałki po 100 znaków."""
    pieces = []
    for start in range(0, len(text), length):
        piece = text[start:start + length]
        # ostatni kawałek jest zwykle krótszy niż 100 znaków, więc go pomijamy
        if len(piece) == length:
            pieces.append(piece)
    return pieces


def load_data():
    """Wczytuje wszystkie pliki, czyści je, tnie na kawałki i zwraca jedną tabelę.

    Kolumny: text, language, topic, source ("wikipedia" albo "books").
    """
    rows = []
    for source in ["wikipedia", "books"]:
        for file in sorted((RAW_FOLDER / source).glob("*.txt")):
            # język i temat bierzemy z nazwy pliku, np. "polish_football" to "polish" i "football"
            language, topic = file.stem.split("_")
            text = file.read_text(encoding="utf-8")
            text = clean_text(text)
            for piece in cut_into_pieces(text):
                rows.append({"text": piece, "language": language, "topic": topic, "source": source})

    data = pd.DataFrame(rows)

    # jeśli ten sam kawałek jest dwa razy, zostawiamy jeden
    data = data.drop_duplicates(subset="text")
    data = data.reset_index(drop=True)

    # zapisujemy gotową tabelę, żeby było widać, co wyszło z czyszczenia
    data.to_csv(PIECES_FILE, index=False)
    return data


def letter_frequencies(text):
    """Zamienia jeden tekst na słownik: litera i jaki to procent wszystkich liter."""
    text = text.lower()

    # na start każda litera ma 0
    counts = {}
    for letter in LETTERS:
        counts[letter] = 0

    # liczymy tylko te znaki, które są w LETTERS (spacje, kropki itp. pomijamy)
    for znak in text:
        if znak in counts:
            counts[znak] += 1

    total = sum(counts.values())

    # jeśli w tekście nie było żadnej litery, zwracamy same zera, żeby nie dzielić przez 0
    if total == 0:
        return counts

    # liczbę każdej litery dzielimy przez liczbę wszystkich liter
    frequencies = {}
    for letter in LETTERS:
        frequencies[letter] = counts[letter] / total
    return frequencies


def make_features(data):
    """Dla każdego kawałka liczy letter_frequencies(), wychodzi tabela z jedną kolumną na każdą literę."""

    return pd.DataFrame([letter_frequencies(text) for text in data["text"]], columns=LETTERS)


# Ten fragment działa tylko wtedy, gdy odpalamy sam plik komendą: python3 tools.py
# (kiedy app.py robi "from tools import ...", to się nie wykonuje)
if __name__ == "__main__":
    data = load_data()
    X = make_features(data)
    print("Kawałków tekstu:", len(data))
    print("Tabela X:", X.shape[0], "wierszy i", X.shape[1], "kolumn (liter)")
    print()
    print(data.groupby(["language", "source"]).size().unstack())
    print()
    print("Przykład:", data["text"][0])
