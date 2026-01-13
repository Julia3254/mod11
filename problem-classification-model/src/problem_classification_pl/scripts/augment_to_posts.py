import pandas as pd
import random
import re

IN_PATH = "data/raw/raw_dataset1.csv"
OUT_PATH = "data/raw/raw_dataset_aug.csv"
SEED = 42
N_VARIANTS = 3

random.seed(SEED)

TEMPLATES = {
    "label_smieci": [
        "Od kilku dni {core}. Kontenery/kosze są przepełnione i odpady stoją obok. Proszę o interwencję.",
        "Na naszym osiedlu występuje problem: {core}. Sytuacja się powtarza, proszę o szybkie rozwiązanie.",
        "Zgłaszam sprawę dotyczącą odpadów: {core}. Proszę o informację, kiedy będzie odbiór i uporządkowanie miejsca."
    ],
    "label_halas": [
        "Od kilku dni {core}. Szczególnie wieczorami i w nocy jest bardzo głośno. Proszę o reakcję.",
        "Zgłaszam uciążliwy hałas: {core}. Nie da się normalnie odpocząć. Proszę o interwencję.",
        "Proszę o pomoc w sprawie: {core}. Problem pojawia się regularnie."
    ],
    "label_parking": [
        "Zgłaszam problem z parkowaniem: {core}. Samochody blokują przejście/przejazd. Proszę o kontrolę.",
        "Na ulicy/parkingu {core}. Jest to niebezpieczne i utrudnia ruch. Proszę o działania.",
        "Proszę o rozwiązanie sytuacji: {core}. Problem powtarza się codziennie."
    ],
    "label_infrastruktura": [
        "Zgłaszam problem infrastruktury: {core}. To utrudnia poruszanie się i stwarza zagrożenie.",
        "Na terenie osiedla {core}. Proszę o naprawę w możliwie krótkim czasie.",
        "Proszę o interwencję: {core}. Po deszczu sytuacja się pogarsza."
    ],
    "label_transport": [
        "Zgłaszam problem w komunikacji: {core}. Kursy są opóźnione/nieregularne. Proszę o sprawdzenie.",
        "Od jakiegoś czasu {core}. Pasażerowie mają problem z dojazdem. Proszę o poprawę sytuacji.",
        "Proszę o weryfikację: {core}. Rozkład jazdy nie zgadza się z rzeczywistością."
    ],
    "label_zielen": [
        "Zgłaszam sprawę związaną z zielenią: {core}. Proszę o uporządkowanie/konserwację.",
        "Na terenie osiedla {core}. Proszę o działania służb.",
        "Proszę o interwencję w sprawie: {core}. Sytuacja trwa od dłuższego czasu."
    ],
    "label_zwierzeta": [
        "Zgłaszam problem ze zwierzętami: {core}. Proszę o pomoc i informację co można zrobić.",
        "Na osiedlu {core}. Sytuacja jest uciążliwa dla mieszkańców.",
        "Proszę o interwencję: {core}. Problem pojawia się regularnie."
    ],
    "label_bezpieczenstwo": [
        "Zgłaszam kwestię bezpieczeństwa: {core}. Proszę o sprawdzenie i podjęcie działań.",
        "W okolicy {core}. Mieszkańcy czują się niebezpiecznie. Proszę o reakcję.",
        "Proszę o interwencję w sprawie: {core}. Sytuacja wymaga pilnej uwagi."
    ],
    "label_inne": [
        "Zgłaszam sprawę: {core}. Proszę o rozpatrzenie i informację zwrotną.",
        "Proszę o pomoc w sprawie: {core}. Dziękuję.",
        "Zgłaszam problem: {core}. Proszę o interwencję."
    ],
}

def simplify_core(text: str) -> str:
    # usuń “kategorie” typu "Odpady", "Drogi", "Komunikacja miejska" na początku
    t = re.sub(r"^\s*(Odpady|Drogi|Komunikacja miejska|Pojazdy i parkowanie|Zieleń|Hałas|Bezpieczeństwo)\s*", "", text.strip())
    return t.strip()

def pick_primary_label(row, label_cols):
    ones = [c for c in label_cols if int(row[c]) == 1]
    # jeśli multilabel, bierzemy pierwszą (albo możesz losować)
    return ones[0] if ones else "label_inne"

def main():
    df = pd.read_csv(IN_PATH)
    label_cols = [c for c in df.columns if c.startswith("label_")]

    out_rows = []
    for _, row in df.iterrows():
        base_text = str(row["text"])
        core = simplify_core(base_text)
        primary = pick_primary_label(row, label_cols)

        # dadwamei oryginalu
        out_rows.append(row.to_dict())

        # dodaje wriantu
        templates = TEMPLATES.get(primary, TEMPLATES["label_inne"])
        for _k in range(N_VARIANTS):
            tmp = random.choice(templates)
            new_row = row.to_dict()
            new_row["text"] = tmp.format(core=core)
            out_rows.append(new_row)

    out = pd.DataFrame(out_rows)
    out.to_csv(OUT_PATH, index=False)
    print(f"Saved: {OUT_PATH} | rows: {len(out)}")

if __name__ == "__main__":
    main()
