# Translation Drift

Do rhymed English translations of Urdu couplets drift from the original meaning, and can a similarity score tell a translator who missed the Urdu from one who is recreating how it sounds?

## Headline result
Across 8 couplets and 17 published English translations, literal translations averaged 0.723 similarity to the Urdu and rhymed ones 0.635 (LaBSE, cosine similarity). In 5 of the 6 couplets that had both kinds, the rhymed version scored lower. Two couplets (Mir, Nasir Kazmi) were then read closely by hand to see what the score misses.

Full write-up: WRITEUP.md. Close readings: CLOSE_READING.md.

## What is in this repository
- `src/drift.py`: the Python pipeline (loads aligned Urdu and English files, embeds them with LaBSE, scores them, writes tables and figures)
- `translation_meta.csv`: my rhymed / literal / paraphrase label for each translation
- `SOURCES.md`: where each translation came from, with credit to the translators
- `results/`: figures and summary tables

## What is not included
The Urdu texts and the English translations are not included, because many are still under copyright. See `SOURCES.md` for links to the original pages.

## How to run it
1. Install the requirements: `pip install -r requirements.txt`
2. Create a folder `data/poems/<couplet_name>/` for each couplet, containing `original.txt` (the Urdu, with the two halves joined by " / ") and one `.txt` file per translation, named after its source.
3. Run: `python src/drift.py --data data/poems --backend labse`

## Limitations
Only 8 couplets (6 with both rhymed and literal versions), so this is a pattern and not a proven result. The model is probably weaker on Urdu than on English. I chose the rhymed/literal labels myself.

Built by Muhammad Saleh, November 2026 .
