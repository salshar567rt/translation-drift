# Do Rhymed Translations Drift From the Urdu?

A small test with embeddings and close reading

Saleh

## QUESTION
When English translators rhyme Urdu couplets, do they move away from the original meaning, and can a similarity score tell a translator who missed the Urdu from one who is recreating how it sounds?

## DATA
Eight well-known couplets (Iqbal, Ghalib, Mir, Nasir Kazmi, Ahmad Faraz), with 17 published English translations, two or three per couplet, from the sources listed in the repository. I labelled each translation as rhymed, literal or paraphrase.

## METHOD
I built a Python pipeline with AI assistance (pandas, NumPy, matplotlib, sentence-transformers) and ran it on Google Colab. The code is in the GitHub repository.

1. Data. Each couplet is stored as a folder with the Urdu original and one file per English translation. Each file holds one line, with the two halves of the couplet joined by " / ", so every couplet is one unit of comparison. The script checks that all versions are aligned before running.

2. Embeddings. I used LaBSE, a pretrained multilingual sentence model that covers Urdu and English, to convert every text into a vector of numbers. I did not train or fine-tune anything. The vectors are normalised to length 1.

3. Scoring. For each translation I computed cosine similarity, which measures how closely two vectors point in the same direction (1 = same direction, lower = more different). Two scores per translation:
   - similarity to the Urdu original (main measure, since LaBSE places Urdu and English in the same space)
   - average similarity to the other translations of the same couplet
     
   For each couplet I also computed a disagreement score (1 minus the average similarity between its translations) to find the couplets worth reading closely.

4. Comparing forms. I labelled each translation by hand as rhymed, literal or paraphrase (in a CSV file), then averaged the scores by label and compared rhymed and literal versions within each couplet.

5. Close reading. I read two couplets by hand, Mir and Nasir Kazmi, to check what the numbers could and could not capture.

## RESULT
Literal translations averaged 0.723 similarity to the Urdu and rhymed translations 0.635. Within each couplet, the rhymed version scored lower in 5 of the 6 couplets that had both kinds (Faraz was the exception). Averaged over all six, the rhymed version was about 0.07 lower.

## CLOSE READING
Mir Taqi Mir, "Hasti apni hubaab ki si hai". Raza Mir's rhymed version (0.454) adds "transient" and "evanescent", which are not in the Urdu. It seems to echo the Urdu rhyme hubaab / saraab. Shivpreet Singh's literal version (0.585) is more restrained, but it drops "like" in the second line, turning a detached simile into a blunt statement.

Nasir Kazmi, "Gaye dinon ka suragh". Huzaif's rhymed version (0.653) ends with "surprised woe", but the Urdu says hairaan (astonished), not sorrow, so the emotion changes. His "go / woe" does echo the Urdu's repeated gaya wo. Sobhia Kamal's literal version (0.792) stays closest, though she adds "utterly".

## WHAT SURPRISED ME
The score seemed to treat form and rhyme as if they were errors in meaning. It cannot tell a translator who missed the Urdu from one trying to recreate its sound. In Mir's couplet, Raza Mir lost points for adding words, while Shivpreet Singh's change of tone is hard to see in his number. In Kazmi's couplet, the gap between the two translators matches my reading of "woe", but a sentence embedding is unlikely to credit Huzaif's echo of the refrain. I also noticed that the literal Mir translation scored 0.585 and the literal Kazmi one 0.792. Dense classical metaphor may be harder for the model to map onto English, but this is a guess that two couplets cannot test.

## LIMITATIONS
Only eight couplets, and six with both rhymed and literal versions, so this is a pattern and not a proven result. The model is probably weaker on Urdu than English. I chose the rhymed/literal labels myself. The reasons I give for translators' choices are my reading, not their stated intentions.

Translations are quoted briefly for analysis and credited to their translators as given on the linked source pages; full texts are not reproduced.
