"""Build word_priors.csv: how likely each dictionary word is to be a Wordle answer.

Offline tool; the server only reads the CSV it writes.
    pip install wordfreq && python build_word_priors.py

weight  1.0      word is in the original Wordle answer list
        <=0.15   other words, scaled by how common they are in English;
                 plain -S plurals and -ED past tenses are cut a further 10x
        1e-4     floor, so an obscure answer is still found by elimination
zipf    English word frequency, used only to break ties
"""
import csv
import math
from pathlib import Path

from wordfreq import zipf_frequency

from wordle_fast import load_words

# In our dictionary, but not accepted as guesses by the Wordle word list.
NOT_ACCEPTED = set(
    "archy arent ascii bemba covid fraid gatha gouda hatti hundi injun kodak "
    "kongo mecon nowel pathy rambo shant spiro sudra tigre".split()
)

HERE = Path(__file__).resolve().parent


def is_inflection(word: str) -> bool:
    if word.endswith("s") and word[-2] != "s":
        return zipf_frequency(word[:-1], "en") > 2
    return word.endswith("ed") and word[-3] != "e"


def weight(word: str, answers: set[str]) -> float:
    if word in answers:
        return 1.0
    if word in NOT_ACCEPTED:
        return 1e-4
    commonness = 1 / (1 + math.exp(-2.5 * (zipf_frequency(word, "en") - 3.4)))
    return max(0.15 * commonness * (0.1 if is_inflection(word) else 1), 1e-4)


if __name__ == "__main__":
    answers = set((HERE / "analysis/original_answers.txt").read_text().split())
    with open(HERE / "word_priors.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["word", "weight", "zipf"])
        for w in load_words():
            out.writerow([w, f"{weight(w, answers):.6f}", 0 if w in NOT_ACCEPTED else zipf_frequency(w, "en")])
