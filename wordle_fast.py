###############################################################################
# wordle_fast.py - Optimized Wordle Solver
#
# KEY SPEEDUPS OVER wordle.py:
#
# 1. NUMPY VECTORIZATION (biggest win):
#    - wordle.py scores one guess vs one answer at a time using Python loops
#      and pandas .apply(lambda ...), called thousands of times.
#    - This module converts all words to a numeric matrix once, then scores
#      one guess against EVERY candidate answer in a single vectorized
#      NumPy operation - no Python loops over words.
#
# 2. PATTERN ENCODING:
#    - wordle.py uses string comparison ("01202" == "01202") for filtering.
#    - This module encodes each 5-char score pattern as a single integer
#      using base-3 positional weights [81,27,9,3,1], so "01202" -> 0*81+1*27+2*9+0*3+2*1 = 45.
#      Integer comparison is much faster than string comparison.
#
# 3. CACHING:
#    - pattern_codes for each guess are computed once and cached in
#      _pattern_cache, so repeated queries for the same guess are O(1).
#
# 4. INDEX-BASED FILTERING:
#    - Instead of creating new DataFrames each round (copying data), the
#      solver maintains an integer array (answer_indices) of which words
#      are still viable. Filtering is just a boolean mask on indices.
#
# 5. SINGLE MATRIX CONVERSION:
#    - All words are converted to numeric codes (a=0, b=1, ...) once at
#      initialization, avoiding repeated ord() calls during scoring.
###############################################################################

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Wordle uses 5-letter words
WORD_LENGTH = 5

# There are 3^5 = 243 possible score patterns (each position: 0, 1, or 2)
PATTERN_COUNT = 3**WORD_LENGTH

# Base-3 positional weights for encoding a 5-digit ternary pattern into one integer.
# E.g. pattern "21012" -> 2*81 + 1*27 + 0*9 + 1*3 + 2*1 = 197
# This allows fast integer comparison instead of string comparison.
PATTERN_WEIGHTS = np.array([81, 27, 9, 3, 1], dtype=np.uint16)


def _default_word_path() -> Path:
    """Auto-detect the word list CSV file location."""
    local_path = Path(__file__).with_name("validated__words.csv")
    if local_path.exists():
        return local_path
    return Path(__file__).resolve().parents[1] / "validated__words.csv"


def load_words(path: str | Path | None = None) -> list[str]:
    """Load and validate 5-letter words from CSV.

    Compared to wordle.py, this also filters out any non-string or non-5-letter
    entries for safety.
    """
    csv_path = Path(path) if path is not None else _default_word_path()
    words = pd.read_csv(csv_path).iloc[:, 0].str.lower().drop_duplicates()
    return [word for word in words.tolist() if isinstance(word, str) and len(word) == WORD_LENGTH]


# Global word list - same as wordle.py's WORDSERIES
WORDSERIES = pd.DataFrame({"words": load_words()})


def encode_score(score: str) -> int:
    """Convert a score string like '01202' to a single integer.

    Uses base-3 positional encoding: each digit (0/1/2) is multiplied by
    its positional weight [81, 27, 9, 3, 1] and summed.
    This is fast because it's a dot product of two small NumPy arrays.

    Example: '21012' -> [2,1,0,1,2] @ [81,27,9,3,1] = 162+27+0+3+2 = 194
    """
    if len(score) != WORD_LENGTH or any(char not in "012" for char in score):
        raise ValueError("score must be a five-character string using only 0, 1, and 2")
    # np.fromiter creates a NumPy array from the generator expression
    # The @ operator computes the dot product in one shot
    digits = np.fromiter((int(char) for char in score), dtype=np.uint16, count=WORD_LENGTH)
    return int(digits @ PATTERN_WEIGHTS)


def decode_score(code: int) -> str:
    """Reverse of encode_score: convert integer back to score string.

    Uses repeated divmod to extract each base-3 digit.
    """
    if code < 0 or code >= PATTERN_COUNT:
        raise ValueError(f"score code must be between 0 and {PATTERN_COUNT - 1}")

    remaining = int(code)
    digits: list[str] = []
    for weight in PATTERN_WEIGHTS:
        digit, remaining = divmod(remaining, int(weight))
        digits.append(str(digit))
    return "".join(digits)


def score_guess(guess: str, answer: str) -> str:
    """Return Wordle feedback for a single guess vs a single answer.

    This is the same algorithm as wordle.py's genScore, but rewritten with
    clearer variable names and list-based mutation instead of string slicing
    (string slicing creates new string objects each time, which is slower).
    """
    result = ["0"] * WORD_LENGTH
    remaining_answer = list(answer)

    # First pass: mark exact matches (green / score 2)
    for idx, (guess_char, answer_char) in enumerate(zip(guess, answer)):
        if guess_char == answer_char:
            result[idx] = "2"
            remaining_answer[idx] = ""  # "consume" this letter

    # Second pass: mark present-but-wrong-position matches (yellow / score 1)
    for idx, guess_char in enumerate(guess):
        if result[idx] == "2":
            continue  # already scored as green
        try:
            # Find this letter in the remaining (unconsumed) answer positions
            match_idx = remaining_answer.index(guess_char)
        except ValueError:
            continue  # letter not found - stays "0"
        result[idx] = "1"
        remaining_answer[match_idx] = ""  # consume this letter

    return "".join(result)


# Alias for compatibility with wordle.py's function name
def genScore(guess: str, answer: str) -> str:
    return score_guess(guess, answer)


def _words_to_matrix(words: Sequence[str]) -> np.ndarray:
    """Convert a list of words into a numeric matrix.

    Each word becomes a row of integers where a=0, b=1, ..., z=25.
    This conversion happens ONCE at initialization, so all subsequent
    scoring uses fast integer comparison instead of character comparison.

    Shape: (num_words, 5), dtype uint8
    """
    encoded = np.empty((len(words), WORD_LENGTH), dtype=np.uint8)
    for row, word in enumerate(words):
        encoded[row] = [ord(char) - ord("a") for char in word]
    return encoded


def _pattern_codes_for_guess(guess_codes: np.ndarray, answer_matrix: np.ndarray) -> np.ndarray:
    """CORE OPTIMIZATION: Score one guess against ALL candidate answers at once.

    This is the function that provides the massive speedup over wordle.py.

    In wordle.py, genGuessImpact calls genScore(guess, answer) for every
    answer word using pandas .apply(lambda ...), which means thousands of
    individual Python function calls with string operations.

    Here, we do the entire scoring in vectorized NumPy operations:
      - 'green' is a boolean matrix comparing all answers to the guess at once
      - 'remaining_counts' tracks letter frequencies for yellow detection
      - The final pattern codes are computed via a dot product

    Returns an array of shape (num_answers,) where each element is the
    encoded pattern code (0-242) for that answer vs this guess.

    WORKED EXAMPLE
    --------------
    guess = "apple"  ->  guess_codes = [0, 15, 15, 11, 4]
    answers = ["apple", "apply", "ample"]
              [[0,15,15,11, 4],          # apple
               [0,15,15,11,24],          # apply
               [0,15,11,15, 4]]          # ample

    STEP 1 -- Green detection (line: green = answer_matrix == guess_codes):
        green matrix (T=green, F=not):
              pos0  pos1  pos2  pos3  pos4
        apple   T     T     T     T     T
        apply   T     T     T     T     F
        ample   T     T     F     F     T

        result after result[green] = 2:
              pos0  pos1  pos2  pos3  pos4
        apple   2     2     2     2     2
        apply   2     2     2     2     0
        ample   2     2     0     0     2

    STEP 2 -- Build remaining_counts (non-green letter frequencies per answer):
        apple: all green -> all zeros
        apply: pos4='y' not green -> remaining_counts['y'] = 1
        ample: pos2='l', pos3='p' not green -> remaining_counts['l']=1, ['p']=1

    STEP 3 -- Yellow detection (loop over each guess position):
        pos2: guess='p'(15), ample is not green, remaining_counts['p']=1 -> YELLOW
        pos3: guess='l'(11), ample is not green, remaining_counts['l']=1 -> YELLOW
        pos4: guess='e'(4),  apply is not green, remaining_counts['e']=0  -> stays 0

        result after yellow pass:
              pos0  pos1  pos2  pos3  pos4
        apple   2     2     2     2     2   -> "22222"
        apply   2     2     2     2     0   -> "22220"
        ample   2     2     1     1     2   -> "22112"

    STEP 4 -- Encode to single integers via dot product with [81,27,9,3,1]:
        apple: 2*81+2*27+2*9+2*3+2*1 = 242
        apply: 2*81+2*27+2*9+2*3+0*1 = 240
        ample: 2*81+2*27+1*9+1*3+2*1 = 224

        return np.array([242, 240, 224], dtype=uint8)
    """
    answer_count = len(answer_matrix)

    # Initialize result matrix: (num_answers, 5), all zeros
    result = np.zeros((answer_count, WORD_LENGTH), dtype=np.uint8)

    # GREEN DETECTION (vectorized):
    # Compare the guess letter at each position against ALL answer words
    # at the same position. This produces a boolean matrix of shape
    # (num_answers, 5) in one operation.
    green = answer_matrix == guess_codes
    result[green] = 2  # Mark all green positions with score 2

    # Build letter frequency counts for non-green positions in each answer.
    # This tracks how many of each letter are still "available" for yellow matching.
    remaining_counts = np.zeros((answer_count, 26), dtype=np.uint8)
    rows = np.arange(answer_count)
    for position in range(WORD_LENGTH):
        # Only count letters at positions that weren't green
        non_green_rows = rows[~green[:, position]]
        # np.add.at efficiently increments the count for each letter
        np.add.at(remaining_counts, (non_green_rows, answer_matrix[non_green_rows, position]), 1)

    # YELLOW DETECTION (vectorized):
    # For each position in the guess, check if that letter is available
    # in the answer's remaining counts, and if this position isn't already green.
    for position, letter_code in enumerate(guess_codes):
        available = (remaining_counts[:, letter_code] > 0) & ~green[:, position]
        result[available, position] = 1  # Mark yellow
        remaining_counts[available, letter_code] -= 1  # Consume the letter

    # Encode the (num_answers, 5) score matrix into (num_answers,) pattern codes
    # using the same base-3 dot product as encode_score, but vectorized across
    # all answers simultaneously.
    return (result.astype(np.uint16) @ PATTERN_WEIGHTS).astype(np.uint8)


def _words_from_frame(word_list: pd.DataFrame) -> list[str]:
    """Extract word list from a pandas DataFrame."""
    return word_list.words.str.lower().tolist()


def nextChoices(wordList: pd.DataFrame, guess: str, scores: str) -> pd.DataFrame:
    """Filter candidate words that match the given guess+score.

    OPTIMIZATION: Instead of calling genScore for each word individually
    (as wordle.py does via .apply), this creates a FastWordleSolver that
    pre-computes all pattern codes, then filters with a single boolean mask.

    If the guess word isn't in the candidate list, it's temporarily added
    so the solver can still score it.
    """
    answer_words = _words_from_frame(wordList)
    guess = guess.lower()
    choice_words = answer_words if guess in answer_words else [guess, *answer_words]
    solver = FastWordleSolver(words=choice_words, answer_words=answer_words)
    guess_index = solver._word_to_guess_index[guess]
    score_code = encode_score(scores)
    # Boolean mask: keep only answers whose pattern code matches the observed score
    mask = solver.pattern_codes(guess_index) == score_code
    return wordList.loc[mask].copy()


def genGuessImpact(guess: str, wdList: pd.DataFrame) -> float:
    """Calculate the information-theoretic impact of a guess.

    Same formula as wordle.py: sum(log2(count) * count) / total_words
    but computed on pre-scored pattern codes instead of per-word scoring.
    """
    answer_words = _words_from_frame(wdList)
    choice_words = answer_words if guess in answer_words else [guess, *answer_words]
    solver = FastWordleSolver(words=choice_words, answer_words=answer_words)
    return solver.guess_impact(solver._word_to_guess_index[guess.lower()])


def bestSolver(choiceSpace: pd.DataFrame, answerSpace: pd.DataFrame) -> str:
    """Find the single best guess using the fast solver."""
    if len(answerSpace) == 1:
        return answerSpace.words.values[0]
    solver = FastWordleSolver(words=_words_from_frame(choiceSpace), answer_words=_words_from_frame(answerSpace))
    return solver.best_guess(allow_all_guesses=True)


def bestNSolver(choiceSpace: pd.DataFrame, answerSpace: pd.DataFrame, n: int = 1) -> list[str] | str:
    """Find the top-N best guesses using the fast solver."""
    if len(answerSpace) == 1:
        return answerSpace.words.values[0]
    solver = FastWordleSolver(words=_words_from_frame(choiceSpace), answer_words=_words_from_frame(answerSpace))
    return [word for word, _, _ in solver.rank_guesses(n, allow_all_guesses=True)]


def genBestGuess(wordList: pd.DataFrame) -> str:
    return bestSolver(wordList, wordList)


def genBestNGuess(wordList: pd.DataFrame, n: int = 1) -> list[str] | str:
    return bestNSolver(wordList, wordList, n)


@dataclass
class FastWordleSolver:
    """Core solver that provides the speedup.

    Architecture:
    - At initialization, all words are converted to a numeric matrix ONCE.
    - Pattern codes (guess vs all answers) are cached per guess to avoid
      recomputation.
    - Filtering uses integer indexing instead of DataFrame copies.

    This avoids the O(n) Python loop overhead that dominates wordle.py.
    """

    words: Sequence[str] | None = None           # All allowable guess words
    answer_words: Sequence[str] | None = None    # All possible answer words
    _all_words: list[str] = field(init=False, repr=False)
    _answer_words: list[str] = field(init=False, repr=False)
    _all_matrix: np.ndarray = field(init=False, repr=False)       # Numeric matrix of all words
    _answer_matrix: np.ndarray = field(init=False, repr=False)    # Numeric matrix of answer words
    _word_to_guess_index: dict[str, int] = field(init=False, repr=False)  # Fast word->index lookup
    _word_to_answer_index: dict[str, int] = field(init=False, repr=False)
    _pattern_cache: dict[int, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    # answer_indices tracks which answer words are still viable after each round.
    # This is an integer array, not a DataFrame - much cheaper to filter.
    answer_indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize the solver: convert words to numeric matrix and build lookups."""
        self._all_words = list(self.words if self.words is not None else load_words())
        self._answer_words = list(self.answer_words if self.answer_words is not None else self._all_words)
        # The expensive matrix conversion happens ONCE here
        self._all_matrix = _words_to_matrix(self._all_words)
        self._answer_matrix = _words_to_matrix(self._answer_words)
        # Dict lookups are O(1) vs O(n) list scanning
        self._word_to_guess_index = {word: idx for idx, word in enumerate(self._all_words)}
        self._word_to_answer_index = {word: idx for idx, word in enumerate(self._answer_words)}
        # Start with all answers as viable
        self.answer_indices = np.arange(len(self._answer_words), dtype=np.int32)

    @property
    def answer_space(self) -> list[str]:
        """Return the current list of viable answer words."""
        return [self._answer_words[idx] for idx in self.answer_indices]

    @property
    def choice_space(self) -> list[str]:
        return self.answer_space

    def pattern_codes(self, guess_index: int) -> np.ndarray:
        """Get the pattern codes for a guess vs all answers.

        CACHING: The first call computes pattern codes using the vectorized
        _pattern_codes_for_guess function. Subsequent calls for the same
        guess_index return the cached result instantly.

        This is critical because wordle.py's bestSolver calls genGuessImpact
        for EVERY candidate word, which means scoring every word against
        every answer - O(n^2) individual genScore calls. Here, each unique
        guess is only scored once and cached.
        """
        cached = self._pattern_cache.get(guess_index)
        if cached is None:
            cached = _pattern_codes_for_guess(self._all_matrix[guess_index], self._answer_matrix)
            self._pattern_cache[guess_index] = cached
        return cached

    def update_choices(self, guess: str, score: str) -> list[str]:
        """Narrow the answer space based on a guess and its score.

        OPTIMIZATION: Instead of creating a new DataFrame subset (as
        wordle.py's updateChoices does), we simply filter the integer
        index array. This avoids copying word data.
        """
        guess_index = self._word_to_guess_index[guess.lower()]
        score_code = encode_score(score)
        guess_patterns = self.pattern_codes(guess_index)
        # Filter: keep only indices where the pattern code matches
        self.answer_indices = self.answer_indices[guess_patterns[self.answer_indices] == score_code]
        return self.answer_space

    def see_next_choices(self, guess: str, score: str) -> list[str]:
        """Non-destructively preview what the answer space would be."""
        guess_index = self._word_to_guess_index[guess.lower()]
        score_code = encode_score(score)
        guess_patterns = self.pattern_codes(guess_index)
        next_indices = self.answer_indices[guess_patterns[self.answer_indices] == score_code]
        return [self._answer_words[idx] for idx in next_indices]

    def guess_impact(self, guess_index: int) -> float:
        """Calculate information-theoretic impact of a guess.

        Uses np.bincount to count how many answers fall into each pattern
        bucket. This is a single vectorized operation on the pre-computed
        pattern codes, versus wordle.py which recomputes scores from scratch.

        Formula: sum(count * log2(count)) / total  (lower is better)
        """
        active_patterns = self.pattern_codes(guess_index)[self.answer_indices]
        counts = np.bincount(active_patterns, minlength=PATTERN_COUNT)
        counts = counts[counts > 0]  # Only non-empty buckets contribute
        return float(np.sum(counts * np.log2(counts)) / len(active_patterns))

    def rank_guesses(
        self,
        n: int = 5,
        *,
        allow_all_guesses: bool = True,
        prefer_possible_answer: bool = True,
    ) -> list[tuple[str, float, int]]:
        """Rank the top-N guesses by impact score.

        New feature vs wordle.py: also tracks worst_bucket (largest remaining
        group) and answer_penalty (prefers words that could actually be the
        answer), providing better tiebreaking.

        With caching, each guess_index only triggers one vectorized scoring
        operation, even if called repeatedly.
        """
        if len(self.answer_indices) == 0:
            return []

        if len(self.answer_indices) == 1:
            answer = self._answer_words[int(self.answer_indices[0])]
            return [(answer, 0.0, 1)]

        # If allow_all_guesses, evaluate every dictionary word as a potential guess
        # (not just words still in the answer space)
        if allow_all_guesses:
            guess_indices: Iterable[int] = range(len(self._all_words))
        else:
            guess_indices = (self._word_to_guess_index[self._answer_words[idx]] for idx in self.answer_indices)

        answer_set = set(self.answer_space)
        ranked: list[tuple[float, int, int, str]] = []
        for guess_index in guess_indices:
            active_patterns = self.pattern_codes(guess_index)[self.answer_indices]
            counts = np.bincount(active_patterns, minlength=PATTERN_COUNT)
            nonzero_counts = counts[counts > 0]
            impact = float(np.sum(nonzero_counts * np.log2(nonzero_counts)) / len(active_patterns))
            worst_bucket = int(nonzero_counts.max())  # Largest group remaining
            guess_word = self._all_words[guess_index]
            # Prefer words that could still be the actual answer
            answer_penalty = 0 if not prefer_possible_answer or guess_word in answer_set else 1
            ranked.append((impact, worst_bucket, answer_penalty, guess_word))

        ranked.sort()
        return [(word, impact, worst_bucket) for impact, worst_bucket, _, word in ranked[:n]]

    def best_guess(self, *, allow_all_guesses: bool = True) -> str:
        """Return the single best guess."""
        return self.rank_guesses(1, allow_all_guesses=allow_all_guesses)[0][0]


class Wordle:
    """Drop-in faster version of the original wordle.py Wordle class.

    Maintains the same API as the original, but internally delegates to
    FastWordleSolver for all scoring and optimization work.

    The _sync_* methods bridge the DataFrame-based choiceSpace (for API
    compatibility) with the solver's index-based tracking.
    """

    def __init__(self):
        self.guess = []
        self.scores = []
        self.allWords = WORDSERIES
        self.choiceSpace = self.allWords
        self.answer = self.allWords.words.sample(1).values[0]
        self.hint = "TARSE"
        self.mode = "WORDLE"
        # Initialize the fast solver once - matrix conversion happens here
        self._solver = FastWordleSolver(words=_words_from_frame(self.allWords))

    def _sync_solver_to_choice_space(self) -> None:
        """Update the solver's answer_indices to match the current DataFrame choiceSpace.

        This bridge is needed because the public API still uses DataFrames
        for choiceSpace, but the solver uses integer indices internally.
        """
        choice_words = _words_from_frame(self.choiceSpace)
        self._solver.answer_indices = np.array(
            [self._solver._word_to_answer_index[word] for word in choice_words],
            dtype=np.int32,
        )

    def _sync_choice_space_to_solver(self) -> None:
        """Update the DataFrame choiceSpace to match the solver's current answer space."""
        active_words = set(self._solver.answer_space)
        self.choiceSpace = self.allWords[self.allWords.words.isin(active_words)].copy()

    def reset(self, mode: str = "WORDLE"):
        self.answer = self.allWords.words.sample(1).values[0]
        self.guess = []
        self.scores = []
        self.choiceSpace = self.allWords
        self.hint = "raise"
        self.mode = mode
        self._solver.answer_indices = np.arange(len(self._solver._answer_words), dtype=np.int32)

    def getGuess(self, currentGuess: str) -> str:
        self.guess.append(currentGuess)
        return currentGuess

    def getScore(self, guess: str) -> str:
        currentScore = genScore(guess, self.answer)
        self.scores.append(currentScore)
        return currentScore

    def updateChoices(self, guess: str, score: str) -> pd.DataFrame:
        """Delegate filtering to the fast solver, then sync back to DataFrame."""
        self._sync_solver_to_choice_space()
        self._solver.update_choices(guess, score)
        self._sync_choice_space_to_solver()
        return self.choiceSpace

    def seeNextChoices(self, guess: str, score: str) -> pd.DataFrame:
        self._sync_solver_to_choice_space()
        next_words = set(self._solver.see_next_choices(guess, score))
        return self.choiceSpace[self.choiceSpace.words.isin(next_words)].copy()

    def genHint(self) -> str:
        """Generate best guess from remaining candidate answers only."""
        if len(self.guess) == 0:
            return self.hint

        self._sync_solver_to_choice_space()
        self.hint = self._solver.best_guess(allow_all_guesses=False)
        return self.hint

    def genTopNHint(self, n: int = 5) -> list[str] | str:
        """Generate top-N best guesses from remaining candidates."""
        if len(self.guess) == 0:
            return self.hint

        self._sync_solver_to_choice_space()
        self.hint = [word for word, _, _ in self._solver.rank_guesses(n, allow_all_guesses=False)]
        return self.hint

    def genSlowHint(self) -> str:
        """Generate best guess from ALL dictionary words (slower but more thorough)."""
        if len(self.guess) == 0:
            return self.hint

        self._sync_solver_to_choice_space()
        self.hint = self._solver.best_guess(allow_all_guesses=True)
        return self.hint

    def genHintOptimal(self) -> str:
        """Switch strategy: once the answer is found (score sums to 5+),
        search all dictionary words for safety."""
        if len(self.guess) == 0:
            return self.hint

        self._sync_solver_to_choice_space()
        allow_all_guesses = sum(int(value) for value in self.scores[-1]) >= 5
        self.hint = self._solver.best_guess(allow_all_guesses=allow_all_guesses)
        return self.hint

    def genNHintOptimal(self, n: int = 5) -> list[str] | str:
        """Top-N version of genHintOptimal."""
        if len(self.guess) == 0:
            return self.hint

        self._sync_solver_to_choice_space()
        allow_all_guesses = sum(int(value) for value in self.scores[-1]) >= 5
        self.hint = [word for word, _, _ in self._solver.rank_guesses(n, allow_all_guesses=allow_all_guesses)]
        return self.hint

    def printCurrent(self) -> None:
        for guess, score in zip(self.guess, self.scores):
            print("======")
            print(guess)
            print(score)
            print("======")


def best_guess(words: Sequence[str] | None = None, answer_words: Sequence[str] | None = None) -> str:
    """Convenience function to get the best guess in one call."""
    return FastWordleSolver(words=words, answer_words=answer_words).best_guess()
