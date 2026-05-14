###############################################################################
# wordle_solver.py - Min-Max Wordle Solver with Precomputed Pattern Matrix
#
# Uses MIN-MAX optimization to rank guesses:
#   - Primary sort: smallest worst-case remaining group
#   - Secondary: prefer possible answers
#   - Tertiary: entropy (tiebreaker when worst-case is tied)
#
# Precomputes the optimal first guess (SERAI) during init_global_matrix()
# instead of hardcoding a fixed opener.
#
# FILE STRUCTURE:
#   PatternMatrix       — loads/serves the precomputed matrix from disk chunks
#   FastWordleSolverV2  — uses PatternMatrix for O(1) pattern lookups
#   WordleV3            — API-compatible session wrapper
#   Free functions      — genScore, nextChoices, bestSolver, etc.
###############################################################################

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Re-export all the core constants and functions from wordle_fast
from wordle_fast import (
    WORD_LENGTH,
    PATTERN_COUNT,
    PATTERN_WEIGHTS,
    WORDSERIES,
    encode_score,
    decode_score,
    score_guess,
    genScore,
    _words_to_matrix,
    _pattern_codes_for_guess,
    _words_from_frame,
    load_words,
    _default_word_path,
)

# ---------------------------------------------------------------------------
# PatternMatrix — Precomputed matrix manager
# ---------------------------------------------------------------------------

CHUNK_FMT = "pattern_matrix_chunk{}.npz"
META_FILENAME = "pattern_matrix_meta.npz"
NUM_CHUNKS = 2


class PatternMatrix:
    """Manages the precomputed 13,033 x 13,033 pattern matrix.

    The matrix is split into 2 chunk files on disk (each < 100 MB for
    PythonAnywhere compatibility). At load time, chunks are concatenated
    into a single (num_words, num_words) uint8 array in memory.
    """

    def __init__(
        self,
        words: list[str] | None = None,
        matrix_dir: str | Path = ".",
    ):
        self.matrix_dir = Path(matrix_dir)
        self._words = words
        self._matrix: np.ndarray | None = None
        self._word_to_index: dict[str, int] | None = None

    def ensure_built(self, force: bool = False) -> None:
        all_exist = all(
            (self.matrix_dir / CHUNK_FMT.format(i)).exists()
            for i in range(NUM_CHUNKS)
        )
        meta_exists = (self.matrix_dir / META_FILENAME).exists()
        if all_exist and meta_exists and not force:
            self.load()
        else:
            self._build()

    def load(self) -> None:
        chunks: list[np.ndarray] = []
        for i in range(NUM_CHUNKS):
            path = self.matrix_dir / CHUNK_FMT.format(i)
            if not path.exists():
                raise FileNotFoundError(
                    f"Pattern matrix chunk not found: {path}. "
                    f"Run build_pattern_matrix.py first, or call ensure_built()."
                )
            data = np.load(path)
            chunks.append(data["matrix"])
        self._matrix = np.vstack(chunks)
        self._build_index()

    def _build(self) -> None:
        if self._words is None:
            self._words = load_words()
        print("Building pattern matrix (this is a one-time operation)...")
        import time as _time
        from build_pattern_matrix import build_matrix
        build_matrix(self._words, output_dir=str(self.matrix_dir), force=True, verbose=True)
        self.load()

    def _build_index(self) -> None:
        words = self._load_meta_words()
        self._word_to_index = {word: idx for idx, word in enumerate(words)}

    def _load_meta_words(self) -> list[str]:
        meta_path = self.matrix_dir / META_FILENAME
        if meta_path.exists():
            meta = np.load(meta_path, allow_pickle=True)
            return list(meta["words"])
        return load_words()

    @property
    def matrix(self) -> np.ndarray:
        if self._matrix is None:
            raise RuntimeError("PatternMatrix not loaded. Call load() or ensure_built() first.")
        return self._matrix

    @property
    def words(self) -> list[str]:
        if self._word_to_index is not None:
            return list(self._word_to_index.keys())
        return self._load_meta_words()

    @property
    def num_words(self) -> int:
        return self.matrix.shape[0]

    def get_patterns(self, guess_index: int) -> np.ndarray:
        return self.matrix[guess_index]

    def get_patterns_for_word(self, word: str) -> np.ndarray:
        if self._word_to_index is None:
            self._build_index()
        return self.matrix[self._word_to_index[word]]

    def guess_index(self, word: str) -> int:
        if self._word_to_index is None:
            self._build_index()
        return self._word_to_index[word]


# ---------------------------------------------------------------------------
# FastWordleSolverV2 — O(1) pattern lookups with min-max ranking
# ---------------------------------------------------------------------------

@dataclass
class FastWordleSolverV2:
    """Optimized solver using precomputed PatternMatrix with min-max ranking.

    rank_guesses() sorts by smallest worst-case bucket first instead of
    expected information gain. This directly minimizes the maximum number
    of guesses needed.
    """

    pattern_matrix: PatternMatrix
    answer_words: Sequence[str] | None = None

    _answer_words: list[str] = field(init=False, repr=False)
    _word_to_answer_index: dict[str, int] = field(init=False, repr=False)
    answer_indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.answer_words is not None:
            self._answer_words = list(self.answer_words)
        else:
            self._answer_words = list(self.pattern_matrix.words)
        self._word_to_answer_index = {
            word: idx for idx, word in enumerate(self._answer_words)
        }
        self.answer_indices = np.arange(len(self._answer_words), dtype=np.int32)

    @property
    def answer_space(self) -> list[str]:
        return [self._answer_words[idx] for idx in self.answer_indices]

    @property
    def choice_space(self) -> list[str]:
        return self.answer_space

    def pattern_codes(self, guess_index: int) -> np.ndarray:
        return self.pattern_matrix.get_patterns(guess_index)

    def update_choices(self, guess: str, score: str) -> list[str]:
        guess_idx = self.pattern_matrix.guess_index(guess.lower())
        score_code = encode_score(score)
        guess_patterns = self.pattern_codes(guess_idx)
        self.answer_indices = self.answer_indices[
            guess_patterns[self.answer_indices] == score_code
        ]
        return self.answer_space

    def see_next_choices(self, guess: str, score: str) -> list[str]:
        guess_idx = self.pattern_matrix.guess_index(guess.lower())
        score_code = encode_score(score)
        guess_patterns = self.pattern_codes(guess_idx)
        next_indices = self.answer_indices[
            guess_patterns[self.answer_indices] == score_code
        ]
        return [self._answer_words[idx] for idx in next_indices]

    def guess_impact(self, guess_index: int) -> float:
        active_patterns = self.pattern_codes(guess_index)[self.answer_indices]
        counts = np.bincount(active_patterns, minlength=PATTERN_COUNT)
        counts = counts[counts > 0]
        return float(np.sum(counts * np.log2(counts)) / len(active_patterns))

    def rank_guesses(
        self,
        n: int = 5,
        *,
        allow_all_guesses: bool = True,
        prefer_possible_answer: bool = True,
    ) -> list[tuple[str, int, float]]:
        """Rank the top-N guesses by min-max.

        Primary sort: smallest worst-case bucket (minimize max remaining).
        Secondary: prefer possible answers.
        Tertiary: lower entropy (tiebreaker).

        Returns list of (word, worst_bucket_size, entropy_impact).
        """
        if len(self.answer_indices) == 0:
            return []

        if len(self.answer_indices) == 1:
            answer = self._answer_words[int(self.answer_indices[0])]
            return [(answer, 1, 0.0)]

        if allow_all_guesses:
            guess_indices: Iterable[int] = range(self.pattern_matrix.num_words)
        else:
            guess_indices = (
                self.pattern_matrix.guess_index(self._answer_words[idx])
                for idx in self.answer_indices
            )

        all_words = self.pattern_matrix.words
        answer_set = set(self.answer_space)
        ranked: list[tuple[int, int, float, str]] = []

        for guess_index in guess_indices:
            active_patterns = self.pattern_codes(guess_index)[self.answer_indices]
            counts = np.bincount(active_patterns, minlength=PATTERN_COUNT)
            nonzero_counts = counts[counts > 0]
            impact = float(
                np.sum(nonzero_counts * np.log2(nonzero_counts))
                / len(active_patterns)
            )
            worst_bucket = int(nonzero_counts.max())
            guess_word = all_words[guess_index]
            answer_penalty = (
                0
                if not prefer_possible_answer or guess_word in answer_set
                else 1
            )
            ranked.append((worst_bucket, answer_penalty, impact, guess_word))

        ranked.sort()
        return [
            (word, worst_bucket, impact)
            for worst_bucket, _, impact, word in ranked[:n]
        ]

    def best_guess(self, *, allow_all_guesses: bool = True) -> str:
        return self.rank_guesses(1, allow_all_guesses=allow_all_guesses)[0][0]


# ---------------------------------------------------------------------------
# WordleV3 — API-compatible session wrapper
# ---------------------------------------------------------------------------

class WordleV3:
    """Wordle solver session using min-max ranking.

    Same public API as previous versions:
        getGuess(), getScore(), updateChoices(), seeNextChoices()
        genHint(), genTopNHint(), genSlowHint()
        genHintOptimal(), genNHintOptimal()
        printCurrent(), reset()

    Uses precomputed optimal opener instead of a hardcoded word.
    """

    def __init__(self, pattern_matrix: PatternMatrix):
        self.guess: list[str] = []
        self.scores: list[str] = []
        self.allWords = WORDSERIES
        self.choiceSpace = self.allWords
        self.answer = self.allWords.words.sample(1).values[0]
        self.hint = _optimal_opener
        self.mode = "WORDLE"
        self._pattern_matrix = pattern_matrix
        self._solver = FastWordleSolverV2(
            pattern_matrix=pattern_matrix,
            answer_words=pattern_matrix.words,
        )

    def _sync_solver_to_choice_space(self) -> None:
        choice_words = _words_from_frame(self.choiceSpace)
        self._solver.answer_indices = np.array(
            [self._solver._word_to_answer_index[word] for word in choice_words],
            dtype=np.int32,
        )

    def _sync_choice_space_to_solver(self) -> None:
        active_words = set(self._solver.answer_space)
        self.choiceSpace = self.allWords[
            self.allWords.words.isin(active_words)
        ].copy()

    def reset(self, mode: str = "WORDLE") -> None:
        self.answer = self.allWords.words.sample(1).values[0]
        self.guess = []
        self.scores = []
        self.choiceSpace = self.allWords
        self.hint = _optimal_opener
        self.mode = mode
        self._solver.answer_indices = np.arange(
            len(self._solver._answer_words), dtype=np.int32
        )

    def getGuess(self, currentGuess: str) -> str:
        self.guess.append(currentGuess)
        return currentGuess

    def getScore(self, guess: str) -> str:
        currentScore = genScore(guess, self.answer)
        self.scores.append(currentScore)
        return currentScore

    def updateChoices(self, guess: str, score: str) -> pd.DataFrame:
        self._sync_solver_to_choice_space()
        self._solver.update_choices(guess, score)
        self._sync_choice_space_to_solver()
        return self.choiceSpace

    def seeNextChoices(self, guess: str, score: str) -> pd.DataFrame:
        self._sync_solver_to_choice_space()
        next_words = set(self._solver.see_next_choices(guess, score))
        return self.choiceSpace[
            self.choiceSpace.words.isin(next_words)
        ].copy()

    def genHint(self) -> str:
        if len(self.guess) == 0:
            return self.hint
        self._sync_solver_to_choice_space()
        self.hint = self._solver.best_guess(allow_all_guesses=False)
        return self.hint

    def genTopNHint(self, n: int = 5) -> list[str] | str:
        if len(self.guess) == 0:
            return self.hint
        self._sync_solver_to_choice_space()
        self.hint = [
            word for word, _, _ in self._solver.rank_guesses(
                n, allow_all_guesses=False
            )
        ]
        return self.hint

    def genSlowHint(self) -> str:
        if len(self.guess) == 0:
            return self.hint
        self._sync_solver_to_choice_space()
        self.hint = self._solver.best_guess(allow_all_guesses=True)
        return self.hint

    def genHintOptimal(self) -> str:
        if len(self.guess) == 0:
            return self.hint
        self._sync_solver_to_choice_space()
        allow_all = sum(int(v) for v in self.scores[-1]) >= 5
        self.hint = self._solver.best_guess(allow_all_guesses=allow_all)
        return self.hint

    def genNHintOptimal(self, n: int = 5) -> list[str] | str:
        if len(self.guess) == 0:
            return self.hint
        self._sync_solver_to_choice_space()
        allow_all = sum(int(v) for v in self.scores[-1]) >= 5
        self.hint = [
            word for word, _, _ in self._solver.rank_guesses(
                n, allow_all_guesses=allow_all
            )
        ]
        return self.hint

    def printCurrent(self) -> None:
        for guess, score in zip(self.guess, self.scores):
            print("======")
            print(guess)
            print(score)
            print("======")


# ---------------------------------------------------------------------------
# DataFrame-based free functions (backward-compatible with wordle_fast API)
# ---------------------------------------------------------------------------

def nextChoices(wordList: pd.DataFrame, guess: str, scores: str) -> pd.DataFrame:
    from wordle_solver import _get_global_matrix
    pm = _get_global_matrix()
    answer_words = _words_from_frame(wordList)
    guess = guess.lower()
    choice_words = answer_words if guess in answer_words else [guess, *answer_words]
    solver = FastWordleSolverV2(pattern_matrix=pm, answer_words=choice_words)
    solver._answer_words = answer_words
    solver._word_to_answer_index = {w: i for i, w in enumerate(answer_words)}
    solver.answer_indices = np.arange(len(answer_words), dtype=np.int32)
    guess_idx = pm.guess_index(guess)
    score_code = encode_score(scores)
    mask = solver.pattern_codes(guess_idx) == score_code
    return wordList.loc[mask].copy()


def genGuessImpact(guess: str, wdList: pd.DataFrame) -> float:
    from wordle_solver import _get_global_matrix
    pm = _get_global_matrix()
    answer_words = _words_from_frame(wdList)
    solver = FastWordleSolverV2(pattern_matrix=pm, answer_words=answer_words)
    return solver.guess_impact(pm.guess_index(guess.lower()))


def bestSolver(choiceSpace: pd.DataFrame, answerSpace: pd.DataFrame) -> str:
    if len(answerSpace) == 1:
        return answerSpace.words.values[0]
    from wordle_solver import _get_global_matrix
    pm = _get_global_matrix()
    solver = FastWordleSolverV2(
        pattern_matrix=pm,
        answer_words=_words_from_frame(answerSpace),
    )
    return solver.best_guess(allow_all_guesses=True)


def bestNSolver(
    choiceSpace: pd.DataFrame, answerSpace: pd.DataFrame, n: int = 1
) -> list[str] | str:
    if len(answerSpace) == 1:
        return answerSpace.words.values[0]
    from wordle_solver import _get_global_matrix
    pm = _get_global_matrix()
    solver = FastWordleSolverV2(
        pattern_matrix=pm,
        answer_words=_words_from_frame(answerSpace),
    )
    return [word for word, _, _ in solver.rank_guesses(n, allow_all_guesses=True)]


def genBestGuess(wordList: pd.DataFrame) -> str:
    return bestSolver(wordList, wordList)


def genBestNGuess(wordList: pd.DataFrame, n: int = 1) -> list[str] | str:
    return bestNSolver(wordList, wordList, n)


# ---------------------------------------------------------------------------
# Global pattern matrix singleton + optimal opener precomputation
# ---------------------------------------------------------------------------

_global_pattern_matrix: PatternMatrix | None = None
_optimal_opener: str = "serai"  # recomputed in init_global_matrix()


def _get_global_matrix() -> PatternMatrix:
    global _global_pattern_matrix
    if _global_pattern_matrix is None:
        _global_pattern_matrix = PatternMatrix(words=None, matrix_dir=".")
        _global_pattern_matrix.ensure_built()
    return _global_pattern_matrix


def get_optimal_opener() -> str:
    """Return the precomputed optimal first guess (min-max over full dict)."""
    return _optimal_opener


def _compute_optimal_opener(pm: PatternMatrix) -> str:
    """Compute the best first guess using min-max over the full word list."""
    solver = FastWordleSolverV2(pattern_matrix=pm, answer_words=pm.words)
    return solver.best_guess(allow_all_guesses=True)


def init_global_matrix(
    words: list[str] | None = None,
    matrix_dir: str | Path = ".",
    force_rebuild: bool = False,
) -> PatternMatrix:
    """Initialize the global pattern matrix (call once at server startup).

    Loads the precomputed matrix from disk and precomputes the optimal
    first guess using min-max ranking.
    """
    global _global_pattern_matrix, _optimal_opener
    pm = PatternMatrix(words=words, matrix_dir=matrix_dir)
    pm.ensure_built(force=force_rebuild)
    _global_pattern_matrix = pm
    _optimal_opener = _compute_optimal_opener(pm)
    return pm


def create_session() -> WordleV3:
    """Create a new WordleV3 game session backed by the global matrix."""
    pm = _get_global_matrix()
    return WordleV3(pattern_matrix=pm)


def best_guess(
    words: Sequence[str] | None = None,
    answer_words: Sequence[str] | None = None,
) -> str:
    """Convenience: get the best guess in one call."""
    pm = _get_global_matrix()
    solver = FastWordleSolverV2(
        pattern_matrix=pm,
        answer_words=list(answer_words) if answer_words is not None else None,
    )
    return solver.best_guess()
