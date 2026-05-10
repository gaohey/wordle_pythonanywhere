###############################################################################
# wordle_fast_v2.py - Wordle Solver with Precomputed Pattern Matrix
#
# KEY IMPROVEMENT OVER wordle_fast.py:
#
# The critical bottleneck in v1 was that rank_guesses() computes pattern codes
# for ALL 13,199 guesses against ALL 13,199 answers every time a new user
# started a session — ~169 million pattern evaluations, taking 5-15 seconds.
#
# In v2, the full 13,199 × 13,199 pattern matrix is precomputed ONCE and saved
# as 2 chunked .npz files (each < 100 MB for PythonAnywhere compatibility).
# At server startup, both chunks are loaded and concatenated into RAM.
# All pattern lookups become O(1) array indexing instead of O(n) computation.
#
# FILE STRUCTURE:
#   PatternMatrix       — loads/serves the precomputed matrix from disk chunks
#   FastWordleSolverV2  — uses PatternMatrix for O(1) pattern lookups
#   WordleV2            — drop-in replacement for wordle_fast.Wordle
#   Free functions      — genScore, nextChoices, bestSolver, etc.
#
# COMPATIBILITY:
#   - Same public API as wordle_fast.py (Wordle, genScore, bestSolver, etc.)
#   - Same scoring algorithm (score_guess / genScore) — identical results
#   - flask_app_v2.py imports from here instead of wordle_fast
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

# Chunk filenames (must match build_pattern_matrix.py)
CHUNK_FMT = "pattern_matrix_chunk{}.npz"
META_FILENAME = "pattern_matrix_meta.npz"
NUM_CHUNKS = 2


class PatternMatrix:
    """Manages the precomputed 13,199 × 13,199 pattern matrix.

    The matrix is split into 2 chunk files on disk (each < 100 MB for
    PythonAnywhere compatibility). At load time, chunks are concatenated
    into a single (num_words, num_words) uint8 array in memory.

    Usage:
        pm = PatternMatrix(words, matrix_dir=".")
        pm.ensure_built()  # builds if missing, otherwise loads
        patterns = pm.get_patterns(guess_idx)  # O(1) array slice
    """

    def __init__(
        self,
        words: list[str] | None = None,
        matrix_dir: str | Path = ".",
    ):
        self.matrix_dir = Path(matrix_dir)
        self._words = words
        self._matrix: np.ndarray | None = None  # loaded lazily
        self._word_to_index: dict[str, int] | None = None

    # ------------------------------------------------------------------
    # Loading / building
    # ------------------------------------------------------------------

    def ensure_built(self, force: bool = False) -> None:
        """Build the matrix if chunk files don't exist, otherwise load.

        Args:
            force: If True, rebuild even if chunks exist.
        """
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
        """Load precomputed chunks from disk and concatenate into RAM."""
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

        self._matrix = np.vstack(chunks)  # (num_words, num_words), uint8
        self._build_index()

    def _build(self) -> None:
        """Build the pattern matrix from scratch (one-time ~30-60s)."""
        if self._words is None:
            self._words = load_words()
        print("Building pattern matrix (this is a one-time operation)...")
        import time
        from build_pattern_matrix import build_matrix
        build_matrix(self._words, output_dir=str(self.matrix_dir), force=True, verbose=True)
        self.load()

    def _build_index(self) -> None:
        """Build word → index lookup dict."""
        words = self._load_meta_words()
        self._word_to_index = {word: idx for idx, word in enumerate(words)}

    def _load_meta_words(self) -> list[str]:
        """Load the word list from the metadata file."""
        meta_path = self.matrix_dir / META_FILENAME
        if meta_path.exists():
            meta = np.load(meta_path, allow_pickle=True)
            return list(meta["words"])
        # Fallback: load from CSV
        return load_words()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def matrix(self) -> np.ndarray:
        """The full (num_words, num_words) uint8 pattern matrix."""
        if self._matrix is None:
            raise RuntimeError("PatternMatrix not loaded. Call load() or ensure_built() first.")
        return self._matrix

    @property
    def words(self) -> list[str]:
        """List of all words (in index order)."""
        if self._word_to_index is not None:
            return list(self._word_to_index.keys())
        return self._load_meta_words()

    @property
    def num_words(self) -> int:
        return self.matrix.shape[0]

    def get_patterns(self, guess_index: int) -> np.ndarray:
        """Get pattern codes for a guess vs ALL answers.

        This is O(1) — a single array slice — replacing the expensive
        _pattern_codes_for_guess() call in v1.
        """
        return self.matrix[guess_index]

    def get_patterns_for_word(self, word: str) -> np.ndarray:
        """Get pattern codes for a guess word vs ALL answers."""
        if self._word_to_index is None:
            self._build_index()
        return self.matrix[self._word_to_index[word]]

    def guess_index(self, word: str) -> int:
        """Return the row index for a guess word."""
        if self._word_to_index is None:
            self._build_index()
        return self._word_to_index[word]


# ---------------------------------------------------------------------------
# FastWordleSolverV2 — O(1) pattern lookups via PatternMatrix
# ---------------------------------------------------------------------------

@dataclass
class FastWordleSolverV2:
    """Optimized solver using a precomputed PatternMatrix.

    Compared to FastWordleSolver (v1):
    - pattern_codes() is O(1) array slice instead of O(n) computation + caching
    - No _pattern_cache dict needed (matrix is the cache)
    - Matrix is shared across all solver instances (read-only → thread-safe)
    - rank_guesses() over 13k guesses takes ~50-200ms instead of 5-15s
    """

    pattern_matrix: PatternMatrix
    answer_words: Sequence[str] | None = None

    _answer_words: list[str] = field(init=False, repr=False)
    _word_to_answer_index: dict[str, int] = field(init=False, repr=False)
    answer_indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize: build answer-space tracking."""
        if self.answer_words is not None:
            self._answer_words = list(self.answer_words)
        else:
            self._answer_words = list(self.pattern_matrix.words)

        self._word_to_answer_index = {
            word: idx for idx, word in enumerate(self._answer_words)
        }
        self.answer_indices = np.arange(len(self._answer_words), dtype=np.int32)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def answer_space(self) -> list[str]:
        return [self._answer_words[idx] for idx in self.answer_indices]

    @property
    def choice_space(self) -> list[str]:
        return self.answer_space

    # ------------------------------------------------------------------
    # Pattern codes — the critical O(1) improvement
    # ------------------------------------------------------------------

    def pattern_codes(self, guess_index: int) -> np.ndarray:
        """Get pattern codes for a guess vs ALL possible answers.

        O(1) — single array slice from the precomputed matrix.
        """
        return self.pattern_matrix.get_patterns(guess_index)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def update_choices(self, guess: str, score: str) -> list[str]:
        """Narrow the answer space based on a guess and its score."""
        guess_idx = self.pattern_matrix.guess_index(guess.lower())
        score_code = encode_score(score)
        guess_patterns = self.pattern_codes(guess_idx)
        self.answer_indices = self.answer_indices[
            guess_patterns[self.answer_indices] == score_code
        ]
        return self.answer_space

    def see_next_choices(self, guess: str, score: str) -> list[str]:
        """Non-destructively preview what the answer space would be."""
        guess_idx = self.pattern_matrix.guess_index(guess.lower())
        score_code = encode_score(score)
        guess_patterns = self.pattern_codes(guess_idx)
        next_indices = self.answer_indices[
            guess_patterns[self.answer_indices] == score_code
        ]
        return [self._answer_words[idx] for idx in next_indices]

    # ------------------------------------------------------------------
    # Information-theoretic impact
    # ------------------------------------------------------------------

    def guess_impact(self, guess_index: int) -> float:
        """Calculate the expected information gain from a guess.

        Formula: sum(count * log2(count)) / total  (lower is better)
        """
        active_patterns = self.pattern_codes(guess_index)[self.answer_indices]
        counts = np.bincount(active_patterns, minlength=PATTERN_COUNT)
        counts = counts[counts > 0]
        return float(np.sum(counts * np.log2(counts)) / len(active_patterns))

    # ------------------------------------------------------------------
    # Ranking / best guess
    # ------------------------------------------------------------------

    def rank_guesses(
        self,
        n: int = 5,
        *,
        allow_all_guesses: bool = True,
        prefer_possible_answer: bool = True,
    ) -> list[tuple[str, float, int]]:
        """Rank the top-N guesses by impact score.

        KEY PERFORMANCE NOTE:
        With the precomputed matrix, each guess_index triggers a single
        array slice + bincount. Even iterating over all 13,199 guesses
        completes in ~50-200ms (vs. 5-15s in v1).
        """
        if len(self.answer_indices) == 0:
            return []

        if len(self.answer_indices) == 1:
            answer = self._answer_words[int(self.answer_indices[0])]
            return [(answer, 0.0, 1)]

        if allow_all_guesses:
            guess_indices: Iterable[int] = range(self.pattern_matrix.num_words)
        else:
            guess_indices = (
                self.pattern_matrix.guess_index(self._answer_words[idx])
                for idx in self.answer_indices
            )

        all_words = self.pattern_matrix.words
        answer_set = set(self.answer_space)
        ranked: list[tuple[float, int, int, str]] = []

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
            ranked.append((impact, worst_bucket, answer_penalty, guess_word))

        ranked.sort()
        return [
            (word, impact, worst_bucket)
            for impact, worst_bucket, _, word in ranked[:n]
        ]

    def best_guess(self, *, allow_all_guesses: bool = True) -> str:
        """Return the single best guess."""
        return self.rank_guesses(1, allow_all_guesses=allow_all_guesses)[0][0]


# ---------------------------------------------------------------------------
# WordleV2 — drop-in replacement for wordle_fast.Wordle
# ---------------------------------------------------------------------------

class WordleV2:
    """Drop-in replacement for wordle_fast.Wordle, using precomputed matrix.

    Same public API:
        getGuess(), getScore(), updateChoices(), seeNextChoices()
        genHint(), genTopNHint(), genSlowHint()
        genHintOptimal(), genNHintOptimal()
        printCurrent(), reset()

    Internally delegates to FastWordleSolverV2 with a shared PatternMatrix.
    """

    def __init__(self, pattern_matrix: PatternMatrix):
        self.guess: list[str] = []
        self.scores: list[str] = []
        self.allWords = WORDSERIES
        self.choiceSpace = self.allWords
        self.answer = self.allWords.words.sample(1).values[0]
        self.hint = "TARSE"
        self.mode = "WORDLE"
        self._pattern_matrix = pattern_matrix
        self._solver = FastWordleSolverV2(
            pattern_matrix=pattern_matrix,
            answer_words=pattern_matrix.words,
        )

    def _sync_solver_to_choice_space(self) -> None:
        """Sync solver's answer_indices to match DataFrame choiceSpace."""
        choice_words = _words_from_frame(self.choiceSpace)
        self._solver.answer_indices = np.array(
            [self._solver._word_to_answer_index[word] for word in choice_words],
            dtype=np.int32,
        )

    def _sync_choice_space_to_solver(self) -> None:
        """Sync DataFrame choiceSpace to match solver's answer space."""
        active_words = set(self._solver.answer_space)
        self.choiceSpace = self.allWords[
            self.allWords.words.isin(active_words)
        ].copy()

    def reset(self, mode: str = "WORDLE") -> None:
        """Reset the game session."""
        self.answer = self.allWords.words.sample(1).values[0]
        self.guess = []
        self.scores = []
        self.choiceSpace = self.allWords
        self.hint = "raise"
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
    """Filter candidate words matching a guess+score, using v2 solver."""
    from wordle_fast_v2 import _get_global_matrix
    pm = _get_global_matrix()
    answer_words = _words_from_frame(wordList)
    guess = guess.lower()
    choice_words = answer_words if guess in answer_words else [guess, *answer_words]
    # Build a temporary solver with the correct answer set
    solver = FastWordleSolverV2(
        pattern_matrix=pm,
        answer_words=choice_words,
    )
    # But we need the solver's answer_words to be the original list
    solver._answer_words = answer_words
    solver._word_to_answer_index = {w: i for i, w in enumerate(answer_words)}
    solver.answer_indices = np.arange(len(answer_words), dtype=np.int32)

    guess_idx = pm.guess_index(guess)
    score_code = encode_score(scores)
    mask = solver.pattern_codes(guess_idx) == score_code
    return wordList.loc[mask].copy()


def genGuessImpact(guess: str, wdList: pd.DataFrame) -> float:
    """Calculate information-theoretic impact of a guess."""
    from wordle_fast_v2 import _get_global_matrix
    pm = _get_global_matrix()
    answer_words = _words_from_frame(wdList)
    solver = FastWordleSolverV2(
        pattern_matrix=pm,
        answer_words=answer_words,
    )
    return solver.guess_impact(pm.guess_index(guess.lower()))


def bestSolver(choiceSpace: pd.DataFrame, answerSpace: pd.DataFrame) -> str:
    """Find the single best guess."""
    if len(answerSpace) == 1:
        return answerSpace.words.values[0]
    from wordle_fast_v2 import _get_global_matrix
    pm = _get_global_matrix()
    solver = FastWordleSolverV2(
        pattern_matrix=pm,
        answer_words=_words_from_frame(answerSpace),
    )
    return solver.best_guess(allow_all_guesses=True)


def bestNSolver(
    choiceSpace: pd.DataFrame, answerSpace: pd.DataFrame, n: int = 1
) -> list[str] | str:
    """Find the top-N best guesses."""
    if len(answerSpace) == 1:
        return answerSpace.words.values[0]
    from wordle_fast_v2 import _get_global_matrix
    pm = _get_global_matrix()
    solver = FastWordleSolverV2(
        pattern_matrix=pm,
        answer_words=_words_from_frame(answerSpace),
    )
    return [
        word for word, _, _ in solver.rank_guesses(n, allow_all_guesses=True)
    ]


def genBestGuess(wordList: pd.DataFrame) -> str:
    return bestSolver(wordList, wordList)


def genBestNGuess(wordList: pd.DataFrame, n: int = 1) -> list[str] | str:
    return bestNSolver(wordList, wordList, n)


# ---------------------------------------------------------------------------
# Global pattern matrix singleton (lazy, shared across all users)
# ---------------------------------------------------------------------------

_global_pattern_matrix: PatternMatrix | None = None


def _get_global_matrix() -> PatternMatrix:
    """Return the global PatternMatrix singleton, loading if needed."""
    global _global_pattern_matrix
    if _global_pattern_matrix is None:
        _global_pattern_matrix = PatternMatrix(words=None, matrix_dir=".")
        _global_pattern_matrix.ensure_built()
    return _global_pattern_matrix


def init_global_matrix(
    words: list[str] | None = None,
    matrix_dir: str | Path = ".",
    force_rebuild: bool = False,
) -> PatternMatrix:
    """Initialize the global pattern matrix (call once at server startup).

    Args:
        words: Word list. If None, auto-loaded from CSV.
        matrix_dir: Directory containing chunk files.
        force_rebuild: If True, rebuild matrix even if files exist.

    Returns:
        The initialized PatternMatrix instance.
    """
    global _global_pattern_matrix
    pm = PatternMatrix(words=words, matrix_dir=matrix_dir)
    pm.ensure_built(force=force_rebuild)
    _global_pattern_matrix = pm
    return pm


def create_session() -> WordleV2:
    """Create a new WordleV2 game session backed by the global matrix.

    Lightweight — no pattern computation, just initializes per-session state.
    """
    pm = _get_global_matrix()
    return WordleV2(pattern_matrix=pm)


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
