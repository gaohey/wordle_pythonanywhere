"""Word list loading, index mappings, pattern matrix access."""

from pathlib import Path

import numpy as np

from wordle_fast import load_words, encode_score
from wordle_solver import PatternMatrix, init_global_matrix


class WordleUtils:
    """Manages the word list, pattern matrix, and index mappings.

    The pattern matrix is loaded once as a global singleton (reusing the
    existing mechanism from wordle_solver). This gives O(1) feedback
    lookups during MCTS and self-play.
    """

    def __init__(self, matrix_dir: str | Path = "."):
        self.matrix_dir = Path(matrix_dir)

        # Load the global pattern matrix (builds if missing)
        self.pattern_matrix: PatternMatrix = init_global_matrix(
            matrix_dir=str(self.matrix_dir),
        )

        # Word lists
        self.all_words: list[str] = self.pattern_matrix.words  # 13k+ words
        self.vocab_size: int = len(self.all_words)

        # Index mappings (word → int)
        self._word_to_idx: dict[str, int] = {}
        for idx, word in enumerate(self.all_words):
            self._word_to_idx[word] = idx

        # Pre-compute the answer-word filter:
        # The "answer words" are the 2309 words that are actual Wordle answers.
        # We load the full validated list and only those also in the matrix.
        self.answer_words: list[str] = [
            w for w in load_words() if w in self._word_to_idx
        ]
        self.answer_indices: np.ndarray = np.array(
            [self._word_to_idx[w] for w in self.answer_words],
            dtype=np.int32,
        )

        # Pre-compute all pattern codes for quick lookup
        # During self-play, feedback(word_idx, answer_idx) = pattern_matrix[word_idx, answer_idx]
        self.pattern_codes: np.ndarray = self.pattern_matrix.matrix  # (V, V) uint8

    def word_to_idx(self, word: str) -> int:
        return self._word_to_idx[word.lower()]

    def idx_to_word(self, idx: int) -> str:
        return self.all_words[idx]

    def feedback_code(self, guess_idx: int, answer_idx: int) -> int:
        """Get the feedback pattern code for a guess vs a specific answer.

        Returns an integer 0..242 (3^5 - 1).
        """
        return int(self.pattern_codes[guess_idx, answer_idx])

    def feedback_str(self, guess_idx: int, answer_idx: int) -> str:
        """Get the feedback string (e.g. '01202') for a guess vs an answer."""
        from wordle_fast import decode_score

        return decode_score(self.feedback_code(guess_idx, answer_idx))

    def is_won(self, feedback_code: int) -> bool:
        """22222 (all green) = code 242 in base-3 = win."""
        return feedback_code == 242  # 2*81 + 2*27 + 2*9 + 2*3 + 2*1 = 242
