"""Wordle environment: state encoding, belief computation, game orchestration."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from wordle_fast import WORD_LENGTH, PATTERN_COUNT
from .utils import WordleUtils


def _decode_feedback(code: int) -> str:
    """Convert feedback code 0..242 to a 5-char string of '0','1','2'."""
    from wordle_fast import decode_score
    return decode_score(code)


class WordleEnvironment:
    """Wordle game mechanics: state encoding, belief computation, rules."""

    def __init__(self, utils: WordleUtils, max_guesses: int = 6):
        self.utils = utils
        self.max_guesses = max_guesses

        # Pre-computed decoding lookup: code → string
        self._feedback_strs = {c: _decode_feedback(c) for c in range(PATTERN_COUNT)}

    def encode_state(
        self,
        guess_indices: list[int],
        feedback_codes: list[int],
    ) -> np.ndarray:
        """Encode the current board as a (5, 26, 5) constraint tensor.

        Channels:
          0: green   — letter confirmed at this position
          1: not_at  — letter confirmed NOT at this position (from yellow)
          2: present — letter confirmed present in answer (any green/yellow)
          3: absent  — letter confirmed absent from answer
          4: turn    — normalized turn count (t / max_guesses)
        """
        state = np.zeros((WORD_LENGTH, 26, 5), dtype=np.float32)

        # Set turn indicator (channel 4)
        turn = len(guess_indices)
        state[:, :, 4] = turn / self.max_guesses

        for word_idx, fb_code in zip(guess_indices, feedback_codes):
            word = self.utils.idx_to_word(word_idx)
            fb_str = self._feedback_strs[fb_code]

            greens = []
            yellows = []
            grays = []

            for pos, (char, score_char) in enumerate(zip(word, fb_str)):
                letter_idx = ord(char) - ord("a")
                if score_char == "2":
                    # Green: letter IS at this position
                    state[pos, letter_idx, 0] = 1.0  # green
                    state[pos, letter_idx, 2] = 1.0  # present
                    greens.append((pos, letter_idx))
                elif score_char == "1":
                    # Yellow: letter is NOT at this position, but IS present
                    state[pos, letter_idx, 1] = 1.0  # not_at this pos
                    state[pos, letter_idx, 2] = 1.0  # present
                    yellows.append((pos, letter_idx))
                else:
                    grays.append((pos, letter_idx))

            # Gray letters: we need to check if the letter also appears
            # elsewhere as green/yellow — if so, it's not truly absent.
            for pos, letter_idx in grays:
                # Check if this letter also received a green or yellow somewhere
                letter_present = any(
                    state[p, letter_idx, 2] > 0 for p in range(WORD_LENGTH)
                )
                if not letter_present:
                    # Only mark absent if the letter is truly not in the answer
                    state[pos, letter_idx, 3] = 1.0

            # For "not_at" (channel 1): any green position means other letters
            # are confirmed NOT at that position. Also, for yellows, the letter
            # is confirmed not at the guessed position.
            # Channel 1 is already set per-position from yellows above.
            # Greens also imply other letters not at those positions,
            # but we don't encode every-negative (too sparse / not useful).

        return state

    def compute_belief(
        self,
        guess_indices: list[int],
        feedback_codes: list[int],
    ) -> np.ndarray:
        """Compute the set of candidate answer indices consistent with feedback.

        Returns an int32 array of answer indices that match all feedback.

        Uses the precomputed pattern matrix for O(1) feedback lookups.
        """
        if len(guess_indices) == 0:
            # All answers are possible at the start
            return np.arange(len(self.utils.answer_words), dtype=np.int32)

        # Start with all answer word indices
        answer_ix = self.utils.answer_indices.copy()

        for word_idx, fb_code in zip(guess_indices, feedback_codes):
            # pattern_codes[word_idx] is shape (V,) — feedback for this guess vs all words
            guess_patterns = self.utils.pattern_codes[word_idx]
            # Filter to only answers that produce the observed feedback
            mask = guess_patterns[answer_ix] == fb_code
            answer_ix = answer_ix[mask]
            if len(answer_ix) == 0:
                break

        return answer_ix

    def count_remaining(self, belief: np.ndarray) -> int:
        return len(belief)


class WordleGame:
    """Plays one game of Wordle. Used during self-play and evaluation.

    The agent provides a guess index each turn; the environment (this class)
    reveals feedback deterministically (the answer is known internally).
    """

    def __init__(self, env: WordleEnvironment, answer_idx: int):
        self.env = env
        self.answer_idx = answer_idx
        self.guess_indices: list[int] = []
        self.feedback_codes: list[int] = []
        self.turn = 0
        self.done = False
        self.won = False

    @property
    def state(self) -> np.ndarray:
        """Current constraint tensor state."""
        return self.env.encode_state(self.guess_indices, self.feedback_codes)

    def step(self, guess_idx: int) -> Tuple[np.ndarray, int, bool, bool]:
        """Take a guess. Returns (next_state, feedback_code, done, won)."""
        fb_code = self.env.utils.feedback_code(guess_idx, self.answer_idx)
        self.guess_indices.append(guess_idx)
        self.feedback_codes.append(fb_code)
        self.turn += 1

        self.won = self.env.utils.is_won(fb_code)
        self.done = self.won or (self.turn >= self.env.max_guesses)

        return self.state, fb_code, self.done, self.won
