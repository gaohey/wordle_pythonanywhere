"""
Compare unweighted vs weighted min-max solver performance.
Weighted: common words (zipf > 3.5) weight=1.0, obscure words weight=0.3
Tests against common, obscure, and all words to measure the tradeoff.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
from wordfreq import zipf_frequency

from wordle_solver import (
    init_global_matrix,
    PatternMatrix,
    FastWordleSolverV2,
    genScore,
    PATTERN_COUNT,
    get_optimal_opener,
)
from wordle_fast import load_words

# -------------------------------------------------------
# Setup
# -------------------------------------------------------
print("Loading...")
init_global_matrix()
pm = PatternMatrix(matrix_dir=".")
pm.ensure_built()
words = pm.words
total = len(words)

# Classify words
common_set = set()
obscure_set = set()
for w in words:
    zf = zipf_frequency(w, "en")
    if zf > 3.5:
        common_set.add(w)
    else:
        obscure_set.add(w)

common_list = sorted(common_set, key=lambda w: words.index(w) if w in words else 0)
obscure_list = sorted(obscure_set, key=lambda w: words.index(w) if w in words else 0)
common_list = [w for w in words if w in common_set]  # preserve order
obscure_list = [w for w in words if w in obscure_set]

print(f"Common words (weight=1.0):  {len(common_list)}")
print(f"Obscure words (weight=0.3): {len(obscure_list)}")

# Build weight array (indexed by word index in pm.words)
word_to_idx = {w: i for i, w in enumerate(words)}
weights = np.ones(len(words), dtype=np.float32)
for w in obscure_set:
    if w in word_to_idx:
        weights[word_to_idx[w]] = 0.3

OBSCURE_WEIGHT = 0.3

# -------------------------------------------------------
# Weighted rank_guesses (inline, without modifying source)
# -------------------------------------------------------

def weighted_rank_guesses(
    solver: FastWordleSolverV2,
    n: int = 1,
    *,
    allow_all_guesses: bool = True,
) -> list[tuple[str, int, float]]:
    """Rank guesses by weighted min-max.

    Uses np.bincount with weights to compute weighted bucket sizes.
    Primary sort: weighted worst_bucket (largest weighted group)
    Secondary: weighted entropy impact
    Then: prefer possible answers
    """
    if len(solver.answer_indices) == 0:
        return []

    if len(solver.answer_indices) == 1:
        answer = solver._answer_words[int(solver.answer_indices[0])]
        return [(answer, 1, 0.0)]

    if allow_all_guesses:
        guess_indices = range(pm.num_words)
    else:
        guess_indices = (
            pm.guess_index(solver._answer_words[idx])
            for idx in solver.answer_indices
        )

    all_words = pm.words
    answer_set = set(solver.answer_space)
    active_weights = weights[solver.answer_indices]
    total_weight = float(np.sum(active_weights))

    ranked: list[tuple[float, float, int, str]] = []  # (weighted_worst, weighted_impact, answer_penalty, word)

    for guess_index in guess_indices:
        active_patterns = solver.pattern_codes(guess_index)[solver.answer_indices]
        # Weighted bucket counts
        weighted_counts = np.bincount(
            active_patterns,
            weights=active_weights,
            minlength=PATTERN_COUNT,
        )
        nonzero = weighted_counts[weighted_counts > 0]
        weighted_worst = float(nonzero.max())  # largest weighted group
        # Weighted entropy impact
        weighted_impact = float(
            np.sum(nonzero * np.log2(nonzero)) / total_weight
        )
        guess_word = all_words[guess_index]
        answer_penalty = 0 if guess_word in answer_set else 1
        ranked.append((weighted_worst, weighted_impact, answer_penalty, guess_word))

    ranked.sort()
    return [
        (word, int(worst), impact)
        for worst, impact, _, word in ranked[:n]
    ]


def solve_one(
    answer: str,
    first_guess: str,
    weighted: bool = False,
    max_guesses: int = 10,
) -> tuple[int, list[str], bool]:
    """Simulate solving 'answer' with the solver."""
    solver = FastWordleSolverV2(pattern_matrix=pm, answer_words=words)
    guesses = []

    for turn in range(1, max_guesses + 1):
        if turn == 1:
            guess = first_guess
        else:
            if weighted:
                top = weighted_rank_guesses(solver, n=1, allow_all_guesses=True)
            else:
                top = solver.rank_guesses(1, allow_all_guesses=True)
            guess = top[0][0]

        guesses.append(guess)
        score = genScore(guess, answer)
        solver.update_choices(guess, score)

        if score == "22222":
            return turn, guesses, True

    return len(guesses), guesses, False


# -------------------------------------------------------
# Benchmark
# -------------------------------------------------------

MAX_GUESSES = 6
SAMPLE = 2000  # sample size for speed; use full common list always

# Select samples
rng = np.random.default_rng(42)
common_sample = common_list  # all common words (1774)
obscure_sample = list(rng.choice(obscure_list, size=min(SAMPLE, len(obscure_list)), replace=False))

print(f"\nBenchmarking: {len(common_sample)} common + {len(obscure_sample)} obscure words")
print(f"Max guesses: {MAX_GUESSES}")
print()

opener = get_optimal_opener()

for label, test_words in [("COMMON", common_sample), ("OBSCURE", obscure_sample)]:
    print(f"{'='*60}")
    print(f"{label} WORDS ({len(test_words)} words)")
    print(f"{'='*60}")

    for mode, wlabel in [(False, "Unweighted"), (True, "Weighted (0.3 obscure)")]:
        guess_counts = Counter()
        failures = []
        total_moves = 0
        start = time.perf_counter()

        for i, answer in enumerate(test_words):
            moves, guesses, solved = solve_one(answer, opener, weighted=mode, max_guesses=MAX_GUESSES + 2)
            guess_counts[min(moves, MAX_GUESSES + 1)] += 1
            total_moves += moves
            if not solved or moves > MAX_GUESSES:
                failures.append((answer, moves, guesses))

            if (i + 1) % 500 == 0:
                elapsed = time.perf_counter() - start
                print(f"  {wlabel}: {i+1}/{len(test_words)} ({elapsed:.1f}s)")

        elapsed = time.perf_counter() - start
        solved_in_6 = len(test_words) - len(failures)

        print(f"\n  {wlabel} results ({elapsed:.1f}s total):")
        print(f"  Avg moves: {total_moves/len(test_words):.2f}")
        print(f"  Solved in <=6: {solved_in_6}/{len(test_words)} ({solved_in_6/len(test_words)*100:.1f}%)")
        print(f"  Distribution: ", end="")
        dist_parts = []
        for m in range(1, MAX_GUESSES + 2):
            c = guess_counts.get(m, 0)
            if c > 0:
                dist_parts.append(f"{m}g:{c}")
        print(", ".join(dist_parts))

        if failures:
            common_fails = sum(1 for w, _, _ in failures if w in common_set)
            obscure_fails = sum(1 for w, _, _ in failures if w in obscure_set)
            print(f"  Failures: {len(failures)} ({common_fails} common, {obscure_fails} obscure)")
            if len(failures) <= 15:
                for w, m, g in failures:
                    print(f"    {w.upper()}: {m} moves -> {' -> '.join(x.upper() for x in g)}")
    print()

print("Done.")
