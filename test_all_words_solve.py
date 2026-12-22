"""
Test solver against ALL words in validated__words.csv as potential answers.
Checks: can each word be solved in ≤ 6 guesses?
Uses wordle_solver (likelihood-weighted + precomputed matrix).
"""
from __future__ import annotations

import sys
import time
from collections import Counter

from wordle_solver import (
    init_global_matrix,
    create_session,
    genScore,
    get_optimal_opener,
)


def log(msg: str = "") -> None:
    print(msg, flush=True)


# Initialize the global matrix once
log("Loading pattern matrix...")
init_global_matrix()
log("Matrix ready.")
log()

MAX_GUESSES = 6
FIRST_GUESS = get_optimal_opener()


def solve_one(answer: str) -> tuple[int, list[str], bool]:
    """Simulate solving 'answer' with the solver. Returns (num_guesses, guess_list, solved)."""
    session = create_session()
    session.answer = answer
    guesses = []

    for turn in range(1, MAX_GUESSES + 2):  # allow up to 7 to see how many go over
        if turn == 1:
            guess = session.genHintOptimal()  # uses computed optimal opener
        else:
            guess = session.genHintOptimal()

        guesses.append(guess)
        score = genScore(guess, answer)
        session.getGuess(guess)
        session.scores.append(score)
        session.updateChoices(guess, score)

        if score == "22222":
            return turn, guesses, True

    return len(guesses), guesses, False


def main():
    from wordle_fast import load_words
    words = load_words()
    total = len(words)
    log(f"Optimal opener: {FIRST_GUESS.upper()}")
    log(f"Testing solver against {total} words...")
    log()

    results = []
    failures = []  # words that took >6 guesses
    guess_counts = Counter()
    start = time.perf_counter()

    for i, answer in enumerate(words):
        moves, guesses, solved = solve_one(answer)
        guess_counts[moves] += 1
        if not solved or moves > MAX_GUESSES:
            failures.append((answer, moves, guesses))
            status = f"FAIL ({moves} moves)"
        else:
            status = f"OK ({moves} moves)"

        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - start
            rate = (i + 1) / elapsed
            remain = (total - i - 1) / rate
            log(f"  {i+1}/{total} ({elapsed:.1f}s elapsed, ~{remain:.0f}s remaining)")

    elapsed = time.perf_counter() - start
    log()
    log(f"{'='*60}")
    log(f"RESULTS")
    log(f"{'='*60}")
    log(f"Total words tested: {total}")
    log(f"Total time: {elapsed:.1f}s ({elapsed/total:.3f}s per word)")
    log()
    log(f"Guess distribution:")
    for moves in sorted(guess_counts):
        count = guess_counts[moves]
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        log(f"  {moves} guesses: {count:>6} ({pct:5.1f}%) {bar}")

    solved_in_6 = total - len(failures)
    log()
    log(f"Solved in ≤{MAX_GUESSES} moves: {solved_in_6}/{total} ({solved_in_6/total*100:.2f}%)")
    log(f"Failed (> {MAX_GUESSES} moves): {len(failures)}/{total} ({len(failures)/total*100:.2f}%)")

    if failures:
        log()
        log(f"FAILURES ({len(failures)} words):")
        log(f"{'Word':<10} {'Moves':<8} {'Guesses'}")
        log("-" * 50)
        for word, moves, guesses in sorted(failures, key=lambda x: -x[1]):
            guess_str = " → ".join(g.upper() for g in guesses)
            log(f"{word.upper():<10} {moves:<8} {guess_str}")

if __name__ == "__main__":
    main()
