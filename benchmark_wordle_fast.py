from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from wordle import Wordle as OriginalWordle
from wordle import bestNSolver, genScore, nextChoices
from wordle_fast import FastWordleSolver, Wordle as FastWordle
from wordle_fast import load_words, score_guess


REPEATED_LETTER_CASES = [
    ("allee", "apple"),
    ("apple", "allee"),
    ("eerie", "erase"),
    ("banal", "canal"),
    ("sissy", "missy"),
    ("cocoa", "colon"),
]


def time_call(label: str, func):
    start = time.perf_counter()
    value = func()
    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed:.4f}s")
    return value, elapsed


def assert_scoring_matches(words: list[str], sample_size: int) -> None:
    sample = words[:sample_size]
    pairs = [(guess, answer) for guess in sample for answer in sample]
    pairs.extend(REPEATED_LETTER_CASES)

    for guess, answer in pairs:
        old_score = genScore(guess, answer)
        new_score = score_guess(guess, answer)
        if old_score != new_score:
            raise AssertionError(f"score mismatch for {guess=} {answer=}: {old_score=} {new_score=}")

    print(f"Scoring compatibility: {len(pairs)} guess/answer pairs matched")


def assert_filtering_matches(words: list[str]) -> None:
    word_df = pd.DataFrame({"words": words})
    solver = FastWordleSolver(words=words)
    scenarios = [("raise", "00000"), ("raise", "01010"), ("crane", "10020"), ("adieu", "00100")]

    for guess, score in scenarios:
        if guess not in set(words):
            continue
        old_choices = nextChoices(word_df, guess, score).words.tolist()
        new_choices = solver.see_next_choices(guess, score)
        if old_choices != new_choices:
            raise AssertionError(f"filter mismatch for {guess=} {score=}")

    print("Filtering compatibility: old and new candidate lists matched")


def assert_wordle_class_matches(answer: str, guess: str) -> None:
    old_session = OriginalWordle()
    fast_session = FastWordle()
    old_session.answer = answer
    fast_session.answer = answer

    old_session.getGuess(guess)
    fast_session.getGuess(guess)
    old_score = old_session.getScore(guess)
    fast_score = fast_session.getScore(guess)
    if old_score != fast_score:
        raise AssertionError(f"Wordle.getScore mismatch: {old_score=} {fast_score=}")

    old_choices = old_session.updateChoices(guess, old_score).words.tolist()
    fast_choices = fast_session.updateChoices(guess, fast_score).words.tolist()
    if old_choices != fast_choices:
        raise AssertionError("Wordle.updateChoices mismatch")

    old_next = old_session.seeNextChoices(guess, old_score).words.tolist()
    fast_next = fast_session.seeNextChoices(guess, fast_score).words.tolist()
    if old_next != fast_next:
        raise AssertionError("Wordle.seeNextChoices mismatch")

    print("Wordle class compatibility: getScore/updateChoices/seeNextChoices matched")


def assert_single_answer_hint_shape(answer: str) -> None:
    fast_session = FastWordle()
    fast_session.getGuess(answer)
    fast_session.scores.append("22222")
    fast_session.updateChoices(answer, "22222")

    single_hint = fast_session.genHintOptimal()
    multi_hint = fast_session.genNHintOptimal(5)
    if single_hint != answer:
        raise AssertionError(f"single hint should be the answer: {single_hint=}")
    if multi_hint != [answer]:
        raise AssertionError(f"multi hint should stay list-shaped for Flask: {multi_hint=}")

    print("Single-answer hint shape: genHintOptimal returns str, genNHintOptimal returns list")


def benchmark_best_guess(words: list[str], subset_size: int, top_n: int) -> None:
    subset = words[:subset_size]
    word_df = pd.DataFrame({"words": subset})

    old_top, old_elapsed = time_call(
        f"Original bestNSolver over {subset_size} choices x {subset_size} answers",
        lambda: bestNSolver(word_df, word_df, top_n),
    )
    fast_solver = FastWordleSolver(words=subset)
    new_top, new_elapsed = time_call(
        f"Fast rank_guesses over {subset_size} choices x {subset_size} answers",
        lambda: [word for word, _, _ in fast_solver.rank_guesses(top_n, allow_all_guesses=False)],
    )

    print(f"Original top {top_n}: {old_top}")
    print(f"Fast top {top_n}:     {new_top}")
    print(f"Speedup on subset: {old_elapsed / new_elapsed:.1f}x")


def benchmark_incremental_hint(words: list[str], subset_size: int, top_n: int) -> None:
    subset = words[:subset_size]
    solver = FastWordleSolver(words=subset)
    first_guess = "raise" if "raise" in set(subset) else subset[0]
    answer_for_demo = subset[-1]
    score = score_guess(first_guess, answer_for_demo)
    remaining = solver.update_choices(first_guess, score)
    print(f"After {first_guess}/{score} from demo answer {answer_for_demo}: {len(remaining)} possible answers remain")

    top, elapsed = time_call(
        f"Fast next hint over reduced answer space",
        lambda: solver.rank_guesses(top_n, allow_all_guesses=True),
    )
    print(f"Fast reduced-space top {top_n}: {top}")
    print(f"Reduced-space hint time: {elapsed:.4f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare wordle.py with wordle_fast.py")
    parser.add_argument("--score-sample", type=int, default=120)
    parser.add_argument("--subset-size", type=int, default=600)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    words = load_words(Path(__file__).with_name("validated__words.csv"))
    subset_size = min(args.subset_size, len(words))
    score_sample = min(args.score_sample, len(words))

    print(f"Loaded {len(words)} words")
    assert_scoring_matches(words, score_sample)
    assert_filtering_matches(words[:subset_size])
    assert_wordle_class_matches(words[-1], "raise" if "raise" in words else words[0])
    assert_single_answer_hint_shape(words[-1])
    benchmark_best_guess(words, subset_size, args.top_n)
    benchmark_incremental_hint(words, subset_size, args.top_n)


if __name__ == "__main__":
    main()
