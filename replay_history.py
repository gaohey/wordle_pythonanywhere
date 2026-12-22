"""Replay real Wordle answers through the solver and report how it does.

    python replay_history.py answers.txt                 # local code, all answers
    python replay_history.py answers.txt --since 2026-01-01
    python replay_history.py answers.txt --live --since 2026-12-21   # deployed API

answers.txt: one "YYYY-MM-DD WORD" per line, e.g. solutions-era1.txt + solutions.txt
from https://github.com/mfilej/wrdl. Each answer is played once per add-in opener
(the published Chrome add-in picks one of these three at random).
Exits 1 if any game is lost.
"""
import argparse
import json
import sys
import urllib.request
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

from wordle_fast import genScore

OPENERS = ("tarse", "raise", "arise")
LIVE_API = "https://yianhe.pythonanywhere.com/get-hint-multi/"


@lru_cache(maxsize=None)
def live_hint(history: tuple) -> tuple[str, int]:
    """Returns (next guess, words still possible)."""
    query = "-".join(g + s for g, s in history)
    with urllib.request.urlopen(LIVE_API + query, timeout=60) as response:
        reply = json.load(response)
    return reply["hint"], reply["possible_choices"]


@lru_cache(maxsize=None)
def local_hint(history: tuple) -> tuple[str, int]:
    from wordle_solver import create_session

    session = create_session()
    for guess, score in history:
        session.getGuess(guess)
        session.scores.append(score)
        session.updateChoices(guess, score)
    if not len(session.choiceSpace):
        raise LookupError("answer is not in the dictionary")
    return session.genNHintOptimal()[0], len(session.choiceSpace)


def share_grid(history: tuple, remaining: list[int]) -> str:
    """Same layout as the add-in's share button: tiles, then words left."""
    tiles = str.maketrans("012", "⬜🟨🟩")
    return "\n".join(
        f"{score.translate(tiles)} ({left}) {guess.upper()}"
        for (guess, score), left in zip(history, remaining)
    )


def play(answer: str, opener: str, hint) -> tuple[list[str], str, str]:
    """Returns (guesses, problem, share grid); problem is "" for a win."""
    history, remaining = (), []
    guess, problem = opener, ""
    try:
        while True:
            score = genScore(guess, answer)
            history += ((guess, score),)
            if score == "22222":
                remaining.append(1)
                break
            guess, left = hint(history)
            remaining.append(left)
            if len(history) == 6:
                problem = "out of guesses"
                break
    except Exception as error:
        problem = repr(error)
    return [g for g, _ in history], problem, share_grid(history, remaining)


def play_all(job):
    opener, games, live = job
    hint = live_hint if live else local_hint
    return opener, [(date, answer, *play(answer, opener, hint)) for date, answer in games]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("answers", nargs="+")
    parser.add_argument("--live", action="store_true", help="use the deployed API")
    parser.add_argument("--since", default="", help="first date, YYYY-MM-DD")
    parser.add_argument("--verbose", action="store_true", help="print every game")
    parser.add_argument("--share", action="store_true", help="add tile grids to printed games")
    args = parser.parse_args()

    games = []
    for path in args.answers:
        with open(path) as f:
            games += [line.lower().split()[:2] for line in f if line.strip()]
    games = sorted(g for g in games if g[0] >= args.since)
    if not games:
        sys.exit("no answers in that date range")
    print(f"{len(games)} games per opener, {games[0][0]} to {games[-1][0]}")

    lost = 0
    with Pool(len(OPENERS)) as pool:
        for opener, results in pool.imap(play_all, [(o, games, args.live) for o in OPENERS]):
            wins = Counter(len(g) for _, _, g, problem, _ in results if not problem)
            losses = [r for r in results if r[3]]
            lost += len(losses)
            average = sum(n * c for n, c in wins.items()) / max(sum(wins.values()), 1)
            print(f"{opener}: won {sum(wins.values())}/{len(results)}, "
                  f"average {average:.2f}, by guesses {dict(sorted(wins.items()))}")
            for date, answer, guesses, problem, grid in results if args.verbose else losses:
                print(f"  {date} {answer}: {' '.join(guesses)} {problem and '<- ' + problem}")
                if args.share:
                    print(grid)
    sys.exit(1 if lost else 0)
