"""Evaluation: benchmark AlphaWordle against the existing solver."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch

from .config import AlphaWordleConfig
from .network import AlphaWordleNet
from .env import WordleEnvironment, WordleGame
from .mcts import mcts_search
from .utils import WordleUtils


def benchmark(
    network: AlphaWordleNet,
    utils: WordleUtils,
    env: WordleEnvironment,
    device: torch.device,
    config: AlphaWordleConfig,
    num_words: int | None = None,
) -> dict:
    """Benchmark AlphaWordle against all (or a subset of) answer words.

    Uses greedy MCTS (temperature=0) for deterministic play.

    Args:
        network: The trained network.
        utils: WordleUtils instance.
        env: WordleEnvironment instance.
        device: torch device.
        config: AlphaWordleConfig.
        num_words: Number of random test words (None = all answer words).

    Returns:
        dict with solve_rate, avg_guesses, guess_distribution, failures.
    """
    network.eval()

    # Select test set
    if num_words is not None:
        test_indices = np.random.choice(
            utils.answer_indices, size=num_words, replace=False,
        )
    else:
        test_indices = utils.answer_indices

    total = len(test_indices)
    results = []
    failures = []
    guess_counts = Counter()
    start = time.perf_counter()

    for idx, answer_idx in enumerate(test_indices):
        answer_word = utils.idx_to_word(answer_idx)
        game = WordleGame(env, answer_idx)
        belief = utils.answer_indices.copy()
        guessed = set()

        for turn in range(config.max_guesses):
            state = game.state

            # Use MCTS with belief state (exclude already-guessed words)
            policy, _root = mcts_search(
                root_state=state,
                env=env,
                network=network,
                device=device,
                config=config,
                belief=belief,
                vocab_size=utils.vocab_size,
                temperature=0.0,
                exclude_actions=guessed,
            )

            guess_idx = int(policy.argmax())
            guessed.add(guess_idx)
            _next_state, fb_code, done, won = game.step(guess_idx)

            # Update belief
            guess_patterns = utils.pattern_codes[guess_idx]
            belief = belief[guess_patterns[belief] == fb_code]

            if done:
                guesses = turn + 1
                guess_counts[guesses] += 1
                if won:
                    results.append({"answer": answer_word, "guesses": guesses, "won": True})
                else:
                    results.append({"answer": answer_word, "guesses": guesses, "won": False})
                    failures.append(answer_word)
                break

        if (idx + 1) % 200 == 0:
            elapsed = time.perf_counter() - start
            print(f"  {idx+1}/{total} ({elapsed:.1f}s)")

    elapsed = time.perf_counter() - start
    solved = total - len(failures)
    solve_rate = solved / total * 100
    avg_guesses = float(np.mean([r["guesses"] for r in results if r["won"]]))

    print(f"\n{'='*50}")
    print(f"RESULTS")
    print(f"{'='*50}")
    print(f"Words tested: {total}")
    print(f"Time: {elapsed:.1f}s ({elapsed/total:.3f}s per word)")
    print(f"\nGuess distribution:")
    for moves in sorted(guess_counts):
        count = guess_counts[moves]
        bar = "#" * int(count / total * 100 / 2)
        print(f"  {moves} guesses: {count:>6} ({count/total*100:.1f}%) {bar}")
    print(f"\nSolved in <=6: {solved}/{total} ({solve_rate:.2f}%)")
    print(f"Failed: {len(failures)}/{total} ({len(failures)/total*100:.2f}%)")
    if failures:
        print(f"\nFailures: {failures}")

    return {
        "solve_rate": solve_rate,
        "avg_guesses": avg_guesses,
        "guess_distribution": dict(guess_counts),
        "failures": failures,
        "total": total,
        "solved": solved,
        "time_seconds": elapsed,
    }


def head_to_head(
    network: AlphaWordleNet,
    utils: WordleUtils,
    env: WordleEnvironment,
    device: torch.device,
    config: AlphaWordleConfig,
    num_games: int = 1000,
) -> dict:
    """Compare AlphaWordle against the existing min-max solver.

    Both play the same answer words. Reports win rates and average guesses.
    """
    # Import the existing solver
    from wordle_solver import create_session, genScore

    network.eval()
    alpha_wins = 0
    solver_wins = 0
    alpha_guesses: list[int] = []
    solver_guesses: list[int] = []

    test_indices = np.random.choice(
        utils.answer_indices, size=num_games, replace=False,
    )

    for idx, answer_idx in enumerate(test_indices):
        answer_word = utils.idx_to_word(answer_idx)

        # AlphaWordle
        game = WordleGame(env, answer_idx)
        belief = utils.answer_indices.copy()
        guessed = set()
        alpha_won = False
        for turn in range(config.max_guesses):
            policy, _root = mcts_search(
                root_state=game.state,
                env=env,
                network=network,
                device=device,
                config=config,
                belief=belief,
                vocab_size=utils.vocab_size,
                temperature=0.0,
                exclude_actions=guessed,
            )
            guess_idx = int(policy.argmax())
            guessed.add(guess_idx)
            _ns, fb_code, done, won = game.step(guess_idx)
            guess_patterns = utils.pattern_codes[guess_idx]
            belief = belief[guess_patterns[belief] == fb_code]
            if done:
                if won:
                    alpha_wins += 1
                    alpha_guesses.append(turn + 1)
                else:
                    alpha_guesses.append(99)
                alpha_won = won
                break

        # Existing solver
        session = create_session()
        session_guess = ""
        solver_won = False
        for turn in range(config.max_guesses):
            if turn == 0:
                session_guess = session.genHintOptimal()
            else:
                session.genHintOptimal()
                session_guess = session.hint if isinstance(session.hint, str) else session.hint[0]

            score = genScore(session_guess, answer_word)
            session.getGuess(session_guess)
            session.scores.append(score)
            session.updateChoices(session_guess, score)
            if score == "22222":
                solver_wins += 1
                solver_guesses.append(turn + 1)
                solver_won = True
                break

        if not solver_won:
            solver_guesses.append(99)

        if (idx + 1) % 200 == 0:
            print(f"  {idx+1}/{num_games}")

    print(f"\n{'='*50}")
    print(f"HEAD-TO-HEAD RESULTS ({num_games} games)")
    print(f"{'='*50}")
    print(f"AlphaWordle: {alpha_wins}/{num_games} ({alpha_wins/num_games*100:.2f}%)")
    print(f"  Avg guesses: {np.mean(alpha_guesses):.2f}")
    print(f"Existing solver: {solver_wins}/{num_games} ({solver_wins/num_games*100:.2f}%)")
    print(f"  Avg guesses: {np.mean(solver_guesses):.2f}")

    return {
        "alpha_wins": alpha_wins,
        "solver_wins": solver_wins,
        "alpha_avg_guesses": float(np.mean(alpha_guesses)),
        "solver_avg_guesses": float(np.mean(solver_guesses)),
        "alpha_guess_list": alpha_guesses,
        "solver_guess_list": solver_guesses,
    }
