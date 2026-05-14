"""Self-play game generation for AlphaWordle training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import torch

from .config import AlphaWordleConfig
from .network import AlphaWordleNet
from .mcts import mcts_search
from .env import WordleEnvironment, WordleGame


@dataclass
class TrainingExample:
    """A single training example from a self-play game."""
    state: np.ndarray      # (5, 26, 5) constraint tensor at turn t
    policy: np.ndarray     # (V,) MCTS visit distribution
    outcome: float         # +1.0 if game was won, -1.0 if lost


class SelfPlayWorker:
    """Generates self-play games for training.

    Each game:
    1. Picks a random answer word
    2. At each turn, runs MCTS to get the improved policy
    3. Samples a guess from the MCTS policy (with temperature for exploration)
    4. Records (state, MCTS_policy, final_outcome) for training
    5. Plays until win or 6 guesses
    """

    def __init__(
        self,
        env: WordleEnvironment,
        network: AlphaWordleNet,
        device: torch.device,
        config: AlphaWordleConfig,
    ):
        self.env = env
        self.network = network
        self.device = device
        self.config = config

    def generate_game(self, use_mcts: bool = True) -> list[TrainingExample]:
        """Play one self-play game. Returns training examples for each turn.

        Args:
            use_mcts: If True, use MCTS to improve the policy. If False, use
                      the raw network policy (pure REINFORCE / policy gradient).
        """
        answer_idx = int(np.random.choice(self.env.utils.answer_indices))
        game = WordleGame(self.env, answer_idx)

        examples: list[TrainingExample] = []
        belief = self.env.utils.answer_indices.copy()
        guessed_indices: set[int] = set()

        for turn in range(self.config.max_guesses):
            state = game.state

            if len(belief) == 1:
                guess_idx = int(belief[0])
                policy = np.zeros(self.env.utils.vocab_size, dtype=np.float32)
                policy[guess_idx] = 1.0
            else:
                tau = (
                    self.config.temperature_high
                    if turn < self.config.temperature_cutoff
                    else self.config.temperature_low
                )

                if use_mcts:
                    policy, _root = mcts_search(
                        root_state=state,
                        env=self.env,
                        network=self.network,
                        device=self.device,
                        config=self.config,
                        belief=belief,
                        vocab_size=self.env.utils.vocab_size,
                        temperature=tau,
                        exclude_actions=guessed_indices,
                    )
                else:
                    # Pure policy gradient: sample from network policy directly
                    import torch
                    state_t = torch.from_numpy(state).float().to(self.device).unsqueeze(0)
                    with torch.no_grad():
                        logits, _value = self.network(state_t)
                    logits = logits.cpu().numpy().flatten()
                    # Zero out excluded actions
                    for g in guessed_indices:
                        logits[g] = -1e10
                    # Softmax with temperature
                    logits = logits / max(tau, 0.01)
                    logits = logits - logits.max()
                    probs = np.exp(logits)
                    probs = probs / probs.sum()
                    policy = probs.astype(np.float32)

                guess_idx = int(np.random.choice(len(policy), p=policy))

            guessed_indices.add(guess_idx)
            _next_state, fb_code, done, won = game.step(guess_idx)

            guess_patterns = self.env.utils.pattern_codes[guess_idx]
            belief = belief[guess_patterns[belief] == fb_code]

            examples.append(TrainingExample(
                state=state.copy(),
                policy=policy.astype(np.float32),
                outcome=0.0,
            ))

            if done:
                break

        outcome = 1.0 if game.won else -1.0
        for ex in examples:
            ex.outcome = outcome

        return examples

    def generate_batch(self, n_games: int, use_mcts: bool = True) -> list[TrainingExample]:
        """Generate multiple games sequentially."""
        all_examples: list[TrainingExample] = []
        for _ in range(n_games):
            examples = self.generate_game(use_mcts=use_mcts)
            all_examples.extend(examples)
        return all_examples
