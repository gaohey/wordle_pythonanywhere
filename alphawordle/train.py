"""Training loop for AlphaWordle: self-play, replay buffer, network training."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import AlphaWordleConfig
from .network import AlphaWordleNet, compute_loss
from .env import WordleEnvironment
from .mcts import mcts_search
from .self_play import SelfPlayWorker, TrainingExample
from .replay_buffer import ReplayBuffer
from .utils import WordleUtils


def _reinforce_loss(
    policy_logits: torch.Tensor,
    value: torch.Tensor,
    target_policy: torch.Tensor,
    target_value: torch.Tensor,
) -> torch.Tensor:
    """REINFORCE-style loss with advantage weighting.

    Policy loss: -grad(log π(a|s)) * advantage — encourages actions that
    were part of winning trajectories, discourages losing ones.
    Value loss: MSE(value, outcome).
    """
    # Advantage: how much better/worse the outcome was than predicted
    v = value.view(-1)
    adv = target_value - v.detach()  # (B,) — don't backprop through advantage

    # Policy gradient: negative log prob weighted by advantage
    log_probs = torch.log_softmax(policy_logits, dim=-1)
    # target_policy is the action distribution at sampling time
    policy_loss = -(target_policy * log_probs).sum(dim=-1)  # (B,) cross-entropy
    weighted_policy_loss = (policy_loss * adv).mean()

    # Value loss
    value_loss = torch.nn.functional.mse_loss(v, target_value)

    return weighted_policy_loss + value_loss


class Trainer:
    """Orchestrates the full AlphaWordle training pipeline.

    Each iteration:
    1. Generate self-play games using current network + MCTS
    2. Add examples to replay buffer
    3. Train network on sampled batches from replay buffer
    4. Optionally evaluate against previous best network
    5. Save checkpoints
    """

    def __init__(
        self,
        config: AlphaWordleConfig,
        device: torch.device = torch.device("cpu"),
        use_mcts: bool = True,
    ):
        self.config = config
        self.device = device
        self.use_mcts = use_mcts

        self.utils = WordleUtils(matrix_dir=config.matrix_dir)
        self.env = WordleEnvironment(self.utils, max_guesses=config.max_guesses)

        self.network = AlphaWordleNet(config, self.utils.vocab_size).to(device)
        self.best_network = AlphaWordleNet(config, self.utils.vocab_size).to(device)
        self.best_network.load_state_dict(self.network.state_dict())

        self.optimizer = optim.AdamW(
            self.network.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=config.optimizer_betas,
        )
        total_steps = 100_000
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=config.learning_rate_min,
        )

        state_dim = config.num_positions * config.num_letters * config.state_channels
        self.replay_buffer = ReplayBuffer(
            capacity=config.replay_buffer_capacity,
            state_dim=state_dim,
            policy_dim=self.utils.vocab_size,
            topk=config.replay_policy_topk,
        )

        self.self_play = SelfPlayWorker(
            env=self.env,
            network=self.network,
            device=self.device,
            config=self.config,
        )

        self.iteration = 0
        self.loss_history: list[float] = []
        self.win_rate_history: list[float] = []
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_iteration(self) -> dict:
        """Run one training iteration."""
        self.network.eval()

        # --- Self-play: generate games ---
        examples = self.self_play.generate_batch(
            self.config.games_per_iteration, use_mcts=self.use_mcts,
        )

        for ex in examples:
            self.replay_buffer.push(ex.state, ex.policy, ex.outcome)

        # --- Train on replay buffer ---
        self.network.train()
        epoch_losses = []

        for _ in range(self.config.epochs_per_iteration):
            states, target_policies, target_values = self.replay_buffer.sample(
                self.config.batch_size, self.device,
            )

            policy_logits, values = self.network(states)

            if self.use_mcts:
                loss = compute_loss(
                    policy_logits, values,
                    target_policies, target_values,
                )
            else:
                loss = _reinforce_loss(
                    policy_logits, values,
                    target_policies, target_values,
                )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.network.parameters(), self.config.gradient_clip,
            )
            self.optimizer.step()
            self.scheduler.step()

            epoch_losses.append(loss.item())

        avg_loss = float(np.mean(epoch_losses))
        self.loss_history.append(avg_loss)

        # --- Evaluation ---
        self.network.eval()
        win_rate = self._quick_eval(n_games=50)
        self.win_rate_history.append(win_rate)

        if win_rate > 0.35 and self.iteration > 5:
            best_win_rate = self._compare_networks(n_games=self.config.eval_games)
            if best_win_rate > self.config.accept_win_rate:
                self.best_network.load_state_dict(self.network.state_dict())

        self.iteration += 1

        return {
            "iteration": self.iteration,
            "loss": avg_loss,
            "win_rate": win_rate,
            "replay_size": len(self.replay_buffer),
            "games_generated": len(examples),
            "lr": self.scheduler.get_last_lr()[0],
        }

    def _quick_eval(self, n_games: int = 50) -> float:
        """Evaluate the current network by playing n_games with MCTS."""
        import copy
        eval_config = copy.copy(self.config)
        eval_config.num_simulations = self.config.quick_eval_simulations
        wins = 0
        for _ in range(n_games):
            answer_idx = int(np.random.choice(self.utils.answer_indices))
            from .env import WordleGame
            game = WordleGame(self.env, answer_idx)
            belief = self.utils.answer_indices.copy()
            guessed = set()

            for turn in range(self.config.max_guesses):
                state = game.state
                policy, _root = mcts_search(
                    root_state=state,
                    env=self.env,
                    network=self.network,
                    device=self.device,
                    config=eval_config,
                    belief=belief,
                    vocab_size=self.utils.vocab_size,
                    temperature=0.0,
                    exclude_actions=guessed,
                )

                guess_idx = int(policy.argmax())
                guessed.add(guess_idx)
                _, fb_code, done, won = game.step(guess_idx)

                guess_patterns = self.utils.pattern_codes[guess_idx]
                belief = belief[guess_patterns[belief] == fb_code]

                if done:
                    if won:
                        wins += 1
                    break
        return wins / n_games

    def _compare_networks(self, n_games: int = 200) -> float:
        """Compare current network vs best network. Returns win rate of current."""
        import copy
        eval_config = copy.copy(self.config)
        eval_config.num_simulations = self.config.eval_simulations
        current_wins = 0
        for _ in range(n_games):
            answer_idx = int(np.random.choice(self.utils.answer_indices))
            current_guesses = self._play_game(
                answer_idx, self.network, eval_config,
            )
            best_guesses = self._play_game(
                answer_idx, self.best_network, eval_config,
            )
            if current_guesses <= best_guesses:
                current_wins += 1
        return current_wins / n_games

    def _play_game(
        self, answer_idx: int, network: AlphaWordleNet, eval_config, temperature: float = 0.0,
    ) -> int:
        """Play a game with the given network. Returns number of guesses (or 99 if loss)."""
        from .env import WordleGame
        network.eval()
        game = WordleGame(self.env, answer_idx)
        belief = self.utils.answer_indices.copy()
        guessed = set()

        for turn in range(self.config.max_guesses):
            state = game.state
            policy, _root = mcts_search(
                root_state=state,
                env=self.env,
                network=network,
                device=self.device,
                config=eval_config,
                belief=belief,
                vocab_size=self.utils.vocab_size,
                temperature=temperature,
                exclude_actions=guessed,
            )
            guess_idx = int(policy.argmax())
            guessed.add(guess_idx)
            _, fb_code, done, won = game.step(guess_idx)
            guess_patterns = self.utils.pattern_codes[guess_idx]
            belief = belief[guess_patterns[belief] == fb_code]
            if done:
                return turn + 1 if won else 99
        return 99

    def save_checkpoint(self) -> str:
        """Save a checkpoint of the current network and training state."""
        path = self.checkpoint_dir / f"checkpoint_{self.iteration:04d}.pt"
        torch.save({
            "iteration": self.iteration,
            "network_state_dict": self.network.state_dict(),
            "best_network_state_dict": self.best_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss_history": self.loss_history,
            "win_rate_history": self.win_rate_history,
            "config": self.config,
        }, path)
        return str(path)

    def load_checkpoint(self, path: str) -> None:
        """Load a checkpoint."""
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(data["network_state_dict"])
        self.best_network.load_state_dict(data["best_network_state_dict"])
        self.optimizer.load_state_dict(data["optimizer_state_dict"])
        self.scheduler.load_state_dict(data["scheduler_state_dict"])
        self.iteration = data["iteration"]
        self.loss_history = data["loss_history"]
        self.win_rate_history = data["win_rate_history"]

    def train(
        self,
        num_iterations: int,
        start_iteration: int = 0,
        eval_interval: int | None = None,
    ) -> None:
        """Run training for num_iterations starting from start_iteration.

        Args:
            num_iterations: How many iterations to run.
            start_iteration: Starting iteration number (for resuming).
            eval_interval: How often to save checkpoints (defaults to config value).
        """
        eval_interval = eval_interval or self.config.checkpoint_interval

        for i in range(num_iterations):
            stats = self.train_iteration()
            print(
                f"Iter {stats['iteration']:4d} | "
                f"loss: {stats['loss']:.4f} | "
                f"win_rate: {stats['win_rate']:.3f} | "
                f"replay: {stats['replay_size']} | "
                f"lr: {stats['lr']:.6f}"
            )

            if (i + 1) % eval_interval == 0:
                self.save_checkpoint()
