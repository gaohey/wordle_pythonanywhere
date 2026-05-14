"""Sliding-window replay buffer for self-play training data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch


class ReplayBuffer:
    """Stores (state, policy_target, outcome) tuples from self-play.

    The policy target is stored sparsely: only the top-K entries by
    probability mass are kept, to save memory. Older entries are evicted
    when the capacity is reached.
    """

    def __init__(self, capacity: int, state_dim: int, policy_dim: int, topk: int = 50):
        """
        Args:
            capacity: Maximum number of examples to store.
            state_dim: Flattened state dimension (650).
            policy_dim: Vocabulary size (13033).
            topk: Only store the top-K policy indices+probs per example.
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.policy_dim = policy_dim
        self.topk = topk

        self._states = np.zeros((capacity, state_dim), dtype=np.float16)
        self._policy_indices = np.zeros((capacity, topk), dtype=np.int32)
        self._policy_probs = np.zeros((capacity, topk), dtype=np.float16)
        self._outcomes = np.zeros(capacity, dtype=np.float32)
        self._size = 0
        self._ptr = 0  # ring-buffer write pointer

    def push(
        self,
        state: np.ndarray,
        policy: np.ndarray,
        outcome: float,
    ) -> None:
        """Add one (state, policy, outcome) example.

        Args:
            state: (5, 26, 5) constraint tensor
            policy: (V,) MCTS visit probability distribution
            outcome: +1.0 (win) or -1.0 (loss)
        """
        # Flatten state
        state_flat = state.reshape(-1).astype(np.float16)

        # Find top-K policy entries
        if len(policy) > self.topk:
            top_indices = np.argpartition(policy, -self.topk)[-self.topk:]
            top_probs = policy[top_indices]
            # Sort by probability descending
            order = np.argsort(-top_probs)
            top_indices = top_indices[order]
            top_probs = top_probs[order]
        else:
            top_indices = np.arange(len(policy), dtype=np.int32)
            top_probs = policy.astype(np.float16)

        self._states[self._ptr] = state_flat
        self._policy_indices[self._ptr] = top_indices
        self._policy_probs[self._ptr] = top_probs
        self._outcomes[self._ptr] = outcome

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a random batch.

        Returns:
            states: (B, 5, 26, 5) — reconstructed constraint tensor
            policies: (B, V) — full policy distributions (sparse → dense)
            outcomes: (B,) — +1 or -1
        """
        if self._size < batch_size:
            batch_size = self._size

        indices = np.random.randint(0, self._size, size=batch_size)

        # States
        state_batch = torch.tensor(
            self._states[indices], dtype=torch.float32, device=device,
        )
        # Reshape back to (B, 5, 26, 5)
        state_batch = state_batch.view(batch_size, 5, 26, 5)

        # Policies: reconstruct full distribution from sparse storage
        policy_batch = torch.zeros(
            batch_size, self.policy_dim, dtype=torch.float32, device=device,
        )
        for i, idx in enumerate(indices):
            idxs = self._policy_indices[idx]
            probs = self._policy_probs[idx]
            # The stored probs might not sum to 1 (only top-K), so renormalize
            total = probs.sum()
            if total > 0:
                policy_batch[i, idxs] = (
                    torch.tensor(probs, dtype=torch.float32, device=device) / total
                )

        outcomes_batch = torch.tensor(
            self._outcomes[indices], dtype=torch.float32, device=device,
        )

        return state_batch, policy_batch, outcomes_batch

    def __len__(self) -> int:
        return self._size

    def save(self, path: str | Path) -> None:
        """Save the replay buffer to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            states=self._states[:self._size],
            policy_indices=self._policy_indices[:self._size],
            policy_probs=self._policy_probs[:self._size],
            outcomes=self._outcomes[:self._size],
            size=self._size,
            ptr=self._ptr,
        )

    def load(self, path: str | Path) -> None:
        """Load a saved replay buffer."""
        data = np.load(path)
        n = data["size"]
        self._states[:n] = data["states"]
        self._policy_indices[:n] = data["policy_indices"]
        self._policy_probs[:n] = data["policy_probs"]
        self._outcomes[:n] = data["outcomes"]
        self._size = int(n)
        self._ptr = int(n) % self.capacity
