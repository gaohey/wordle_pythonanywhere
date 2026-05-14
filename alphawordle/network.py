"""AlphaWordle neural network: shared torso + policy head + value head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AlphaWordleConfig


class AlphaWordleNet(nn.Module):
    """Policy-value network for AlphaWordle.

    Architecture (AlphaGo Zero-style):
      Input: (batch, 5, 26, 5) constraint tensor
       → flattened to (batch, 650)
       → shared torso (3 FC layers)
       → policy head: embedding-based logits over vocabulary
       → value head: scalar win probability

    The policy head uses a learned word embedding matrix E of shape
    (vocab_size, embed_dim). Logits = p @ E.T where p is the policy
    representation vector. This avoids a massive (512 × 13033) FC layer
    and provides a semantic word space.
    """

    def __init__(self, config: AlphaWordleConfig, vocab_size: int):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size

        input_dim = config.num_positions * config.num_letters * config.state_channels  # 650

        # ---- Shared torso ----
        layers = []
        in_dim = input_dim
        for h in config.torso_hidden:
            layers.extend([
                nn.Linear(in_dim, h),
                nn.ReLU(inplace=True),
                nn.Dropout(config.dropout),
            ])
            in_dim = h
        self.torso = nn.Sequential(*layers)

        # ---- Policy head (embedding-based) ----
        self.policy_proj = nn.Sequential(
            nn.Linear(config.torso_hidden[-1], config.policy_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(config.policy_embed_dim, config.policy_embed_dim),
        )
        self.word_embeddings = nn.Embedding(
            vocab_size, config.policy_embed_dim,
        )

        # ---- Value head ----
        self.value_head = nn.Sequential(
            nn.Linear(config.torso_hidden[-1], config.value_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(config.value_hidden, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform init for linear layers, normal for embeddings."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            states: (batch, 5, 26, 5) constraint tensor

        Returns:
            policy_logits: (batch, vocab_size) unnormalized logits
            value: (batch, 1) win probability in [-1, 1]
        """
        batch_size = states.shape[0]

        # Flatten: (B, 5, 26, 5) → (B, 650)
        x = states.view(batch_size, -1)

        # Shared torso
        h = self.torso(x)  # (B, torso_hidden[-1])

        # Policy head: project to embed space, then dot with word embeddings
        p = self.policy_proj(h)  # (B, embed_dim)
        word_emb = self.word_embeddings.weight  # (V, embed_dim)
        policy_logits = torch.mm(p, word_emb.t())  # (B, V)

        # Value head
        value = torch.tanh(self.value_head(h))  # (B, 1) in [-1, 1]

        return policy_logits, value


def compute_loss(
    policy_logits: torch.Tensor,
    value: torch.Tensor,
    target_policy: torch.Tensor,
    target_value: torch.Tensor,
    weight_decay: float = 1e-4,
) -> torch.Tensor:
    """Compute combined policy + value loss.

    Args:
        policy_logits: (B, V) from network
        value: (B, 1) from network
        target_policy: (B, V) MCTS visit distribution (target)
        target_value: (B,) or (B, 1) game outcome (+1 win, -1 loss)
        weight_decay: L2 regularization coefficient

    Returns:
        scalar loss: L_policy + L_value + L_reg
    """
    # Policy loss: cross-entropy(π_MCTS || π_NN)
    log_probs = F.log_softmax(policy_logits, dim=-1)
    policy_loss = -(target_policy * log_probs).sum(dim=-1).mean()

    # Value loss: MSE(v_NN, z)
    tv = target_value.view(-1, 1)
    value_loss = F.mse_loss(value, tv)

    return policy_loss + value_loss
