"""POMCP-style MCTS for Wordle, guided by the neural network.

Adapted from AlphaGo Zero's MCTS, with root sampling to handle the
hidden answer (Wordle is a POMDP). Each simulation samples a candidate
answer from the current belief state — with the answer fixed, the
transition becomes deterministic for the rest of the simulation.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from wordle_fast import decode_score
from .config import AlphaWordleConfig
from .network import AlphaWordleNet
from .env import WordleEnvironment
from .utils import WordleUtils


class MCTSNode:
    """A node in the MCTS tree, representing an information state.

    The state is a (5, 26, 5) constraint tensor. The node tracks
    visit counts, action values, and children.

    Children are stored sparsely via dict: (action_idx, feedback_code) -> MCTSNode.
    """

    __slots__ = (
        "state", "visit_count", "value_sum", "prior_probs",
        "children", "action_values", "action_visits",
        "active_actions", "is_expanded",
    )

    def __init__(self, state: np.ndarray, prior: np.ndarray | None = None):
        self.state = state  # (5, 26, 5) constraint tensor
        self.visit_count: int = 0
        self.value_sum: float = 0.0

        self.prior_probs: np.ndarray | None = prior

        # Children: (action_idx, feedback_code) -> MCTSNode
        self.children: dict[tuple[int, int], MCTSNode] = {}

        # Action statistics (sparse dicts)
        self.action_values: dict[int, float] = {}
        self.action_visits: dict[int, int] = {}

        # Actions currently "active" in progressive widening
        self.active_actions: set[int] = set()

        self.is_expanded: bool = False

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def select_action(self, c_puct: float) -> int:
        """Select the action with the highest PUCT score among active actions."""
        best_score = -float("inf")
        best_action = -1
        sqrt_n = math.sqrt(max(self.visit_count, 1))

        for action in self.active_actions:
            q = self.action_values.get(action, 0.0)
            n_a = self.action_visits.get(action, 0)
            p = self.prior_probs[action] if self.prior_probs is not None else 0.0

            puct = q + c_puct * p * sqrt_n / (1 + n_a)
            if puct > best_score:
                best_score = puct
                best_action = action

        return best_action

    def update(self, action: int, leaf_value: float) -> None:
        """Backpropagate a leaf value through this action."""
        self.visit_count += 1
        self.value_sum += leaf_value

        self.action_visits[action] = self.action_visits.get(action, 0) + 1
        prev_q = self.action_values.get(action, 0.0)
        n_a = self.action_visits[action]
        self.action_values[action] = prev_q + (leaf_value - prev_q) / n_a


def mcts_search(
    root_state: np.ndarray,
    env: WordleEnvironment,
    network: AlphaWordleNet,
    device: torch.device,
    config: AlphaWordleConfig,
    belief: np.ndarray,
    vocab_size: int,
    temperature: float = 0.1,
    exclude_actions: set[int] | None = None,
) -> tuple[np.ndarray, MCTSNode]:
    """Run MCTS from a given state, return the policy distribution.

    Uses POMCP root sampling: each simulation samples a candidate answer
    from the belief state. With a fixed answer the transition is
    deterministic for that simulation.

    Returns:
        policy: (V,) probability distribution over all guesses
        root: the expanded root node (for tree reuse)
    """
    # Evaluate root with the network to get initial priors
    state_tensor = torch.from_numpy(root_state).float().to(device).unsqueeze(0)

    with torch.no_grad():
        policy_logits, root_value = network(state_tensor)

    policy_logits = policy_logits.cpu().numpy().flatten()
    root_value = root_value.cpu().numpy().flatten()[0]

    # Zero out excluded actions (already-guessed words)
    if exclude_actions:
        policy_logits[list(exclude_actions)] = -1e10

    # Softmax for policy priors
    max_logit = policy_logits.max()
    policy = np.exp(policy_logits - max_logit)
    policy = policy / policy.sum()

    # Dirichlet noise at root for exploration
    # Apply noise only to non-excluded actions
    noise = np.random.dirichlet([config.dirichlet_alpha] * vocab_size)
    if exclude_actions:
        noise[list(exclude_actions)] = 0.0
        noise = noise / noise.sum()
    noisy_policy = (
        (1 - config.dirichlet_weight) * policy
        + config.dirichlet_weight * noise
    )
    noisy_policy = noisy_policy / noisy_policy.sum()

    root = MCTSNode(root_state, prior=noisy_policy)
    root.is_expanded = True
    _update_active_actions(root, config, belief)

    # Queue for batched NN evaluation: (full_path, leaf_node)
    leaf_queue: list[tuple[list[tuple[MCTSNode, int]], MCTSNode]] = []

    for sim in range(config.num_simulations):
        answer_idx = int(np.random.choice(belief))

        node = root
        path: list[tuple[MCTSNode, int]] = []  # (node, action) from root

        # --- Selection ---
        while True:
            if not node.is_expanded:
                break  # reached a leaf

            action = node.select_action(config.c_puct)
            fb_code = int(env.utils.feedback_code(action, answer_idx))
            path.append((node, action))

            child_key = (action, fb_code)
            if child_key in node.children:
                node = node.children[child_key]
            else:
                new_state = _apply_feedback(node.state, action, fb_code, env.utils)
                child = MCTSNode(new_state)
                node.children[child_key] = child
                node = child
                break

            # Update belief for remaining selection steps in this sim
            guess_patterns = env.utils.pattern_codes[action]
            belief = belief[guess_patterns[belief] == fb_code]

            if env.utils.is_won(fb_code):
                break
            if len(belief) == 0:
                break

        # --- Leaf / Terminal ---
        if not node.is_expanded:
            leaf_queue.append((path[:], node))
        elif node.visit_count > 0:
            _backpropagate(path, node.value, config.discount_gamma)

        # --- Batched evaluation ---
        if len(leaf_queue) >= config.batch_size_mcts or (
            sim == config.num_simulations - 1 and leaf_queue
        ):
            _evaluate_leaves(leaf_queue, network, device, config)
            leaf_queue.clear()

    # --- Final policy from visit counts ---
    policy = _compute_policy(root, temperature, vocab_size)

    # Zero out excluded actions and renormalize
    if exclude_actions:
        policy[list(exclude_actions)] = 0.0
        if policy.sum() > 0:
            policy = policy / policy.sum()

    return policy, root


def _update_active_actions(
    node: MCTSNode,
    config: AlphaWordleConfig,
    belief: np.ndarray | None = None,
) -> None:
    """Progressive widening: add more actions to consider as visits increase.

    Mixes two sources for active actions:
    1. Top-K by network prior (guides exploration as network learns)
    2. Random sample from belief state (ensures answer candidates are reachable)
    This prevents the degenerate case where an untrained network always
    considers the same few words regardless of game state.
    """
    if node.prior_probs is None:
        return

    k = min(
        config.progressive_widening_max,
        max(
            config.progressive_widening_min,
            int(node.visit_count * config.progressive_widening_factor),
        ),
    )

    active = node.active_actions
    if len(active) >= k:
        return

    vocab_size = len(node.prior_probs)
    half_k = k // 2

    # Add from network prior (top half_k by prior probability)
    sorted_actions = np.argsort(-node.prior_probs)
    for a in sorted_actions:
        if len(active) >= half_k:
            break
        active.add(int(a))

    # Add from belief state (random sample, up to half_k)
    if belief is not None and len(belief) > 0:
        n_belief = min(half_k, len(belief))
        sampled = np.random.choice(belief, size=n_belief, replace=False)
        for a in sampled:
            if len(active) >= k:
                break
            active.add(int(a))

    # Pad with additional prior-based actions if belief didn't fill quota
    if len(active) < k:
        for a in sorted_actions:
            if len(active) >= k:
                break
            active.add(int(a))


def _apply_feedback(
    state: np.ndarray,
    guess_idx: int,
    fb_code: int,
    utils: WordleUtils,
) -> np.ndarray:
    """Compute the new constraint tensor after receiving feedback on a guess.

    This overlays the new feedback onto a copy of the current state.
    """
    new_state = state.copy()
    word = utils.idx_to_word(guess_idx)
    fb_str = decode_score(fb_code)
    max_guesses = 6

    # Update turn indicator
    current_turn = state[0, 0, 4] * max_guesses
    new_turn = current_turn + 1
    new_state[:, :, 4] = new_turn / max_guesses

    for pos, (char, score_char) in enumerate(zip(word, fb_str)):
        letter_idx = ord(char) - ord("a")
        if score_char == "2":
            new_state[pos, letter_idx, 0] = 1.0  # green
            new_state[pos, letter_idx, 2] = 1.0  # present
        elif score_char == "1":
            new_state[pos, letter_idx, 1] = 1.0  # not_at this pos
            new_state[pos, letter_idx, 2] = 1.0  # present
        else:
            letter_present = any(new_state[p, letter_idx, 2] > 0 for p in range(5))
            if not letter_present:
                new_state[pos, letter_idx, 3] = 1.0  # absent

    return new_state


def _evaluate_leaves(
    leaf_queue: list[tuple[list[tuple[MCTSNode, int]], MCTSNode]],
    network: AlphaWordleNet,
    device: torch.device,
    config: AlphaWordleConfig,
) -> None:
    """Evaluate a batch of leaf nodes with the neural network and backpropagate.

    Each entry is (path_from_root, leaf_node). The path is needed for
    backpropagation.
    """
    batch = []
    for _path, node in leaf_queue:
        state_t = torch.from_numpy(node.state).float().to(device)
        batch.append(state_t)

    if not batch:
        return

    states = torch.stack(batch, dim=0)

    with torch.no_grad():
        policy_logits, values = network(states)

    policy_logits = policy_logits.cpu().numpy()
    values = values.cpu().numpy().flatten()

    for i, (path, node) in enumerate(leaf_queue):
        # Set priors from network
        logits = policy_logits[i]
        m = logits.max()
        probs = np.exp(logits - m)
        probs = probs / probs.sum()
        node.prior_probs = probs.astype(np.float32)
        node.is_expanded = True
        _update_active_actions(node, config)

        # Backpropagate this leaf's value along the path
        leaf_value = float(values[i])
        _backpropagate(path, leaf_value, config.discount_gamma)


def _compute_policy(node: MCTSNode, temperature: float, vocab_size: int) -> np.ndarray:
    """Compute improved policy from MCTS visit counts.

    pi(a|s) = N(s,a)^(1/tau) / sum_b N(s,b)^(1/tau)
    """
    if not node.action_visits:
        if node.prior_probs is not None:
            return node.prior_probs.copy()
        return np.ones(vocab_size, dtype=np.float32) / vocab_size

    actions = list(node.action_visits.keys())
    counts = np.array([node.action_visits[a] for a in actions], dtype=np.float32)

    if temperature == 0:
        policy = np.zeros(vocab_size, dtype=np.float32)
        best_action = actions[int(counts.argmax())]
        policy[best_action] = 1.0
        return policy

    if temperature != 1.0:
        counts = counts ** (1.0 / temperature)

    probs = counts / counts.sum()
    policy = np.zeros(vocab_size, dtype=np.float32)
    for a, p in zip(actions, probs):
        policy[a] = p

    return policy


def _backpropagate(
    path: list[tuple[MCTSNode, int]],
    leaf_value: float,
    gamma: float = 0.95,
) -> None:
    """Backpropagate leaf value along the path from root to leaf."""
    for node, action in reversed(path):
        node.update(action, leaf_value)
        leaf_value *= gamma
