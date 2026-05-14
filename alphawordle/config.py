from dataclasses import dataclass, field
from typing import Literal


@dataclass
class AlphaWordleConfig:
    """All hyperparameters for the AlphaWordle system."""

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    max_guesses: int = 6
    word_length: int = 5
    use_answer_words_only: bool = False  # False = all 13k+ words

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------
    # Constraint tensor: (5, 26, 5) — 5 positions × 26 letters × 5 channels
    # channels: green, not_at, present, absent, turn_norm
    num_positions: int = 5
    num_letters: int = 26
    state_channels: int = 5

    # ------------------------------------------------------------------
    # Neural network architecture
    # ------------------------------------------------------------------
    torso_hidden: list[int] = field(default_factory=lambda: [1024, 1024, 512])
    dropout: float = 0.2
    policy_embed_dim: int = 128
    value_hidden: int = 256

    # ------------------------------------------------------------------
    # MCTS
    # ------------------------------------------------------------------
    num_simulations: int = 200
    eval_simulations: int = 150  # Used during evaluation (faster)
    quick_eval_simulations: int = 50  # Used for quick progress checks
    c_puct: float = 1.0
    dirichlet_alpha: float = 0.03
    dirichlet_weight: float = 0.50
    progressive_widening_min: int = 100
    progressive_widening_max: int = 500
    progressive_widening_factor: float = 2.0  # k = min(max, max(min, N * factor))
    batch_size_mcts: int = 64  # leaf evaluations per batch
    discount_gamma: float = 0.95  # for MCTS backup

    # ------------------------------------------------------------------
    # Temperature schedule (self-play)
    # ------------------------------------------------------------------
    temperature_high: float = 1.0
    temperature_low: float = 0.1
    temperature_cutoff: int = 2  # moves 1-2 use high temp

    # ------------------------------------------------------------------
    # Self-play
    # ------------------------------------------------------------------
    games_per_iteration: int = 500
    max_queue_size: int = 2000

    # ------------------------------------------------------------------
    # Replay buffer
    # ------------------------------------------------------------------
    replay_buffer_capacity: int = 50_000  # number of (state, policy, outcome) tuples
    replay_policy_topk: int = 50  # store only top-K policy entries
    store_dtype: Literal["float16", "float32"] = "float16"

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    batch_size: int = 256
    epochs_per_iteration: int = 10
    learning_rate: float = 0.001
    learning_rate_min: float = 0.0001
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    optimizer_betas: tuple[float, float] = (0.9, 0.999)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    eval_games: int = 200
    accept_win_rate: float = 0.55
    full_eval_interval: int = 20  # iterations between full benchmarks

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    matrix_dir: str = "."  # directory with pattern_matrix*.npz
    checkpoint_dir: str = "alphawordle_checkpoints"
    checkpoint_interval: int = 5
