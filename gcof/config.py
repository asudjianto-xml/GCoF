"""GCoF configuration: hyperparameters, paths, constants."""

import os
from dataclasses import dataclass, field
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = os.environ.get(
    "GCOF_MODEL_PATH",
    str(_PROJECT_ROOT / "models"
        / "models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B"
        / "snapshots" / "916b56a44061fd5cd7d6a8fb632557ed4f724f60"),
)
RESULTS_DIR = _PROJECT_ROOT / "results"

# ── Model architecture constants ───────────────────────────────────────────
NUM_LAYERS = 28          # decoder layers (0..27)
NUM_CAPTURE_LAYERS = 29  # embedding + 28 decoder layers
HIDDEN_SIZE = 3584
VOCAB_SIZE = 152064

# ── Special token IDs ──────────────────────────────────────────────────────
BOS_TOKEN_ID = 151643
EOS_TOKEN_ID = 151643


@dataclass
class GenerationConfig:
    """Controls autoregressive generation."""
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 2048
    seed: int | None = 42


@dataclass
class CommitmentConfig:
    """Controls commitment detection thresholds."""
    tau: float = 2.0       # margin threshold
    K: int = 5             # consecutive steps required
    logit_chunk_size: int = 10  # steps processed per chunk for memory


@dataclass
class SemanticConfig:
    """Controls PCA-based semantic analysis."""
    n_components: int = 10  # PCA dimensions per subspace


@dataclass
class GCOFConfig:
    """Top-level configuration aggregating all sub-configs."""
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    commitment: CommitmentConfig = field(default_factory=CommitmentConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    # GCoF score weights
    w_commit: float = 0.4
    w_cue: float = 0.3
    w_smooth: float = 0.3
