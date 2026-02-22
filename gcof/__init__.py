"""GCoF: Geometric Chain-of-Fit Detection framework."""

from .config import (
    GCOFConfig,
    GenerationConfig,
    CommitmentConfig,
    SemanticConfig,
    MODEL_PATH,
    NUM_LAYERS,
    HIDDEN_SIZE,
    RESULTS_DIR,
)
from .model_loader import load_model_and_tokenizer, prepare_prompt
from .generation import generate_with_trace, GenerationTrace
from .trajectory import compute_trajectory
from .commitment import compute_commitment
from .gcof_score import compute_gcof_score

__all__ = [
    "GCOFConfig",
    "GenerationConfig",
    "CommitmentConfig",
    "SemanticConfig",
    "MODEL_PATH",
    "NUM_LAYERS",
    "HIDDEN_SIZE",
    "RESULTS_DIR",
    "load_model_and_tokenizer",
    "prepare_prompt",
    "generate_with_trace",
    "GenerationTrace",
    "compute_trajectory",
    "compute_commitment",
    "compute_gcof_score",
]
