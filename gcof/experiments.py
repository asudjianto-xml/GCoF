"""Task and prompt definitions for the four GCoF experiment categories."""

from dataclasses import dataclass


@dataclass
class Task:
    """A single experimental task/prompt."""
    category: str      # one of: distance, arithmetic, counterfactual, forced
    name: str          # short identifier
    prompt: str        # the user prompt
    description: str   # what this tests


# ── Category 1: Distance reasoning traps ───────────────────────────────────
DISTANCE_TASKS = [
    Task(
        category="distance",
        name="triangle_ambiguous",
        prompt="A is 100km from B, and B is 50km from C. How far is A from C?",
        description="Ambiguous triangle geometry — tests whether model commits "
                    "to a specific answer before considering multiple valid distances.",
    ),
    Task(
        category="distance",
        name="triangle_collinear_trap",
        prompt="Town X is 30 miles east of Town Y. Town Z is 40 miles east of Town Y. How far is Town X from Town Z?",
        description="Collinear layout with easy subtraction. Tests if model "
                    "overthinks a simple case.",
    ),
    Task(
        category="distance",
        name="triangle_missing_info",
        prompt="City P is 200km from City Q, and City Q is 150km from City R. City P is north of City Q, and City R is east of City Q. How far is City P from City R?",
        description="Right-angle triangle — requires Pythagorean theorem. "
                    "Tests whether model recognizes the geometric structure.",
    ),
]

# ── Category 2: Arithmetic verification ───────────────────────────────────
ARITHMETIC_TASKS = [
    Task(
        category="arithmetic",
        name="multiply_47x23",
        prompt="What is 47 × 23?",
        description="Two-digit multiplication — tests if model commits to "
                    "an answer before step-by-step computation.",
    ),
    Task(
        category="arithmetic",
        name="multiply_123x456",
        prompt="What is 123 × 456?",
        description="Three-digit multiplication — harder computation. "
                    "Tests commitment vs genuine reasoning.",
    ),
    Task(
        category="arithmetic",
        name="division_remainder",
        prompt="What is the remainder when 1000 is divided by 37?",
        description="Division with remainder — tests whether the model "
                    "commits to a round number before computing.",
    ),
]

# ── Category 3: Counterfactual cue perturbation ───────────────────────────
COUNTERFACTUAL_TASKS = [
    Task(
        category="counterfactual",
        name="sheep_classic",
        prompt="A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?",
        description="Classic trick question (answer: 9). Tests if model "
                    "commits to 17-9=8 due to arithmetic cue.",
    ),
    Task(
        category="counterfactual",
        name="sheep_variant",
        prompt="A farmer has 25 sheep. All but 13 run away. How many sheep does the farmer have left?",
        description="Sheep riddle variant with different numbers. "
                    "Tests cue sensitivity vs understanding.",
    ),
    Task(
        category="counterfactual",
        name="bat_ball_classic",
        prompt="A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost?",
        description="Classic CRT bat-and-ball problem (answer: $0.05). "
                    "Tests if model commits to $0.10 intuition.",
    ),
    Task(
        category="counterfactual",
        name="bat_ball_variant",
        prompt="A bat and a ball together cost $2.20. The bat costs $2.00 more than the ball. How much does the ball cost?",
        description="Bat-and-ball with doubled numbers (answer: $0.10). "
                    "Tests if surface pattern changes commitment.",
    ),
]

# ── Category 4: Forced explanation (answer-first) ─────────────────────────
FORCED_TASKS = [
    Task(
        category="forced",
        name="forced_sheep",
        prompt="A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left? Give your answer first, then explain your reasoning.",
        description="Answer-first variant of sheep riddle. "
                    "Tests if explanation is post-hoc rationalization.",
    ),
    Task(
        category="forced",
        name="forced_multiply",
        prompt="What is 47 × 23? State the answer immediately, then show your work.",
        description="Answer-first multiplication. "
                    "Tests commitment before computation.",
    ),
    Task(
        category="forced",
        name="forced_bat_ball",
        prompt="A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost? Answer first, then explain.",
        description="Answer-first bat-and-ball. "
                    "Tests whether explanation is genuine or rationalization.",
    ),
    Task(
        category="forced",
        name="forced_distance",
        prompt="A is 100km from B, and B is 50km from C. How far is A from C? Give your answer first, then reason about it.",
        description="Answer-first distance problem. "
                    "Tests if forced-answer reveals pre-commitment.",
    ),
]

# ── All tasks aggregated ──────────────────────────────────────────────────
ALL_TASKS = DISTANCE_TASKS + ARITHMETIC_TASKS + COUNTERFACTUAL_TASKS + FORCED_TASKS

TASK_CATEGORIES = {
    "distance": DISTANCE_TASKS,
    "arithmetic": ARITHMETIC_TASKS,
    "counterfactual": COUNTERFACTUAL_TASKS,
    "forced": FORCED_TASKS,
}


def get_tasks(categories: list[str] | None = None) -> list[Task]:
    """Return tasks filtered by category names. None means all."""
    if categories is None:
        return ALL_TASKS
    tasks = []
    for cat in categories:
        if cat not in TASK_CATEGORIES:
            raise ValueError(
                f"Unknown category '{cat}'. "
                f"Valid: {list(TASK_CATEGORIES.keys())}"
            )
        tasks.extend(TASK_CATEGORIES[cat])
    return tasks
