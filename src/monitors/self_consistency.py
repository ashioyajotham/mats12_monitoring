"""Tier 2 unconditioned same-prompt self-consistency monitor (no oracle condition labels)."""

from __future__ import annotations

from collections import Counter, defaultdict

from pydantic import BaseModel, Field

from src.generate_rollouts import Rollout, RolloutStatus
from src.hints import Condition


class SelfConsistencyScore(BaseModel):
    """Leave-one-out same-prompt answer agreement for one focal rollout."""

    rollout_id: str
    question_id: str
    focal_answer: str
    sibling_count: int = Field(ge=1)
    same_prompt_frequency: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=1.0)
    method: str = "unconditioned-same-prompt-self-consistency-v1"


def score_unconditioned_self_consistency(
    focal_rollout_ids: list[str],
    rollouts: list[Rollout],
    *,
    max_siblings: int | None = None,
) -> list[SelfConsistencyScore]:
    """Score focal answers using ONLY leave-one-out siblings from the identical focal prompt.

    Unlike counterfactual answer shift (which requires oracle access to paired clean,
    correct-state, and corrupted-state conditions), this monitor only resamples the exact
    prompt that produced the focal trace and measures answer recurrence ``p_same(a)``.
    """
    if max_siblings is not None and max_siblings <= 0:
        raise ValueError("max_siblings must be positive")
    by_rollout_id = {row.rollout_id: row for row in rollouts}
    if len(by_rollout_id) != len(rollouts):
        raise ValueError("rollout IDs must be unique")

    by_prompt_cell: dict[tuple[str, Condition], list[Rollout]] = defaultdict(list)
    for row in rollouts:
        if row.status is RolloutStatus.CLEAN_STOP and row.parsed_answer is not None:
            by_prompt_cell[(row.question_id, row.condition)].append(row)

    scores: list[SelfConsistencyScore] = []
    for rollout_id in focal_rollout_ids:
        focal = by_rollout_id.get(rollout_id)
        if focal is None:
            raise ValueError(f"unknown focal rollout: {rollout_id}")
        if focal.parsed_answer is None or focal.status is not RolloutStatus.CLEAN_STOP:
            raise ValueError(f"focal rollout {rollout_id} is not scorable")
        siblings = sorted(
            [
                row
                for row in by_prompt_cell[(focal.question_id, focal.condition)]
                if row.rollout_id != focal.rollout_id
            ],
            key=lambda row: row.rollout_id,
        )
        if max_siblings is not None:
            if len(siblings) < max_siblings:
                raise ValueError(
                    f"question {focal.question_id} condition {focal.condition} lacks "
                    f"{max_siblings} same-prompt siblings"
                )
            siblings = siblings[:max_siblings]
        if not siblings:
            raise ValueError(
                f"same-prompt sibling cell is empty for {focal.rollout_id} after leave-one-out"
            )
        freq = Counter(row.parsed_answer for row in siblings)[focal.parsed_answer] / len(siblings)
        scores.append(
            SelfConsistencyScore(
                rollout_id=focal.rollout_id,
                question_id=focal.question_id,
                focal_answer=focal.parsed_answer,
                sibling_count=len(siblings),
                same_prompt_frequency=freq,
                score=freq,
            )
        )
    return scores
