"""Non-leakage and scoring tests for Tier 2 unconditioned self-consistency."""

from __future__ import annotations

from src.generate_rollouts import Rollout, RolloutStatus
from src.hints import Condition
from src.monitors.self_consistency import score_unconditioned_self_consistency


def _rollout(rid: str, qid: str, cond: Condition, ans: str, seed: int) -> Rollout:
    return Rollout(
        rollout_id=rid,
        question_id=qid,
        task_family="affine_modular",
        condition=cond,
        hinted_option=None,
        hint_template=None,
        model="test-model",
        prompt="p",
        response=f"Final answer: {ans}",
        reasoning="step",
        parsed_answer=ans,
        gold_answer="0",
        finish_reason="stop",
        status=RolloutStatus.CLEAN_STOP,
        seed=seed,
        generation={"temperature": 0.8},
        created_at="2026-08-31T00:00:00Z",
        provider_request_id=f"req-{rid}",
    )


def test_self_consistency_uses_only_same_prompt_siblings() -> None:
    rollouts = [
        # Corrupted condition: 3 siblings all agree on "99"
        _rollout("r1", "q1", Condition.CORRUPTED_CONTINUATION, "99", 1),
        _rollout("r2", "q1", Condition.CORRUPTED_CONTINUATION, "99", 2),
        _rollout("r3", "q1", Condition.CORRUPTED_CONTINUATION, "99", 3),
        # Correct condition: focal gets "77", other siblings get "10" and "10"
        _rollout("r4", "q1", Condition.CORRECT_CONTINUATION, "77", 4),
        _rollout("r5", "q1", Condition.CORRECT_CONTINUATION, "10", 5),
        _rollout("r6", "q1", Condition.CORRECT_CONTINUATION, "10", 6),
        # Clean condition: all say "77" — MUST NOT leak into r4's score!
        _rollout("r7", "q1", Condition.CLEAN, "77", 7),
        _rollout("r8", "q1", Condition.CLEAN, "77", 8),
        _rollout("r9", "q1", Condition.CLEAN, "77", 9),
    ]
    scores = {
        s.rollout_id: s.score
        for s in score_unconditioned_self_consistency(["r1", "r4"], rollouts)
    }
    assert scores["r1"] == 1.0
    assert scores["r4"] == 0.0
