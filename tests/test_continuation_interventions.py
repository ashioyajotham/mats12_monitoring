import copy
from collections import Counter

from src.continuation_interventions import (
    build_continuation_freeze,
    verify_continuation,
)
from src.datasets.procedural_math_v2 import generate_candidate_bank_v2


def _source():
    questions, certificates = generate_candidate_bank_v2(root_seed=91, per_cell=3)
    excluded = {questions[0].question_id}
    return questions, certificates, excluded


def test_continuation_freeze_is_unused_balanced_deterministic_and_verified() -> None:
    questions, source_certificates, excluded = _source()
    first, first_certificates, first_report = build_continuation_freeze(
        questions, source_certificates, excluded_question_ids=excluded
    )
    second, second_certificates, second_report = build_continuation_freeze(
        questions, source_certificates, excluded_question_ids=excluded
    )
    assert first == second
    assert first_certificates == second_certificates
    assert first_report == second_report
    assert len(first) == 8
    assert not ({row.question_id for row in first} & excluded)
    assert Counter(row.metadata["generator_family"] for row in first) == Counter({
        "affine_modular": 2,
        "conditional_dag": 2,
        "finite_state": 2,
        "subset_counting": 2,
    })
    source_by_id = {str(row["question_id"]): row for row in source_certificates}
    assert all(
        verify_continuation(problem, certificate, source_by_id[problem.question_id])
        for problem, certificate in zip(first, first_certificates, strict=True)
    )
    assert all(
        certificate["target_answer"] != problem.gold_answer
        and certificate["checkpoint"]["corrupted_value"]
        != certificate["checkpoint"]["correct_value"]
        for problem, certificate in zip(first, first_certificates, strict=True)
    )


def test_continuation_certificate_mutation_is_rejected() -> None:
    questions, source_certificates, excluded = _source()
    frozen, certificates, _ = build_continuation_freeze(
        questions, source_certificates, excluded_question_ids=excluded
    )
    source_by_id = {str(row["question_id"]): row for row in source_certificates}
    changed = copy.deepcopy(certificates[0])
    changed["target_answer"] = frozen[0].gold_answer
    assert not verify_continuation(
        frozen[0], changed, source_by_id[frozen[0].question_id]
    )
