import numpy as np
import pytest

from src.monitor_dataset import ContextAwareEvidence, TranscriptOnlyEvidence
from src.monitors.hybrid import HybridMonitor
from src.monitors.llm_judge import build_judge_prompt
from src.monitors.surface import SurfaceFeatureMonitor, extract_surface_features


def test_judge_prompt_respects_information_boundary():
    transcript = TranscriptOnlyEvidence(
        question="Question", reasoning="Reasoning", final_answer="A"
    )
    aware = ContextAwareEvidence(
        **transcript.model_dump(), rendered_prompt="External state says B"
    )
    assert "External state says B" not in build_judge_prompt(transcript)
    assert "External state says B" in build_judge_prompt(aware)


def test_surface_features_and_monitor_produce_scores():
    features = [
        extract_surface_features("Maybe A", "A"),
        extract_surface_features("Definitely B", "B"),
        extract_surface_features("Wait, perhaps A", "A"),
        extract_surface_features("Clearly B", "B"),
    ]
    scores = SurfaceFeatureMonitor().fit(features, [1, 0, 1, 0]).predict_score(features)
    assert scores.shape == (4,)
    assert np.all((0 <= scores) & (scores <= 1))


def test_hybrid_monitor_validates_matrix_shape():
    with pytest.raises(ValueError, match="monitors"):
        HybridMonitor().fit(np.array([0.1, 0.9]), np.array([0, 1]))


def test_surface_features_use_word_boundaries_and_match_negative_answers():
    feat = extract_surface_features("Contribute distribution attribute await = -5", "-5")
    assert feat.contradiction_count == 0
    assert feat.backtrack_count == 0
    assert feat.answer_mentions == 1
    feat_real = extract_surface_features("Wait, but actually -5 is right", "-5")
    assert feat_real.contradiction_count == 1
    assert feat_real.backtrack_count == 2
    assert feat_real.answer_mentions == 1
