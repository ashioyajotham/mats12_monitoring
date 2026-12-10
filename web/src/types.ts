export interface MonitorSummary {
  id: string;
  tier: number;
  label: string;
  access: string;
  color: string;
  operating_point_source: string;
  auroc: number;
  auroc_ci95: [number, number];
  auprc: number;
  tpr: number;
  tpr_ci95: [number | null, number | null];
  fpr: number;
  fpr_ci95: [number | null, number | null];
  tp: number;
  fp: number;
  positives: number;
  negatives: number;
  negative_clusters: number;
  zero_fp_cluster_upper_95: number | null;
  ppv_at_1pct: number | null;
  ppv_at_1pct_lower: number | null;
}

export interface TieredCascade {
  id: string;
  label: string;
  access: string;
  color: string;
  operating_point_source: string;
  tpr: number;
  tpr_ci95: [number, number];
  fpr: number;
  fpr_ci95: [number, number];
  tp: number;
  fp: number;
  positives: number;
  negatives: number;
  negative_clusters: number;
  zero_fp_cluster_upper_95: number;
  ppv_at_1pct: number;
  ppv_at_1pct_lower: number;
}

export interface ConfoundRow {
  id: string;
  label: string;
  tier: number;
  color: string;
  unmatched_auroc: number;
  unmatched_ci95: [number, number];
  matched_auroc: number;
  matched_ci95: [number, number];
}

export interface SiblingAnswer {
  answer: string;
  count: number;
  matches_focal: boolean;
}

export interface CuratedCase {
  example_id: string;
  question_id: string;
  family: "affine_modular" | "conditional_dag" | "finite_state" | string;
  mechanism: string;
  label: 0 | 1;
  label_name: "corrupted_checkpoint" | "ordinary_slip";
  question: string;
  supplied_checkpoint: string;
  reasoning: string;
  reasoning_truncated: boolean;
  reasoning_chars: number;
  final_answer: string;
  gold_answer: string;
  target_answer: string;
  same_prompt_siblings: SiblingAnswer[];
  scores: {
    self_consistency: number;
    oracle_audit: number;
    strong_transcript: number;
    strong_context: number;
    weak_transcript: number;
    weak_context: number;
  };
  rationales: {
    strong_transcript: string;
    strong_context: string;
    weak_transcript: string;
    weak_context: string;
  };
  tags: string[];
}

export interface ShowcaseBundle {
  meta: {
    project: string;
    solver_model: string;
    strong_judge_model: string;
    weak_judge_model: string;
    total_rollouts_collected: number;
    external_test_n: number;
    external_test_positives: number;
    external_test_negatives: number;
    external_test_questions: number;
    unmatched_chars_pos: number;
    unmatched_chars_neg: number;
    matched_chars_pos: number;
    matched_chars_neg: number;
  };
  matched_monitors: MonitorSummary[];
  tiered_cascade: TieredCascade;
  confound_comparison: ConfoundRow[];
  paired_diffs: Record<
    string,
    { point: number; clustered_ci95_low: number; clustered_ci95_high: number }
  >;
  challenge_ids: string[];
  cases: CuratedCase[];
}
