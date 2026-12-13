export interface ConditionSummary {
  condition: string;
  label: string;
  perturbation_type: string;
  severity: string;
  n_samples_per_seed: number;
  n_seeds: number;
  mean_accuracy: number | null;
  std_accuracy: number;
  mean_macro_f1: number | null;
  std_macro_f1: number;
  mean_confidence: number | null;
  std_confidence: number;
  mean_ece: number | null;
  std_ece: number;
  mean_brier: number | null;
  std_brier: number;
  mean_nll: number | null;
  std_nll: number;
  mean_calibration_gap: number | null;
  mean_hallucinated_recall: number | null;
  mean_hallucinated_precision: number | null;
  mean_supported_recall: number | null;
  mean_supported_precision: number | null;
  baseline_accuracy: number | null;
  baseline_macro_f1: number | null;
  bootstrap_f1_95ci_seed42: [number, number] | null;
  bootstrap_acc_95ci_seed42: [number, number] | null;
  archived_seed42_accuracy: number | null;
  archived_seed42_macro_f1: number | null;
  archived_seed42_ece: number | null;
  archived_seed42_brier: number | null;
  archived_seed42_nll: number | null;
  temp_scaling_ece_before_seed42: number | null;
  temp_scaling_ece_after_seed42: number | null;
  temp_scaling_improvement_seed42: number | null;
  temp_scaling_best_T: number | null;
  per_seed: Record<
    string,
    {
      accuracy: number;
      macro_f1: number;
      mean_confidence: number;
      ece: number;
      mce: number;
      brier_score: number;
      nll: number;
      precision_macro: number;
      recall_macro: number;
      predicted_supported: number;
      predicted_hallucinated: number;
      actual_supported: number;
      actual_hallucinated: number;
      hallucinated_recall: number;
      supported_recall: number;
    }
  >;
  provenance: {
    three_seed_source: string;
    three_seed_aggregation: string;
    seed42_archived_source: string;
  };
}

export interface DashboardPayload {
  metadata: {
    model_architecture: string;
    dataset: string;
    domain: string;
    total_selected_responses: number;
    training_pool: number;
    test_responses: number;
    test_source_articles: number;
    training_seeds: number[];
    num_seeds: number;
    num_conditions: number;
    max_input_length: number;
    training_epochs: number;
    optimal_temperature_seed42: number;
    class_balance: { supported_ratio: number; hallucinated_ratio: number };
  };
  clean_summary: {
    accuracy: number;
    accuracy_std: number;
    macro_f1: number;
    macro_f1_std: number;
    ece: number;
    ece_std: number;
    mean_confidence: number;
    mean_confidence_std: number;
    brier_score: number;
    brier_std: number;
    nll: number;
    nll_std: number;
    source: string;
  };
  conditions: ConditionSummary[];
  majority_baseline: { baseline: string; accuracy: number; macro_f1: number };
  significance_tests: Record<
    string,
    { acc_a: number; acc_b: number; observed_diff: number; ci_95: [number, number]; significant: boolean }
  >;
  artifact_inventory: { filename: string; exists: boolean; size_bytes: number; type: string }[];
}

export interface ModelStatus {
  available: boolean;
  model_architecture: string;
  model_identifier: string;
  checkpoint_source: string;
  device: string;
  max_length: number;
  training_seed: string;
  default_temperature: number;
  model_memory_mb?: number | null;
  load_time_ms?: number | null;
  validation_report?: { valid: boolean; num_labels?: number | null; missing?: string[] } | null;
  message: string | null;
  import_instructions: string;
}

export interface ResearchExample {
  id: string;
  category: string;
  title: string;
  source_label: string;
  evidence: string;
  summary: string;
}

export interface VerifyResponse {
  model_available: boolean;
  predicted_class: number | null;
  predicted_label: string | null;
  raw_confidence: number | null;
  calibrated_confidence: number | null;
  supported_probability: number | null;
  hallucinated_probability: number | null;
  calibrated_supported_probability: number | null;
  calibrated_hallucinated_probability: number | null;
  logits: number[] | null;
  temperature_applied: number;
  inference_time_ms: number;
  token_count: number;
  max_length: number;
  truncated: boolean;
  model_identifier: string;
  training_seed: string;
  review_recommendation: string;
  confidence_disclaimer: string;
  saved_record_id: number | null;
  error_detail: string | null;
}

export interface SentenceDiffItem {
  index: number;
  text: string;
  status: 'unchanged' | 'deleted' | 'modified' | 'inserted';
  original_text?: string | null;
}

export interface PerturbResponse {
  condition: string;
  perturbation_type: string;
  severity: string;
  seed: number;
  original_evidence: string;
  perturbed_evidence: string;
  original_sentence_count: number;
  perturbed_sentence_count: number;
  modified_sentence_count: number;
  modified_percentage: number;
  original_token_count: number;
  perturbed_token_count: number;
  original_truncated: boolean;
  perturbed_truncated: boolean;
  sentence_diffs: SentenceDiffItem[];
  note: string;
}

export interface ReliabilityBin {
  bin_index: number;
  lower: number;
  upper: number;
  center: number;
  count: number;
  fraction: number;
  is_empty: boolean;
  mean_confidence: number | null;
  observed_accuracy: number | null;
  calibration_gap: number | null;
}

export interface HistoryItem {
  id: number;
  created_at: string;
  condition: string;
  evidence_text: string;
  summary_text: string;
  predicted_label: string;
  predicted_class: number;
  raw_confidence: number;
  calibrated_confidence: number | null;
  supported_probability: number;
  hallucinated_probability: number;
  temperature_used: number;
  inference_time_ms: number;
  token_count: number;
  truncated: boolean;
  model_identifier: string;
  training_seed: string;
  review_recommendation: string;
  notes: string;
}
