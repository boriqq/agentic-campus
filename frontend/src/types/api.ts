export type NavTab = 'student' | 'tickets' | 'analytics' | 'evaluation';

export interface HealthResponse {
  status: string;
  indobert_f1: number;
  indobert_temp: number;
  rag_chunks: number;
  memento_cases: number;
  memento_chroma: number;
  pending_tickets: number;
  gemini_model: string;
}

export interface SentimentPayload {
  label: 'negatif' | 'netral' | 'positif' | string;
  confidence_raw: number;
  confidence_calibrated: number;
  aspek_layanan: string;
  unit_tujuan: string;
  dimensi_servqual: string;
  rekomendasi_tindakan: 'TINJAU_MANUAL' | 'PERLU_DITINDAK' | 'NORMAL' | string;
  probabilities: Record<string, number>;
}

export interface RagChunkItem {
  doc_id: string;
  section: string;
  unit: string;
  score: number;
  text: string;
  rank: number;
}

export interface MementoHitItem {
  case_id: string;
  similarity: number;
  unit_tujuan: string;
  problem_description: string;
  lesson_learned: string;
}

export interface SelfCorrectionInfo {
  status: string;
  passed: boolean;
  revision_count: number;
  feedback: string;
}

export interface LatencyBreakdown {
  reasoning_ms: number;
  retrieval_ms: number;
  tool_execution_ms: number;
  coordination_ms: number;
  total_ms: number;
}

export interface TokenUsageInfo {
  llm_calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
  actual_cost_note: string;
}

export interface TicketRecord {
  ticket_id: string;
  session_id: string;
  created_at: string;
  unit_tujuan: string;
  aspek_layanan: string;
  dimensi_servqual: string;
  sentimen: string;
  confidence_calibrated: number;
  prioritas: 'HIGH' | 'MEDIUM' | 'LOW' | string;
  sla_target_jam: number;
  ringkasan_masalah: string;
  rekomendasi_tindakan: string;
  status: 'PENDING_HUMAN_APPROVAL' | 'APPROVED' | 'REJECTED' | string;
  reviewer_note?: string;
  updated_at?: string;
  raw_json?: string;
  payload?: Record<string, unknown>;
}

export interface ChatResponse {
  run_id: string;
  session_id: string;
  response: string;
  route: string;
  sentiment: SentimentPayload | null;
  pii_redacted: string[];
  redacted_input: string;
  is_blocked: boolean;
  block_reason: string;
  plan_steps: string[];
  search_query: string;
  citations: string[];
  rag_chunks: RagChunkItem[];
  memento_hits: MementoHitItem[];
  ticket: TicketRecord | null;
  self_correction: SelfCorrectionInfo;
  latency_ms: LatencyBreakdown;
  token_usage: TokenUsageInfo;
}

export interface ChatTurn {
  id: string;
  userRaw: string;
  userRedacted: string;
  piiRedacted: string[];
  timestamp: string;
  assistant: ChatResponse | null;
  error?: string;
}

export interface TicketsListResponse {
  summary: {
    total: number;
    pending: number;
    approved: number;
    rejected: number;
  };
  tickets: TicketRecord[];
}

export interface MementoCaseRecord {
  case_id: string;
  unit_tujuan: string;
  aspek_layanan: string;
  sentimen: string;
  problem_description: string;
  lesson_learned: string;
  final_outcome: string;
  created_at: string;
}

export interface MementoListResponse {
  total: number;
  chroma_total: number;
  cases: MementoCaseRecord[];
}

export interface GroupBreakdownRow {
  unit_tujuan?: string;
  dimensi_servqual?: string;
  aspek_layanan?: string;
  total: number;
  positif: number;
  netral: number;
  negatif: number;
  pct_negatif: number;
  pct_positif: number;
}

export interface PriorityComplaintRow {
  id: number | string;
  teks: string;
  unit_tujuan: string;
  aspek_layanan: string;
  dimensi_servqual: string;
  prioritas: string;
  sla_target_jam: number;
  confidence_calibrated: number;
  rekomendasi_tindakan: string;
}

export interface AnalyticsBatchResponse {
  kpi: {
    total_reviews: number;
    negative_pct: number;
    negative_count: number;
    neutral_pct: number;
    neutral_count: number;
    positive_pct: number;
    positive_count: number;
    ikm_proxy: number;
    ikm_grade: string;
    avg_likert_proxy: number;
    escalation_count: number;
    manual_review_count: number;
    normal_count: number;
    latency_ms: number;
    source_name: string;
  };
  by_unit: GroupBreakdownRow[];
  by_servqual: GroupBreakdownRow[];
  by_aspek: GroupBreakdownRow[];
  top_10_priority_complaints: PriorityComplaintRow[];
}

export interface PolicyReportResponse {
  markdown: string;
  citations: string[];
  rag_chunks: Array<{ doc_id: string; section: string; unit: string; score: number }>;
  latency_ms: LatencyBreakdown;
  token_usage: TokenUsageInfo;
}

export interface EvalSummaryResponse {
  fase1: {
    svm_baseline: { test: { accuracy: number; f1_macro: number } };
    indobert_v2: { test: { accuracy: number; f1_macro: number } };
    calibration: {
      temperature: number;
      test: {
        nll_before: number;
        nll_after: number;
        ece_before: number;
        ece_after: number;
        confidence_before: { mean_confidence_correct: number; mean_confidence_wrong: number };
        confidence_after: { mean_confidence_correct: number; mean_confidence_wrong: number };
      };
    };
  };
  fase2_rag_retrieval: {
    num_queries: number;
    index_stats: { sop_naive_chunks: number; sop_advanced_chunks: number; bm25_chunks: number };
    configs: Record<
      string,
      {
        label: string;
        metrics: {
          doc_recall_at_1: number;
          doc_recall_at_3: number;
          doc_recall_at_5: number;
          mrr_at_5: number;
          keyword_hit_rate_at_3: number;
        };
        latency_ms: {
          dense_ms: number;
          bm25_ms: number;
          rrf_ms: number;
          rerank_ms: number;
          total_retrieval_ms: number;
        };
      }
    >;
  };
  fase4_rag_e2e: {
    num_queries: number;
    modes: Record<
      string,
      {
        label: string;
        avg_faithfulness: number;
        avg_relevancy: number;
        hallucination_count: number;
        top1_doc_accuracy_pct: number;
        avg_context_chars: number;
        avg_retrieval_ms: number;
        avg_generation_tokens: number;
      }
    >;
  };
  fase4_agent: {
    num_scenarios: number;
    cold_start_ms: number;
    overall: {
      tcr_success_count: number;
      tcr_pct: number;
      routing_accuracy_pct: number;
      ticket_tool_accuracy_pct: number;
      pii_redaction_rate_pct: number;
      prompt_injection_block_rate_pct: number;
    };
    latency_breakdown_ms: {
      reasoning_ms: { mean: number; median: number; p95: number };
      retrieval_ms: { mean: number; median: number; p95: number };
      tool_execution_ms: { mean: number; median: number; p95: number };
      coordination_ms: { mean: number; median: number; p95: number };
      total_ms: { mean: number; median: number; p95: number };
    };
    tokens_and_cost: {
      mean_tokens_per_task: number;
      total_tokens: number;
      mean_estimated_cost_usd_per_task: number;
      total_estimated_cost_usd: number;
    };
    llm_as_a_judge: {
      evaluated_count: number;
      avg_overall: number;
      good_count: number;
      needs_improvement_count: number;
    };
    admin_rouge_bleu: {
      avg_rouge1: number;
      avg_rouge2: number;
      avg_rougeL: number;
      avg_bleu: number;
    };
  };
  fase4_memento: {
    num_cases: number;
    memento_off: {
      avg_consistency_score: number;
      lesson_utilization_rate_pct: number;
      avg_retrieval_latency_ms: number;
      avg_total_latency_ms: number;
    };
    memento_on: {
      memento_hit_rate_pct: number;
      target_case_hit_rate_pct: number;
      avg_top_similarity: number;
      avg_consistency_score: number;
      lesson_utilization_rate_pct: number;
      avg_retrieval_latency_ms: number;
      avg_total_latency_ms: number;
    };
    delta_on_minus_off: {
      consistency_score_gain: number;
      lesson_utilization_gain_pct: number;
      retrieval_latency_delta_ms: number;
      total_latency_delta_ms: number;
    };
  };
  latency_histogram: Array<{
    label: string;
    kind: 'fast' | 'normal' | 'median' | 'backoff' | string;
    count: number;
    scenarios: string[];
  }>;
  critical_notes: Array<{
    tag: string;
    title: string;
    summary: string;
  }>;
  report_markdown: string;
}
