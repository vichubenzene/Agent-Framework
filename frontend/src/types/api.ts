export type SessionSummary = {
  id: string;
  title: string;
  created_at: string;
  last_accessed_at: string;
  message_count: number;
};

export type RecommendedApi = {
  tool_id: string;
  api_name: string;
  service: string;
  category: string;
  description: string;
  http_method: string;
  endpoint: string;
  headers: Record<string, string>;
  request_body: unknown;
  required_parameters: string[];
  optional_parameters: string[];
  extracted_parameters: Record<string, unknown>;
  missing_parameters: string[];
  example_curl: string;
  expected_status_code: number | null;
  expected_response_body: unknown;
  response_source: string;
  response_note: string;
  selection_explanation: string;
  risk: string;
};

export type PlanStep = {
  step: number;
  tool_id: string;
  api_name: string;
  http_method: string;
  endpoint: string;
  parameters: Record<string, unknown>;
  request_body?: unknown;
  depends_on: number[];
  output_ref: string;
  expected_output: string;
  expected_status_code?: number | null;
  missing_parameters: string[];
  ready: boolean;
  notes: string;
};

export type ChatResponse = {
  request_type?: string;
  user_intent?: string;
  contextualized_search_query?: string;
  answer_summary?: string;
  clarification_question?: string | null;
  missing_parameters?: string[];
  recommended_apis?: RecommendedApi[];
  multi_step_plan?: PlanStep[];
  expected_result?: unknown;
  warnings?: string[];
  knowledge_hits?: Array<{ document_name: string; page?: number; excerpt: string }>;
  system_search?: unknown;
  retrieved_candidates?: {
    total_registered_tools?: number;
    semantic_candidates?: string[];
    keyword_candidates?: string[];
    final_shortlist?: string[];
    selected?: string[];
    ranking_scores?: Record<string, number>;
    retrieval_mode?: string;
    retrieval_latency_ms?: number;
    embedding_latency_ms?: number;
  };
  processing_time_ms?: number;
  disclaimer?: string;
  request_id?: string;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  payload?: ChatResponse | null;
};
