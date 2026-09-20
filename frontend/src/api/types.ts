export type BackendStatus = "online" | "offline" | "degraded";

export type TaskStatus =
  | "queued"
  | "running"
  | "paused"
  | "needs_attention"
  | "completed"
  | "failed"
  | "cancelled";

export type TaskKind = "video" | "audio" | "subtitle" | "batch";
export type WorkflowMode = "single_track" | "basic" | "advanced";
export type ContentProfile = "general" | "jav";

export interface HealthResponse {
  status: BackendStatus | string;
  version?: string;
  message?: string;
  ws_clients?: number;
}

export interface SubtitleTaskRequest {
  input_path?: string;
  upload_id?: string;
  output_dir?: string;
  kind: TaskKind;
  workflow_mode: WorkflowMode;
  content_profile: ContentProfile;
  source_language: string;
  target_language: string;
  asr_preset: string;
  asr_engine: string;
  asr_model: string;
  translation_profile: string;
  fallback_chain: string[];
}

export interface TaskArtifact {
  kind: "original" | "translated";
  basename: string;
  size: number;
  download_url: string;
}

export interface AgentCue {
  source: { id: number; start_ms: number; end_ms: number; text: string };
  text: string;
  issue: string;
  state: string;
}

export interface TaskRecord {
  agent?: {
    schema?: string;
    warning_count?: number;
    requests_total?: number;
    accepted_count?: number;
    polished_count?: number;
    source_uncertain_count?: number;
    refinement_round?: number;
    refinement_limit_count?: number;
    action: string;
    total: number;
    ready: number;
    draft: number;
    pending: number;
    message: string;
    events: { action: string; message: string }[];
  };
  id: string;
  name?: string;
  input_path?: string;
  status: TaskStatus | string;
  workflow_mode?: WorkflowMode | string;
  content_profile?: ContentProfile | string;
  stage?: string;
  progress?: number;
  overall_progress?: number;
  stage_progress?: number;
  stage_detail?: string;
  total_segments?: number;
  translated_count?: number;
  processed_seconds?: number | null;
  duration_seconds?: number | null;
  message?: string;
  error?: string;
  output_path?: string;
  created_at?: string;
  updated_at?: string;
  warnings?: string[];
  processing_summary?: Record<string, unknown>;
  artifacts?: TaskArtifact[];
}

export interface LogEntry {
  id?: string;
  time?: string;
  level: "debug" | "info" | "warn" | "error" | string;
  message: string;
  logger?: string;
  task_id?: string;
}

export interface ModelStatus {
  key: string;
  label: string;
  path?: string;
  available: boolean;
  detail?: string;
  provider?: string;
}

export interface LlmProfile {
  id: string;
  name: string;
  provider: "local_ct2" | "openai_compatible" | "openai-completions" | string;
  api?: string;
  model?: string;
  model_name?: string;
  /** Omitted retains the saved credential; null or an empty string clears it. */
  api_key?: string | null;
  api_key_configured?: boolean;
  credential_source?: "config" | "environment" | "none";
  auth_mode?: "bearer" | "none";
  allow_insecure_http?: boolean;
  api_key_env?: string;
  request_retries?: number;
  max_cues_per_request?: number;
  max_request_chars?: number;
  max_output_tokens?: number;
  base_url?: string;
  region?: string;
  thinking?: "enabled" | "disabled" | "";
  reasoning_effort?: "high" | "max" | "";
  prompt_format?: "numbered" | "sakura" | "";
  temperature?: number;
  top_p?: number;
  think?: boolean;
  timeout?: number;
  system_prompt?: string;
  enabled: boolean;
}

export type CredentialAction = "keep" | "replace" | "clear";

export interface TranslationServicesState {
  services: LlmProfile[];
  primary_service: string;
  fallback_chain: string[];
}

export interface TranslationServiceMutation {
  profile: Record<string, unknown>;
  credential_action: CredentialAction;
  api_key?: string;
  make_primary?: boolean;
}

export interface TranslationServiceTestRequest {
  profile: Record<string, unknown>;
  service_id?: string;
  credential_action: CredentialAction;
  api_key?: string;
  acknowledge_cost: boolean;
}

export interface LlmProfileTestResponse {
  ok: boolean;
  validation: string;
  message: string;
  latency_ms?: number;
  provider?: string;
  model?: string;
  request_sent: boolean;
  cost_risk: boolean;
}

export interface AsrSettings {
  preset: string;
  asr_preset?: string;
  engine: string;
  model: string;
  language: string;
  device: "auto" | "cpu" | "cuda" | string;
  compute_type: "auto" | "int8" | "float16" | "float32" | string;
}

export interface AppConfig {
  backend_url: string;
  workflow: {
    mode: WorkflowMode;
  };
  paths: {
    model_dir: string;
    output_dir: string;
  };
  asr: AsrSettings;
  translation: {
    enabled: boolean;
    context_cues?: number;
    instructions?: string;
    glossary?: Record<string, string>;
    auto_refine_enabled?: boolean;
    auto_refine_max_rounds?: number;
    auto_refine_max_units?: number;
    source_language: string;
    target_language: string;
    primary_profile: string;
    fallback_chain: string[];
    style?: string;
    batch_size: number;
    max_batch_chars?: number;
    context_before?: number;
    context_after?: number;
    context_strategy?: string;
    scene_gap_seconds?: number;
    max_retries?: number;
    subtitle_planning?: {
      enabled: boolean;
      preprocess_enabled: boolean;
      postprocess_enabled: boolean;
      predictive_completion: boolean;
      repair_threshold?: number;
      completion_threshold?: number;
      predictive_threshold?: number;
      max_expansion_ratio?: number;
      min_gap_ms?: number;
      min_duration_ms?: number;
      suspicious_short_duration_ms?: number;
      max_window_cues?: number;
      merge_candidate_gap_cues?: number;
    };
  };
  llm_profiles: LlmProfile[];
}

export interface GlobalConfigPatch {
  workflow: AppConfig["workflow"];
  paths: AppConfig["paths"];
  asr: AppConfig["asr"];
  translation: Omit<AppConfig["translation"], "primary_profile" | "fallback_chain">;
}

export interface LocalPathBrowseRequest {
  path?: string;
}

export interface LocalPathEntry {
  name: string;
  path: string;
  is_dir: boolean;
  size: number | null;
}

export interface LocalPathBrowseResponse {
  current_path: string;
  parent_path: string | null;
  roots: string[];
  entries: LocalPathEntry[];
  truncated?: boolean;
}

export interface ProgressEvent {
  task_id?: string;
  status?: TaskStatus | string;
  stage?: string;
  progress?: number;
  message?: string;
  record?: TaskRecord;
  event?: unknown;
}
