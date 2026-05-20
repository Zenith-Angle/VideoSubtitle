export type BackendStatus = "online" | "offline" | "degraded";

export type TaskStatus =
  | "queued"
  | "running"
  | "paused"
  | "completed"
  | "failed"
  | "cancelled";

export type TaskKind = "video" | "audio" | "subtitle" | "batch";

export interface HealthResponse {
  status: BackendStatus | string;
  version?: string;
  message?: string;
  ws_clients?: number;
}

export interface SubtitleTaskRequest {
  input_path: string;
  output_dir?: string;
  kind: TaskKind;
  source_language: string;
  target_language: string;
  asr_preset: string;
  asr_engine: string;
  asr_model: string;
  translation_profile: string;
  fallback_chain: string[];
}

export interface TaskRecord {
  id: string;
  name?: string;
  input_path?: string;
  status: TaskStatus | string;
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
  output_path?: string;
  created_at?: string;
  updated_at?: string;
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
  api_key?: string;
  base_url?: string;
  region?: string;
  thinking?: "enabled" | "disabled" | "";
  reasoning_effort?: "high" | "max" | "";
  timeout?: number;
  system_prompt?: string;
  enabled: boolean;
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
  paths: {
    model_dir: string;
    output_dir: string;
  };
  asr: AsrSettings;
  translation: {
    enabled: boolean;
    source_language: string;
    target_language: string;
    primary_profile: string;
    fallback_chain: string[];
    batch_size: number;
    max_batch_chars?: number;
    context_before?: number;
    context_after?: number;
    context_strategy?: string;
    max_retries?: number;
  };
  llm_profiles: LlmProfile[];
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
