import type {
  AppConfig,
  HealthResponse,
  LogEntry,
  ModelStatus,
  SubtitleTaskRequest,
  TaskRecord,
} from "./types";

const DEFAULT_BACKEND_URL = "http://127.0.0.1:18923";

export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export const defaultConfig: AppConfig = {
  backend_url: DEFAULT_BACKEND_URL,
  paths: {
    model_dir: "C:\\CodeProgram\\Python\\VideoSubtitle\\models",
    output_dir: "",
  },
  asr: {
    preset: "large-v3-turbo",
    asr_preset: "large-v3-turbo",
    engine: "faster-whisper",
    model: "large-v3-turbo",
    language: "auto",
    device: "auto",
    compute_type: "auto",
  },
  translation: {
    enabled: true,
    source_language: "auto",
    target_language: "zh",
    primary_profile: "deepseek_flash",
    fallback_chain: ["local_ct2_nllb"],
    batch_size: 512,
    max_batch_chars: 0,
    context_before: 24,
    context_after: 6,
    context_strategy: "partial",
    max_retries: 3,
  },
  llm_profiles: [
    {
      id: "deepseek_flash",
      name: "DeepSeek Flash",
      provider: "openai-completions",
      api: "openai-completions",
      model: "deepseek-v4-flash",
      api_key: "",
      base_url: "https://api.deepseek.com",
      thinking: "disabled",
      reasoning_effort: "",
      timeout: 180,
      enabled: true,
    },
    {
      id: "local_ct2_nllb",
      name: "NLLB 200 CT2",
      provider: "local_ct2",
      model: "nllb-200-distilled-600m-ct2",
      api_key: "",
      base_url: "",
      timeout: 180,
      enabled: true,
    },
  ],
};

const jsonHeaders = { "Content-Type": "application/json" };
const DEFAULT_ASR_PRESET = "large-v3-turbo";

function inferAsrPreset(asr?: Partial<AppConfig["asr"]>): string {
  if (asr?.preset || asr?.asr_preset) {
    return asr.preset || asr.asr_preset || DEFAULT_ASR_PRESET;
  }

  // 兼容旧配置：后端当前仍保存 engine/model，前端展示时反推到新的 preset。
  if (asr?.engine === "sensevoice") {
    return "sensevoice-optimized";
  }
  if (asr?.engine === "whisperx") {
    return "whisperx-silero-optimized";
  }
  return DEFAULT_ASR_PRESET;
}

async function request<T>(path: string, init?: RequestInit, backendUrl = DEFAULT_BACKEND_URL): Promise<T> {
  const response = await fetch(`${backendUrl}${path}`, {
    ...init,
    headers: {
      ...jsonHeaders,
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new ApiError(text || `请求失败: ${response.status}`, response.status);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export function wsUrl(path: string, backendUrl = DEFAULT_BACKEND_URL): string {
  const url = new URL(path, backendUrl);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

export const api = {
  health(backendUrl?: string) {
    return request<HealthResponse>("/api/health", undefined, backendUrl);
  },
  listTasks(backendUrl?: string) {
    return request<TaskRecord[]>("/api/tasks", undefined, backendUrl);
  },
  createTask(payload: SubtitleTaskRequest, backendUrl?: string) {
    return request<TaskRecord>("/api/tasks", {
      method: "POST",
      body: JSON.stringify(payload),
    }, backendUrl);
  },
  pauseTask(taskId: string, backendUrl?: string) {
    return request<TaskRecord>(`/api/tasks/${encodeURIComponent(taskId)}/pause`, { method: "POST" }, backendUrl);
  },
  resumeTask(taskId: string, backendUrl?: string) {
    return request<TaskRecord>(`/api/tasks/${encodeURIComponent(taskId)}/resume`, { method: "POST" }, backendUrl);
  },
  cancelTask(taskId: string, backendUrl?: string) {
    return request<TaskRecord>(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, { method: "POST" }, backendUrl);
  },
  deleteTask(taskId: string, backendUrl?: string) {
    return request<TaskRecord>(`/api/tasks/${encodeURIComponent(taskId)}`, { method: "DELETE" }, backendUrl);
  },
  getConfig(backendUrl?: string) {
    return request<AppConfig>("/api/config", undefined, backendUrl);
  },
  saveConfig(config: AppConfig, backendUrl?: string) {
    return request<AppConfig>("/api/config", {
      method: "PUT",
      body: JSON.stringify(config),
    }, backendUrl);
  },
  listModels(backendUrl?: string) {
    return request<ModelStatus[]>("/api/models", undefined, backendUrl);
  },
  listLogs(backendUrl?: string) {
    return request<LogEntry[]>("/api/logs", undefined, backendUrl);
  },
  clearLogs(backendUrl?: string) {
    return request<{ cleared: string[]; failed: Array<{ file: string; error: string }> }>("/api/logs", { method: "DELETE" }, backendUrl);
  },
};

export function mergeConfig(remote?: Partial<AppConfig>): AppConfig {
  if (!remote) {
    return defaultConfig;
  }

  const asrPreset = inferAsrPreset(remote.asr);

  return {
    ...defaultConfig,
    ...remote,
    paths: { ...defaultConfig.paths, ...(remote.paths ?? {}) },
    asr: { ...defaultConfig.asr, ...(remote.asr ?? {}), preset: asrPreset, asr_preset: asrPreset },
    translation: { ...defaultConfig.translation, ...(remote.translation ?? {}) },
    llm_profiles: remote.llm_profiles?.length ? remote.llm_profiles : defaultConfig.llm_profiles,
  };
}

export function normalizeTask(record: Partial<TaskRecord>): TaskRecord {
  const progressObject =
    typeof record.progress === "object" && record.progress !== null
      ? (record.progress as {
          overall_progress?: number;
          stage_progress?: number;
          stage_detail?: string;
          total_segments?: number;
          translated_count?: number;
          processed_seconds?: number | null;
          duration_seconds?: number | null;
        })
      : undefined;
  const progressValue =
    typeof record.progress === "number"
      ? record.progress
      : typeof progressObject?.overall_progress === "number"
        ? progressObject.overall_progress
        : typeof record.overall_progress === "number"
          ? record.overall_progress
          : 0;
  return {
    id: String(record.id ?? (record as { task_id?: string }).task_id ?? crypto.randomUUID()),
    status: record.status ?? "queued",
    ...record,
    progress: progressValue,
    overall_progress: progressValue,
    stage_progress: progressObject?.stage_progress ?? record.stage_progress ?? progressValue,
    stage_detail: progressObject?.stage_detail ?? record.stage_detail,
    total_segments: progressObject?.total_segments ?? record.total_segments,
    translated_count: progressObject?.translated_count ?? record.translated_count,
    processed_seconds: progressObject?.processed_seconds ?? record.processed_seconds,
    duration_seconds: progressObject?.duration_seconds ?? record.duration_seconds,
  };
}
