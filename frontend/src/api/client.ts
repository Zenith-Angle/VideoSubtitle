import type {
  AppConfig,
  GlobalConfigPatch,
  HealthResponse,
  LlmProfileTestResponse,
  LocalPathBrowseRequest,
  LocalPathBrowseResponse,
  LogEntry,
  ModelStatus,
  SubtitleTaskRequest,
  TaskRecord,
  TranslationServiceMutation,
  TranslationServicesState,
  TranslationServiceTestRequest,
} from "./types";

const DEFAULT_BACKEND_URL = "http://127.0.0.1:18923";
const SESSION_HEADER = "X-VideoSubtitle-Token";
const DEFAULT_WORKFLOW_MODE = "single_track" as const;
let sessionToken = "";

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
  workflow: {
    mode: DEFAULT_WORKFLOW_MODE,
  },
  paths: {
    model_dir: "models",
    output_dir: "",
  },
  asr: {
    preset: "large-v3",
    asr_preset: "large-v3",
    engine: "faster-whisper",
    model: "large-v3",
    language: "auto",
    device: "auto",
    compute_type: "auto",
  },
  translation: {
    enabled: true,
    context_cues: 8,
    instructions: "",
    glossary: {},
    source_language: "auto",
    target_language: "zh",
    primary_profile: "deepseek_flash",
    fallback_chain: [],
    style: "faithful",
    batch_size: 24,
    max_batch_chars: 0,
    context_before: 0,
    context_after: 0,
    context_strategy: "off",
    scene_gap_seconds: 30,
    max_retries: 2,
    subtitle_planning: {
      enabled: false,
      preprocess_enabled: false,
      postprocess_enabled: false,
      predictive_completion: false,
      repair_threshold: 0.85,
      completion_threshold: 0.92,
      predictive_threshold: 0.97,
      max_expansion_ratio: 2.5,
      min_gap_ms: 20,
      min_duration_ms: 500,
      suspicious_short_duration_ms: 3000,
      max_window_cues: 40,
      merge_candidate_gap_cues: 6,
    },
  },
  llm_profiles: [
    {
      id: "deepseek_flash",
      name: "DeepSeek Flash",
      provider: "openai-completions",
      api: "openai-completions",
      model: "deepseek-v4.1-flash-expires-on-0910",
      base_url: "https://api.deepseek.com",
      auth_mode: "bearer",
      allow_insecure_http: false,
      api_key_env: "",
      request_retries: 2,
      max_cues_per_request: 80,
      max_request_chars: 48_000,
      max_output_tokens: 8_192,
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
      base_url: "",
      auth_mode: "none",
      allow_insecure_http: false,
      api_key_env: "",
      request_retries: 0,
      timeout: 180,
      enabled: true,
    },
  ],
};

const jsonHeaders = { "Content-Type": "application/json" };
// Quality-first fallback for legacy configs that only expose engine/model.
// Explicit task or global presets still win over this fallback.
const DEFAULT_ASR_PRESET = "large-v3";

export function setSessionToken(token: string) {
  sessionToken = token;
}

export function getSessionToken() {
  return sessionToken;
}

export async function bootstrapSession(backendUrl = DEFAULT_BACKEND_URL): Promise<string> {
  const response = await fetch(`${backendUrl}/api/session`);
  if (!response.ok) {
    throw new ApiError(`无法建立安全会话: ${response.status}`, response.status);
  }
  const payload = (await response.json()) as { token?: string };
  if (!payload.token) {
    throw new ApiError("后端未返回安全会话凭据");
  }
  setSessionToken(payload.token);
  return payload.token;
}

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

async function authorizedFetch(path: string, init?: RequestInit, backendUrl = DEFAULT_BACKEND_URL, retried = false): Promise<Response> {
  if (path !== "/api/health" && !sessionToken) {
    await bootstrapSession(backendUrl);
  }
  const response = await fetch(`${backendUrl}${path}`, {
    ...init,
    headers: {
      ...(sessionToken ? { [SESSION_HEADER]: sessionToken } : {}),
      ...(init?.headers ?? {}),
    },
  });

  if (response.status === 401 && !retried) {
    sessionToken = "";
    await bootstrapSession(backendUrl);
    return authorizedFetch(path, init, backendUrl, true);
  }

  return response;
}

async function responseErrorMessage(response: Response, fallback: string): Promise<string> {
  const text = await response.text().catch(() => "");
  if (!text) {
    return fallback;
  }
  try {
    const payload = JSON.parse(text) as { detail?: unknown };
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail;
    }
    if (Array.isArray(payload.detail)) {
      const messages = payload.detail
        .map((item) => (typeof item === "object" && item !== null && "msg" in item ? String(item.msg) : ""))
        .filter(Boolean);
      if (messages.length) {
        return messages.join("；");
      }
    }
  } catch {
    // Non-JSON errors are already suitable for display.
  }
  return text;
}

async function request<T>(path: string, init?: RequestInit, backendUrl = DEFAULT_BACKEND_URL): Promise<T> {
  const response = await authorizedFetch(path, {
    ...init,
    headers: { ...jsonHeaders, ...(init?.headers ?? {}) },
  }, backendUrl);

  if (!response.ok) {
    throw new ApiError(await responseErrorMessage(response, `请求失败: ${response.status}`), response.status);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

function responseFilename(response: Response, fallback: string): string {
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const encoded = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
  if (encoded) {
    try {
      return decodeURIComponent(encoded);
    } catch {
      return fallback;
    }
  }
  return disposition.match(/filename="?([^";]+)"?/i)?.[1] ?? fallback;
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
  browseLocalPaths(payload: LocalPathBrowseRequest, backendUrl?: string) {
    return request<LocalPathBrowseResponse>("/api/local-paths/browse", {
      method: "POST",
      body: JSON.stringify(payload),
    }, backendUrl);
  },
  async downloadArtifact(taskId: string, kind: "original" | "translated" | "draft" | "review", backendUrl?: string) {
    const response = await authorizedFetch(
      `/api/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeURIComponent(kind)}`,
      undefined,
      backendUrl,
    );
    if (!response.ok) {
      throw new ApiError(await responseErrorMessage(response, `下载失败: ${response.status}`), response.status);
    }
    return {
      blob: await response.blob(),
      filename: responseFilename(response, `${kind}.srt`),
    };
  },
  pauseTask(taskId: string, backendUrl?: string) {
    return request<TaskRecord>(`/api/tasks/${encodeURIComponent(taskId)}/pause`, { method: "POST" }, backendUrl);
  },
  resumeTask(taskId: string, backendUrl?: string) {
    return request<TaskRecord>(`/api/tasks/${encodeURIComponent(taskId)}/resume`, { method: "POST" }, backendUrl);
  },
  agentCues(taskId: string, offset = 0, backendUrl?: string) {
    return request<{total: number; entries: import('./types').AgentCue[]}>(`/api/tasks/${encodeURIComponent(taskId)}/agent/cues?offset=${offset}`, undefined, backendUrl);
  },
  editAgentCue(taskId: string, cueId: number, text: string, backendUrl?: string) {
    return request(`/api/tasks/${encodeURIComponent(taskId)}/agent/cues`, { method: 'POST', body: JSON.stringify({cue_id: cueId, text}) }, backendUrl);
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
  saveGlobalConfig(config: GlobalConfigPatch, backendUrl?: string) {
    return request<AppConfig>("/api/config/global", {
      method: "PUT",
      body: JSON.stringify(config),
    }, backendUrl);
  },
  testTranslationService(payload: TranslationServiceTestRequest, backendUrl?: string) {
    return request<LlmProfileTestResponse>("/api/config/llm/services/test", {
      method: "POST",
      body: JSON.stringify(payload),
    }, backendUrl);
  },
  saveTranslationService(serviceId: string, payload: TranslationServiceMutation, backendUrl?: string) {
    return request<TranslationServicesState>(`/api/config/llm/services/${encodeURIComponent(serviceId)}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }, backendUrl);
  },
  deleteTranslationService(serviceId: string, backendUrl?: string) {
    return request<TranslationServicesState>(`/api/config/llm/services/${encodeURIComponent(serviceId)}`, {
      method: "DELETE",
    }, backendUrl);
  },
  setTranslationServiceChain(chain: string[], backendUrl?: string) {
    return request<TranslationServicesState>("/api/config/llm/services/chain", {
      method: "PUT",
      body: JSON.stringify({ chain }),
    }, backendUrl);
  },
  testLlmProfile(profileId: string, backendUrl?: string) {
    return request<LlmProfileTestResponse>(`/api/config/llm/profiles/${encodeURIComponent(profileId)}/test`, {
      method: "POST",
      body: JSON.stringify({ acknowledge_cost: true }),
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

type AppConfigPatch = Omit<Partial<AppConfig>, "asr" | "paths" | "translation" | "workflow"> & {
  paths?: Partial<AppConfig["paths"]>;
  asr?: Partial<AppConfig["asr"]>;
  translation?: Partial<AppConfig["translation"]>;
  workflow?: Partial<AppConfig["workflow"]>;
};

export function mergeConfig(remote?: AppConfigPatch): AppConfig {
  if (!remote) {
    return defaultConfig;
  }

  const asrPreset = inferAsrPreset(remote.asr);
  const workflowMode = "single_track";

  return {
    ...defaultConfig,
    ...remote,
    workflow: { ...defaultConfig.workflow, ...(remote.workflow ?? {}), mode: workflowMode },
    paths: { ...defaultConfig.paths, ...(remote.paths ?? {}) },
    asr: { ...defaultConfig.asr, ...(remote.asr ?? {}), preset: asrPreset, asr_preset: asrPreset },
    translation: { ...defaultConfig.translation, ...(remote.translation ?? {}) },
    llm_profiles: remote.llm_profiles?.length ? remote.llm_profiles : defaultConfig.llm_profiles,
  };
}

export function normalizeTask(record: Partial<TaskRecord>): TaskRecord {
  const workflowMode = record.workflow_mode ?? (
    typeof record.processing_summary?.workflow_mode === "string" ? record.processing_summary.workflow_mode : undefined
  );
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
    name: record.name ?? (record as { file_path?: string }).file_path?.split(/[\\/]/).pop(),
    input_path: record.input_path ?? (record as { file_path?: string }).file_path,
    status: record.status ?? "queued",
    ...record,
    workflow_mode: workflowMode,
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
