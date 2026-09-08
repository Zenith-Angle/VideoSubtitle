import type {
  AppConfig,
  CredentialAction,
  GlobalConfigPatch,
  LlmProfile,
  TranslationServicesState,
} from "../api/types";

export function isRemoteService(profile: LlmProfile): boolean {
  return profile.provider === "openai_compatible" || profile.provider === "openai-completions";
}

export function translationServicePayload(profile: LlmProfile): Record<string, unknown> {
  return {
    display_name: profile.name.trim(),
    model_name: (profile.model_name || profile.model || "").trim(),
    provider: "openai-completions",
    api: "openai-completions",
    model_id: (profile.model || "").trim(),
    base_url: (profile.base_url || "").trim(),
    auth_mode: profile.auth_mode || "bearer",
    api_key_env: (profile.api_key_env || "").trim(),
    allow_insecure_http: Boolean(profile.allow_insecure_http),
    request_retries: profile.request_retries ?? 2,
    max_cues_per_request: profile.max_cues_per_request ?? 80,
    max_request_chars: profile.max_request_chars ?? 48_000,
    max_output_tokens: profile.max_output_tokens ?? 8_192,
    thinking: profile.thinking ?? "disabled",
    reasoning_effort: profile.reasoning_effort ?? "",
    timeout: profile.timeout ?? 60,
    system_prompt: profile.system_prompt ?? "",
  };
}

function secretMarker(value: string): string {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return `${value.length}:${(hash >>> 0).toString(16)}`;
}

export function translationServiceFingerprint(
  profile: LlmProfile,
  credentialAction: CredentialAction,
  apiKey: string,
): string {
  return JSON.stringify({
    provider: "openai-completions",
    model_id: (profile.model || "").trim(),
    base_url: (profile.base_url || "").trim(),
    auth_mode: profile.auth_mode || "bearer",
    api_key_env: (profile.api_key_env || "").trim(),
    allow_insecure_http: Boolean(profile.allow_insecure_http),
    timeout: profile.timeout ?? 60,
    max_cues_per_request: profile.max_cues_per_request ?? 80,
    max_request_chars: profile.max_request_chars ?? 48_000,
    max_output_tokens: profile.max_output_tokens ?? 8_192,
    thinking: profile.thinking || "",
    reasoning_effort: profile.reasoning_effort || "",
    system_prompt: profile.system_prompt || "",
    request_retries: profile.request_retries ?? 2,
    credential_action: credentialAction,
    credential_marker: credentialAction === "replace" ? secretMarker(apiKey) : "",
  });
}

export function mergeTranslationServices(
  config: AppConfig,
  state: TranslationServicesState,
): AppConfig {
  return {
    ...config,
    llm_profiles: state.services,
    translation: {
      ...config.translation,
      primary_profile: state.primary_service,
      fallback_chain: state.fallback_chain,
    },
  };
}

export function globalConfigPatch(config: AppConfig): GlobalConfigPatch {
  const { primary_profile: _primary, fallback_chain: _fallback, ...translation } = config.translation;
  return {
    workflow: config.workflow,
    paths: config.paths,
    asr: config.asr,
    translation,
  };
}

export function createTranslationServiceDraft(): LlmProfile {
  return {
    id: `service-${Date.now()}`,
    name: "",
    provider: "openai-completions",
    api: "openai-completions",
    model_name: "",
    model: "",
    base_url: "",
    auth_mode: "bearer",
    api_key_env: "",
    allow_insecure_http: false,
    request_retries: 2,
    max_cues_per_request: 80,
    max_request_chars: 48_000,
    max_output_tokens: 8_192,
    thinking: "disabled",
    reasoning_effort: "",
    timeout: 60,
    system_prompt: "",
    enabled: false,
  };
}

export function validateTranslationService(profile: LlmProfile, credentialAction: CredentialAction, apiKey: string): string[] {
  const errors: string[] = [];
  if (!profile.name.trim()) errors.push("请填写服务名称");
  if (!(profile.model || "").trim()) errors.push("请填写模型 ID");
  if (!(profile.base_url || "").trim()) errors.push("请填写 Base URL");
  if (
    profile.auth_mode !== "none"
    && credentialAction === "replace"
    && !apiKey.trim()
    && !(profile.api_key_env || "").trim()
  ) {
    errors.push("请填写 API Key 或环境变量名");
  }
  return errors;
}
