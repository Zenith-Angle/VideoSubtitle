import {
  ChevronDown,
  ChevronUp,
  Clapperboard,
  Eye,
  EyeOff,
  Loader2,
  Network,
  Plus,
  Save,
  Settings2,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import type { AppConfig, ContentProfile, LlmProfile } from "../api/types";
import { asrPresets, languages, normalizeWorkflowMode, resolveAsrPreset } from "../ui/taskHelpers";

const providerLabels: Record<string, string> = {
  local_ct2: "本地 CT2",
  openai_compatible: "OpenAI ChatCompletions",
  "openai-completions": "OpenAI ChatCompletions",
};

type ProfileTestState = { status: "idle" | "testing" | "success" | "error"; message?: string };

function isRemoteProvider(provider: string) {
  return provider === "openai_compatible" || provider === "openai-completions";
}

function profileForSave(profile: LlmProfile): LlmProfile {
  const { api_key_configured: _apiKeyConfigured, credential_source: _credentialSource, ...writableProfile } = profile;
  const nextProfile = { ...writableProfile };

  // Older backends returned a masked key. It means retain, not replace it with stars.
  if (nextProfile.api_key === "********" || nextProfile.auth_mode === "none") {
    delete nextProfile.api_key;
  }
  return nextProfile;
}

export function ConfigPanel({ config, contentProfile, setContentProfile, setConfig, onSave }: {
  config: AppConfig;
  contentProfile: ContentProfile;
  setContentProfile: (profile: ContentProfile) => void;
  setConfig: (config: AppConfig) => void;
  onSave: (config: AppConfig) => Promise<void>;
}) {
  const [saving, setSaving] = useState(false);
  const [profileDrafts, setProfileDrafts] = useState<LlmProfile[]>(config.llm_profiles);
  const [profileDraftDirty, setProfileDraftDirty] = useState(false);
  const [configDraftDirty, setConfigDraftDirty] = useState(false);
  const [expandedProfiles, setExpandedProfiles] = useState<Set<string>>(new Set());
  const [visibleKeys, setVisibleKeys] = useState<Set<string>>(new Set());
  const [testStates, setTestStates] = useState<Record<string, ProfileTestState>>({});

  useEffect(() => {
    if (!profileDraftDirty) setProfileDrafts(config.llm_profiles);
  }, [config.llm_profiles, profileDraftDirty]);

  const committedProfileIds = useMemo(() => new Set(config.llm_profiles.map((profile) => profile.id)), [config.llm_profiles]);
  const translationProfiles = useMemo(
    () => profileDrafts.filter((profile) => isRemoteProvider(profile.provider)),
    [profileDrafts],
  );
  const hasUnsavedChanges = profileDraftDirty || configDraftDirty;

  function updateConfig(producer: (current: AppConfig) => AppConfig) {
    setConfig(producer(config));
    setConfigDraftDirty(true);
  }

  function updateProfile(id: string, patch: Partial<LlmProfile>) {
    setProfileDraftDirty(true);
    setProfileDrafts((current) => current.map((profile) => profile.id === id ? { ...profile, ...patch } : profile));
  }

  function toggleSet(setter: React.Dispatch<React.SetStateAction<Set<string>>>, id: string) {
    setter((current) => {
      const next = new Set(current);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  }

  function addProfile() {
    setProfileDraftDirty(true);
    setProfileDrafts((current) => [...current, {
      id: `profile-${Date.now()}`,
      name: "新 Profile",
      provider: "openai-completions",
      api: "openai-completions",
      model: "",
      base_url: "https://api.example.com/v1",
      auth_mode: "bearer",
      allow_insecure_http: false,
      api_key_env: "",
      request_retries: 2,
      region: "",
      thinking: "disabled",
      reasoning_effort: "",
      timeout: 60,
      system_prompt: "",
      enabled: false,
    }]);
  }

  function removeProfile(id: string) {
    setProfileDraftDirty(true);
    setProfileDrafts((current) => current.filter((profile) => profile.id !== id));
  }

  function setPrimaryProfile(primaryProfile: string) {
    updateConfig((current) => ({
      ...current,
      translation: {
        ...current.translation,
        primary_profile: primaryProfile,
        fallback_chain: current.translation.fallback_chain.filter((id) => id !== primaryProfile),
      },
    }));
  }

  function addFallback() {
    const usedIds = new Set([config.translation.primary_profile, ...config.translation.fallback_chain]);
    const nextProfile = translationProfiles.find((profile) => !usedIds.has(profile.id));
    if (!nextProfile) return;
    updateConfig((current) => ({
      ...current,
      translation: { ...current.translation, fallback_chain: [...current.translation.fallback_chain, nextProfile.id] },
    }));
  }

  function updateFallback(index: number, profileId: string) {
    updateConfig((current) => {
      const fallbackChain = [...current.translation.fallback_chain];
      fallbackChain[index] = profileId;
      return {
        ...current,
        translation: {
          ...current.translation,
          fallback_chain: fallbackChain.filter((id, itemIndex) => id !== current.translation.primary_profile && fallbackChain.indexOf(id) === itemIndex),
        },
      };
    });
  }

  function moveFallback(index: number, direction: -1 | 1) {
    updateConfig((current) => {
      const destination = index + direction;
      if (destination < 0 || destination >= current.translation.fallback_chain.length) return current;
      const fallbackChain = [...current.translation.fallback_chain];
      [fallbackChain[index], fallbackChain[destination]] = [fallbackChain[destination], fallbackChain[index]];
      return { ...current, translation: { ...current.translation, fallback_chain: fallbackChain } };
    });
  }

  function removeFallback(index: number) {
    updateConfig((current) => ({
      ...current,
      translation: { ...current.translation, fallback_chain: current.translation.fallback_chain.filter((_, itemIndex) => itemIndex !== index) },
    }));
  }

  async function testProfile(profile: LlmProfile) {
    setExpandedProfiles((current) => new Set(current).add(profile.id));
    setTestStates((current) => ({ ...current, [profile.id]: { status: "testing" } }));
    try {
      const result = await api.testLlmProfile(profile.id, config.backend_url);
      const details = [result.message, result.latency_ms !== undefined ? `${result.latency_ms} ms` : ""].filter(Boolean).join(" · ");
      setTestStates((current) => ({ ...current, [profile.id]: { status: result.ok ? "success" : "error", message: details } }));
    } catch (error) {
      setTestStates((current) => ({
        ...current,
        [profile.id]: { status: "error", message: error instanceof Error ? error.message : "测试连接失败" },
      }));
    }
  }

  async function save() {
    const profileIds = new Set(profileDrafts.map((profile) => profile.id));
    const firstProfileId = profileDrafts[0]?.id ?? "";
    const primaryProfile = profileIds.has(config.translation.primary_profile)
      ? config.translation.primary_profile
      : firstProfileId;
    const fallbackChain = config.translation.fallback_chain.filter(
      (id, index, chain) => profileIds.has(id) && id !== primaryProfile && chain.indexOf(id) === index,
    );
    const nextConfig: AppConfig = {
      ...config,
      llm_profiles: profileDrafts.map(profileForSave),
      translation: { ...config.translation, primary_profile: primaryProfile, fallback_chain: fallbackChain },
    };
    setSaving(true);
    try {
      await onSave(nextConfig);
      setProfileDraftDirty(false);
      setConfigDraftDirty(false);
      setProfileDrafts(nextConfig.llm_profiles);
    } catch {
      // useBackend owns the visible error banner; keep drafts dirty so retry is lossless.
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="panel config-panel">
      <div className="section-heading"><Settings2 size={18} /><h2>配置</h2></div>
      <div className="workflow-setting">
        <span className="subheading">默认工作流</span>
        <div className="segmented workflow-segmented" aria-label="默认工作流">
          {(["basic", "advanced"] as const).map((workflowMode) => (
            <button
              key={workflowMode}
              className={normalizeWorkflowMode(config.workflow?.mode) === workflowMode ? "active" : ""}
              onClick={() => updateConfig((current) => ({ ...current, workflow: { ...current.workflow, mode: workflowMode } }))}
              type="button"
            >
              {workflowMode === "basic" ? "基础" : "进阶"}
            </button>
          ))}
        </div>
      </div>
      <div className="content-label-setting">
        <span className="subheading">内容标签</span>
        <div className="content-label-list" aria-label="内容标签">
          <button
            className={contentProfile === "jav" ? "active" : ""}
            type="button"
            aria-label="JAV 内容标签"
            aria-pressed={contentProfile === "jav"}
            onClick={() => setContentProfile(contentProfile === "jav" ? "general" : "jav")}
          >
            <Clapperboard size={13} aria-hidden="true" />
            JAV
          </button>
        </div>
      </div>
      <div className="config-grid">
        <label className="field"><span>当前后端地址</span><input value={config.backend_url} readOnly aria-readonly="true" /></label>
        <label className="field"><span>模型目录</span><input value={config.paths.model_dir} onChange={(event) => updateConfig((current) => ({ ...current, paths: { ...current.paths, model_dir: event.target.value } }))} /></label>
        <label className="field">
          <span>默认 ASR Preset</span>
          <select value={resolveAsrPreset(config).value} onChange={(event) => {
            const preset = asrPresets.find((item) => item.value === event.target.value) ?? asrPresets[0];
            updateConfig((current) => ({ ...current, asr: { ...current.asr, preset: preset.value, asr_preset: preset.value, engine: preset.engine, model: preset.model } }));
          }}>
            {asrPresets.map((preset) => <option key={preset.value} value={preset.value}>{preset.label}</option>)}
          </select>
        </label>
        <label className="field"><span>默认识别语言</span><select value={config.translation.source_language} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, source_language: event.target.value } }))}>{languages.map((language) => <option key={language.value} value={language.value}>{language.label}</option>)}</select></label>
        <label className="field"><span>目标语言</span><select value={config.translation.target_language} onChange={(event) => updateConfig((current) => ({ ...current, translation: { ...current.translation, target_language: event.target.value } }))}>{languages.filter((language) => language.value !== "auto").map((language) => <option key={language.value} value={language.value}>{language.label}</option>)}</select></label>
      </div>

      <div className="fallback-editor">
        <div className="list-header"><div className="subheading">翻译链路</div></div>
        <label className="field"><span>主要翻译 Profile</span><select aria-label="主要翻译 Profile" value={config.translation.primary_profile} onChange={(event) => setPrimaryProfile(event.target.value)}>{translationProfiles.map((profile) => <option key={profile.id} value={profile.id}>{profile.name || profile.id}</option>)}</select></label>
        <div className="fallback-list" aria-label="备用翻译 Profile">
          {config.translation.fallback_chain.map((profileId, index) => (
            <div className="fallback-row" key={`${profileId}-${index}`}>
              <span>{index + 1}</span>
              <select aria-label={`备用 Profile ${index + 1}`} value={profileId} onChange={(event) => updateFallback(index, event.target.value)}>
                {translationProfiles.filter((profile) => profile.id !== config.translation.primary_profile).map((profile) => <option key={profile.id} value={profile.id}>{profile.name || profile.id}</option>)}
              </select>
              <button className="icon-button" type="button" aria-label="上移备用 Profile" onClick={() => moveFallback(index, -1)} disabled={index === 0}><ChevronUp size={15} /></button>
              <button className="icon-button" type="button" aria-label="下移备用 Profile" onClick={() => moveFallback(index, 1)} disabled={index === config.translation.fallback_chain.length - 1}><ChevronDown size={15} /></button>
              <button type="button" aria-label="移除备用 Profile" onClick={() => removeFallback(index)}>移除</button>
            </div>
          ))}
          <button className="add-profile-btn" type="button" onClick={addFallback} disabled={translationProfiles.length <= config.translation.fallback_chain.length + 1}><Plus size={15} />添加备用</button>
        </div>
      </div>

      <div className="profile-list">
        <div className="list-header"><div className="subheading">LLM 翻译 Profile</div><button className="add-profile-btn" type="button" onClick={addProfile}><Plus size={16} />新增</button></div>
        {profileDrafts.map((profile) => {
          const expanded = expandedProfiles.has(profile.id);
          const keyVisible = visibleKeys.has(profile.id);
          const saved = committedProfileIds.has(profile.id);
          const testState = testStates[profile.id] ?? { status: "idle" };
          const usesNoKey = profile.auth_mode === "none";
          const credentialStatus = usesNoKey
            ? "无需密钥"
            : profile.credential_source === "environment" ? "使用环境变量" : profile.api_key_configured ? "已配置密钥" : "未配置密钥";
          return (
            <div className="profile-card" key={profile.id}>
              <div className="profile-card-header" onClick={() => toggleSet(setExpandedProfiles, profile.id)}>
                <div className="profile-card-summary"><span className="provider-badge">{providerLabels[profile.provider] ?? profile.provider}</span><strong>{profile.name}</strong><span className="profile-model-hint">{profile.model || "未设置模型"}</span>{!saved ? <span className="profile-model-hint">未保存</span> : null}</div>
                <div className="profile-card-actions">
                  {saved && isRemoteProvider(profile.provider) ? <button className="test-profile-button" type="button" onClick={(event) => { event.stopPropagation(); void testProfile(profile); }} disabled={hasUnsavedChanges || testState.status === "testing"} title={hasUnsavedChanges ? "请先保存配置" : "发送真实短探针，可能产生费用"}>{testState.status === "testing" ? <Loader2 size={14} className="spin" /> : <Network size={14} />}测试连接（可能计费）</button> : null}
                  {profile.id !== "deepseek_flash" ? <button className="icon-button" type="button" onClick={(event) => { event.stopPropagation(); removeProfile(profile.id); }} aria-label="删除 Profile"><Trash2 size={14} /></button> : null}
                  {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </div>
              </div>
              {expanded ? (
                <div className="profile-card-body">
                  {testState.status !== "idle" ? <div className={`profile-test-status ${testState.status}`} role="status">{testState.message || "正在测试连接"}</div> : null}
                  <label className="field"><span>名称</span><input value={profile.name} onChange={(event) => updateProfile(profile.id, { name: event.target.value })} /></label>
                  <label className="field"><span>翻译引擎</span><select value={profile.provider} disabled={profile.id === "deepseek_flash"} onChange={(event) => updateProfile(profile.id, { provider: event.target.value, api: event.target.value })}>{Object.entries(providerLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
                  <label className="field"><span>{profile.id === "deepseek_flash" ? "DeepSeek 模型 ID" : "模型 ID"}</span><input value={profile.model ?? ""} onChange={(event) => updateProfile(profile.id, { model: event.target.value })} placeholder={profile.provider === "local_ct2" ? "nllb-200-distilled-600m-ct2" : "deepseek-v4-flash"} /></label>
                  {isRemoteProvider(profile.provider) ? <>
                    <label className="field"><span>鉴权方式</span><select value={profile.auth_mode ?? "bearer"} onChange={(event) => updateProfile(profile.id, { auth_mode: event.target.value as LlmProfile["auth_mode"] })}><option value="bearer">Bearer API Key</option><option value="none">无需 API Key</option></select></label>
                    {usesNoKey ? <div className="credential-status">无需 API Key；保存时不会发送密钥字段。</div> : <>
                      <label className="field"><span>API Key <em className="credential-status">{credentialStatus}</em></span><div className="path-row key-row"><input type={keyVisible ? "text" : "password"} value={profile.api_key ?? ""} onChange={(event) => updateProfile(profile.id, { api_key: event.target.value })} placeholder={profile.api_key_configured ? "已配置，留空则保留" : "sk-..."} autoComplete="off" /><button className="icon-button" type="button" onClick={() => toggleSet(setVisibleKeys, profile.id)} aria-label={keyVisible ? "隐藏密钥" : "显示密钥"}>{keyVisible ? <EyeOff size={16} /> : <Eye size={16} />}</button><button className="icon-button" type="button" onClick={() => updateProfile(profile.id, { api_key: null })} aria-label="清除密钥" title="清除已保存的密钥"><X size={16} /></button></div></label>
                      <label className="field"><span>API Key 环境变量（可选）</span><input value={profile.api_key_env ?? ""} onChange={(event) => updateProfile(profile.id, { api_key_env: event.target.value })} placeholder="DEEPSEEK_API_KEY" autoComplete="off" /></label>
                    </>}
                    <label className="field"><span>API 地址</span><input value={profile.base_url ?? ""} onChange={(event) => updateProfile(profile.id, { base_url: event.target.value })} placeholder="https://api.example.com/v1" /></label>
                    <label className="switch-field"><span>允许不安全的本地 HTTP</span><input type="checkbox" checked={profile.allow_insecure_http ?? false} onChange={(event) => updateProfile(profile.id, { allow_insecure_http: event.target.checked })} /></label>
                    <label className="field"><span>请求重试 (0-5)</span><input type="number" min={0} max={5} value={profile.request_retries ?? 2} onChange={(event) => updateProfile(profile.id, { request_retries: Math.min(5, Math.max(0, Number(event.target.value) || 0)) })} /></label>
                    <label className="field"><span>Thinking 模式</span><select value={profile.thinking ?? ""} onChange={(event) => updateProfile(profile.id, { thinking: event.target.value as LlmProfile["thinking"] })}><option value="">不发送</option><option value="disabled">关闭</option><option value="enabled">开启</option></select></label>
                    <label className="field"><span>Reasoning effort</span><select value={profile.reasoning_effort ?? ""} onChange={(event) => updateProfile(profile.id, { reasoning_effort: event.target.value as LlmProfile["reasoning_effort"] })}><option value="">不发送</option><option value="high">high</option><option value="max">max</option></select></label>
                  </> : null}
                  <label className="field"><span>超时 (秒)</span><input type="number" min={5} max={600} value={profile.timeout ?? 60} onChange={(event) => updateProfile(profile.id, { timeout: Number(event.target.value) || 60 })} /></label>
                  {isRemoteProvider(profile.provider) ? <label className="field"><span>系统提示词（留空使用默认）</span><textarea rows={4} value={profile.system_prompt ?? ""} onChange={(event) => updateProfile(profile.id, { system_prompt: event.target.value })} placeholder="留空将使用内置的字幕翻译专家提示词" /></label> : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
      <button className="primary-action" type="button" onClick={save} disabled={saving}>{saving ? <Loader2 size={18} className="spin" /> : <Save size={18} />}保存配置</button>
    </section>
  );
}
