import { ChevronDown, ChevronUp, Clapperboard, Eye, EyeOff, Loader2, Plus, Save, Settings2, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { AppConfig, ContentProfile, LlmProfile } from "../api/types";
import { asrPresets, languages, normalizeWorkflowMode, resolveAsrPreset } from "../ui/taskHelpers";

const providerLabels: Record<string, string> = {
  local_ct2: "本地 CT2",
  openai_compatible: "OpenAI ChatCompletions",
  "openai-completions": "OpenAI ChatCompletions",
};

function isRemoteProvider(provider: string) {
  return provider === "openai_compatible" || provider === "openai-completions";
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
  const [expandedProfiles, setExpandedProfiles] = useState<Set<string>>(new Set());
  const [visibleKeys, setVisibleKeys] = useState<Set<string>>(new Set());

  useEffect(() => {
    if (!profileDraftDirty) setProfileDrafts(config.llm_profiles);
  }, [config.llm_profiles, profileDraftDirty]);

  const committedProfileIds = useMemo(() => new Set(config.llm_profiles.map((profile) => profile.id)), [config.llm_profiles]);
  function updateConfig(producer: (current: AppConfig) => AppConfig) {
    setConfig(producer(config));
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
      api_key: "",
      base_url: "https://api.deepseek.com",
      region: "",
      thinking: "disabled",
      reasoning_effort: "",
      timeout: 60,
      system_prompt: "",
      enabled: false,
    }]);
  }

  async function save() {
    const profileIds = new Set(profileDrafts.map((profile) => profile.id));
    const nextConfig = {
      ...config,
      llm_profiles: profileDrafts,
      translation: {
        ...config.translation,
        primary_profile: profileIds.has(config.translation.primary_profile) ? config.translation.primary_profile : "",
        fallback_chain: config.translation.fallback_chain.filter((id) => profileIds.has(id)),
      },
    };
    setSaving(true);
    try {
      await onSave(nextConfig);
      setProfileDraftDirty(false);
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

      <div className="profile-list">
        <div className="list-header"><div className="subheading">LLM 翻译 Profile</div><button className="add-profile-btn" type="button" onClick={addProfile}><Plus size={16} />新增</button></div>
        {profileDrafts.map((profile) => {
          const expanded = expandedProfiles.has(profile.id);
          const keyVisible = visibleKeys.has(profile.id);
          return (
            <div className="profile-card" key={profile.id}>
              <div className="profile-card-header" onClick={() => toggleSet(setExpandedProfiles, profile.id)}>
                <div className="profile-card-summary"><span className="provider-badge">{providerLabels[profile.provider] ?? profile.provider}</span><strong>{profile.name}</strong><span className="profile-model-hint">{profile.model || "未设置模型"}</span>{!committedProfileIds.has(profile.id) ? <span className="profile-model-hint">未保存</span> : null}</div>
                <div className="profile-card-actions">
                  {profile.id !== "deepseek_flash" ? <button className="icon-button" type="button" onClick={(event) => { event.stopPropagation(); setProfileDraftDirty(true); setProfileDrafts((current) => current.filter((item) => item.id !== profile.id)); }} aria-label="删除 Profile"><Trash2 size={14} /></button> : null}
                  {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </div>
              </div>
              {expanded ? (
                <div className="profile-card-body">
                  <label className="field"><span>名称</span><input value={profile.name} onChange={(event) => updateProfile(profile.id, { name: event.target.value })} /></label>
                  <label className="field"><span>翻译引擎</span><select value={profile.provider} disabled={profile.id === "deepseek_flash"} onChange={(event) => updateProfile(profile.id, { provider: event.target.value, api: event.target.value })}>{Object.entries(providerLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
                  <label className="field"><span>{profile.id === "deepseek_flash" ? "DeepSeek 模型 ID" : "模型 ID"}</span><input value={profile.model ?? ""} onChange={(event) => updateProfile(profile.id, { model: event.target.value })} placeholder={profile.provider === "local_ct2" ? "nllb-200-distilled-600m-ct2" : "deepseek-v4-flash"} /></label>
                  {isRemoteProvider(profile.provider) ? <>
                    <label className="field"><span>API Key</span><div className="path-row"><input type={keyVisible ? "text" : "password"} value={profile.api_key ?? ""} onChange={(event) => updateProfile(profile.id, { api_key: event.target.value })} placeholder="sk-..." /><button className="icon-button" type="button" onClick={() => toggleSet(setVisibleKeys, profile.id)} aria-label={keyVisible ? "隐藏密钥" : "显示密钥"}>{keyVisible ? <EyeOff size={16} /> : <Eye size={16} />}</button></div></label>
                    <label className="field"><span>API 地址</span><input value={profile.base_url ?? ""} onChange={(event) => updateProfile(profile.id, { base_url: event.target.value })} placeholder="https://api.deepseek.com" /></label>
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
