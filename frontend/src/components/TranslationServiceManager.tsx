import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Network,
  Pencil,
  Plus,
  Server,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type {
  AppConfig,
  CredentialAction,
  LlmProfile,
  LlmProfileTestResponse,
  TranslationServiceMutation,
  TranslationServicesState,
  TranslationServiceTestRequest,
} from "../api/types";
import {
  createTranslationServiceDraft,
  isRemoteService,
  translationServiceFingerprint,
  translationServicePayload,
  validateTranslationService,
} from "../ui/translationServices";

export interface TranslationServiceActions {
  test: (payload: TranslationServiceTestRequest) => Promise<LlmProfileTestResponse>;
  save: (serviceId: string, payload: TranslationServiceMutation) => Promise<TranslationServicesState>;
  delete: (serviceId: string) => Promise<TranslationServicesState>;
  setChain: (chain: string[]) => Promise<TranslationServicesState>;
}

type TestRecord = {
  fingerprint: string;
  status: "testing" | "success" | "error";
  message: string;
};

type EditorState = {
  mode: "create" | "edit";
  draft: LlmProfile;
  credentialAction: CredentialAction;
  apiKey: string;
};

function credentialLabel(profile: LlmProfile): string {
  if (profile.auth_mode === "none") return "无需密钥";
  if (profile.credential_source === "environment") return "环境变量";
  if (profile.api_key_configured) return "密钥已配置";
  return "缺少密钥";
}

function testMessage(result: LlmProfileTestResponse): string {
  return [result.message, result.latency_ms === undefined ? "" : `${result.latency_ms} ms`]
    .filter(Boolean)
    .join(" · ");
}

export function TranslationServiceManager({ config, actions }: {
  config: AppConfig;
  actions: TranslationServiceActions;
}) {
  const services = useMemo(() => config.llm_profiles.filter(isRemoteService), [config.llm_profiles]);
  const [editor, setEditor] = useState<EditorState>();
  const [showKey, setShowKey] = useState(false);
  const [showFallback, setShowFallback] = useState(false);
  const [testRecords, setTestRecords] = useState<Record<string, TestRecord>>({});
  const [pending, setPending] = useState<string>();
  const [error, setError] = useState<string>();

  const primary = services.find((service) => service.id === config.translation.primary_profile);
  const fallbackServices = config.translation.fallback_chain
    .map((id) => services.find((service) => service.id === id))
    .filter((service): service is LlmProfile => Boolean(service));

  function openCreate() {
    setError(undefined);
    setShowKey(false);
    setEditor({ mode: "create", draft: createTranslationServiceDraft(), credentialAction: "replace", apiKey: "" });
  }

  function openEdit(profile: LlmProfile) {
    setError(undefined);
    setShowKey(false);
    setEditor({
      mode: "edit",
      draft: { ...profile, model_name: profile.model_name || profile.model || "" },
      credentialAction: profile.auth_mode === "none" ? "clear" : profile.api_key_configured || profile.credential_source === "environment" ? "keep" : "replace",
      apiKey: "",
    });
  }

  function updateDraft(patch: Partial<LlmProfile>) {
    setEditor((current) => current ? { ...current, draft: { ...current.draft, ...patch } } : current);
    setError(undefined);
  }

  function updateCredential(action: CredentialAction, apiKey = editor?.apiKey ?? "") {
    setEditor((current) => current ? { ...current, credentialAction: action, apiKey } : current);
    setError(undefined);
  }

  async function runTest(
    profile: LlmProfile,
    credentialAction: CredentialAction,
    apiKey: string,
    serviceId?: string,
  ) {
    const validationErrors = validateTranslationService(profile, credentialAction, apiKey);
    if (validationErrors.length) {
      setError(validationErrors[0]);
      return;
    }
    const fingerprint = translationServiceFingerprint(profile, credentialAction, apiKey);
    setPending(`test:${profile.id}`);
    setError(undefined);
    setTestRecords((current) => ({ ...current, [profile.id]: { fingerprint, status: "testing", message: "正在测试连接" } }));
    try {
      const result = await actions.test({
        profile: translationServicePayload(profile),
        service_id: serviceId,
        credential_action: credentialAction,
        ...(credentialAction === "replace" && apiKey.trim() ? { api_key: apiKey.trim() } : {}),
        acknowledge_cost: true,
      });
      setTestRecords((current) => ({
        ...current,
        [profile.id]: {
          fingerprint,
          status: result.ok ? "success" : "error",
          message: testMessage(result),
        },
      }));
      if (!result.ok) setError(testMessage(result));
    } catch (caught) {
      const message = caught instanceof Error ? caught.message : "测试连接失败";
      setTestRecords((current) => ({ ...current, [profile.id]: { fingerprint, status: "error", message } }));
      setError(message);
    } finally {
      setPending(undefined);
    }
  }

  async function testSaved(profile: LlmProfile) {
    const action: CredentialAction = profile.auth_mode === "none" ? "clear" : "keep";
    await runTest(profile, action, "", profile.id);
  }

  async function saveEditor(makePrimary: boolean) {
    if (!editor) return;
    const validationErrors = validateTranslationService(editor.draft, editor.credentialAction, editor.apiKey);
    if (validationErrors.length) {
      setError(validationErrors[0]);
      return;
    }
    setPending("save");
    setError(undefined);
    const tested = testRecords[editor.draft.id];
    const testedFingerprint = translationServiceFingerprint(editor.draft, editor.credentialAction, editor.apiKey);
    try {
      const state = await actions.save(editor.draft.id, {
        profile: translationServicePayload(editor.draft),
        credential_action: editor.credentialAction,
        ...(editor.credentialAction === "replace" && editor.apiKey.trim() ? { api_key: editor.apiKey.trim() } : {}),
        make_primary: makePrimary,
      });
      const saved = state.services.find((service) => service.id === editor.draft.id);
      if (saved && tested?.status === "success" && tested.fingerprint === testedFingerprint) {
        const savedAction: CredentialAction = saved.auth_mode === "none" ? "clear" : "keep";
        setTestRecords((current) => ({
          ...current,
          [saved.id]: {
            fingerprint: translationServiceFingerprint(saved, savedAction, ""),
            status: "success",
            message: tested.message,
          },
        }));
      }
      setEditor(undefined);
      window.setTimeout(() => document.getElementById(`translation-service-${editor.draft.id}`)?.focus(), 0);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "保存服务失败");
    } finally {
      setPending(undefined);
    }
  }

  async function setPrimary(serviceId: string) {
    const chain = [serviceId, config.translation.primary_profile, ...config.translation.fallback_chain]
      .filter((id, index, items) => id && items.indexOf(id) === index);
    setPending(`primary:${serviceId}`);
    setError(undefined);
    try {
      await actions.setChain(chain);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "切换主要服务失败");
    } finally {
      setPending(undefined);
    }
  }

  async function deleteService(profile: LlmProfile) {
    const fallbackMessage = profile.id === config.translation.primary_profile
      ? "删除主要服务后将自动切换回 DeepSeek Flash。"
      : "删除后将同时从故障转移链中移除。";
    if (!window.confirm(`确定删除“${profile.name}”吗？\n${fallbackMessage}`)) return;
    setPending(`delete:${profile.id}`);
    setError(undefined);
    try {
      await actions.delete(profile.id);
      setTestRecords((current) => {
        const next = { ...current };
        delete next[profile.id];
        return next;
      });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "删除服务失败");
    } finally {
      setPending(undefined);
    }
  }

  async function updateFallback(nextFallback: string[]) {
    const primaryId = config.translation.primary_profile;
    setPending("chain");
    setError(undefined);
    try {
      await actions.setChain([primaryId, ...nextFallback]);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "更新故障转移失败");
    } finally {
      setPending(undefined);
    }
  }

  const availableFallback = services.find(
    (service) => service.id !== config.translation.primary_profile && !config.translation.fallback_chain.includes(service.id),
  );

  return (
    <div className="translation-services">
      <div className="list-header translation-services-heading">
        <div>
          <span className="subheading">翻译服务</span>
          <strong>{primary?.name || "未设置主要服务"}</strong>
        </div>
        <button className="add-profile-btn" type="button" onClick={openCreate}><Plus size={15} />新增服务</button>
      </div>

      {error ? <div className="service-operation-error" role="alert"><AlertCircle size={14} />{error}</div> : null}

      <div className="translation-service-list" aria-label="翻译服务列表">
        {services.map((profile) => {
          const isPrimary = profile.id === config.translation.primary_profile;
          const currentFingerprint = translationServiceFingerprint(profile, profile.auth_mode === "none" ? "clear" : "keep", "");
          const record = testRecords[profile.id];
          const currentRecord = record?.fingerprint === currentFingerprint ? record : undefined;
          const testDisabled = Boolean(pending) || (profile.auth_mode !== "none" && !profile.api_key_configured && profile.credential_source !== "environment");
          return (
            <div className="translation-service-row" id={`translation-service-${profile.id}`} key={profile.id} tabIndex={-1}>
              <div className="translation-service-icon"><Server size={16} /></div>
              <div className="translation-service-copy">
                <div className="translation-service-title">
                  <strong>{profile.name}</strong>
                  {isPrimary ? <span className="primary-service-badge"><Star size={10} />主要</span> : null}
                </div>
                <span>{profile.model_name || profile.model || "未设置模型"}</span>
                {profile.model_name && profile.model_name !== profile.model ? <code>{profile.model}</code> : null}
                <span className="service-capacity-summary">
                  {(profile.max_request_chars ?? 500_000).toLocaleString()} 字符 · {(profile.max_output_tokens ?? 65_536).toLocaleString()} Tokens
                </span>
                <div className="service-state-line">
                  <span className={credentialLabel(profile) === "缺少密钥" ? "danger" : ""}><KeyRound size={11} />{credentialLabel(profile)}</span>
                  {currentRecord?.status === "success" ? <span className="success"><CheckCircle2 size={11} />已验证</span> : null}
                  {currentRecord?.status === "error" ? <span className="danger"><AlertCircle size={11} />验证失败</span> : null}
                </div>
              </div>
              <div className="translation-service-actions">
                <button className="icon-button" type="button" aria-label={`测试 ${profile.name}`} title="测试连接（可能计费）" disabled={testDisabled} onClick={() => void testSaved(profile)}>
                  {pending === `test:${profile.id}` ? <Loader2 size={14} className="spin" /> : <Network size={14} />}
                </button>
                {!isPrimary ? <button className="icon-button" type="button" aria-label={`设 ${profile.name} 为主要服务`} title="设为主要服务" disabled={Boolean(pending)} onClick={() => void setPrimary(profile.id)}><Star size={14} /></button> : null}
                <button className="icon-button" type="button" aria-label={`编辑 ${profile.name}`} title="编辑服务" disabled={Boolean(pending)} onClick={() => openEdit(profile)}><Pencil size={14} /></button>
                {profile.id !== "deepseek_flash" ? <button className="icon-button" type="button" aria-label={`删除 ${profile.name}`} title="删除服务" disabled={Boolean(pending)} onClick={() => void deleteService(profile)}>{pending === `delete:${profile.id}` ? <Loader2 size={14} className="spin" /> : <Trash2 size={14} />}</button> : null}
              </div>
            </div>
          );
        })}
      </div>

      <div className="fallback-disclosure">
        <button type="button" className="fallback-disclosure-toggle" aria-expanded={showFallback} onClick={() => setShowFallback((value) => !value)}>
          <span>故障转移</span><span>{fallbackServices.length ? `${fallbackServices.length} 个备用` : "未配置"}</span>{showFallback ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>
        {showFallback ? (
          <div className="fallback-service-list">
            {fallbackServices.map((profile, index) => (
              <div className="fallback-service-row" key={profile.id}>
                <span>{index + 1}</span>
                <div><strong>{profile.name}</strong><small>{profile.model_name || profile.model}</small></div>
                <button className="icon-button" type="button" aria-label={`上移 ${profile.name}`} disabled={Boolean(pending) || index === 0} onClick={() => {
                  const next = [...config.translation.fallback_chain];
                  [next[index - 1], next[index]] = [next[index], next[index - 1]];
                  void updateFallback(next);
                }}><ArrowUp size={13} /></button>
                <button className="icon-button" type="button" aria-label={`下移 ${profile.name}`} disabled={Boolean(pending) || index === fallbackServices.length - 1} onClick={() => {
                  const next = [...config.translation.fallback_chain];
                  [next[index], next[index + 1]] = [next[index + 1], next[index]];
                  void updateFallback(next);
                }}><ArrowDown size={13} /></button>
                <button className="icon-button" type="button" aria-label={`移除备用 ${profile.name}`} disabled={Boolean(pending)} onClick={() => void updateFallback(config.translation.fallback_chain.filter((id) => id !== profile.id))}><X size={13} /></button>
              </div>
            ))}
            <button className="add-profile-btn" type="button" disabled={Boolean(pending) || !availableFallback} onClick={() => availableFallback && void updateFallback([...config.translation.fallback_chain, availableFallback.id])}><Plus size={14} />添加备用</button>
          </div>
        ) : null}
      </div>

      {editor ? (
        <ServiceDialog
          editor={editor}
          showKey={showKey}
          setShowKey={setShowKey}
          updateDraft={updateDraft}
          updateCredential={updateCredential}
          testRecord={testRecords[editor.draft.id]}
          pending={pending}
          error={error}
          onTest={() => void runTest(
            editor.draft,
            editor.credentialAction,
            editor.apiKey,
            editor.mode === "edit" ? editor.draft.id : undefined,
          )}
          onSave={(makePrimary) => void saveEditor(makePrimary)}
          onClose={() => !pending && setEditor(undefined)}
        />
      ) : null}
    </div>
  );
}

function ServiceDialog({ editor, showKey, setShowKey, updateDraft, updateCredential, testRecord, pending, error, onTest, onSave, onClose }: {
  editor: EditorState;
  showKey: boolean;
  setShowKey: (value: boolean) => void;
  updateDraft: (patch: Partial<LlmProfile>) => void;
  updateCredential: (action: CredentialAction, apiKey?: string) => void;
  testRecord?: TestRecord;
  pending?: string;
  error?: string;
  onTest: () => void;
  onSave: (makePrimary: boolean) => void;
  onClose: () => void;
}) {
  const { draft, credentialAction, apiKey, mode } = editor;
  const fingerprint = translationServiceFingerprint(draft, credentialAction, apiKey);
  const currentTest = testRecord?.fingerprint === fingerprint ? testRecord : undefined;
  const busy = Boolean(pending);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !busy) onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [busy, onClose]);

  return (
    <div className="service-dialog-backdrop" onMouseDown={(event) => event.target === event.currentTarget && !busy && onClose()}>
      <section className="service-dialog" role="dialog" aria-modal="true" aria-labelledby="service-dialog-title">
        <header>
          <div><span className="eyebrow">翻译服务</span><h2 id="service-dialog-title">{mode === "create" ? "新增服务" : `编辑 ${draft.name}`}</h2></div>
          <button className="icon-button" type="button" aria-label="关闭服务编辑器" disabled={busy} onClick={onClose}><X size={16} /></button>
        </header>
        <div className="service-dialog-body">
          {error ? <div className="service-operation-error" role="alert"><AlertCircle size={14} />{error}</div> : null}
          {currentTest ? <div className={`service-test-result ${currentTest.status}`} role="status">{currentTest.status === "success" ? <CheckCircle2 size={15} /> : currentTest.status === "testing" ? <Loader2 size={15} className="spin" /> : <AlertCircle size={15} />}{currentTest.message}</div> : null}

          <div className="service-core-fields">
            <label className="field"><span>服务名称</span><input autoFocus value={draft.name} onChange={(event) => updateDraft({ name: event.target.value })} placeholder="例如：OC Test" /></label>
            <label className="field"><span>模型名称（展示）</span><input value={draft.model_name || ""} onChange={(event) => updateDraft({ model_name: event.target.value })} placeholder="例如：DeepSeek V4 Flash" /></label>
            <label className="field"><span>模型 ID（请求值）</span><input value={draft.model || ""} onChange={(event) => updateDraft({ model: event.target.value })} placeholder="deepseek-v4-flash" /></label>
            <label className="field service-url-field"><span>Base URL</span><input value={draft.base_url || ""} onChange={(event) => updateDraft({ base_url: event.target.value })} placeholder="https://api.example.com" /></label>
          </div>

          <div className="service-capacity-fields" aria-label="长字幕容量">
            <div><span className="subheading">长字幕容量</span><small>请求过长时会按此容量自动分块</small></div>
            <label className="field"><span>单次请求字符</span><input type="number" min={4096} max={500000} step={1024} value={draft.max_request_chars ?? 500000} onChange={(event) => updateDraft({ max_request_chars: Math.min(500000, Math.max(4096, Number(event.target.value) || 500000)) })} /></label>
            <label className="field"><span>最大输出 Tokens</span><input type="number" min={512} max={262144} step={512} value={draft.max_output_tokens ?? 65536} onChange={(event) => updateDraft({ max_output_tokens: Math.min(262144, Math.max(512, Number(event.target.value) || 65536)) })} /></label>
          </div>

          <div className="auth-mode-field">
            <span className="subheading">鉴权方式</span>
            <div className="segmented auth-mode-segmented" aria-label="鉴权方式">
              <button type="button" className={draft.auth_mode !== "none" ? "active" : ""} onClick={() => {
                updateDraft({ auth_mode: "bearer" });
                updateCredential(mode === "edit" && draft.api_key_configured ? "keep" : "replace", "");
              }}>API Key</button>
              <button type="button" className={draft.auth_mode === "none" ? "active" : ""} onClick={() => { updateDraft({ auth_mode: "none" }); updateCredential("clear", ""); }}>无需鉴权</button>
            </div>
          </div>

          {draft.auth_mode !== "none" ? (
            <label className="field"><span>API Key <em className={`credential-action-state ${credentialAction}`}>{credentialAction === "keep" ? "保留现有" : credentialAction === "clear" ? "保存后清除" : draft.api_key_env && !apiKey ? "使用环境变量" : "使用新密钥"}</em></span>
              <div className="service-key-row">
                <input type={showKey ? "text" : "password"} value={apiKey} autoComplete="off" placeholder={credentialAction === "keep" ? "已配置，输入内容将替换" : "输入 API Key"} onChange={(event) => updateCredential("replace", event.target.value)} />
                <button className="icon-button" type="button" aria-label={showKey ? "隐藏 API Key" : "显示 API Key"} onClick={() => setShowKey(!showKey)}>{showKey ? <EyeOff size={15} /> : <Eye size={15} />}</button>
                {mode === "edit" ? <button className="icon-button" type="button" aria-label={credentialAction === "clear" ? "保留现有 API Key" : "清除 API Key"} title={credentialAction === "clear" ? "撤销清除" : "清除已保存密钥"} onClick={() => updateCredential(credentialAction === "clear" ? "keep" : "clear", "")}>{credentialAction === "clear" ? <KeyRound size={15} /> : <Trash2 size={15} />}</button> : null}
              </div>
            </label>
          ) : null}

          <details className="service-advanced-settings">
            <summary>高级设置 <ChevronDown size={14} /></summary>
            <div className="service-advanced-grid">
              <label className="field"><span>API Key 环境变量</span><input value={draft.api_key_env || ""} onChange={(event) => updateDraft({ api_key_env: event.target.value })} placeholder="DEEPSEEK_API_KEY" /></label>
              <label className="switch-field"><span>允许本机 HTTP</span><input type="checkbox" checked={draft.allow_insecure_http || false} onChange={(event) => updateDraft({ allow_insecure_http: event.target.checked })} /></label>
              <label className="field"><span>请求重试</span><input type="number" min={0} max={5} value={draft.request_retries ?? 2} onChange={(event) => updateDraft({ request_retries: Math.min(5, Math.max(0, Number(event.target.value) || 0)) })} /></label>
              <label className="field"><span>超时（秒）</span><input type="number" min={5} max={600} value={draft.timeout ?? 60} onChange={(event) => updateDraft({ timeout: Number(event.target.value) || 60 })} /></label>
              <label className="field"><span>单次字幕条数</span><input type="number" min={1} max={500} value={draft.max_cues_per_request ?? 80} onChange={(event) => updateDraft({ max_cues_per_request: Math.min(500, Math.max(1, Number(event.target.value) || 80)) })} /></label>
              <label className="field"><span>Thinking</span><select value={draft.thinking || ""} onChange={(event) => updateDraft({ thinking: event.target.value as LlmProfile["thinking"] })}><option value="">不发送</option><option value="disabled">关闭</option><option value="enabled">开启</option></select></label>
              <label className="field"><span>Reasoning effort</span><select value={draft.reasoning_effort || ""} onChange={(event) => updateDraft({ reasoning_effort: event.target.value as LlmProfile["reasoning_effort"] })}><option value="">不发送</option><option value="high">high</option><option value="max">max</option></select></label>
              <label className="field service-prompt-field"><span>系统提示词</span><textarea rows={4} value={draft.system_prompt || ""} onChange={(event) => updateDraft({ system_prompt: event.target.value })} /></label>
            </div>
          </details>
        </div>
        <footer>
          <button className="service-test-command" type="button" disabled={busy} onClick={onTest}>{pending?.startsWith("test:") ? <Loader2 size={15} className="spin" /> : <Network size={15} />}测试连接（可能计费）</button>
          <div>
            <button type="button" disabled={busy} onClick={() => onSave(false)}>{pending === "save" ? <Loader2 size={15} className="spin" /> : null}保存服务</button>
            <button className="primary-dialog-action" type="button" disabled={busy} onClick={() => onSave(true)}>{pending === "save" ? <Loader2 size={15} className="spin" /> : <Star size={15} />}保存并设为主要</button>
          </div>
        </footer>
      </section>
    </div>
  );
}
