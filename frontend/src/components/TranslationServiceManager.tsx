import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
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
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { useConfirmation } from './ConfirmationProvider';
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
  test: (
    payload: TranslationServiceTestRequest,
  ) => Promise<LlmProfileTestResponse>;
  save: (
    serviceId: string,
    payload: TranslationServiceMutation,
  ) => Promise<TranslationServicesState>;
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
  return [
    result.message,
    result.latency_ms === undefined ? "" : `${result.latency_ms} ms`,
  ]
    .filter(Boolean)
    .join(" · ");
}

export function TranslationServiceManager({
  config,
  actions,
  onDirtyChange,
}: {
  config: AppConfig;
  actions: TranslationServiceActions;
  onDirtyChange?: (dirty: boolean) => void;
}) {
  const confirm = useConfirmation();
  const services = useMemo(
    () => config.llm_profiles.filter(isRemoteService),
    [config.llm_profiles],
  );
  const [editor, setEditor] = useState<EditorState>();
  const [showKey, setShowKey] = useState(false);
  const [fallbackChoice, setFallbackChoice] = useState("");
  const [testRecords, setTestRecords] = useState<Record<string, TestRecord>>(
    {},
  );
  const [pending, setPending] = useState<string>();
  const [error, setError] = useState<string>();

  const primary = services.find(
    (service) => service.id === config.translation.primary_profile,
  );
  const fallbackServices = config.translation.fallback_chain
    .map((id) => services.find((service) => service.id === id))
    .filter((service): service is LlmProfile => Boolean(service));

  function openCreate() {
    setError(undefined);
    setShowKey(false);
    setEditor({
      mode: "create",
      draft: createTranslationServiceDraft(),
      credentialAction: "replace",
      apiKey: "",
    });
  }

  function openEdit(profile: LlmProfile) {
    setError(undefined);
    setShowKey(false);
    setEditor({
      mode: "edit",
      draft: {
        ...profile,
        model_name: profile.model_name || profile.model || "",
      },
      credentialAction:
        profile.auth_mode === "none"
          ? "clear"
          : profile.api_key_configured ||
              profile.credential_source === "environment"
            ? "keep"
            : "replace",
      apiKey: "",
    });
  }

  function updateDraft(patch: Partial<LlmProfile>) {
    setEditor((current) =>
      current ? { ...current, draft: { ...current.draft, ...patch } } : current,
    );
    setError(undefined);
  }

  function updateCredential(
    action: CredentialAction,
    apiKey = editor?.apiKey ?? "",
  ) {
    setEditor((current) =>
      current ? { ...current, credentialAction: action, apiKey } : current,
    );
    setError(undefined);
  }

  async function runTest(
    profile: LlmProfile,
    credentialAction: CredentialAction,
    apiKey: string,
    serviceId?: string,
  ) {
    const validationErrors = validateTranslationService(
      profile,
      credentialAction,
      apiKey,
    );
    if (validationErrors.length) {
      setError(validationErrors[0]);
      return;
    }
    const fingerprint = translationServiceFingerprint(
      profile,
      credentialAction,
      apiKey,
    );
    setPending(`test:${profile.id}`);
    setError(undefined);
    setTestRecords((current) => ({
      ...current,
      [profile.id]: { fingerprint, status: "testing", message: "正在测试连接" },
    }));
    try {
      const result = await actions.test({
        profile: translationServicePayload(profile),
        service_id: serviceId,
        credential_action: credentialAction,
        ...(credentialAction === "replace" && apiKey.trim()
          ? { api_key: apiKey.trim() }
          : {}),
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
      setTestRecords((current) => ({
        ...current,
        [profile.id]: { fingerprint, status: "error", message },
      }));
      setError(message);
    } finally {
      setPending(undefined);
    }
  }

  async function testSaved(profile: LlmProfile) {
    const action: CredentialAction =
      profile.auth_mode === "none" ? "clear" : "keep";
    await runTest(profile, action, "", profile.id);
  }

  async function saveEditor(makePrimary: boolean) {
    if (!editor) return;
    const validationErrors = validateTranslationService(
      editor.draft,
      editor.credentialAction,
      editor.apiKey,
    );
    if (validationErrors.length) {
      setError(validationErrors[0]);
      return;
    }
    setPending("save");
    setError(undefined);
    const tested = testRecords[editor.draft.id];
    const testedFingerprint = translationServiceFingerprint(
      editor.draft,
      editor.credentialAction,
      editor.apiKey,
    );
    try {
      const state = await actions.save(editor.draft.id, {
        profile: translationServicePayload(editor.draft),
        credential_action: editor.credentialAction,
        ...(editor.credentialAction === "replace" && editor.apiKey.trim()
          ? { api_key: editor.apiKey.trim() }
          : {}),
        make_primary: makePrimary,
      });
      const saved = state.services.find(
        (service) => service.id === editor.draft.id,
      );
      if (
        saved &&
        tested?.status === "success" &&
        tested.fingerprint === testedFingerprint
      ) {
        const savedAction: CredentialAction =
          saved.auth_mode === "none" ? "clear" : "keep";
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
      window.setTimeout(
        () =>
          document
            .getElementById(`translation-service-${editor.draft.id}`)
            ?.focus(),
        0,
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "保存服务失败");
    } finally {
      setPending(undefined);
    }
  }

  async function setPrimary(serviceId: string) {
    const chain = [
      serviceId,
      config.translation.primary_profile,
      ...config.translation.fallback_chain,
    ].filter((id, index, items) => id && items.indexOf(id) === index);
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
    const fallbackMessage =
      profile.id === config.translation.primary_profile
        ? "删除主要服务后将自动切换回 DeepSeek Flash。"
        : "删除后将同时从故障转移链中移除。";
    if (!await confirm({title: '删除翻译服务', message: `删除“${profile.name}”？${fallbackMessage}`, confirmLabel: '删除服务', cancelLabel: '保留服务'}))
      return;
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

  const availableFallbacks = services.filter(
    (service) =>
      service.id !== config.translation.primary_profile &&
      !config.translation.fallback_chain.includes(service.id),
  );
  const selectedFallback =
    availableFallbacks.find((s) => s.id === fallbackChoice) ||
    availableFallbacks[0];

  return (
    <div className="translation-services">
      <div className="service-overview">
        <div>
          <span className="overline">SERVICE LIBRARY</span>
          <h2>
            你的服务库 <span>{services.length}</span>
          </h2>
          <p>兼容 Chat Completions 的远程服务与本机网关。</p>
        </div>
        <button className="primary-action" type="button" onClick={openCreate}>
          <Plus size={17} />
          新增服务
        </button>
      </div>
      {error && !editor ? (
        <div className="notice error" role="alert">
          <AlertCircle size={16} />
          {error}
        </div>
      ) : null}
      <div className="service-workspace">
        <div className="translation-service-list" aria-label="翻译服务列表">
          {services.map((profile) => {
            const isPrimary = profile.id === config.translation.primary_profile;
            const fingerprint = translationServiceFingerprint(
              profile,
              profile.auth_mode === "none" ? "clear" : "keep",
              "",
            );
            const record = testRecords[profile.id];
            const result =
              record?.fingerprint === fingerprint ? record : undefined;
            const missingKey =
              profile.auth_mode !== "none" &&
              !profile.api_key_configured &&
              profile.credential_source !== "environment";
            return (
              <article
                className={`service-card ${isPrimary ? "primary" : ""}`}
                id={`translation-service-${profile.id}`}
                key={profile.id}
                tabIndex={-1}
              >
                <div className="service-card-header">
                  <span className="service-glyph">
                    <Server size={22} />
                  </span>
                  <div>
                    <h3>{profile.name}</h3>
                    <p>
                      {profile.model_name || profile.model || "尚未指定模型"}
                    </p>
                  </div>
                  {isPrimary ? (
                    <span className="primary-service-badge">
                      <Star size={12} />
                      首选服务
                    </span>
                  ) : null}
                </div>
                <dl className="service-facts">
                  <div>
                    <dt>连接地址</dt>
                    <dd title={profile.base_url}>
                      {profile.base_url || "尚未填写"}
                    </dd>
                  </div>
                  <div>
                    <dt>模型 ID</dt>
                    <dd>{profile.model || "尚未填写"}</dd>
                  </div>
                  <div>
                    <dt>请求预算</dt>
                    <dd>
                      {profile.max_cues_per_request ?? 50} 条 /{" "}
                      {profile.max_output_tokens ?? 8192} tokens
                    </dd>
                  </div>
                </dl>
                <div className="service-state-line">
                  <span className={missingKey ? "danger" : ""}>
                    <KeyRound size={13} />
                    {credentialLabel(profile)}
                  </span>
                  <span
                    className={
                      result?.status === "success"
                        ? "success"
                        : result?.status === "error"
                          ? "danger"
                          : ""
                    }
                  >
                    {result?.status === "success"
                      ? "连接已验证"
                      : result?.status === "error"
                        ? "连接失败"
                        : result?.status === "testing"
                          ? "正在验证…"
                          : "本次会话未验证"}
                  </span>
                </div>
                {result ? (
                  <p
                    className={`connection-detail ${result.status}`}
                    role="status"
                  >
                    {result.message}
                  </p>
                ) : null}
                {profile.thinking === "enabled" &&
                (profile.max_output_tokens ?? 8192) <= 8192 ? (
                  <p className="notice warning">
                    推理已开启，可能耗尽输出预算。若任务报截断，请关闭推理或增加输出额度。
                  </p>
                ) : null}
                <div className="service-card-actions">
                  <button
                    type="button"
                    disabled={Boolean(pending) || missingKey}
                    aria-label={`测试 ${profile.name}`}
                    onClick={() => void testSaved(profile)}
                  >
                    {pending === `test:${profile.id}` ? (
                      <Loader2 size={15} className="spin" />
                    ) : (
                      <Network size={15} />
                    )}
                    验证连接
                  </button>
                  <button
                    type="button"
                    aria-label={`编辑 ${profile.name}`}
                    disabled={Boolean(pending)}
                    onClick={() => openEdit(profile)}
                  >
                    <Pencil size={15} />
                    编辑
                  </button>
                  {!isPrimary ? (
                    <button
                      type="button"
                      aria-label={`设 ${profile.name} 为主要服务`}
                      disabled={Boolean(pending)}
                      onClick={() => void setPrimary(profile.id)}
                    >
                      <Star size={15} />
                      设为首选
                    </button>
                  ) : null}
                  {profile.id !== "deepseek_flash" ? (
                    <button
                      className="icon-button danger"
                      type="button"
                      aria-label={`删除 ${profile.name}`}
                      disabled={Boolean(pending)}
                      onClick={() => void deleteService(profile)}
                    >
                      <Trash2 size={15} />
                    </button>
                  ) : null}
                </div>
              </article>
            );
          })}
        </div>
        <aside className="routing-card">
          <span className="overline">REQUEST ROUTING</span>
          <h2>服务调用顺序</h2>
          <p>按顺序使用首选与备用服务。思考输出截断时，本任务自动关闭思考重试；不修改保存的配置。</p>
          <div className="route-primary">
            <span>01</span>
            <div>
              <small>首选</small>
              <strong>{primary?.name || "尚未配置"}</strong>
            </div>
            <Star size={16} />
          </div>
          <div className="fallback-service-list">
            {fallbackServices.map((profile, index) => (
              <div className="fallback-service-row" key={profile.id}>
                <span>{String(index + 2).padStart(2, "0")}</span>
                <div>
                  <small>备用 {index + 1}</small>
                  <strong>{profile.name}</strong>
                </div>
                <div className="route-actions">
                  <button
                    className="icon-button"
                    aria-label={`上移 ${profile.name}`}
                    disabled={Boolean(pending) || index === 0}
                    onClick={() => {
                      const next = [...config.translation.fallback_chain];
                      [next[index - 1], next[index]] = [
                        next[index],
                        next[index - 1],
                      ];
                      void updateFallback(next);
                    }}
                  >
                    <ArrowUp size={14} />
                  </button>
                  <button
                    className="icon-button"
                    aria-label={`下移 ${profile.name}`}
                    disabled={
                      Boolean(pending) || index === fallbackServices.length - 1
                    }
                    onClick={() => {
                      const next = [...config.translation.fallback_chain];
                      [next[index], next[index + 1]] = [
                        next[index + 1],
                        next[index],
                      ];
                      void updateFallback(next);
                    }}
                  >
                    <ArrowDown size={14} />
                  </button>
                  <button
                    className="icon-button"
                    aria-label={`移除备用 ${profile.name}`}
                    disabled={Boolean(pending)}
                    onClick={() =>
                      void updateFallback(
                        config.translation.fallback_chain.filter(
                          (id) => id !== profile.id,
                        ),
                      )
                    }
                  >
                    <X size={14} />
                  </button>
                </div>
              </div>
            ))}
          </div>
          {!fallbackServices.length ? (
            <p className="route-empty">
              尚无备用服务。首选不可用时，任务会明确报告失败。
            </p>
          ) : null}
          <label className="field">
            <span>添加备用服务</span>
            <select
              aria-label="选择备用服务"
              disabled={!availableFallbacks.length || Boolean(pending)}
              value={selectedFallback?.id || ""}
              onChange={(e) => setFallbackChoice(e.target.value)}
            >
              {!availableFallbacks.length ? (
                <option value="">没有可用的其他服务</option>
              ) : (
                availableFallbacks.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))
              )}
            </select>
          </label>
          <button
            className="button-secondary full"
            disabled={!selectedFallback || Boolean(pending)}
            onClick={() =>
              selectedFallback &&
              void updateFallback([
                ...config.translation.fallback_chain,
                selectedFallback.id,
              ])
            }
          >
            <Plus size={15} />
            添加备用
          </button>
          <div className="route-note">
            <Network size={17} />
            <p>
              连接验证会发送一个小请求，可能计费。验证成功只代表服务可连接，实际字幕仍会进行完整性校验。
            </p>
          </div>
        </aside>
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
          onTest={() =>
            void runTest(
              editor.draft,
              editor.credentialAction,
              editor.apiKey,
              editor.mode === "edit" ? editor.draft.id : undefined,
            )
          }
          onSave={(makePrimary) => void saveEditor(makePrimary)}
          onClose={() => !pending && setEditor(undefined)}
          onDirtyChange={onDirtyChange}
        />
      ) : null}
    </div>
  );
}

function ServiceDialog({
  editor,
  showKey,
  setShowKey,
  updateDraft,
  updateCredential,
  testRecord,
  pending,
  error,
  onTest,
  onSave,
  onClose,
  onDirtyChange,
}: {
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
  onDirtyChange?: (dirty: boolean) => void;
}) {
  const { draft, credentialAction, apiKey, mode } = editor;
  const fingerprint = translationServiceFingerprint(
    draft,
    credentialAction,
    apiKey,
  );
  const currentTest =
    testRecord?.fingerprint === fingerprint ? testRecord : undefined;
  const busy = Boolean(pending);
  const dialogRef = useRef<HTMLElement>(null);
  const [section, setSection] = useState("connection");
  const bodyRef = useRef<HTMLFieldSetElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {if (bodyRef.current) bodyRef.current.scrollTop = 0;}, [section]);
  useEffect(() => {
    if (error) {
      if (bodyRef.current) bodyRef.current.scrollTop = 0;
      errorRef.current?.focus({preventScroll: true});
    }
  }, [error]);
  const editorSnapshot = JSON.stringify(editor);
  const initialSnapshot = useRef(editorSnapshot);
  const previousFocus = useRef(document.activeElement as HTMLElement | null);
  const confirm = useConfirmation();
  useEffect(() => {
    onDirtyChange?.(editorSnapshot !== initialSnapshot.current);
    return () => onDirtyChange?.(false);
  }, [editorSnapshot, onDirtyChange]);
  async function dismiss() {
    if (!busy && (editorSnapshot === initialSnapshot.current || await confirm({title: '服务尚未保存', message: '关闭会放弃这些服务修改。', confirmLabel: '放弃修改', cancelLabel: '保留修改'}))) onClose();
  }
  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = previousOverflow;
      previousFocus.current?.focus({preventScroll: true});
    };
  }, []);

  function handleKeyDown(event: ReactKeyboardEvent<HTMLElement>) {
      if (event.key === "Escape" && !busy) {event.stopPropagation(); void dismiss();}
      if (event.key === "Tab") {
        const nodes = dialogRef.current?.querySelectorAll<HTMLElement>(
          "button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled)",
        );
        const visible = [...(nodes || [])].filter(
          (el) => !el.closest("[hidden]"),
        );
        const first = visible[0],
          last = visible[visible.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
  }

  return (
    <div
      className="service-dialog-backdrop"
      onMouseDown={(event) =>
        event.target === event.currentTarget && !busy && dismiss()
      }
    >
      <section
        ref={dialogRef}
        className="service-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="service-dialog-title"
        onKeyDown={handleKeyDown}
      >
        <header>
          <div>
            <span className="eyebrow">翻译服务</span>
            <h2 id="service-dialog-title">
              {mode === "create" ? "新增服务" : `编辑 ${draft.name}`}
            </h2>
          </div>
          <button
            className="icon-button"
            type="button"
            aria-label="关闭服务编辑器"
            disabled={busy}
            onClick={dismiss}
          >
            <X size={16} />
          </button>
        </header>
        <div className="editor-tabs" role="tablist" aria-label="服务设置分类">
          {[
            ["connection", "连接与鉴权"],
            ["budget", "请求与输出"],
          ].map(([id, label]) => (
            <button
              role="tab"
              aria-selected={section === id}
              tabIndex={section === id ? 0 : -1}
              onKeyDown={event => {
                if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
                  event.preventDefault();
                  const next = event.key === 'Home' ? 'connection' : event.key === 'End' ? 'budget' : section === 'connection' ? 'budget' : 'connection';
                  setSection(next);
                  requestAnimationFrame(() => dialogRef.current?.querySelector<HTMLButtonElement>('[role="tab"][aria-selected="true"]')?.focus());
                }
              }}
              key={id}
              onClick={() => setSection(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <fieldset ref={bodyRef} disabled={busy} className="service-dialog-body">
          {error ? (
            <div ref={errorRef} tabIndex={-1} className="service-operation-error" role="alert">
              <AlertCircle size={14} />
              {error}
            </div>
          ) : null}
          {currentTest ? (
            <div
              className={`service-test-result ${currentTest.status}`}
              role="status"
            >
              {currentTest.status === "success" ? (
                <CheckCircle2 size={15} />
              ) : currentTest.status === "testing" ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <AlertCircle size={15} />
              )}
              {currentTest.message}
            </div>
          ) : null}

          <div hidden={section !== "connection"}>
            <p className="editor-intro">
              填写服务连接信息。已有密钥默认保留，只有输入新密钥时才替换。
            </p>
            <div className="service-core-fields">
              <label className="field">
                <span>服务名称</span>
                <input
                  autoFocus
                  value={draft.name}
                  onChange={(event) =>
                    updateDraft({ name: event.target.value })
                  }
                  placeholder="例如：OC Test"
                />
              </label>
              <label className="field">
                <span>模型名称（展示）</span>
                <input
                  value={draft.model_name || ""}
                  onChange={(event) =>
                    updateDraft({ model_name: event.target.value })
                  }
                  placeholder="例如：DeepSeek Flash"
                />
              </label>
              <label className="field">
                <span>模型 ID（请求值）</span>
                <input
                  value={draft.model || ""}
                  onChange={(event) =>
                    updateDraft({ model: event.target.value })
                  }
                  placeholder="deepseek-flash"
                />
              </label>
              <label className="field service-url-field">
                <span>Base URL</span>
                <input
                  value={draft.base_url || ""}
                  onChange={(event) =>
                    updateDraft({ base_url: event.target.value })
                  }
                  placeholder="https://api.example.com"
                />
              </label>
            </div>

            <div className="auth-mode-field">
              <span className="subheading">鉴权方式</span>
              <div
                className="segmented auth-mode-segmented"
                aria-label="鉴权方式"
              >
                <button
                  type="button"
                  className={draft.auth_mode !== "none" ? "active" : ""}
                  onClick={() => {
                    updateDraft({ auth_mode: "bearer" });
                    updateCredential(
                      mode === "edit" && draft.api_key_configured
                        ? "keep"
                        : "replace",
                      "",
                    );
                  }}
                >
                  API Key
                </button>
                <button
                  type="button"
                  className={draft.auth_mode === "none" ? "active" : ""}
                  onClick={() => {
                    updateDraft({ auth_mode: "none" });
                    updateCredential("clear", "");
                  }}
                >
                  无需鉴权
                </button>
              </div>
            </div>

            {draft.auth_mode !== "none" ? (
              <label className="field">
                <span>
                  API Key{" "}
                  <em className={`credential-action-state ${credentialAction}`}>
                    {credentialAction === "keep"
                      ? "保留现有"
                      : credentialAction === "clear"
                        ? "保存后清除"
                        : draft.api_key_env && !apiKey
                          ? "使用环境变量"
                          : "使用新密钥"}
                  </em>
                </span>
                <div className="service-key-row">
                  <input
                    type={showKey ? "text" : "password"}
                    value={apiKey}
                    autoComplete="off"
                    placeholder={
                      credentialAction === "keep"
                        ? "已配置，输入内容将替换"
                        : "输入 API Key"
                    }
                    onChange={(event) =>
                      updateCredential("replace", event.target.value)
                    }
                  />
                  <button
                    className="icon-button"
                    type="button"
                    aria-label={showKey ? "隐藏 API Key" : "显示 API Key"}
                    onClick={() => setShowKey(!showKey)}
                  >
                    {showKey ? <EyeOff size={15} /> : <Eye size={15} />}
                  </button>
                  {mode === "edit" ? (
                    <button
                      className="icon-button"
                      type="button"
                      aria-label={
                        credentialAction === "clear"
                          ? "保留现有 API Key"
                          : "清除 API Key"
                      }
                      title={
                        credentialAction === "clear"
                          ? "撤销清除"
                          : "清除已保存密钥"
                      }
                      onClick={() =>
                        updateCredential(
                          credentialAction === "clear" ? "keep" : "clear",
                          "",
                        )
                      }
                    >
                      {credentialAction === "clear" ? (
                        <KeyRound size={15} />
                      ) : (
                        <Trash2 size={15} />
                      )}
                    </button>
                  ) : null}
                </div>
              </label>
            ) : null}
          </div>
          <div
            hidden={section !== "budget"}
            className="service-advanced-settings"
          >
            <p className="editor-intro">
              按字幕批次控制请求大小。推理额度与译文共享输出预算，普通字幕建议关闭推理。
            </p>
            <div className="budget-preview">
              <strong>
                每批最多 {draft.max_cues_per_request ?? 50} 条字幕
              </strong>
              <span>
                输出上限 {draft.max_output_tokens ?? 8192} tokens · 超时{" "}
                {draft.timeout ?? 60} 秒
              </span>
            </div>
            <div className="service-advanced-grid">
              <label className="field">
                <span>API Key 环境变量</span>
                <input
                  value={draft.api_key_env || ""}
                  onChange={(event) =>
                    updateDraft({ api_key_env: event.target.value })
                  }
                  placeholder="DEEPSEEK_API_KEY"
                />
              </label>
              <label className="switch-field">
                <span>允许本机 HTTP</span>
                <input
                  type="checkbox"
                  checked={draft.allow_insecure_http || false}
                  onChange={(event) =>
                    updateDraft({ allow_insecure_http: event.target.checked })
                  }
                />
              </label>
              <label className="field">
                <span>请求重试</span>
                <input
                  type="number"
                  min={0}
                  max={5}
                  value={draft.request_retries ?? 2}
                  onChange={(event) =>
                    updateDraft({
                      request_retries: Math.min(
                        5,
                        Math.max(0, Number(event.target.value) || 0),
                      ),
                    })
                  }
                />
              </label>
              <label className="field">
                <span>超时（秒）</span>
                <input
                  type="number"
                  min={5}
                  max={600}
                  value={draft.timeout ?? 60}
                  onChange={(event) =>
                    updateDraft({ timeout: Number(event.target.value) || 60 })
                  }
                />
              </label>
              <label className="field">
                <span>单次字幕条数</span>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={draft.max_cues_per_request ?? 80}
                  onChange={(event) =>
                    updateDraft({
                      max_cues_per_request: Math.min(
                        500,
                        Math.max(1, Number(event.target.value) || 80),
                      ),
                    })
                  }
                />
              </label>
              <label className="field">
                <span>单次请求字符</span>
                <input
                  type="number"
                  min={4096}
                  max={500000}
                  step={1024}
                  value={draft.max_request_chars ?? 48000}
                  onChange={(event) =>
                    updateDraft({
                      max_request_chars: Math.min(
                        500000,
                        Math.max(4096, Number(event.target.value) || 48000),
                      ),
                    })
                  }
                />
              </label>
              <label className="field">
                <span>最大输出 Tokens</span>
                <input
                  type="number"
                  min={512}
                  max={262144}
                  step={512}
                  value={draft.max_output_tokens ?? 8192}
                  onChange={(event) =>
                    updateDraft({
                      max_output_tokens: Math.min(
                        262144,
                        Math.max(512, Number(event.target.value) || 8192),
                      ),
                    })
                  }
                />
              </label>
              <label className="field">
                <span>Thinking</span>
                <select
                  value={draft.thinking || ""}
                  onChange={(event) =>
                    updateDraft({
                      thinking: event.target.value as LlmProfile["thinking"],
                      ...(event.target.value !== "enabled"
                        ? { reasoning_effort: "" }
                        : {}),
                    })
                  }
                >
                  <option value="">不发送</option>
                  <option value="disabled">关闭</option>
                  <option value="enabled">开启</option>
                </select>
              </label>
              <label className="field">
                <span>Reasoning effort</span>
                <select
                  disabled={draft.thinking !== "enabled"}
                  value={draft.reasoning_effort || ""}
                  onChange={(event) =>
                    updateDraft({
                      reasoning_effort: event.target
                        .value as LlmProfile["reasoning_effort"],
                    })
                  }
                >
                  <option value="">不发送</option>
                  <option value="high">high</option>
                  <option value="max">max</option>
                </select>
              </label>
              <label className="field service-prompt-field">
                <span>服务补充指令</span>
                <textarea
                  rows={4}
                  maxLength={8000}
                  placeholder="此服务特有的补充说明。通用翻译要求与术语请在处理偏好中设置。"
                  value={draft.system_prompt || ""}
                  onChange={(event) =>
                    updateDraft({ system_prompt: event.target.value })
                  }
                />
              </label>
            </div>
          </div>
        </fieldset>
        <footer>
          <button
            className="service-test-command"
            type="button"
            disabled={busy}
            onClick={onTest}
          >
            {pending?.startsWith("test:") ? (
              <Loader2 size={15} className="spin" />
            ) : (
              <Network size={15} />
            )}
            测试连接（可能计费）
          </button>
          <div>
            <button type="button" disabled={busy} onClick={() => onSave(false)}>
              {pending === "save" ? (
                <Loader2 size={15} className="spin" />
              ) : null}
              保存服务
            </button>
            <button
              className="primary-dialog-action"
              type="button"
              disabled={busy}
              onClick={() => onSave(true)}
            >
              {pending === "save" ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Star size={15} />
              )}
              保存并设为主要
            </button>
          </div>
        </footer>
      </section>
    </div>
  );
}
