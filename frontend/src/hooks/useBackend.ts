import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, bootstrapSession, defaultConfig, getSessionToken, mergeConfig, normalizeTask, setSessionToken, wsUrl } from "../api/client";
import type {
  AppConfig,
  HealthResponse,
  LogEntry,
  ModelStatus,
  ProgressEvent,
  SubtitleTaskRequest,
  TaskRecord,
  TranslationServiceMutation,
  TranslationServiceTestRequest,
} from "../api/types";
import { globalConfigPatch, mergeTranslationServices } from "../ui/translationServices";

interface BackendState {
  config: AppConfig;
  health?: HealthResponse;
  tasks: TaskRecord[];
  logs: LogEntry[];
  models: ModelStatus[];
  loading: boolean;
  error?: string;
  wsConnected: boolean;
  sessionReady: boolean;
}

function initialBackendUrl(): string {
  if (typeof window !== "undefined" && ["http:", "https:"].includes(window.location.protocol)) {
    const host = window.location.hostname;
    if (["127.0.0.1", "localhost", "::1", "[::1]"].includes(host)) {
      return window.location.origin;
    }
  }
  return defaultConfig.backend_url;
}

function toErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function resolveTauriBackendSession(): Promise<{ url: string; token: string } | undefined> {
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    const port = await invoke<number>("get_backend_port");
    const token = await invoke<string>("get_backend_token");
    setSessionToken(token);
    return { url: `http://127.0.0.1:${port}`, token };
  } catch {
    // 浏览器预览没有 Tauri invoke，继续使用默认后端地址。
    return undefined;
  }
}

async function recoverTauriBackendUrl(currentUrl: string): Promise<string | undefined> {
  const resolved = await resolveTauriBackendSession();
  return resolved?.url ?? currentUrl;
}

export function useBackend() {
  const initialConfig = useMemo(() => ({ ...defaultConfig, backend_url: initialBackendUrl() }), []);
  const [state, setState] = useState<BackendState>({
    config: initialConfig,
    tasks: [],
    logs: [],
    models: [],
    loading: true,
    wsConnected: false,
    sessionReady: false,
  });
  const configRef = useRef(initialConfig);
  const wsGenerationRef = useRef(0);
  const serviceMutationRef = useRef(false);

  useEffect(() => {
    configRef.current = state.config;
  }, [state.config]);

  const backendUrl = state.config.backend_url || defaultConfig.backend_url;

  const refresh = useCallback(async (backendUrlOverride?: string, retried = false) => {
    const activeBackendUrl = backendUrlOverride ?? configRef.current.backend_url;
    setState((current) => ({ ...current, loading: true, error: undefined }));
    try {
      const health = await api.health(activeBackendUrl);
      const [remoteConfig, tasks, models, logs] = await Promise.allSettled([
        api.getConfig(activeBackendUrl),
        api.listTasks(activeBackendUrl),
        api.listModels(activeBackendUrl),
        api.listLogs(activeBackendUrl),
      ]);
      const failures = [remoteConfig, tasks, models, logs]
        .filter((result): result is PromiseRejectedResult => result.status === "rejected")
        .map((result) => toErrorMessage(result.reason));

      setState((current) => ({
        ...current,
        health,
        config:
          remoteConfig.status === "fulfilled"
            ? { ...mergeConfig(remoteConfig.value), backend_url: activeBackendUrl }
            : { ...current.config, backend_url: activeBackendUrl },
        tasks: tasks.status === "fulfilled" ? tasks.value.map(normalizeTask) : current.tasks,
        models: models.status === "fulfilled" ? models.value : current.models,
        logs: logs.status === "fulfilled" ? logs.value : current.logs,
        loading: false,
        error: failures.length ? `部分后端数据刷新失败：${failures.join("；")}` : undefined,
      }));
    } catch (error) {
      const recoveredUrl = await recoverTauriBackendUrl(activeBackendUrl);
      if (recoveredUrl && !retried) {
        setState((current) => ({
          ...current,
          config: { ...current.config, backend_url: recoveredUrl },
        }));
        void refresh(recoveredUrl, true);
        return;
      }
      setState((current) => ({
        ...current,
        health: { status: "offline", message: toErrorMessage(error) },
        loading: false,
        error: toErrorMessage(error),
      }));
    }
  }, []);

  const reportActionError = useCallback((error: unknown) => {
    setState((current) => ({ ...current, error: toErrorMessage(error) }));
  }, []);

  useEffect(() => {
    let cancelled = false;
    void resolveTauriBackendSession().then(async (session) => {
      const url = session?.url ?? configRef.current.backend_url;
      if (!session) {
        await bootstrapSession(url);
      }
      if (!cancelled) {
        setState((current) => ({
          ...current,
          sessionReady: true,
          config: { ...current.config, backend_url: url },
        }));
        void refresh(url);
      }
    }).catch((error) => {
      if (!cancelled) {
        setState((current) => ({ ...current, loading: false, error: toErrorMessage(error) }));
      }
    });
    return () => {
      cancelled = true;
    };
  }, [refresh]);

  useEffect(() => {
    if (!state.sessionReady) {
      return;
    }
    const timer = window.setInterval(() => {
      void api.health(configRef.current.backend_url)
        .then((health) => setState((current) => ({ ...current, health, error: undefined })))
        .catch((error) => {
          void recoverTauriBackendUrl(configRef.current.backend_url).then((url) => {
            if (url) {
              setState((current) => ({ ...current, config: { ...current.config, backend_url: url } }));
              void api.health(url)
                .then((health) => setState((current) => ({ ...current, health, error: undefined })))
                .catch(() => refresh(url, true));
            }
          });
          setState((current) => ({
            ...current,
            health: { status: "offline", message: toErrorMessage(error) },
            error: toErrorMessage(error),
          }));
        });
    }, 5000);
    return () => window.clearInterval(timer);
  }, [refresh, state.sessionReady]);

  useEffect(() => {
    if (!state.sessionReady) {
      return;
    }
    let disposed = false;
    type StreamName = "progress" | "logs";
    const sockets: Partial<Record<StreamName, WebSocket>> = {};
    const reconnectTimers: Partial<Record<StreamName, number>> = {};
    const reconnectAttempts: Record<StreamName, number> = { progress: 0, logs: 0 };
    const generation = ++wsGenerationRef.current;
    const openState = { progress: false, logs: false };

    const isCurrent = () => !disposed && generation === wsGenerationRef.current;
    const setConnected = () => {
      if (!isCurrent()) {
        return;
      }
      // 两条流分别承载任务进度和日志；任一流在线即可说明后端 WS 通道可用。
      setState((current) => ({ ...current, wsConnected: openState.progress || openState.logs }));
    };
    const markAuthenticated = (name: StreamName) => {
      openState[name] = true;
      reconnectAttempts[name] = 0;
      setConnected();
    };
    const scheduleReconnect = (name: StreamName) => {
      if (!isCurrent() || reconnectTimers[name] !== undefined) {
        return;
      }
      const delay = Math.min(1000 * 2 ** reconnectAttempts[name], 15000);
      reconnectAttempts[name] += 1;
      reconnectTimers[name] = window.setTimeout(() => {
        delete reconnectTimers[name];
        connect(name);
      }, delay);
    };

    const handleProgressMessage = (event: MessageEvent) => {
      try {
        const payload = JSON.parse(event.data) as ProgressEvent;
        if ((payload as { type?: string }).type === "authenticated") {
          markAuthenticated("progress");
          return;
        }
        const nextRecord = payload.record ?? {
          id: payload.task_id,
          status: payload.status,
          stage: payload.stage,
          progress: payload.progress,
          message: payload.message,
        };

        if (!nextRecord.id) {
          return;
        }

        const normalized = normalizeTask(nextRecord);
        setState((current) => {
          const exists = current.tasks.some((task) => task.id === normalized.id);
          const tasks = exists
            ? current.tasks.map((task) => (task.id === normalized.id ? { ...task, ...normalized } : task))
            : [normalized, ...current.tasks];
          return { ...current, tasks };
        });
      } catch {
        // WebSocket 日志可能是纯文本，无法解析时直接忽略，避免污染任务状态。
      }
    };

    const handleLogMessage = (event: MessageEvent) => {
      let payload: Record<string, unknown>;
      try {
        payload =
          typeof event.data === "string" && event.data.trim().startsWith("{")
            ? JSON.parse(event.data)
            : { type: "log", level: "info", message: String(event.data), time: new Date().toISOString() };
      } catch {
        return;
      }
      if (payload.type === "authenticated") {
        markAuthenticated("logs");
        return;
      }
      if (payload.type && payload.type !== "log") {
        return;
      }
      if (!payload.message) {
        return;
      }
      const entry: LogEntry = {
        level: String(payload.level ?? "info"),
        message: String(payload.message),
        time: String(payload.time ?? new Date().toISOString()),
        logger: payload.logger ? String(payload.logger) : undefined,
        task_id: payload.task_id ? String(payload.task_id) : undefined,
      };
      setState((current) => ({ ...current, logs: [entry, ...current.logs].slice(0, 300) }));
    };

    async function renewSession() {
      const session = await resolveTauriBackendSession();
      if (!session) {
        await bootstrapSession(backendUrl);
      }
    }

    function connect(name: StreamName) {
      if (!isCurrent()) {
        return;
      }
      sockets[name]?.close();
      openState[name] = false;
      setConnected();

      const path = name === "progress" ? "/api/tasks/ws" : "/api/logs/ws";
      const socket = new WebSocket(wsUrl(path, backendUrl));
      sockets[name] = socket;
      socket.onopen = () => {
        socket.send(JSON.stringify({ type: "authenticate", token: getSessionToken() }));
      };
      socket.onclose = (event) => {
        openState[name] = false;
        setConnected();
        if (event.code === 4401) {
          void renewSession().finally(() => scheduleReconnect(name));
        } else {
          scheduleReconnect(name);
        }
      };
      socket.onerror = () => {
        openState[name] = false;
        setConnected();
      };
      socket.onmessage = name === "progress" ? handleProgressMessage : handleLogMessage;
    }

    connect("progress");
    connect("logs");

    return () => {
      disposed = true;
      Object.values(reconnectTimers).forEach((timer) => window.clearTimeout(timer));
      Object.values(sockets).forEach((socket) => socket.close());
    };
  }, [backendUrl, state.sessionReady]);

  const actions = useMemo(
    () => ({
      setConfig(config: AppConfig) {
        setState((current) => ({ ...current, config }));
      },
      async saveConfig(config: AppConfig) {
        try {
          const activeUrl = configRef.current.backend_url;
          const saved = await api.saveConfig(config, activeUrl);
          setState((current) => ({ ...current, error: undefined, config: { ...mergeConfig(saved), backend_url: activeUrl } }));
        } catch (error) {
          reportActionError(error);
          throw error;
        }
      },
      async saveGlobalConfig(config: AppConfig) {
        try {
          const activeUrl = configRef.current.backend_url;
          const saved = await api.saveGlobalConfig(globalConfigPatch(config), activeUrl);
          setState((current) => ({
            ...current,
            error: undefined,
            config: {
              ...current.config,
              workflow: saved.workflow,
              paths: saved.paths,
              asr: saved.asr,
              translation: {
                ...saved.translation,
                primary_profile: current.config.translation.primary_profile,
                fallback_chain: current.config.translation.fallback_chain,
              },
              backend_url: activeUrl,
            },
          }));
        } catch (error) {
          reportActionError(error);
          throw error;
        }
      },
      async testTranslationService(payload: TranslationServiceTestRequest) {
        try {
          return await api.testTranslationService(payload, configRef.current.backend_url);
        } catch (error) {
          reportActionError(error);
          throw error;
        }
      },
      async saveTranslationService(serviceId: string, payload: TranslationServiceMutation) {
        if (serviceMutationRef.current) throw new Error("另一个翻译服务操作正在进行");
        serviceMutationRef.current = true;
        try {
          const saved = await api.saveTranslationService(serviceId, payload, configRef.current.backend_url);
          setState((current) => ({ ...current, error: undefined, config: mergeTranslationServices(current.config, saved) }));
          return saved;
        } catch (error) {
          reportActionError(error);
          throw error;
        } finally {
          serviceMutationRef.current = false;
        }
      },
      async deleteTranslationService(serviceId: string) {
        if (serviceMutationRef.current) throw new Error("另一个翻译服务操作正在进行");
        serviceMutationRef.current = true;
        try {
          const saved = await api.deleteTranslationService(serviceId, configRef.current.backend_url);
          setState((current) => ({ ...current, error: undefined, config: mergeTranslationServices(current.config, saved) }));
          return saved;
        } catch (error) {
          reportActionError(error);
          throw error;
        } finally {
          serviceMutationRef.current = false;
        }
      },
      async setTranslationServiceChain(chain: string[]) {
        if (serviceMutationRef.current) throw new Error("另一个翻译服务操作正在进行");
        serviceMutationRef.current = true;
        try {
          const saved = await api.setTranslationServiceChain(chain, configRef.current.backend_url);
          setState((current) => ({ ...current, error: undefined, config: mergeTranslationServices(current.config, saved) }));
          return saved;
        } catch (error) {
          reportActionError(error);
          throw error;
        } finally {
          serviceMutationRef.current = false;
        }
      },
      async createTask(payload: SubtitleTaskRequest) {
        try {
          const created = await api.createTask(payload, configRef.current.backend_url).catch(async (error) => {
            const url = await recoverTauriBackendUrl(configRef.current.backend_url);
            if (url) {
              setState((current) => ({ ...current, config: { ...current.config, backend_url: url } }));
              return api.createTask(payload, url);
            }
            throw error;
          });
          setState((current) => ({ ...current, error: undefined, tasks: [normalizeTask(created), ...current.tasks] }));
        } catch (error) {
          reportActionError(error);
        }
      },
      async createUploadedTasks(files: File[], payload: SubtitleTaskRequest) {
        try {
          const createdTasks: TaskRecord[] = [];
          for (const file of files) {
            const uploaded = await api.uploadFile(file, configRef.current.backend_url);
            const created = await api.createTask({
              ...payload,
              input_path: undefined,
              output_dir: undefined,
              upload_id: uploaded.upload_id,
              kind: uploaded.kind,
            }, configRef.current.backend_url);
            createdTasks.push(normalizeTask(created));
          }
          setState((current) => ({ ...current, error: undefined, tasks: [...createdTasks.reverse(), ...current.tasks] }));
        } catch (error) {
          reportActionError(error);
          throw error;
        }
      },
      async downloadArtifact(taskId: string, kind: "original" | "translated") {
        try {
          const { blob, filename } = await api.downloadArtifact(taskId, kind, configRef.current.backend_url);
          const href = URL.createObjectURL(blob);
          try {
            const link = document.createElement("a");
            link.href = href;
            link.download = filename;
            document.body.appendChild(link);
            link.click();
            link.remove();
          } finally {
            URL.revokeObjectURL(href);
          }
        } catch (error) {
          reportActionError(error);
          throw error;
        }
      },
      async pauseTask(taskId: string) {
        try {
          const task = await api.pauseTask(taskId, configRef.current.backend_url);
          setState((current) => ({ ...current, error: undefined, tasks: current.tasks.map((item) => (item.id === taskId ? { ...item, ...normalizeTask(task) } : item)) }));
        } catch (error) {
          reportActionError(error);
        }
      },
      async resumeTask(taskId: string) {
        try {
          const task = await api.resumeTask(taskId, configRef.current.backend_url);
          setState((current) => ({ ...current, error: undefined, tasks: current.tasks.map((item) => (item.id === taskId ? { ...item, ...normalizeTask(task) } : item)) }));
        } catch (error) {
          reportActionError(error);
        }
      },
      async cancelTask(taskId: string) {
        try {
          const task = await api.cancelTask(taskId, configRef.current.backend_url);
          setState((current) => ({ ...current, error: undefined, tasks: current.tasks.map((item) => (item.id === taskId ? { ...item, ...normalizeTask(task) } : item)) }));
        } catch (error) {
          reportActionError(error);
        }
      },
      async deleteTask(taskId: string) {
        try {
          await api.deleteTask(taskId, configRef.current.backend_url);
          setState((current) => ({ ...current, error: undefined, tasks: current.tasks.filter((item) => item.id !== taskId) }));
        } catch (error) {
          reportActionError(error);
        }
      },
      async clearLogs() {
        try {
          const result = await api.clearLogs(configRef.current.backend_url);
          setState((current) => ({
            ...current,
            logs: result.failed.length ? current.logs : [],
            error: result.failed.length ? `部分日志无法清除：${result.failed.map((item) => item.file).join("、")}` : undefined,
          }));
        } catch (error) {
          reportActionError(error);
        }
      },
      refresh: () => refresh(),
    }),
    [refresh, reportActionError],
  );

  return { ...state, backendUrl, actions };
}
