import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, defaultConfig, mergeConfig, normalizeTask, wsUrl } from "../api/client";
import type { AppConfig, HealthResponse, LogEntry, ModelStatus, ProgressEvent, SubtitleTaskRequest, TaskRecord } from "../api/types";

interface BackendState {
  config: AppConfig;
  health?: HealthResponse;
  tasks: TaskRecord[];
  logs: LogEntry[];
  models: ModelStatus[];
  loading: boolean;
  error?: string;
  wsConnected: boolean;
}

function toErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function resolveTauriBackendUrl(): Promise<string | undefined> {
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    const port = await invoke<number>("get_backend_port");
    return `http://127.0.0.1:${port}`;
  } catch {
    // 浏览器预览没有 Tauri invoke，继续使用默认后端地址。
    return undefined;
  }
}

async function recoverTauriBackendUrl(currentUrl: string): Promise<string | undefined> {
  const resolved = await resolveTauriBackendUrl();
  return resolved ?? currentUrl;
}

export function useBackend() {
  const [state, setState] = useState<BackendState>({
    config: defaultConfig,
    tasks: [],
    logs: [],
    models: [],
    loading: true,
    wsConnected: false,
  });
  const configRef = useRef(defaultConfig);
  const wsGenerationRef = useRef(0);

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
        error: undefined,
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

  useEffect(() => {
    let cancelled = false;
    void resolveTauriBackendUrl().then((url) => {
      if (!cancelled && url && url !== configRef.current.backend_url) {
        setState((current) => ({
          ...current,
          config: { ...current.config, backend_url: url },
        }));
        void refresh(url);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [refresh]);

  useEffect(() => {
    void refresh();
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
  }, [refresh]);

  useEffect(() => {
    let disposed = false;
    let reconnectTimer: number | undefined;
    let progressSocket: WebSocket | undefined;
    let logSocket: WebSocket | undefined;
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
    const scheduleReconnect = () => {
      if (!isCurrent() || reconnectTimer !== undefined) {
        return;
      }
      reconnectTimer = window.setTimeout(() => {
        reconnectTimer = undefined;
        connect();
      }, 1500);
    };

    const handleProgressMessage = (event: MessageEvent) => {
      try {
        const payload = JSON.parse(event.data) as ProgressEvent;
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
      const payload =
        typeof event.data === "string" && event.data.trim().startsWith("{")
          ? JSON.parse(event.data)
          : { type: "log", level: "info", message: String(event.data), time: new Date().toISOString() };
      if (payload.type && payload.type !== "log") {
        return;
      }
      if (!payload.message) {
        return;
      }
      const entry: LogEntry = {
        level: payload.level ?? "info",
        message: String(payload.message),
        time: payload.time ?? new Date().toISOString(),
        logger: payload.logger,
        task_id: payload.task_id,
      };
      setState((current) => ({ ...current, logs: [entry, ...current.logs].slice(0, 300) }));
    };

    function connect() {
      if (!isCurrent()) {
        return;
      }
      progressSocket?.close();
      logSocket?.close();
      openState.progress = false;
      openState.logs = false;
      setConnected();

      progressSocket = new WebSocket(wsUrl("/api/tasks/ws", backendUrl));
      logSocket = new WebSocket(wsUrl("/api/logs/ws", backendUrl));

      progressSocket.onopen = () => {
        openState.progress = true;
        setConnected();
      };
      progressSocket.onclose = () => {
        openState.progress = false;
        setConnected();
        scheduleReconnect();
      };
      progressSocket.onerror = () => {
        openState.progress = false;
        setConnected();
      };
      progressSocket.onmessage = handleProgressMessage;

      logSocket.onopen = () => {
        openState.logs = true;
        setConnected();
      };
      logSocket.onclose = () => {
        openState.logs = false;
        setConnected();
        scheduleReconnect();
      };
      logSocket.onerror = () => {
        openState.logs = false;
        setConnected();
      };
      logSocket.onmessage = handleLogMessage;
    }

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== undefined) {
        window.clearTimeout(reconnectTimer);
      }
      progressSocket?.close();
      logSocket?.close();
    };
  }, [backendUrl]);

  const actions = useMemo(
    () => ({
      setConfig(config: AppConfig) {
        setState((current) => ({ ...current, config }));
      },
      async saveConfig(config: AppConfig) {
        const saved = await api.saveConfig(config, config.backend_url);
        setState((current) => ({ ...current, config: { ...mergeConfig(saved), backend_url: config.backend_url } }));
      },
      async createTask(payload: SubtitleTaskRequest) {
        const created = await api.createTask(payload, configRef.current.backend_url).catch(async (error) => {
          const url = await recoverTauriBackendUrl(configRef.current.backend_url);
          if (url) {
            setState((current) => ({ ...current, config: { ...current.config, backend_url: url } }));
            return api.createTask(payload, url);
          }
          throw error;
        });
        setState((current) => ({ ...current, tasks: [normalizeTask(created), ...current.tasks] }));
      },
      async pauseTask(taskId: string) {
        const task = await api.pauseTask(taskId, configRef.current.backend_url);
        setState((current) => ({ ...current, tasks: current.tasks.map((item) => (item.id === taskId ? normalizeTask(task) : item)) }));
      },
      async resumeTask(taskId: string) {
        const task = await api.resumeTask(taskId, configRef.current.backend_url);
        setState((current) => ({ ...current, tasks: current.tasks.map((item) => (item.id === taskId ? normalizeTask(task) : item)) }));
      },
      async cancelTask(taskId: string) {
        const task = await api.cancelTask(taskId, configRef.current.backend_url);
        setState((current) => ({ ...current, tasks: current.tasks.map((item) => (item.id === taskId ? normalizeTask(task) : item)) }));
      },
      async deleteTask(taskId: string) {
        await api.deleteTask(taskId, configRef.current.backend_url);
        setState((current) => ({ ...current, tasks: current.tasks.filter((item) => item.id !== taskId) }));
      },
      async clearLogs() {
        await api.clearLogs(configRef.current.backend_url);
        setState((current) => ({ ...current, logs: [] }));
      },
      refresh: () => refresh(),
    }),
    [refresh],
  );

  return { ...state, backendUrl, actions };
}
