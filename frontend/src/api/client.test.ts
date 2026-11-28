import { beforeEach, describe, expect, it, vi } from "vitest";

import { api, normalizeTask, setSessionToken } from "./client";

function jsonResponse(payload: unknown, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("backend client session", () => {
  beforeEach(() => {
    setSessionToken("");
  });

  it("bootstraps a session before a protected request", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ token: "a".repeat(32) }))
      .mockResolvedValueOnce(jsonResponse([]));

    await api.listTasks("http://127.0.0.1:18923");

    expect(fetchMock.mock.calls[0][0]).toBe("http://127.0.0.1:18923/api/session");
    const headers = fetchMock.mock.calls[1][1]?.headers as Record<string, string>;
    expect(headers["X-VideoSubtitle-Token"]).toBe("a".repeat(32));
  });

  it("renews the session once after a 401", async () => {
    setSessionToken("o".repeat(32));
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ detail: "expired" }, 401))
      .mockResolvedValueOnce(jsonResponse({ token: "n".repeat(32) }))
      .mockResolvedValueOnce(jsonResponse([]));

    await api.listTasks("http://127.0.0.1:18923");

    expect(fetchMock).toHaveBeenCalledTimes(3);
    const headers = fetchMock.mock.calls[2][1]?.headers as Record<string, string>;
    expect(headers["X-VideoSubtitle-Token"]).toBe("n".repeat(32));
  });

  it("downloads an artifact using the server attachment filename", async () => {
    setSessionToken("d".repeat(32));
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("subtitle", {
      headers: { "Content-Disposition": "attachment; filename*=UTF-8''movie%20translated.srt" },
    }));

    const result = await api.downloadArtifact("task 1", "translated", "http://127.0.0.1:18923");

    expect(result.filename).toBe("movie translated.srt");
    expect(await result.blob.text()).toBe("subtitle");
  });

  it("surfaces FastAPI detail instead of raw JSON", async () => {
    setSessionToken("e".repeat(32));
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({ detail: "创建任务失败：配置不可用" }, 400),
    );

    await expect(api.createTask({
      input_path: "movie.mp4",
      kind: "video",
      workflow_mode: "advanced",
      content_profile: "jav",
      source_language: "ja",
      target_language: "zh",
      asr_preset: "sensevoice-optimized",
      asr_engine: "sensevoice",
      asr_model: "sensevoice",
      translation_profile: "deepseek_flash",
      fallback_chain: [],
    })).rejects.toMatchObject({
      message: "创建任务失败：配置不可用",
      status: 400,
    });
  });

  it("browses backend-local paths without sending file content", async () => {
    setSessionToken("p".repeat(32));
    const listing = {
      current_path: "E:\\media",
      parent_path: "E:\\",
      roots: ["E:\\"],
      entries: [{ name: "selected.mp4", path: "E:\\media\\selected.mp4", is_dir: false, size: 5 }],
    };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(jsonResponse(listing));

    const result = await api.browseLocalPaths({ path: "E:\\media" });

    expect(result).toEqual(listing);
    expect(fetchMock.mock.calls[0][0]).toBe("http://127.0.0.1:18923/api/local-paths/browse");
    const init = fetchMock.mock.calls[0][1];
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify({ path: "E:\\media" }));
  });

  it("keeps plain-text API errors readable", async () => {
    setSessionToken("e".repeat(32));
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("plain failure", { status: 500 }));

    await expect(api.listTasks()).rejects.toThrow("plain failure");
  });

  it("retries a failed task through the dedicated endpoint", async () => {
    setSessionToken("r".repeat(32));
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(jsonResponse({
      id: "task 1",
      status: "running",
    }));

    await api.retryTask("task 1", "http://127.0.0.1:18923");

    expect(fetchMock.mock.calls[0][0]).toBe("http://127.0.0.1:18923/api/tasks/task%201/retry");
    expect(fetchMock.mock.calls[0][1]?.method).toBe("POST");
  });

  it("tests a saved LLM profile with explicit cost acknowledgement", async () => {
    setSessionToken("t".repeat(32));
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(jsonResponse({
      ok: true,
      validation: "passed",
      message: "连接成功",
      request_sent: true,
      cost_risk: true,
      latency_ms: 123,
    }));

    await api.testLlmProfile("remote / profile", "http://127.0.0.1:18923");

    expect(fetchMock.mock.calls[0][0]).toBe("http://127.0.0.1:18923/api/config/llm/profiles/remote%20%2F%20profile/test");
    const init = fetchMock.mock.calls[0][1];
    expect(init?.method).toBe("POST");
    expect(init?.body).toBe(JSON.stringify({ acknowledge_cost: true }));
  });
});

describe("task response normalization", () => {
  it("keeps compatibility with legacy task_id and file_path fields", () => {
    const task = normalizeTask({
      task_id: "task-1",
      file_path: "C:\\media\\demo.mp4",
      status: "running",
      progress: { overall_progress: 35, stage_progress: 70 },
    } as never);

    expect(task.id).toBe("task-1");
    expect(task.name).toBe("demo.mp4");
    expect(task.input_path).toBe("C:\\media\\demo.mp4");
    expect(task.overall_progress).toBe(35);
    expect(task.stage_progress).toBe(70);
  });
});
