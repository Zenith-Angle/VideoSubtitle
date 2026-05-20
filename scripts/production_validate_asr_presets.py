from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import suppress
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = Path(
    r"C:\Users\25830\Videos\超时空辉夜姬\[Feibanyama] Cosmic Princess Kaguya [NF WebRip 1080p HEVC OPUS Multi-Audio Multi-Subs].mkv"
)
DEFAULT_OUTPUT = ROOT / "cache" / "asr_production_validation"
REFERENCE_DIR = ROOT / "cache" / "asr_benchmark_full" / "references"
PRESETS = ("large-v3-turbo", "sensevoice-optimized", "whisperx-silero-optimized")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
SECRET_RE = re.compile(r"(api_key|Authorization|Bearer|sk-|sk-proj)", re.IGNORECASE)
LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TRANSIENT_HTTP_STATUS = {502, 503, 504}


def request_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    if payload is not None:
        request.add_header("Content-Type", "application/json")
    # 本机 API 验证必须直连 127.0.0.1，避免系统代理偶发返回 502 干扰生产任务状态判断。
    with LOCAL_OPENER.open(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
        return json.loads(raw) if raw else None


def request_json_with_retry(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
    retries: int = 5,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            return request_json(method, url, payload=payload, timeout=timeout)
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in TRANSIENT_HTTP_STATUS or attempt == retries - 1:
                raise
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt == retries - 1:
                raise
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"请求重试失败：{last_error}")


def wait_for_backend(base_url: str, timeout_seconds: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            health = request_json_with_retry("GET", f"{base_url}/api/health", timeout=5, retries=2)
            if health.get("status") == "online":
                return
        except Exception as exc:
            last_error = exc
        time.sleep(1)
    raise RuntimeError(f"后端启动超时：{last_error}")


def parse_srt(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    pattern = re.compile(
        r"\d+\s*\n(?P<start>\d\d:\d\d:\d\d,\d\d\d)\s*-->\s*(?P<end>\d\d:\d\d:\d\d,\d\d\d)\s*\n(?P<text>.*?)(?=\n\s*\n|\Z)",
        re.S,
    )
    return [
        {
            "start": parse_srt_time(match.group("start")),
            "end": parse_srt_time(match.group("end")),
            "text": clean_text(match.group("text")),
        }
        for match in pattern.finditer(text.strip())
    ]


def parse_srt_time(value: str) -> float:
    hours, minutes, rest = value.split(":")
    seconds, millis = rest.split(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000.0


def clean_text(text: str) -> str:
    text = text.replace("\u200e", "").replace("\ufeff", "")
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\{.*?\}", "", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text: str, *, lang: str) -> str:
    text = clean_text(text)
    text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"（.*?）|\(.*?\)", "", text)
    if lang == "zh":
        text = re.sub(r"[^\u3400-\u9fff\w]", "", text)
    elif lang == "ja":
        text = re.sub(r"[^\u3040-\u30ff\u3400-\u9fff\w]", "", text)
    else:
        text = re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff]", "", text)
    return text.lower()


def text_similarity(a: str, b: str, *, lang: str) -> float:
    left = normalize_text(a, lang=lang)
    right = normalize_text(b, lang=lang)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def window_text(segments: list[dict[str, Any]], start: float, end: float) -> str:
    return "".join(item["text"] for item in segments if item["end"] >= start and item["start"] <= end)


def coverage_metrics(candidate: list[dict[str, Any]], reference: list[dict[str, Any]], *, lang: str) -> dict[str, Any]:
    if not candidate or not reference:
        return {"line_coverage": 0.0, "window_similarity_mean": 0.0, "window_similarity_median": 0.0}
    matched = 0
    sims: list[float] = []
    for ref in reference:
        cand_text = window_text(candidate, max(0.0, ref["start"] - 1.0), ref["end"] + 1.0)
        sim = text_similarity(cand_text, ref["text"], lang=lang)
        sims.append(sim)
        if sim >= 0.18:
            matched += 1
    sims_sorted = sorted(sims)
    median = sims_sorted[len(sims_sorted) // 2] if sims_sorted else 0.0
    return {
        "line_coverage": matched / len(reference),
        "window_similarity_mean": sum(sims) / len(sims) if sims else 0.0,
        "window_similarity_median": median,
    }


def srt_stats(path: Path, *, lang: str) -> dict[str, Any]:
    segments = parse_srt(path)
    empty = sum(1 for item in segments if not item["text"])
    kana = sum(1 for item in segments if KANA_RE.search(item["text"]))
    durations = [max(0.0, item["end"] - item["start"]) for item in segments]
    return {
        "path": str(path),
        "exists": path.exists(),
        "bytes": path.stat().st_size if path.exists() else 0,
        "segments": len(segments),
        "empty_segments": empty,
        "kana_segments": kana,
        "max_duration": max(durations, default=0.0),
        "mean_duration": sum(durations) / len(durations) if durations else 0.0,
        "parsed": segments,
        "lang": lang,
    }


def classify_stage_seconds(messages: list[dict[str, Any]]) -> dict[str, float]:
    stage_times: list[tuple[str, float]] = []
    for message in messages:
        if message.get("type") != "stage":
            continue
        stage = str(message.get("data") or "")
        stage_times.append((stage, time.monotonic()))
    # 当前 API 不暴露每条 message 的时间戳，因此生产验证用轮询观测阶段变化来统计耗时。
    return {}


def start_backend(port: int, config_path: Path, output_log: Path, cache_dir: Path | None) -> tuple[subprocess.Popen, Any]:
    env = os.environ.copy()
    if cache_dir is not None:
        # 验证脚本用独立缓存目录强制走真实在线翻译，不复制包含 API key 的配置文件。
        env["VIDEOSUBTITLE_CACHE_DIR"] = str(cache_dir)
    embedded = ROOT / "release" / "embedded-python"
    python_exe = embedded / "python.exe"
    backend = embedded / "backend"
    if python_exe.exists() and backend.exists():
        command = [
            str(python_exe),
            "-m",
            "video_subtitle.main",
            "--port",
            str(port),
            "--config",
            str(config_path),
        ]
        env["PYTHONPATH"] = str(backend)
    else:
        command = [
            sys.executable,
            "-m",
            "video_subtitle.main",
            "--port",
            str(port),
            "--config",
            str(config_path),
        ]
    command = [
        *command,
    ]
    output_log.parent.mkdir(parents=True, exist_ok=True)
    log_handle = output_log.open("w", encoding="utf-8", errors="replace")
    process = subprocess.Popen(
        command,
        cwd=str(ROOT / "release"),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return process, log_handle


def stop_backend(process: subprocess.Popen, log_handle: Any) -> None:
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        with suppress(Exception):
            process.wait(timeout=5)
    log_handle.close()


def create_task(base_url: str, video: Path, preset: str) -> str:
    payload = {
        "input_path": str(video),
        "kind": "video",
        "source_language": "ja",
        "target_language": "zh",
        "asr_preset": preset,
    }
    data = request_json_with_retry("POST", f"{base_url}/api/tasks", payload, timeout=30, retries=5)
    return data["task_id"]


def poll_task(base_url: str, task_id: str, timeout_seconds: float) -> tuple[dict[str, Any], dict[str, float], list[dict[str, Any]]]:
    deadline = time.monotonic() + timeout_seconds
    stage_started = time.monotonic()
    current_stage = ""
    stage_seconds: dict[str, float] = {}
    snapshots: list[dict[str, Any]] = []
    consecutive_timeouts = 0
    while time.monotonic() < deadline:
        try:
            task = request_json("GET", f"{base_url}/api/tasks/{task_id}", timeout=60)
            consecutive_timeouts = 0
        except TimeoutError as exc:
            consecutive_timeouts += 1
            snapshots.append(
                {
                    "time": time.time(),
                    "status": "poll_timeout",
                    "stage": current_stage,
                    "error": str(exc),
                    "consecutive_timeouts": consecutive_timeouts,
                }
            )
            if consecutive_timeouts >= 20:
                raise
            time.sleep(10)
            continue
        except urllib.error.HTTPError as exc:
            consecutive_timeouts += 1
            snapshots.append(
                {
                    "time": time.time(),
                    "status": "poll_http_error",
                    "stage": current_stage,
                    "error": f"HTTP {exc.code}: {exc.reason}",
                    "consecutive_timeouts": consecutive_timeouts,
                }
            )
            if exc.code not in TRANSIENT_HTTP_STATUS or consecutive_timeouts >= 20:
                raise
            time.sleep(10)
            continue
        except urllib.error.URLError as exc:
            consecutive_timeouts += 1
            snapshots.append(
                {
                    "time": time.time(),
                    "status": "poll_url_error",
                    "stage": current_stage,
                    "error": str(exc),
                    "consecutive_timeouts": consecutive_timeouts,
                }
            )
            if consecutive_timeouts >= 20:
                raise
            time.sleep(10)
            continue
        progress = task.get("progress") or {}
        stage = str(task.get("stage") or progress.get("stage_name") or "")
        if stage != current_stage:
            if current_stage:
                stage_seconds[current_stage] = stage_seconds.get(current_stage, 0.0) + time.monotonic() - stage_started
            current_stage = stage
            stage_started = time.monotonic()
        snapshots.append(
            {
                "time": time.time(),
                "status": task.get("status"),
                "stage": stage,
                "overall_progress": progress.get("overall_progress"),
                "stage_progress": progress.get("stage_progress"),
                "translated_count": progress.get("translated_count"),
                "total_segments": progress.get("total_segments"),
                "error": task.get("error"),
            }
        )
        if task.get("status") in {"completed", "finished", "failed", "cancelled"}:
            if current_stage:
                stage_seconds[current_stage] = stage_seconds.get(current_stage, 0.0) + time.monotonic() - stage_started
            return task, stage_seconds, snapshots
        time.sleep(5)
    raise TimeoutError(f"任务超时：{task_id}")


def archive_outputs(task: dict[str, Any], preset_dir: Path) -> dict[str, Path]:
    result = task.get("result") or {}
    original = Path(result.get("original_srt") or "")
    chinese = Path(result.get("chinese_srt") or "")
    if not original.exists() or original.stat().st_size == 0:
        raise RuntimeError(f"原文 SRT 不存在或为空：{original}")
    if not chinese.exists() or chinese.stat().st_size == 0:
        raise RuntimeError(f"中文 SRT 不存在或为空：{chinese}")
    archived_original = preset_dir / "original.srt"
    archived_chinese = preset_dir / "chinese.srt"
    shutil.copy2(original, archived_original)
    shutil.copy2(chinese, archived_chinese)
    return {"original": archived_original, "chinese": archived_chinese}


def production_output_paths(video: Path, language: str = "ja", min_mtime: float = 0.0) -> dict[str, Path]:
    suffix = {"ja": "_jp", "jp": "_jp", "jpn": "_jp", "zh": "_zh"}.get(language.lower(), f"_{language}")
    original_candidates = [
        video.with_name(f"{video.stem}{suffix}.srt"),
        video.with_name(f"{video.stem}_ja.srt"),
        video.with_name(f"{video.stem}_auto.srt"),
    ]
    fresh_originals = [
        path for path in original_candidates
        if path.exists() and path.stat().st_mtime >= min_mtime
    ]
    return {
        "original": max(fresh_originals, key=lambda path: path.stat().st_mtime) if fresh_originals else original_candidates[0],
        "chinese": video.with_suffix(".srt"),
    }


def archive_existing_outputs(video: Path, preset_dir: Path, language: str = "ja", min_mtime: float = 0.0) -> dict[str, Path]:
    paths = production_output_paths(video, language, min_mtime=min_mtime)
    for path in paths.values():
        if not path.exists() or path.stat().st_mtime < min_mtime:
            raise RuntimeError(f"输出文件不是本轮任务新生成：{path}")
    return archive_outputs(
        {
            "result": {
                "original_srt": str(paths["original"]),
                "chinese_srt": str(paths["chinese"]),
            }
        },
        preset_dir,
    )


def archive_outputs_from_result(result: dict[str, Any], preset_dir: Path) -> dict[str, Path]:
    return archive_outputs({"result": result}, preset_dir)


def evaluate_outputs(paths: dict[str, Path], references: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    original = srt_stats(paths["original"], lang="ja")
    chinese = srt_stats(paths["chinese"], lang="zh")
    ja_coverage = coverage_metrics(original["parsed"], references["ja"], lang="ja")
    zh_coverage = coverage_metrics(chinese["parsed"], references["zh"], lang="zh")
    for item in (original, chinese):
        item.pop("parsed", None)
    return {
        "original": original,
        "chinese": chinese,
        "ja_reference": ja_coverage,
        "zh_reference": zh_coverage,
        "checks": {
            "segment_count_reasonable": original["segments"] > 50 and chinese["segments"] > 50 and original["segments"] == chinese["segments"],
            "not_single_giant_segment": original["segments"] > 1 and original["max_duration"] <= 30.0,
            "chinese_kana_residue_ok": chinese["kana_segments"] <= max(10, math.ceil(chinese["segments"] * 0.05)),
        },
    }


def write_report(summary: dict[str, Any], output_dir: Path) -> Path:
    lines = [
        "# ASR 三预设全片生产验证报告",
        "",
        f"- 视频：`{summary['video']}`",
        f"- 后端：`{summary['backend_url']}`",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Preset | 状态 | ASR估算 | 翻译估算 | 总耗时 | 原文/中文条数 | 中文假名残留 | 日文覆盖 | 中文覆盖 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary["runs"]:
        stages = item.get("stage_seconds", {})
        asr_seconds = stages.get("transcribing", 0.0)
        translation_seconds = stages.get("translating", 0.0)
        metrics = item.get("metrics", {})
        original = metrics.get("original", {})
        chinese = metrics.get("chinese", {})
        ja = metrics.get("ja_reference", {})
        zh = metrics.get("zh_reference", {})
        lines.append(
            "| {preset} | {status} | {asr:.1f}s | {translation:.1f}s | {total:.1f}s | {src}/{zh_count} | {kana} | {ja_cov:.3f} | {zh_cov:.3f} |".format(
                preset=item["preset"],
                status=item["status"],
                asr=asr_seconds,
                translation=translation_seconds,
                total=item.get("elapsed_seconds", 0.0),
                src=original.get("segments", 0),
                zh_count=chinese.get("segments", 0),
                kana=chinese.get("kana_segments", 0),
                ja_cov=ja.get("line_coverage", 0.0),
                zh_cov=zh.get("line_coverage", 0.0),
            )
        )
    lines.extend(["", "## 详细结果", ""])
    for item in summary["runs"]:
        lines.extend(
            [
                f"### {item['preset']}",
                "",
                f"- task_id：`{item.get('task_id', '')}`",
                f"- 状态：{item['status']}",
                f"- 输出目录：`{item.get('artifact_dir', '')}`",
                f"- 原文 SRT：`{item.get('outputs', {}).get('original', '')}`",
                f"- 中文 SRT：`{item.get('outputs', {}).get('chinese', '')}`",
                f"- 检查：`{json.dumps(item.get('metrics', {}).get('checks', {}), ensure_ascii=False)}`",
                "",
            ]
        )
        if item.get("error"):
            lines.extend([f"- 错误：{item['error']}", ""])
    report = output_dir / "production_validation_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def scan_secrets(paths: list[Path]) -> list[str]:
    hits: list[str] = []
    for path in paths:
        if not path.exists() or path.is_dir():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if SECRET_RE.search(text):
            hits.append(str(path))
    return hits


def finalize_existing_run(record: dict[str, Any], references: dict[str, list[dict[str, Any]]]) -> bool:
    if record.get("status") not in {"completed", "finished"}:
        return False
    preset_dir = Path(record["artifact_dir"])
    existing_outputs = record.get("outputs") if isinstance(record.get("outputs"), dict) else {}
    existing_original = Path(str(existing_outputs.get("original", "")))
    existing_chinese = Path(str(existing_outputs.get("chinese", "")))
    if existing_original.exists() and existing_chinese.exists():
        outputs = {"original": existing_original, "chinese": existing_chinese}
    else:
        result = record.get("task_result")
        if not isinstance(result, dict):
            return False
        outputs = archive_outputs_from_result(result, preset_dir)
    record["outputs"] = {key: str(value) for key, value in outputs.items()}
    record["metrics"] = evaluate_outputs(outputs, references)
    checks = record.get("metrics", {}).get("checks", {})
    if checks and not all(checks.values()):
        return False
    record.pop("error", None)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="真实后端链路验证三种 ASR preset")
    parser.add_argument("--video", default=str(DEFAULT_VIDEO))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--port", type=int, default=18943)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--presets", default=",".join(PRESETS))
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--no-resume", action="store_true", help="忽略已有验证摘要，强制重跑指定 preset。")
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise FileNotFoundError(video)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    references = {
        "ja": parse_srt(REFERENCE_DIR / "official.ja.srt"),
        "zh": parse_srt(REFERENCE_DIR / "official.zh.srt"),
    }
    resume_path = output_dir / "production_validation_summary.json"
    resumed_runs: dict[str, dict[str, Any]] = {}
    resumed_models: list[dict[str, Any]] | None = None
    if resume_path.exists() and not args.no_resume:
        try:
            existing = json.loads(resume_path.read_text(encoding="utf-8"))
            if isinstance(existing.get("models"), list):
                resumed_models = existing["models"]
            for item in existing.get("runs", []):
                if isinstance(item, dict) and finalize_existing_run(item, references):
                    resumed_runs[str(item.get("preset"))] = item
        except Exception:
            resumed_runs = {}
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else output_dir / "runtime_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / "release" / "config.json"
    backend_url = f"http://127.0.0.1:{args.port}"
    summary: dict[str, Any] = {
        "video": str(video),
        "backend_url": backend_url,
        "cache_dir": str(cache_dir),
        "runs": list(resumed_runs.values()),
    }
    if resumed_models is not None:
        summary["models"] = resumed_models
    try:
        for preset in [item.strip() for item in args.presets.split(",") if item.strip()]:
            if preset in resumed_runs:
                continue
            preset_dir = output_dir / preset
            preset_dir.mkdir(parents=True, exist_ok=True)
            process, log_handle = start_backend(args.port, config_path, preset_dir / "backend_output.log", cache_dir)
            start = time.monotonic()
            started_wall = time.time()
            record: dict[str, Any] = {"preset": preset, "artifact_dir": str(preset_dir)}
            try:
                wait_for_backend(backend_url)
                if "models" not in summary:
                    summary["models"] = request_json_with_retry("GET", f"{backend_url}/api/models", timeout=30, retries=5)
                task_id = create_task(backend_url, video, preset)
                record["task_id"] = task_id
                task, stage_seconds, snapshots = poll_task(backend_url, task_id, args.timeout)
                record["status"] = task.get("status")
                record["stage_seconds"] = stage_seconds
                record["elapsed_seconds"] = time.monotonic() - start
                (preset_dir / "task_snapshots.json").write_text(json.dumps(snapshots, ensure_ascii=False, indent=2), encoding="utf-8")
                record["task_result"] = task.get("result")
                if record["status"] not in {"completed", "finished"}:
                    raise RuntimeError(task.get("error") or f"任务状态异常：{record['status']}")
                outputs = archive_outputs(task, preset_dir)
                record["outputs"] = {key: str(value) for key, value in outputs.items()}
                record["metrics"] = evaluate_outputs(outputs, references)
            except Exception as exc:
                record["status"] = record.get("status", "failed")
                record["elapsed_seconds"] = time.monotonic() - start
                record["error"] = str(exc)
                try:
                    if not record.get("task_id"):
                        raise RuntimeError("任务未创建，不能复用视频旁输出")
                    outputs = archive_existing_outputs(video, preset_dir, "ja", min_mtime=started_wall)
                    metrics = evaluate_outputs(outputs, references)
                    if all(metrics.get("checks", {}).values()):
                        record["status"] = "finished"
                        record["outputs"] = {key: str(value) for key, value in outputs.items()}
                        record["metrics"] = metrics
                        record["recovered_from_outputs"] = True
                        record.pop("error", None)
                except Exception:
                    pass
            finally:
                stop_backend(process, log_handle)
            summary["runs"].append(record)
            (output_dir / "production_validation_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        report = write_report(summary, output_dir)
        summary_path = output_dir / "production_validation_summary.json"
        secret_hits = scan_secrets([summary_path, report])
        summary["secret_scan"] = {"files_scanned": [str(summary_path), str(report)], "hits": secret_hits}
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(summary, output_dir)
        return 0 if all(item.get("status") in {"completed", "finished"} for item in summary["runs"]) and not secret_hits else 1
    finally:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
