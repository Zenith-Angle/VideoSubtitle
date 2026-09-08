from __future__ import annotations

import json
import inspect
import os
import subprocess
import uuid
from pathlib import Path

from video_subtitle.config.manager import ConfigManager


class AudioService:
    def __init__(self, config: ConfigManager):
        self.config = config

    def _run_media_probe(self, cmd: list[str], should_stop=None) -> subprocess.CompletedProcess[str]:
        """Run ffmpeg/ffprobe with a cancellable process boundary."""
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        while True:
            try:
                # communicate continuously drains stdout/stderr while the timeout
                # keeps cancellation responsive for long-running FFmpeg jobs.
                stdout, stderr = process.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if not (should_stop and should_stop()):
                    continue
                process.terminate()
                try:
                    process.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                raise RuntimeError("任务已取消")
        result = subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, cmd, output=stdout, stderr=stderr)
        return result

    def ensure_video_has_audio(self, video_path: Path) -> None:
        cmd = [
            self.config.ffprobe_path(),
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(video_path),
        ]
        try:
            result = self._run_media_probe(cmd)
        except FileNotFoundError as exc:
            raise RuntimeError("FFprobe 不可用，请在配置中设置 ffmpeg_path。") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"无法检测视频音轨: {exc.stderr}") from exc
        data = json.loads(result.stdout or "{}")
        if not data.get("streams"):
            raise RuntimeError("视频文件没有可识别音轨。")

    def _invoke_media_probe(self, cmd: list[str], should_stop=None):
        probe = self._run_media_probe
        if "should_stop" in inspect.signature(probe).parameters:
            return probe(cmd, should_stop=should_stop)
        return probe(cmd)

    def transcode_to_wav(self, media_path: Path, *, source_kind: str, progress_callback=None, should_stop=None) -> Path:
        if not media_path.exists():
            raise FileNotFoundError(f"媒体文件不存在: {media_path}")
        if source_kind == "video":
            self.ensure_video_has_audio(media_path)
        output = self.config.paths.temp_dir() / f"audio_{uuid.uuid4().hex}.wav"
        cmd = [
            self.config.ffmpeg_path(),
            "-y",
            "-i",
            str(media_path),
        ]
        if source_kind == "video":
            # 视频输入需要显式丢弃画面流；纯音频输入只做采样率和声道归一化。
            cmd.append("-vn")
        cmd.extend([
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(output),
        ])
        try:
            self._invoke_media_probe(cmd, should_stop=should_stop)
        except FileNotFoundError as exc:
            output.unlink(missing_ok=True)
            raise RuntimeError("FFmpeg 不可用，请在配置中设置 ffmpeg_path。") from exc
        except subprocess.CalledProcessError as exc:
            output.unlink(missing_ok=True)
            raise RuntimeError(f"音频转换失败: {exc.stderr}") from exc
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        if progress_callback:
            progress_callback(100, "音频准备完成")
        return output

    def extract_audio(self, video_path: Path, progress_callback=None, should_stop=None) -> Path:
        return self.transcode_to_wav(video_path, source_kind="video", progress_callback=progress_callback, should_stop=should_stop)

    def prepare_audio(self, audio_path: Path, progress_callback=None, should_stop=None) -> Path:
        return self.transcode_to_wav(audio_path, source_kind="audio", progress_callback=progress_callback, should_stop=should_stop)
