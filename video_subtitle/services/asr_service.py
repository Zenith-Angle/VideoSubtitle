from __future__ import annotations

import re
import threading
from dataclasses import replace
from pathlib import Path

from video_subtitle.config.manager import ConfigManager
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.asr_providers import create_asr_provider
from video_subtitle.infra.model_assets import resolve_asr_preset
from video_subtitle.infra.models import AsrOptions, AsrTranscript


class ASRService:
    _semaphore = threading.Semaphore(1)

    def __init__(self, config: ConfigManager):
        self.config = config
        self._providers: dict[tuple[str, str], object] = {}
        self.last_provider: str | None = None
        self.last_model: str | None = None

    def transcribe(
        self,
        audio_path: Path,
        progress_callback=None,
        asr_config_override: dict | None = None,
        segment_callback=None,
    ) -> list[SubtitleSegment]:
        transcript = self.transcribe_transcript(
            audio_path,
            progress_callback,
            asr_config_override=asr_config_override,
            segment_callback=segment_callback,
        )
        asr_config = {**self.config.get().get("asr", {}), **(asr_config_override or {})}
        language = transcript.language or asr_config.get("language") or "auto"
        result = []
        for item in transcript.segments:
            if item.words:
                group = []
                def flush(count=None):
                    if not group:
                        return
                    selected = group[:count] if count else group[:]
                    text = "".join(str(w["word"]) for w in selected).strip()
                    start = max(item.start, float(selected[0]["start"]))
                    end = min(item.end, float(selected[-1]["end"]))
                    if text and end > start:
                        result.append(SubtitleSegment(len(result) + 1, start, end, text, language))
                    del group[:len(selected)]
                for word in item.words:
                    if group and float(word["start"]) - float(group[-1]["end"]) > .65:
                        flush()
                    if group and (float(word["end"]) - float(group[0]["start"]) > 7
                                  or sum(len(str(w["word"])) for w in group) > 90):
                        boundaries = [i + 1 for i, w in enumerate(group)
                                      if re.search(r"[,.!?;:，。！？；：][\"'’”)]*$", str(w["word"]))]
                        flush(boundaries[-1] if boundaries else None)
                        if group and float(word["end"]) - float(group[0]["start"]) > 7:
                            flush()
                    group.append(word)
                    if (float(word["end"]) - float(group[0]["start"]) >= 2.5
                            and re.search(r"[.!?。！？][\"'’”)]*$", str(word["word"]))):
                        flush()
                flush()
            elif item.text.strip():
                result.append(SubtitleSegment(len(result) + 1, item.start, item.end, item.text, language))
        # Isolated one-word replies need enough display time, without overlapping
        # the next utterance or extending beyond the media.
        for index, segment in enumerate(result):
            limit = result[index + 1].start if index + 1 < len(result) else transcript.duration
            if limit is not None and segment.end - segment.start < .5:
                segment.end = max(segment.end, min(segment.start + .5, limit))
        return result

    def transcribe_transcript(
        self,
        audio_path: Path,
        progress_callback=None,
        asr_config_override: dict | None = None,
        segment_callback=None,
    ) -> AsrTranscript:
        """Run the selected preset once while retaining provider metadata."""

        asr_config = {**self.config.get().get("asr", {}), **(asr_config_override or {})}
        preset = resolve_asr_preset(
            asr_config.get("preset") or asr_config.get("asr_preset"),
            engine=asr_config.get("engine"),
            model=asr_config.get("model"),
        )
        self.last_provider = preset.provider
        self.last_model = preset.model_name
        provider = self._provider(preset.provider, preset.model_name)
        language = None if asr_config.get("language") == "auto" else asr_config.get("language")
        extra = dict(asr_config.get("extra") or {})
        if preset.name == "sensevoice-optimized":
            # 优化预设固定启用本地 VAD 和时间戳输出，确保生产链路写出字幕级时间轴。
            extra.update(
                {
                    "merge_vad": False,
                    "output_timestamp": True,
                    "batch_size_s": extra.get("batch_size_s", 60),
                    "progress_chunk_seconds": extra.get("progress_chunk_seconds", 300),
                }
            )
        elif preset.name == "whisperx-silero-optimized":
            # WhisperX 正式预设固定使用 Silero VAD，避免走需要 pyannote 权限的默认路径。
            extra.update({"vad_method": "silero", "batch_size": extra.get("batch_size", 16)})
        with self._semaphore:
            transcript = provider.transcribe(
                str(audio_path),
                AsrOptions(
                    model_name=preset.model_name,
                    language=language,
                    device=asr_config.get("device", "auto"),
                    compute_type=asr_config.get("compute_type", "int8"),
                    vad_filter=bool(asr_config.get("vad_filter", True)),
                    beam_size=int(asr_config.get("beam_size", 5)),
                    progress_callback=progress_callback,
                    segment_callback=segment_callback,
                    extra=extra,
                ),
            )
        reported_language = str(transcript.language or "").strip().lower().replace("_", "-")
        if reported_language in {"", "auto", "unknown"}:
            sample = "\n".join(item.text for item in transcript.segments[:20])
            if re.search(r"[\u3040-\u30ff]", sample):
                transcript = replace(transcript, language="ja")
            elif re.search(r"[\uac00-\ud7af]", sample):
                transcript = replace(transcript, language="ko")
            elif re.search(r"[\u4e00-\u9fff]", sample):
                transcript = replace(transcript, language="zh")
            elif re.search(r"[A-Za-z]", sample):
                transcript = replace(transcript, language="en")
        return transcript

    def release_provider(self, asr_config_override: dict | None = None) -> None:
        """Release loaded model state for the selected provider."""

        asr_config = {**self.config.get().get("asr", {}), **(asr_config_override or {})}
        preset = resolve_asr_preset(
            asr_config.get("preset") or asr_config.get("asr_preset"),
            engine=asr_config.get("engine"),
            model=asr_config.get("model"),
        )
        with self._semaphore:
            provider = self._providers.pop((preset.provider, preset.model_name), None)
            close = getattr(provider, "close", None)
            if callable(close):
                close()

    def release_all(self) -> None:
        # A cache-only task owns no model and must not wait behind another
        # task recognizing hours of audio merely to finish its empty cleanup.
        if not self._providers:
            return
        with self._semaphore:
            providers = list(self._providers.values())
            self._providers.clear()
            for provider in providers:
                close = getattr(provider, "close", None)
                if callable(close):
                    close()

    def _provider(self, engine: str, model: str):
        key = (engine, model)
        if key in self._providers:
            return self._providers[key]

        provider = create_asr_provider(engine, self.config.model_dir())
        self._providers[key] = provider
        return provider
