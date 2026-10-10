"""ASR provider 实现。

依赖全部延迟导入，保证基础 API、配置页和模型检查在未安装重型依赖时仍可用。
"""

from __future__ import annotations

import collections
import gc
import re
import tempfile
import uuid
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .errors import ProviderError, ProviderUnavailableError
from .model_assets import require_model_asset
from .models import AsrOptions, AsrSegment, AsrTranscript


class AsrProvider(ABC):
    name: str

    @abstractmethod
    def transcribe(self, audio_path: str | Path, options: AsrOptions) -> AsrTranscript:
        """识别音频并返回标准化结果。"""

    def close(self) -> None:
        """Release loaded model state held by this provider."""


def _release_accelerator_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _import_optional(module_name: str, package_hint: str) -> Any:
    try:
        return __import__(module_name, fromlist=["*"])
    except ImportError as exc:
        raise ProviderUnavailableError(f"缺少可选依赖 {package_hint}，请先安装后再启用该 provider") from exc


def _clean_sensevoice_text(text: str) -> str:
    try:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        text = rich_transcription_postprocess(text)
    except Exception:
        text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"<\|.*?\|>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _join_sensevoice_words(words: list[str]) -> str:
    """FunASR words are words for Latin scripts but characters for CJK."""
    text = ""
    for word in words:
        token = word.strip()
        if not token:
            continue
        if text and re.search(r"[A-Za-z0-9.,!?;:]$", text) and re.match(r"[A-Za-z0-9]", token):
            text += " "
        text += token
    return text


def _split_words_by_time(words: list[str], timestamps: list[Any], base_start: float = 0.0) -> list[AsrSegment]:
    pieces: list[AsrSegment] = []
    current_words: list[str] = []
    current_timing: list[dict[str, Any]] = []
    current_start: float | None = None
    current_end: float | None = None
    for word, timestamp in zip(words, timestamps):
        if not word or not isinstance(timestamp, (list, tuple)) or len(timestamp) < 2:
            continue
        start = base_start + float(timestamp[0]) / 1000.0
        end = base_start + float(timestamp[1]) / 1000.0
        if current_start is None:
            current_start = start
        current_words.append(word)
        current_timing.append({'word': word, 'start': start, 'end': end})
        current_end = end
        joined = _join_sensevoice_words(current_words)
        duration = (current_end or start) - current_start
        # SenseVoice 返回的是 word/token 级时间戳，这里按字幕阅读长度重新聚合，避免产生过碎字幕。
        if duration >= 4.0 or len(joined) >= 42 or re.search(r"[。！？!?]$", joined):
            pieces.append(
                AsrSegment(
                    start=current_start,
                    end=max(current_end or current_start + 0.05, current_start + 0.05),
                    text=joined,
                    words=list(current_timing),
                )
            )
            current_words = []
            current_timing = []
            current_start = None
            current_end = None
    if current_words and current_start is not None:
        joined = _join_sensevoice_words(current_words)
        pieces.append(
            AsrSegment(
                start=current_start,
                end=max(current_end or current_start + 0.05, current_start + 0.05),
                text=joined,
                words=list(current_timing),
            )
        )
    return pieces


def _timestamp_value_to_seconds(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    if not all(isinstance(item, (int, float)) for item in value[:2]):
        return None
    start = float(value[0])
    end = float(value[1])
    if start > 1000 or end > 1000:
        start /= 1000.0
        end /= 1000.0
    return start, end


def _clip_segment_to_window(segment: AsrSegment, start: float, end: float) -> AsrSegment | None:
    """Clamp model timestamps to the exact audio chunk that produced them."""

    if end <= start:
        return segment
    clipped_start = max(start, min(end, segment.start))
    clipped_end = max(start, min(end, segment.end))
    if clipped_end <= clipped_start:
        return None
    return AsrSegment(
        start=clipped_start,
        end=clipped_end,
        text=segment.text,
        confidence=segment.confidence,
        words=segment.words,
    )


def _probe_audio_duration(audio: Path) -> float | None:
    """读取音频总时长，用于不能流式回调的 ASR provider 展示真实时间进度。"""

    try:
        import soundfile

        info = soundfile.info(str(audio))
        if info.frames and info.samplerate:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass

    try:
        with wave.open(str(audio), "rb") as wav:
            rate = wav.getframerate()
            frames = wav.getnframes()
            if rate and frames:
                return float(frames) / float(rate)
    except Exception:
        pass

    return None


def _split_audio_for_progress(audio: Path, chunk_seconds: float) -> list[tuple[Path, float, float, bool]]:
    """把长音频切成临时 wav 片段，让 SenseVoice 可按已处理时长上报进度。"""

    duration = _probe_audio_duration(audio)
    if not duration or duration <= chunk_seconds:
        return [(audio, 0.0, duration or 0.0, False)]

    try:
        import soundfile

        info = soundfile.info(str(audio))
        sample_rate = int(info.samplerate)
        chunks: list[tuple[Path, float, float, bool]] = []
        start_frame = 0
        index = 0
        while start_frame < info.frames:
            frame_count = min(int(chunk_seconds * sample_rate), info.frames - start_frame)
            data, _sample_rate = soundfile.read(
                str(audio),
                start=start_frame,
                frames=frame_count,
                dtype="float32",
                always_2d=True,
            )
            chunk_path = Path(tempfile.gettempdir()) / f"videosubtitle_asr_{audio.stem}_{uuid.uuid4().hex}_{index}.wav"
            soundfile.write(str(chunk_path), data, sample_rate)
            start = start_frame / sample_rate
            end = min(duration, (start_frame + frame_count) / sample_rate)
            chunks.append((chunk_path, start, end, True))
            start_frame += frame_count
            index += 1
        return chunks
    except Exception:
        pass

    try:
        chunks: list[tuple[Path, float, float, bool]] = []
        with wave.open(str(audio), "rb") as source:
            frame_rate = source.getframerate()
            total_frames = source.getnframes()
            frames_per_chunk = max(1, int(chunk_seconds * frame_rate))
            index = 0
            start_frame = 0
            while start_frame < total_frames:
                frame_count = min(frames_per_chunk, total_frames - start_frame)
                source.setpos(start_frame)
                data = source.readframes(frame_count)
                chunk_path = Path(tempfile.gettempdir()) / f"videosubtitle_asr_{audio.stem}_{uuid.uuid4().hex}_{index}.wav"
                with wave.open(str(chunk_path), "wb") as target:
                    target.setnchannels(source.getnchannels())
                    target.setsampwidth(source.getsampwidth())
                    target.setframerate(frame_rate)
                    target.writeframes(data)
                start = start_frame / frame_rate
                end = min(duration, (start_frame + frame_count) / frame_rate)
                chunks.append((chunk_path, start, end, True))
                start_frame += frame_count
                index += 1
        return chunks or [(audio, 0.0, duration, False)]
    except Exception:
        return [(audio, 0.0, duration, False)]


def _iter_asr_windows(audio: Path, chunk_seconds: float = 300):
    """Read one bounded WAV window at a time; overlap is context, core ownership is unique."""
    try:
        import soundfile as sf
        reader = sf.SoundFile(str(audio))
    except Exception:
        yield audio, 0.0, 0.0, _probe_audio_duration(audio) or float("inf")
        return
    with reader:
        rate = reader.samplerate
        total = len(reader)
        step = max(rate, int(min(600, max(30, chunk_seconds)) * rate))
        overlap = int(2 * rate)
        for core in range(0, total, step):
            left, right = max(0, core - overlap), min(total, core + step + overlap)
            reader.seek(left)
            data = reader.read(right - left, dtype="float32", always_2d=True)
            with tempfile.TemporaryDirectory(prefix="videosubtitle-whisper-") as directory:
                path = Path(directory) / "window.wav"
                sf.write(str(path), data, rate)
                yield path, left / rate, core / rate, min(total, core + step) / rate


def _patch_torchaudio_for_whisperx() -> None:
    """兼容新版 torchaudio 移除 AudioMetaData 后 WhisperX 的旧导入路径。"""

    soundfile = _import_optional("soundfile", "soundfile")
    torch = _import_optional("torch", "torch")
    torchaudio = _import_optional("torchaudio", "torchaudio")

    audio_metadata = collections.namedtuple(
        "AudioMetaData",
        ["sample_rate", "num_frames", "num_channels", "bits_per_sample", "encoding"],
        defaults=[None],
    )

    def info(path: str | Path, *args: Any, **kwargs: Any) -> Any:
        data = soundfile.info(str(path))
        return audio_metadata(
            sample_rate=data.samplerate,
            num_frames=data.frames,
            num_channels=data.channels,
            bits_per_sample=0,
            encoding=str(data.format),
        )

    def load(path: str | Path, frame_offset: int = 0, num_frames: int = -1, *args: Any, **kwargs: Any) -> Any:
        stop = None if num_frames is None or num_frames < 0 else frame_offset + num_frames
        data, samplerate = soundfile.read(str(path), start=frame_offset, stop=stop, always_2d=True, dtype="float32")
        tensor = torch.from_numpy(data.T)
        return tensor, samplerate

    torchaudio.AudioMetaData = audio_metadata
    torchaudio.info = info
    torchaudio.load = load


class FasterWhisperProvider(AsrProvider):
    name = "faster-whisper"

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = model_dir
        self._models: dict[tuple[str, str, str], Any] = {}

    def _load_model(self, options: AsrOptions) -> Any:
        faster_whisper = _import_optional("faster_whisper", "faster-whisper")
        model_path = require_model_asset(self.model_dir, options.model_name)
        key = (str(model_path), options.device, options.compute_type)
        if key not in self._models:
            # local_files_only 会阻止 faster-whisper 走 HuggingFace 在线下载。
            self._models[key] = faster_whisper.WhisperModel(
                str(model_path),
                device=options.device,
                compute_type=options.compute_type,
                local_files_only=True,
            )
        return self._models[key]

    def transcribe(self, audio_path: str | Path, options: AsrOptions) -> AsrTranscript:
        audio = Path(audio_path)
        if not audio.exists():
            raise ProviderError(f"音频文件不存在：{audio}")
        model = self._load_model(options)
        extra = dict(options.extra)
        chunk_seconds = float(extra.pop("progress_chunk_seconds", 300))
        extra.setdefault("word_timestamps", True)
        extra.setdefault("condition_on_previous_text", False)
        extra.setdefault("hallucination_silence_threshold", 2.0)
        extra.setdefault("vad_parameters", {"min_silence_duration_ms": 500, "speech_pad_ms": 300})
        duration = _probe_audio_duration(audio) or 0.0
        segments: list[AsrSegment] = []
        language = options.language
        language_probability = None
        windows = 0
        for path, offset, core_start, core_end in _iter_asr_windows(audio, chunk_seconds):
            window_segments: list[AsrSegment] = []
            if options.progress_callback:
                options.progress_callback(int(100 * core_start / duration) if duration else 0,
                                          f"识别 {core_start:.1f}/{duration:.1f} 秒", None)
            iterator, info = model.transcribe(str(path), language=language,
                beam_size=options.beam_size, vad_filter=options.vad_filter, **extra)
            if not language:
                language = getattr(info, "language", None)
                language_probability = getattr(info, "language_probability", None)
            if not duration:
                duration = float(getattr(info, "duration", 0) or 0)
                core_end = duration
            for item in iterator:
                words = []
                for word in (getattr(item, "words", None) or []):
                    start, end = float(word.start) + offset, float(word.end) + offset
                    if core_start <= (start + end) / 2 < core_end:
                        words.append({"start": start, "end": end, "word": str(word.word),
                                      "probability": float(word.probability)})
                if getattr(item, "words", None):
                    if not words:
                        continue
                    start, end = words[0]["start"], words[-1]["end"]
                    text = "".join(word["word"] for word in words).strip()
                else:
                    start, end = float(item.start) + offset, float(item.end) + offset
                    if not core_start <= (start + end) / 2 < core_end:
                        continue
                    text = str(item.text).strip()
                if text and end > start:
                    segment = AsrSegment(max(core_start, start), min(core_end, end), text,
                                         getattr(item, "avg_logprob", None), words)
                    segments.append(segment)
                    window_segments.append(segment)
            windows += 1
            if options.progress_callback:
                options.progress_callback(min(99, int(core_end / duration * 100)) if duration else 99,
                    f"已处理 {core_end:.1f}/{duration:.1f} 秒",
                    {"processed_seconds": core_end, "duration_seconds": duration})
            if options.segment_callback and window_segments:
                # The core interval owns these segments. The callback may apply
                # backpressure while a downstream Agent drains its queue.
                options.segment_callback(window_segments, core_start, core_end)
        if options.progress_callback:
            options.progress_callback(100, f"识别完成，共 {len(segments)} 条",
                {"processed_seconds": duration, "duration_seconds": duration})
        return AsrTranscript(language, duration, segments, self.name, options.model_name,
                             {"language_probability": language_probability, "audio_windows": windows})

    def close(self) -> None:
        self._models.clear()
        _release_accelerator_cache()


class SenseVoiceProvider(AsrProvider):
    name = "sensevoice"

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = model_dir
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        funasr = _import_optional("funasr", "funasr")
        model_path = require_model_asset(self.model_dir, "sensevoice")
        vad_path = require_model_asset(self.model_dir, "sensevoice-vad")
        # disable_update 避免 funasr 在运行时尝试联网更新模型。
        self._model = funasr.AutoModel(
            model=str(model_path),
            trust_remote_code=True,
            vad_model=str(vad_path),
            vad_kwargs={"max_single_segment_time": 15000},
            disable_update=True,
        )
        return self._model

    def transcribe(self, audio_path: str | Path, options: AsrOptions) -> AsrTranscript:
        audio = Path(audio_path)
        if not audio.exists():
            raise ProviderError(f"音频文件不存在：{audio}")
        model = self._load_model()
        duration = _probe_audio_duration(audio)
        chunk_seconds = float(options.extra.get("progress_chunk_seconds") or 300)
        chunks = _split_audio_for_progress(audio, max(15.0, chunk_seconds))
        segments: list[AsrSegment] = []
        raw_count = 0
        timestamp_segments = 0
        fallback_segments = 0
        try:
            for chunk_path, chunk_start, chunk_end, temporary in chunks:
                chunk_segments: list[AsrSegment] = []
                if options.progress_callback and duration:
                    pct = max(1, min(99, int(chunk_start / duration * 100)))
                    options.progress_callback(
                        pct,
                        f"已处理 {chunk_start:.1f}/{duration:.1f} 秒",
                        {"processed_seconds": chunk_start, "duration_seconds": duration},
                    )
                result = model.generate(
                    input=str(chunk_path),
                    language=options.language or "auto",
                    use_itn=options.extra.get("use_itn", True),
                    batch_size_s=options.extra.get("batch_size_s", 60),
                    merge_vad=options.extra.get("merge_vad", False),
                    output_timestamp=options.extra.get("output_timestamp", True),
                )
                chunk_items = result if isinstance(result, list) else [result]
                for item in chunk_items:
                    if not isinstance(item, dict):
                        text = _clean_sensevoice_text(str(item))
                        if text:
                            start = segments[-1].end + 0.02 if segments else chunk_start
                            segments.append(AsrSegment(start=start, end=start + min(6.0, max(0.5, len(text) / 8.0)), text=text))
                            fallback_segments += 1
                        continue

                    raw_count += 1
                    text = _clean_sensevoice_text(str(item.get("text", "")))
                    if not text:
                        continue
                    timestamps = item.get("timestamp") or []
                    words = item.get("words") or []
                    if timestamps and words:
                        parts = _split_words_by_time([str(word) for word in words], timestamps, chunk_start)
                        if parts:
                            clipped_parts = [
                                clipped
                                for part in parts
                                if (clipped := _clip_segment_to_window(part, chunk_start, chunk_end)) is not None
                            ]
                            segments.extend(clipped_parts)
                            chunk_segments.extend(clipped_parts)
                            timestamp_segments += len(clipped_parts)
                            continue

                    value = item.get("value") or item.get("timestamp")
                    timing = _timestamp_value_to_seconds(value)
                    if timing:
                        start_s, end_s = timing
                        start_s += chunk_start
                        end_s += chunk_start
                    else:
                        # 极端情况下 FunASR 可能缺少 timestamp；用相邻字幕推导占位时间，避免退化成 1 条巨段。
                        start_s = segments[-1].end + 0.02 if segments else chunk_start
                        end_s = start_s + min(6.0, max(0.5, len(text) / 8.0))
                    fallback_segment = _clip_segment_to_window(
                        AsrSegment(start=start_s, end=max(end_s, start_s + 0.05), text=text),
                        chunk_start,
                        chunk_end,
                    )
                    if fallback_segment is not None:
                        segments.append(fallback_segment)
                        chunk_segments.append(fallback_segment)
                        fallback_segments += 1
                if options.progress_callback and duration:
                    pct = max(1, min(99, int(chunk_end / duration * 100)))
                    options.progress_callback(
                        pct,
                        f"已处理 {chunk_end:.1f}/{duration:.1f} 秒",
                        {"processed_seconds": chunk_end, "duration_seconds": duration},
                    )
                if temporary:
                    chunk_path.unlink(missing_ok=True)
                if options.segment_callback and chunk_segments:
                    options.segment_callback(chunk_segments, chunk_start, chunk_end)
        finally:
            for chunk_path, _chunk_start, _chunk_end, temporary in chunks:
                if temporary:
                    chunk_path.unlink(missing_ok=True)
        if options.progress_callback:
            options.progress_callback(
                100,
                f"识别完成，共 {len(segments)} 条",
                {"processed_seconds": duration or max((segment.end for segment in segments), default=0.0), "duration_seconds": duration},
            )
        return AsrTranscript(
            language=options.language,
            duration=duration,
            segments=segments,
            provider=self.name,
            model_name=options.model_name,
            metadata={
                "raw_count": raw_count,
                "timestamp_segments": timestamp_segments,
                "fallback_segments": fallback_segments,
            },
        )

    def close(self) -> None:
        self._model = None
        _release_accelerator_cache()


class WhisperXProvider(AsrProvider):
    name = "whisperx"

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = model_dir
        self._models: dict[tuple[str, str], Any] = {}

    def _load_model(self, options: AsrOptions) -> Any:
        _patch_torchaudio_for_whisperx()
        whisperx = _import_optional("whisperx", "whisperx")
        model_path = require_model_asset(self.model_dir, options.model_name)
        key = (str(model_path), options.device)
        if key not in self._models:
            # download_root 指向已存在本地目录，避免隐式写入模型缓存。
            self._models[key] = whisperx.load_model(
                str(model_path),
                device=options.device,
                compute_type=options.compute_type,
                download_root=str(model_path),
                language=options.language,
                vad_method=options.extra.get("vad_method", "silero"),
            )
        return self._models[key]

    def transcribe(self, audio_path: str | Path, options: AsrOptions) -> AsrTranscript:
        _patch_torchaudio_for_whisperx()
        whisperx = _import_optional("whisperx", "whisperx")
        audio = Path(audio_path)
        if not audio.exists():
            raise ProviderError(f"音频文件不存在：{audio}")
        model = self._load_model(options)
        loaded_audio = whisperx.load_audio(str(audio))
        result = model.transcribe(loaded_audio, batch_size=int(options.extra.get("batch_size", 16)))
        segments = [
            AsrSegment(
                start=float(item.get("start", 0.0)),
                end=float(item.get("end", 0.0)),
                text=str(item.get("text", "")).strip(),
                words=item.get("words", []) or [],
            )
            for item in result.get("segments", [])
        ]
        if options.segment_callback and segments:
            options.segment_callback(segments, 0.0, max((segment.end for segment in segments), default=0.0))
        if options.progress_callback:
            max_end = max((segment.end for segment in segments), default=0.0)
            options.progress_callback(
                100,
                f"识别完成，共 {len(segments)} 条，最长时间轴 {max_end:.1f} 秒",
                {"processed_seconds": max_end or None, "duration_seconds": max_end or None},
            )
        return AsrTranscript(
            language=result.get("language"),
            duration=None,
            segments=segments,
            provider=self.name,
            model_name=options.model_name,
            metadata={"raw_keys": list(result.keys())},
        )

    def close(self) -> None:
        self._models.clear()
        _release_accelerator_cache()


def create_asr_provider(provider: str, model_dir: str | Path | None = None) -> AsrProvider:
    normalized = provider.strip().lower().replace("_", "-")
    if normalized == "faster-whisper":
        return FasterWhisperProvider(model_dir)
    if normalized == "sensevoice":
        return SenseVoiceProvider(model_dir)
    if normalized == "whisperx":
        return WhisperXProvider(model_dir)
    raise ProviderUnavailableError(f"未知 ASR provider：{provider}")
