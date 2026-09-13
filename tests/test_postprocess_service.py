from __future__ import annotations

import json
from pathlib import Path

import pytest

from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths
from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.services.advanced_pipeline_service import document_from_segments
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.services.postprocess_service import reprocess_translation_from_json
from video_subtitle.services.artifact_service import build_output_layout


class EchoTranslation:
    name = "echo"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, **kwargs):
        self.calls += 1
        payload = json.loads(prompt)
        if payload["task"] == "subtitle_translation_review":
            return CompletionResponse('{"edits": [], "audio_recheck_ids": []}', "echo", "model", {}, "stop")
        cues = [dict(cue, text=f"中文 {cue['id']}") for cue in payload["core_document"]["cues"]]
        return CompletionResponse(json.dumps({"cues": cues}, ensure_ascii=False), "echo", "model", {}, "stop")


def test_reprocess_existing_json_never_changes_source_and_publishes_exact_video_srt(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    manager = ConfigManager(AppPaths(app_root=tmp_path, config_file=config_path))
    manager.update({"translation": {"semantic_units": False}}) # legacy response contract
    manager.upsert_profile(
        "remote",
        {
            "provider": "openai-completions",
            "model_id": "model",
            "base_url": "https://api.example.test/v1",
            "auth_mode": "none",
            "max_cues_per_request": 2,
            "max_request_chars": 100_000,
            "max_output_tokens": 1_024,
        },
    )
    media = tmp_path / "movie.mp4"
    media.write_bytes(b"media")
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            document_from_segments(
                [SubtitleSegment(index, index, index + 0.5, f"原文 {index}", "ja") for index in range(1, 4)]
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    before = (source.read_bytes(), source.stat().st_mtime_ns)

    result = reprocess_translation_from_json(
        manager,
        source_json=source,
        media_path=media,
        profile_id="remote",
        content_profile="jav",
        task_id="postprocess-test",
        completion_client=EchoTranslation(),
    )

    assert result.cue_count == 3
    assert result.completion_requests == 4
    assert result.corrected_json == ""
    assert result.source_unchanged is True
    assert Path(result.published_srt) == media.with_suffix(".srt")
    assert Path(result.published_srt).is_file()
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


@pytest.mark.parametrize("unsafe_task_id", ["../escape", "..\\escape", "nested/path", "nested\\path"])
def test_reprocess_rejects_task_id_path_traversal_before_completion(
    tmp_path: Path,
    unsafe_task_id: str,
) -> None:
    manager, media, source = _postprocess_inputs(tmp_path)
    completion = EchoTranslation()

    with pytest.raises(ValueError, match="task_id"):
        reprocess_translation_from_json(
            manager,
            source_json=source,
            media_path=media,
            profile_id="remote",
            task_id=unsafe_task_id,
            completion_client=completion,
        )

    assert completion.calls == 0


def test_reprocess_rejects_target_language_path_traversal_before_completion(tmp_path: Path) -> None:
    manager, media, source = _postprocess_inputs(tmp_path)
    completion = EchoTranslation()

    with pytest.raises(ValueError, match="target_language"):
        reprocess_translation_from_json(
            manager,
            source_json=source,
            media_path=media,
            profile_id="remote",
            target_language="../zh",
            completion_client=completion,
        )

    assert completion.calls == 0


def test_reprocess_rejects_source_json_output_collision_before_completion(tmp_path: Path) -> None:
    manager, media, _ = _postprocess_inputs(tmp_path)
    layout = build_output_layout(media, task_id="same-run").ensure()
    source = layout.run_dir / f"{media.stem}_translated_zh.json"
    source.write_text(
        json.dumps(document_from_segments([SubtitleSegment(1, 1, 2, "原文", "ja")]), ensure_ascii=False),
        encoding="utf-8",
    )
    before = source.read_bytes()
    completion = EchoTranslation()

    with pytest.raises(ValueError, match="路径.*冲突"):
        reprocess_translation_from_json(
            manager,
            source_json=source,
            media_path=media,
            profile_id="remote",
            task_id="same-run",
            completion_client=completion,
        )

    assert source.read_bytes() == before
    assert completion.calls == 0


def _postprocess_inputs(tmp_path: Path) -> tuple[ConfigManager, Path, Path]:
    manager = ConfigManager(AppPaths(app_root=tmp_path, config_file=tmp_path / "config.json"))
    manager.update({"translation": {"semantic_units": False}}) # legacy response contract
    manager.upsert_profile(
        "remote",
        {
            "provider": "openai-completions",
            "model_id": "model",
            "base_url": "https://api.example.test/v1",
            "auth_mode": "none",
            "max_cues_per_request": 2,
            "max_request_chars": 100_000,
            "max_output_tokens": 1_024,
        },
    )
    media = tmp_path / "movie.mp4"
    media.write_bytes(b"media")
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(document_from_segments([SubtitleSegment(1, 1, 2, "原文", "ja")]), ensure_ascii=False),
        encoding="utf-8",
    )
    return manager, media, source


def test_reprocess_uses_direct_translation_and_saved_quality_settings(tmp_path):
    manager, media, source = _postprocess_inputs(tmp_path)
    manager.update({"translation": {"glossary": {"Atlas": "阿特拉斯"}, "instructions": "Keep speech natural."}})
    requests = []
    class Capture(EchoTranslation):
        def complete(self, prompt, **kwargs):
            requests.append((json.loads(prompt), kwargs))
            return super().complete(prompt, **kwargs)
    result = reprocess_translation_from_json(manager, source_json=source, media_path=media, profile_id="remote", completion_client=Capture())
    assert [p["task"] for p, _ in requests] == ["subtitle_translation_chunk", "subtitle_translation_review"]
    assert all(p["glossary"] == {"Atlas": "阿特拉斯"} for p, _ in requests)
    assert "Keep speech natural." in requests[0][1]["system_prompt"]
    assert result.completion_requests == 2


def test_reprocess_rejects_correction_output_collision_before_request(tmp_path):
    manager, media, _ = _postprocess_inputs(tmp_path)
    layout = build_output_layout(media, task_id="same-run").ensure()
    source = layout.run_dir / f"{media.stem}_corrected.json"
    original = json.dumps(document_from_segments([SubtitleSegment(1, 1, 2, "original", "ja")]))
    source.write_text(original, encoding="utf-8")
    completion = EchoTranslation()
    with pytest.raises(ValueError, match="冲突"):
        reprocess_translation_from_json(manager, source_json=source, media_path=media, profile_id="remote", task_id="same-run", completion_client=completion)
    assert completion.calls == 0
    assert source.read_text(encoding="utf-8") == original
