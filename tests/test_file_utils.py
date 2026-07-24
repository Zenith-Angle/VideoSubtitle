from __future__ import annotations

import json
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from video_subtitle.utils.file_utils import (
    asr_candidate_srt_path,
    chinese_srt_path,
    content_sha256,
    language_suffix,
    scan_inputs,
    should_skip_video,
)
from video_subtitle.services.artifact_service import (
    FinalSubtitlePublisher,
    OutputLayout,
    OutputReservation,
    PublishError,
    PUBLISH_SCHEMA,
    SCHEMA,
    sidecar_path,
)


def test_language_suffix_known_and_unknown_codes() -> None:
    assert language_suffix("ja") == "_jp"
    assert language_suffix("eng") == "_eng"
    assert language_suffix("pt-br") == "_pt-br"


def test_asr_candidate_path_is_auditable_and_content_hash_is_stable(tmp_path) -> None:
    media = tmp_path / "movie.mp4"
    media.write_bytes(b"media-content")

    assert asr_candidate_srt_path(media, 2, "sensevoice-optimized") == (
        tmp_path / "movie_asr-2_sensevoice-optimized.srt"
    )
    assert content_sha256(media) == "7f57bbb7bcdffc8eddf34019f50a9363982933045603c3c2c8e3e86e20b16f0e"


def test_chinese_srt_path_removes_language_suffix_when_video_exists(tmp_path) -> None:
    video = tmp_path / "movie.name.mp4"
    subtitle = tmp_path / "movie.name_JP.srt"
    video.write_text("", encoding="utf-8")
    subtitle.write_text("", encoding="utf-8")

    assert chinese_srt_path(subtitle, "subtitle") == tmp_path / "movie.name.srt"


def test_chinese_srt_path_falls_back_without_video(tmp_path) -> None:
    subtitle = tmp_path / "movie-eng.srt"
    subtitle.write_text("", encoding="utf-8")

    assert chinese_srt_path(subtitle, "subtitle") == tmp_path / "movie.srt"


def test_scan_inputs_sorts_and_filters_supported_files(tmp_path) -> None:
    (tmp_path / "nested").mkdir()
    keep_video = tmp_path / "b.mp4"
    keep_audio = tmp_path / "nested" / "c.m4s"
    keep_subtitle = tmp_path / "nested" / "a.srt"
    ignored = tmp_path / "note.txt"
    keep_video.write_text("", encoding="utf-8")
    keep_audio.write_text("", encoding="utf-8")
    keep_subtitle.write_text("", encoding="utf-8")
    ignored.write_text("", encoding="utf-8")

    assert scan_inputs(tmp_path) == [keep_video, keep_subtitle, keep_audio]


def test_chinese_srt_path_removes_language_suffix_when_audio_exists(tmp_path) -> None:
    audio = tmp_path / "episode.m4s"
    subtitle = tmp_path / "episode_eng.srt"
    audio.write_text("", encoding="utf-8")
    subtitle.write_text("", encoding="utf-8")

    assert chinese_srt_path(subtitle, "subtitle") == tmp_path / "episode.srt"


def test_should_skip_video_when_matching_subtitle_exists(tmp_path) -> None:
    video = tmp_path / "movie.mp4"
    video.write_text("", encoding="utf-8")
    assert should_skip_video(video) is False

    (tmp_path / "movie_JP.srt").write_text("", encoding="utf-8")
    assert should_skip_video(video) is True


def test_scan_inputs_skips_generated_cleaned_and_target_subtitles(tmp_path) -> None:
    source = tmp_path / "movie_JP.srt"
    cleaned = tmp_path / "movie_JP.cleaned.srt"
    target = tmp_path / "movie_zh.srt"
    target_plain = tmp_path / "movie.srt"
    source.write_text("", encoding="utf-8")
    cleaned.write_text("", encoding="utf-8")
    target.write_text("", encoding="utf-8")
    target_plain.write_text("", encoding="utf-8")

    assert scan_inputs(tmp_path) == [source]


def test_chinese_srt_path_never_overwrites_input_subtitle(tmp_path) -> None:
    source = tmp_path / "movie.srt"
    source.write_text("", encoding="utf-8")

    assert chinese_srt_path(source, "subtitle") != source


def test_output_reservation_adds_model_then_number_without_overwrite(tmp_path) -> None:
    preferred = tmp_path / "movie.srt"
    preferred.write_text("user subtitle", encoding="utf-8")

    first = OutputReservation.reserve(preferred, selected_model="deepseek/chat", role="translated")
    assert first.path.name == "movie_deepseek_chat.srt"
    first.commit_text("translated one")

    second = OutputReservation.reserve(preferred, selected_model="deepseek/chat", role="translated")
    assert second.path.name == "movie_deepseek_chat_2.srt"
    second.commit_text("translated two")

    assert preferred.read_text(encoding="utf-8") == "user subtitle"
    assert sidecar_path(first.path).is_file()
    assert sidecar_path(second.path).is_file()


def test_output_layout_isolated_by_canonical_source_and_run(tmp_path) -> None:
    first = tmp_path / "same.mp4"
    second_dir = tmp_path / "other"
    second_dir.mkdir()
    second = second_dir / "same.mp4"
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    first_layout = OutputLayout.for_source(first, task_id="task-one")
    second_layout = OutputLayout.for_source(second, task_id="task-two")
    selected_layout = OutputLayout.for_source(first, output_dir=tmp_path / "selected", task_id="task-three")

    assert first_layout.temp_root == tmp_path / "字幕临时文件"
    assert first_layout.run_dir == tmp_path / "字幕临时文件" / first_layout.source_key / "runs" / "task-one"
    assert first_layout.source_key != second_layout.source_key
    assert selected_layout.temp_root == tmp_path / "selected" / "字幕临时文件"

    managed = OutputLayout.for_source(
        first,
        output_dir=tmp_path / "ignored",
        managed_output_dir=tmp_path / "upload-output",
        task_id="upload",
    )
    assert managed.final_output_dir == tmp_path / "upload-output"
    assert managed.temp_root == tmp_path / "upload-output" / "字幕临时文件"


def test_scan_inputs_prunes_retained_temp_tree(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    retained = tmp_path / "字幕临时文件" / "movie-key" / "runs" / "task" / "candidate.srt"
    source.write_bytes(b"source")
    retained.parent.mkdir(parents=True)
    retained.write_text("1\n00:00:00,000 --> 00:00:01,000\nstale\n", encoding="utf-8")

    assert scan_inputs(tmp_path) == [source]


def test_final_publisher_requires_exact_target_and_updates_own_output(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    staging = tmp_path / "字幕临时文件" / "key" / "runs" / "task" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("first", encoding="utf-8")
    publish_dir = tmp_path / "字幕临时文件" / "key" / "publish"
    target = tmp_path / "movie.srt"
    publisher = FinalSubtitlePublisher(publish_dir, lock_root=tmp_path / "locks")

    assert publisher.publish(staging, source_path=source, target_path=target, task_id="task") == target
    assert target.read_text(encoding="utf-8") == "first"
    assert list(tmp_path.glob(".movie.srt.*.tmp")) == []
    manifest = publish_dir / f"{target.name}.videosubtitle.json"
    assert json.loads(manifest.read_text(encoding="utf-8"))["schema"] == PUBLISH_SCHEMA

    staging.write_text("second", encoding="utf-8")
    publisher.publish(staging, source_path=source, target_path=target, task_id="task-2")
    assert target.read_text(encoding="utf-8") == "second"

    target.write_text("user edit", encoding="utf-8")
    staging.write_text("third", encoding="utf-8")
    try:
        publisher.publish(staging, source_path=source, target_path=target)
    except PublishError:
        pass
    else:
        raise AssertionError("用户修改后的字幕不得被覆盖")
    assert target.read_text(encoding="utf-8") == "user edit"


def test_final_publisher_migrates_valid_legacy_adjacent_sidecar(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    target = tmp_path / "movie.srt"
    target.write_text("legacy", encoding="utf-8")
    staging = tmp_path / "字幕临时文件" / "key" / "runs" / "task" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("updated", encoding="utf-8")
    publish_dir = tmp_path / "字幕临时文件" / "key" / "publish"
    legacy = {
        "schema": SCHEMA,
        "role": "translation",
        "source": str(source.resolve()),
        "expected_sha256": content_sha256(target),
        "expected_size": target.stat().st_size,
    }
    adjacent = sidecar_path(target)
    adjacent.write_text(json.dumps(legacy), encoding="utf-8")

    publisher = FinalSubtitlePublisher(publish_dir, lock_root=tmp_path / "locks")
    publisher.publish(staging, source_path=source, target_path=target)
    assert target.read_text(encoding="utf-8") == "updated"
    assert not adjacent.exists()
    assert (publish_dir / f"{target.name}.videosubtitle.json").exists()


def test_final_publisher_refuses_unknown_existing_target_without_suffix(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    target = tmp_path / "movie.srt"
    target.write_text("user subtitle", encoding="utf-8")
    staging = tmp_path / "字幕临时文件" / "key" / "runs" / "task" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("translation", encoding="utf-8")
    publisher = FinalSubtitlePublisher(
        tmp_path / "字幕临时文件" / "key" / "publish",
        lock_root=tmp_path / "locks",
    )

    with pytest.raises(PublishError, match="拒绝覆盖"):
        publisher.publish(staging, source_path=source, target_path=target)

    assert target.read_text(encoding="utf-8") == "user subtitle"
    assert list(tmp_path.glob("movie_*.srt")) == []
    assert len(list((tmp_path / "locks").glob("*.lock"))) == 1


def test_final_publisher_serializes_concurrent_updates_to_same_target(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    workspace = tmp_path / "字幕临时文件" / "key"
    first = workspace / "runs" / "one" / "movie.srt"
    second = workspace / "runs" / "two" / "movie.srt"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")
    target = tmp_path / "movie.srt"
    publisher = FinalSubtitlePublisher(
        workspace / "publish",
        lock_root=tmp_path / "locks",
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda path: publisher.publish(path, source_path=source, target_path=target),
                [first, second],
            )
        )

    assert results == [target, target]
    assert target.read_text(encoding="utf-8") in {"first", "second"}
    assert list(tmp_path.glob("movie_*.srt")) == []
    assert len(list((tmp_path / "locks").glob("*.lock"))) == 1


def test_final_publisher_recovers_when_manifest_commit_fails(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    workspace = tmp_path / "字幕临时文件" / "key"
    staging = workspace / "runs" / "one" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("first", encoding="utf-8")
    target = tmp_path / "movie.srt"

    class FailingPublisher(FinalSubtitlePublisher):
        fail_next_commit = False

        def _write_manifest(self, path, payload):
            if self.fail_next_commit and payload.get("state") == "committed":
                self.fail_next_commit = False
                raise OSError("injected manifest failure")
            return super()._write_manifest(path, payload)

    publisher = FailingPublisher(workspace / "publish", lock_root=tmp_path / "locks")
    publisher.publish(staging, source_path=source, target_path=target)
    staging.write_text("second", encoding="utf-8")
    publisher.fail_next_commit = True

    with pytest.raises(PublishError, match="可恢复事务"):
        publisher.publish(staging, source_path=source, target_path=target)

    assert target.read_text(encoding="utf-8") == "second"
    manifest = workspace / "publish" / f"{target.name}.videosubtitle.json"
    assert json.loads(manifest.read_text(encoding="utf-8"))["state"] == "pending"

    staging.write_text("third", encoding="utf-8")
    FinalSubtitlePublisher(workspace / "publish", lock_root=tmp_path / "locks").publish(
        staging,
        source_path=source,
        target_path=target,
    )
    assert target.read_text(encoding="utf-8") == "third"
    assert json.loads(manifest.read_text(encoding="utf-8"))["state"] == "committed"


def test_final_publisher_recovers_pending_manifest_after_interrupted_commit(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    workspace = tmp_path / "字幕临时文件" / "key"
    staging = workspace / "runs" / "one" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("first", encoding="utf-8")
    target = tmp_path / "movie.srt"
    publisher = FinalSubtitlePublisher(workspace / "publish", lock_root=tmp_path / "locks")
    publisher.publish(staging, source_path=source, target_path=target)
    manifest = workspace / "publish" / f"{target.name}.videosubtitle.json"
    previous = json.loads(manifest.read_text(encoding="utf-8"))

    interrupted = b"interrupted-new-target"
    target.write_bytes(interrupted)
    digest = hashlib.sha256(interrupted).hexdigest()
    next_metadata = publisher._publish_metadata(
        source=source.resolve(),
        target=target.resolve(),
        digest=digest,
        size=len(interrupted),
        task_id="interrupted",
    )
    manifest.write_text(
        json.dumps(
            {
                "schema": PUBLISH_SCHEMA,
                "state": "pending",
                "role": "translation",
                "source": str(source.resolve()),
                "target": str(target.resolve()),
                "previous": previous,
                "next": next_metadata,
            }
        ),
        encoding="utf-8",
    )
    staging.write_text("third", encoding="utf-8")

    publisher.publish(staging, source_path=source, target_path=target)

    assert target.read_text(encoding="utf-8") == "third"
    assert json.loads(manifest.read_text(encoding="utf-8"))["state"] == "committed"


def test_final_publisher_ignores_corrupted_persistent_lock_contents(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    staging = tmp_path / "字幕临时文件" / "key" / "runs" / "one" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("translation", encoding="utf-8")
    target = tmp_path / "movie.srt"
    lock_root = tmp_path / "locks"
    lock_root.mkdir()
    lock_name = hashlib.sha256(
        os.path.normcase(str(target.resolve())).encode("utf-8")
    ).hexdigest() + ".lock"
    (lock_root / lock_name).write_bytes(b"{truncated stale lock")
    publisher = FinalSubtitlePublisher(
        tmp_path / "字幕临时文件" / "key" / "publish",
        lock_root=lock_root,
        lock_timeout=0.2,
    )

    publisher.publish(staging, source_path=source, target_path=target)

    assert target.read_text(encoding="utf-8") == "translation"
    assert len(list(lock_root.glob("*.lock"))) == 1


@pytest.mark.parametrize("interrupt_after_target", [False, True])
def test_first_publish_recovers_from_interruption_without_placeholder(
    tmp_path, interrupt_after_target
) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    workspace = tmp_path / "字幕临时文件" / "key"
    staging = workspace / "runs" / "one" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("complete subtitle", encoding="utf-8")
    target = tmp_path / "movie.srt"

    class InterruptedPublisher(FinalSubtitlePublisher):
        def _create_exact_target(self, target_path, payload, staging_dir):
            if not interrupt_after_target:
                raise OSError("crash before exact publish")
            super()._create_exact_target(target_path, payload, staging_dir)

        def _write_manifest(self, path, payload):
            if interrupt_after_target and payload.get("state") == "committed":
                raise OSError("crash after exact publish")
            return super()._write_manifest(path, payload)

    interrupted = InterruptedPublisher(workspace / "publish", lock_root=tmp_path / "locks")
    with pytest.raises(PublishError, match="可恢复事务"):
        interrupted.publish(staging, source_path=source, target_path=target)

    if target.exists():
        assert target.read_text(encoding="utf-8") == "complete subtitle"
    regular = FinalSubtitlePublisher(workspace / "publish", lock_root=tmp_path / "locks")
    regular.publish(staging, source_path=source, target_path=target)
    assert target.read_text(encoding="utf-8") == "complete subtitle"
    assert not target.read_text(encoding="utf-8").startswith("0")
    assert list(tmp_path.glob(".movie.srt.*.tmp")) == []


def test_manifest_failure_never_rolls_back_over_external_user_edit(tmp_path) -> None:
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"media")
    workspace = tmp_path / "字幕临时文件" / "key"
    staging = workspace / "runs" / "one" / "movie.srt"
    staging.parent.mkdir(parents=True)
    staging.write_text("first", encoding="utf-8")
    target = tmp_path / "movie.srt"
    regular = FinalSubtitlePublisher(workspace / "publish", lock_root=tmp_path / "locks")
    regular.publish(staging, source_path=source, target_path=target)

    class UserEditDuringFailurePublisher(FinalSubtitlePublisher):
        def _write_manifest(self, path, payload):
            if payload.get("state") == "committed" and target.read_text(encoding="utf-8") == "second":
                target.write_text("user edit", encoding="utf-8")
                raise OSError("injected failure after user edit")
            return super()._write_manifest(path, payload)

    staging.write_text("second", encoding="utf-8")
    failing = UserEditDuringFailurePublisher(workspace / "publish", lock_root=tmp_path / "locks")
    with pytest.raises(PublishError, match="可恢复事务"):
        failing.publish(staging, source_path=source, target_path=target)

    assert target.read_text(encoding="utf-8") == "user edit"
    with pytest.raises(PublishError, match="外部修改"):
        regular.publish(staging, source_path=source, target_path=target)
    assert target.read_text(encoding="utf-8") == "user edit"
