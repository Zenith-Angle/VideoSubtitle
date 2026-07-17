from __future__ import annotations

from video_subtitle.utils.file_utils import (
    asr_candidate_srt_path,
    chinese_srt_path,
    content_sha256,
    language_suffix,
    scan_inputs,
    should_skip_video,
)
from video_subtitle.services.artifact_service import OutputReservation, sidecar_path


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
