from __future__ import annotations

from video_subtitle.utils.file_utils import (
    chinese_srt_path,
    language_suffix,
    scan_inputs,
    should_skip_video,
)


def test_language_suffix_known_and_unknown_codes() -> None:
    assert language_suffix("ja") == "_jp"
    assert language_suffix("eng") == "_eng"
    assert language_suffix("pt-br") == "_pt-br"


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
