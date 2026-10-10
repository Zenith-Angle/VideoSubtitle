from __future__ import annotations

import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.services.subtitle_service import SubtitleService, format_timestamp, parse_timestamp
from video_subtitle.utils.file_utils import chinese_srt_path, original_srt_path


def test_timestamp_roundtrip() -> None:
    assert format_timestamp(parse_timestamp("01:02:03,456")) == "01:02:03,456"


def test_mixed_valid_and_broken_srt_does_not_silently_drop_input(tmp_path):
    path = tmp_path / 'broken.srt'
    path.write_text('1\n00:00:00,000 --> 00:00:01,000\nhello\n\n2\nbroken timestamp\nsecond line\n', encoding='utf-8')
    with pytest.raises(ValueError, match='部分字幕'):
        SubtitleService().parse_srt(path)


def test_invalid_srt_time_range_is_rejected(tmp_path):
    path = tmp_path / 'broken.srt'
    path.write_text('1\n00:00:02,000 --> 00:00:01,000\nhello\n', encoding='utf-8')
    with pytest.raises(ValueError, match='时间无效'):
        SubtitleService().parse_srt(path)


def test_parse_write_and_detect_language(tmp_path) -> None:
    src = tmp_path / "demo_JP.srt"
    src.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n\n"
        "2\n00:00:01,200 --> 00:00:02,000\n世界\n",
        encoding="utf-8",
    )
    service = SubtitleService()
    segments = service.parse_srt(src)
    assert segments[0].language == "ja"
    segments[0].translation = "你好"
    segments[1].translation = "世界"
    out = tmp_path / "demo.srt"
    service.write_srt(out, segments, translated=True)
    assert "你好" in out.read_text(encoding="utf-8")


def test_parse_srt_treats_auto_as_language_detection(tmp_path) -> None:
    path = tmp_path / "auto.srt"
    path.write_text("1\n00:00:00,000 --> 00:00:01,000\nこれは日本語です\n", encoding="utf-8")

    parsed = SubtitleService().parse_srt(path, "auto")

    assert parsed[0].language == "ja"


def test_output_path_rules(tmp_path) -> None:
    video = tmp_path / "movie.mp4"
    video.write_text("", encoding="utf-8")
    assert original_srt_path(video, "ja").name == "movie_jp.srt"
    source = tmp_path / "movie_JP.srt"
    assert chinese_srt_path(source, "subtitle").name == "movie.srt"
