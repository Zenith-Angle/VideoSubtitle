from __future__ import annotations

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.services.subtitle_service import SubtitleService, format_timestamp, parse_timestamp
from video_subtitle.utils.file_utils import chinese_srt_path, original_srt_path


def test_timestamp_roundtrip() -> None:
    assert format_timestamp(parse_timestamp("01:02:03,456")) == "01:02:03,456"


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


def test_normalize_segments_splits_long_subtitle_by_natural_boundary() -> None:
    service = SubtitleService()
    segments = [
        SubtitleSegment(
            index=1,
            start=10.0,
            end=26.0,
            text="第一句很长，需要先拆开。第二句继续说话。第三句收尾。",
            language="ja",
        )
    ]

    normalized = service.normalize_segments(segments)

    assert len(normalized) == 3
    assert [segment.index for segment in normalized] == [1, 2, 3]
    assert all(0 < segment.end - segment.start <= 7.0 for segment in normalized)
    assert normalized[0].text.endswith("。")
    assert normalized[-1].language == "ja"


def test_normalize_segments_merges_short_adjacent_then_splits_if_needed() -> None:
    service = SubtitleService()
    segments = [
        SubtitleSegment(1, 0.0, 0.3, "短句", "ja"),
        SubtitleSegment(2, 0.34, 8.8, "后面是一段没有明显标点但持续时间很长的识别文本", "ja"),
    ]

    normalized = service.normalize_segments(segments)

    assert len(normalized) == 2
    assert normalized[0].text.startswith("短句")
    assert [segment.index for segment in normalized] == [1, 2]
    assert all(segment.end - segment.start <= 7.0 for segment in normalized)


def test_normalize_segments_prioritizes_non_overlapping_when_gap_is_too_tight() -> None:
    service = SubtitleService()
    segments = [
        SubtitleSegment(1, 0.0, 0.2, "开头", "ja"),
        SubtitleSegment(2, 0.21, 0.4, "紧跟", "ja"),
    ]

    normalized = service.normalize_segments(segments)

    assert len(normalized) == 1
    assert normalized[0].end - normalized[0].start >= 0.5


def test_normalize_segments_caps_short_text_without_consuming_following_timeline() -> None:
    service = SubtitleService()
    segments = [
        SubtitleSegment(1, 0.0, 20.0, "啊", "zh"),
        SubtitleSegment(2, 20.2, 22.2, "下一句", "zh"),
    ]

    normalized = service.normalize_segments(segments)

    assert normalized[0].text == "啊"
    assert normalized[0].end - normalized[0].start <= 2.0
    assert normalized[0].end < normalized[1].start


def test_normalize_segments_preserves_stable_source_ids_when_reindexing() -> None:
    service = SubtitleService()
    segments = [
        SubtitleSegment(10, 0.0, 0.3, "短句", "ja"),
        SubtitleSegment(20, 0.32, 2.0, "后续", "ja"),
    ]

    normalized = service.normalize_segments(segments)

    assert normalized[0].index == 1
    assert normalized[0].source_ids == (10, 20)


def test_cleaned_srt_path_uses_non_overwriting_sidecar_name(tmp_path) -> None:
    source = tmp_path / "movie_JP.srt"

    assert SubtitleService().cleaned_srt_path(source) == tmp_path / "movie_JP.cleaned.srt"


def test_conservative_segments_preserve_short_cues_and_original_timing() -> None:
    segments = [
        SubtitleSegment(1, 0.0, 0.3, "short", "ja"),
        SubtitleSegment(2, 0.32, 2.0, "following", "ja"),
    ]

    result = SubtitleService().conservative_segments(segments)

    assert [(item.text, item.start, item.end) for item in result] == [
        ("short", 0.0, 0.3),
        ("following", 0.32, 2.0),
    ]
    assert [item.index for item in result] == [1, 2]


def test_basic_segments_prefers_previous_for_short_middle_cue() -> None:
    segments = [
        SubtitleSegment(1, 0.0, 1.0, "first", "ja"),
        SubtitleSegment(2, 1.1, 1.3, "short", "ja"),
        SubtitleSegment(3, 1.4, 2.4, "third", "ja"),
    ]

    result = SubtitleService().basic_segments(segments)

    assert [(item.text, item.start, item.end) for item in result] == [
        ("first short", 0.0, 1.3),
        ("third", 1.4, 2.4),
    ]
    assert result[0].source_ids == (1, 2)


def test_basic_segments_iterates_short_chain_and_splits_long_result() -> None:
    segments = [
        SubtitleSegment(1, 0.0, 0.2, "a", "ja"),
        SubtitleSegment(2, 0.3, 0.5, "b", "ja"),
        SubtitleSegment(3, 0.6, 8.6, "long text without punctuation", "ja"),
    ]

    result = SubtitleService().basic_segments(segments)

    assert [item.index for item in result] == list(range(1, len(result) + 1))
    assert all(0 < item.end - item.start <= 7 for item in result)
    assert result[0].text.startswith("a b")
    assert all(current.start >= previous.end for previous, current in zip(result, result[1:]))


def test_basic_segments_keeps_isolated_short_cue_timing() -> None:
    segments = [
        SubtitleSegment(1, 0.0, 0.2, "short", "ja"),
        SubtitleSegment(2, 1.0, 2.0, "far", "ja"),
    ]

    result = SubtitleService().basic_segments(segments)

    assert [(item.start, item.end) for item in result] == [(0.0, 0.2), (1.0, 2.0)]


def test_conservative_segments_never_leave_short_text_over_duration_limit() -> None:
    result = SubtitleService().conservative_segments(
        [SubtitleSegment(1, 0.0, 20.0, "Hi", "en")]
    )

    assert "".join(item.text for item in result) == "Hi"
    assert all(0 < item.end - item.start <= 7.0 for item in result)


def test_basic_segments_preserves_translations_when_merging() -> None:
    result = SubtitleService().basic_segments(
        [
            SubtitleSegment(1, 0.0, 1.0, "first", "en", translation="甲"),
            SubtitleSegment(2, 1.1, 1.3, "short", "en", translation="乙"),
        ]
    )

    assert len(result) == 1
    assert result[0].translation == "甲 乙"
