from __future__ import annotations

from scripts.evaluate_subtitle_quality import evaluate, regressions


def _write_srt(path, cues: list[tuple[str, str, str]]) -> None:
    blocks = []
    for index, (start, end, text) in enumerate(cues, start=1):
        blocks.append(f"{index}\n{start} --> {end}\n{text}")
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def test_quality_metrics_detect_fragmented_long_lived_cues(tmp_path) -> None:
    subtitle = tmp_path / "fragmented.srt"
    _write_srt(
        subtitle,
        [
            ("00:00:00,000", "00:00:05,000", "你"),
            ("00:00:05,020", "00:00:10,000", "好"),
            ("00:00:10,020", "00:00:15,000", "啊"),
        ],
    )

    metrics = evaluate(subtitle)

    assert metrics.short_text_long_duration == 3
    assert metrics.fragmented_run_count == 1
    assert metrics.fragmented_cue_count == 3


def test_regression_gate_reports_only_worse_candidate_metrics(tmp_path) -> None:
    baseline_path = tmp_path / "baseline.srt"
    candidate_path = tmp_path / "candidate.srt"
    _write_srt(baseline_path, [("00:00:00,000", "00:00:01,000", "你好")])
    _write_srt(candidate_path, [("00:00:00,000", "00:00:05,000", "啊")])

    issues = regressions(evaluate(baseline_path), evaluate(candidate_path))

    assert "short_text_long_duration: 0 -> 1" in issues


def test_line_length_metric_preserves_existing_two_line_layout(tmp_path) -> None:
    subtitle = tmp_path / "two-lines.srt"
    _write_srt(
        subtitle,
        [("00:00:00,000", "00:00:03,000", "第一行十个字以内\n第二行也不超十六")],
    )

    metrics = evaluate(subtitle)

    assert metrics.line_length_violations == 0
