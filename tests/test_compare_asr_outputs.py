from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import compare_asr_outputs as comparator


def _srt(*cues: tuple[str, str, str]) -> str:
    return "\n\n".join(
        f"{index}\n{start} --> {end}\n{text}" for index, (start, end, text) in enumerate(cues, 1)
    ) + "\n"


@pytest.fixture
def cache_repo(tmp_path: Path) -> Path:
    (tmp_path / "cache").mkdir()
    return tmp_path


def test_strict_parser_rejects_unparsed_blocks_and_invalid_utf8() -> None:
    valid = _srt(
        ("00:00:00,000", "00:00:01,000", "第一行\n第二行"),
        ("00:00:02,000", "00:00:03,000", "終わり"),
    )
    cues = comparator.parse_srt_text(valid)
    assert [cue.index for cue in cues] == [1, 2]
    assert cues[0].start == 0.0
    assert cues[0].text == "第一行\n第二行"

    malformed = [
        valid.replace("2\n00:00:02", "3\n00:00:02"),
        valid.replace("\n\n2\n", "\n2\n"),
        valid.replace("00:00:03,000", "00:00:01,000"),
        valid.replace("終わり", " \t"),
    ]
    for content in malformed:
        with pytest.raises(comparator.CompareError):
            comparator.parse_srt_text(content)


def test_parse_srt_rejects_non_utf8_and_paths_outside_cache(cache_repo: Path, tmp_path: Path) -> None:
    source = cache_repo / "cache" / "candidate.srt"
    source.write_bytes(b"\xff\xfe")
    with pytest.raises(comparator.CompareError):
        comparator.parse_srt(source, repo_root=cache_repo)

    outside = tmp_path / "outside.srt"
    outside.write_text(_srt(("00:00:00,000", "00:00:01,000", "secret")), encoding="utf-8")
    with pytest.raises(comparator.CompareError):
        comparator.parse_srt(outside, repo_root=cache_repo)

    relative = Path("cache") / "relative.srt"
    (cache_repo / relative).write_text(
        _srt(("00:00:00,000", "00:00:01,000", "relative")), encoding="utf-8"
    )
    cues, _ = comparator.parse_srt(relative, repo_root=cache_repo)
    assert cues[0].text == "relative"


def test_metrics_include_union_gaps_and_linear_percentiles() -> None:
    cues = comparator.parse_srt_text(
        _srt(
            ("00:00:00,000", "00:00:02,000", "abcdefgh"),
            ("00:00:01,000", "00:00:04,000", "ijklmnop"),
            ("00:00:06,000", "00:00:14,000", "qrstuvwx"),
            ("00:00:15,000", "00:00:28,000", "yz012345"),
        )
    )
    metrics = comparator.candidate_metrics(cues, 20.0)
    assert metrics["cue_count"] == 4
    assert metrics["char_count"] == 32
    assert metrics["duration_seconds"]["p50"] == 5.5
    assert metrics["duration_seconds"]["p95"] == 12.25
    assert metrics["time_overlaps"] == 1
    assert metrics["union_coverage"] == 0.85
    assert metrics["first_start"] == 0.0
    assert metrics["last_end"] == 28.0
    assert metrics["gaps"] == {"p50": 1.5, "p95": 1.95, "max": 2.0}


def test_metrics_detect_duplicate_chain_and_8gram_without_homogeneous_run() -> None:
    cues = comparator.parse_srt_text(
        _srt(
            ("00:00:00,000", "00:00:01,000", "abcdefghabcdefgh"),
            ("00:00:01,000", "00:00:02,000", " abcdefgh  abcdefgh "),
            ("00:00:02,000", "00:00:03,000", "ああああああああ"),
        )
    )
    metrics = comparator.candidate_metrics(cues, 3.0)
    assert metrics["normalized_exact_adjacent_duplicates"] == 1
    assert metrics["max_consecutive_identical_cue_run"] == 2
    assert metrics["char_8gram_repetition_rate"] > 0
    assert metrics["repeated_ngram_top_count"] >= 2

    homogeneous = comparator.parse_srt_text(
        _srt(("00:00:00,000", "00:00:01,000", "あ" * 16))
    )
    homogeneous_metrics = comparator.candidate_metrics(homogeneous, 1.0)
    assert homogeneous_metrics["char_8gram_repetition_rate"] == 0.0
    assert homogeneous_metrics["repeated_ngram_top_count"] == 0
    assert homogeneous_metrics["max_identical_character_run"] == 16


def test_comparison_is_redacted_sorted_and_pairwise(cache_repo: Path) -> None:
    first = cache_repo / "cache" / "first.srt"
    second = cache_repo / "cache" / "second.srt"
    first.write_text(_srt(("00:00:00,000", "00:00:01,000", "秘密正文")), encoding="utf-8")
    second.write_text(
        _srt(("00:00:00,000", "00:00:02,000", "別の秘密正文")), encoding="utf-8"
    )
    payload = comparator.compare_asr_outputs(
        [("zeta", second), ("alpha", first)], media_duration=2.0, repo_root=cache_repo
    )
    rendered = json.dumps(payload, ensure_ascii=True)
    assert payload["schema"] == 1
    assert payload["version"] == 1
    assert [item["name"] for item in payload["candidates"]] == ["alpha", "zeta"]
    assert payload["candidates"][0]["bytes"] == first.stat().st_size
    assert payload["candidates"][0]["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert "秘密正文" not in rendered
    assert str(first) not in rendered
    assert len(payload["pairwise"]) == 1
    assert set(payload["pairwise"][0]) == {
        "left",
        "right",
        "cue_count_ratio",
        "char_count_ratio",
        "coverage_delta",
    }
    output = cache_repo / "cache" / "comparison.json"
    comparator._atomic_write_json(output, payload, repo_root=cache_repo)
    output_text = output.read_text(encoding="utf-8")
    assert json.loads(output_text) == payload
    assert "秘密正文" not in output_text
    assert str(first) not in output_text


def test_atomic_output_stays_in_cache_and_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, str(Path(comparator.__file__)), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--candidate" in result.stdout
    assert "--media-duration" in result.stdout
    assert "--output" in result.stdout


def test_validation_rejects_duplicate_names_and_bad_duration(cache_repo: Path) -> None:
    source = cache_repo / "cache" / "one.srt"
    source.write_text(_srt(("00:00:00,000", "00:00:01,000", "one")), encoding="utf-8")
    with pytest.raises(comparator.CompareError):
        comparator.compare_asr_outputs(
            [("same", source), ("same", source)], media_duration=1.0, repo_root=cache_repo
        )
    with pytest.raises(comparator.CompareError):
        comparator.compare_asr_outputs(
            [("one", source), ("two", source)], media_duration=0.0, repo_root=cache_repo
        )
