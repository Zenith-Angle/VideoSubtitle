from __future__ import annotations

import pytest

from scripts.prepare_unseen_holdout import Interval, select_windows


def test_selection_is_deterministic_disjoint_and_speech_valid() -> None:
    used = [Interval(0, 30), Interval(90, 120)]
    speech = [Interval(31, 38), Interval(61, 70), Interval(121, 140), Interval(151, 170)]

    first, ranked = select_windows(
        duration=180,
        used=used,
        speech=speech,
        seed="fixed-seed",
        count=3,
        window_seconds=30,
        grid_seconds=30,
        min_speech_seconds=2,
    )
    second, _ = select_windows(
        duration=180,
        used=used,
        speech=speech,
        seed="fixed-seed",
        count=3,
        window_seconds=30,
        grid_seconds=30,
        min_speech_seconds=2,
    )

    assert first == second
    assert len(ranked) == 4
    assert all(item["start"] not in {0, 90} for item in first)
    assert all(float(item["speech_seconds"]) >= 2 for item in first)


def test_selection_never_lowers_speech_gate_to_fill_count() -> None:
    with pytest.raises(RuntimeError, match="禁止降低门槛或人工补位"):
        select_windows(
            duration=90,
            used=[],
            speech=[Interval(0, 1)],
            seed="fixed-seed",
            count=2,
            window_seconds=30,
            grid_seconds=30,
            min_speech_seconds=2,
        )


def test_touching_windows_are_not_treated_as_overlapping() -> None:
    selected, _ = select_windows(
        duration=60,
        used=[Interval(0, 30)],
        speech=[Interval(30, 40)],
        seed="fixed-seed",
        count=1,
        window_seconds=30,
        grid_seconds=30,
        min_speech_seconds=2,
    )

    assert selected[0]["start"] == 30
