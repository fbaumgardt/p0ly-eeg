"""Tests for p0ly_eeg.analysis.bycycle (US-028).

All signals are simulated in memory (no fixture files, no ``@pytest.mark.slow``):
a clean 10 Hz oscillation, an alternating burst/quiet train, white noise, and a
flat line. Stage 2/3 tests build tiny hand-labelled cycle tables and use
``sfreq = 100`` epochs so window arithmetic is exact.
"""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
import pytest
from mne import create_info

from p0ly_eeg.analysis import (
    ASSIGNMENT_STATUSES,
    assign_cycle_conditions,
    bycycle_raw,
    cycle_assignment_counts,
    group_cycle_summaries,
    summarize_cycles,
)

_SFREQ = 500.0
_CH_NAMES = ("Fp1", "Fp2", "Cz")
_F_RANGE = (8.0, 12.0)
_FEATURES = ("period", "volt_amp", "band_amp", "time_rdsym", "time_ptsym")
_THRESHOLDS = {
    "amp_fraction_threshold": 0.3,
    "amp_consistency_threshold": 0.5,
    "period_consistency_threshold": 0.5,
    "monotonicity_threshold": 0.8,
    "min_n_cycles": 3,
}
_S2_SFREQ = 100.0
_S2_CH_NAMES = ("Fp1", "Fp2")


# --- Synthetic signals ------------------------------------------------------


def _raw(
    signals: np.ndarray,
    ch_names: tuple[str, ...] = _CH_NAMES,
    sfreq: float = _SFREQ,
    first_samp: int = 0,
) -> mne.io.RawArray:
    data = np.atleast_2d(np.asarray(signals, dtype=float))
    names = list(ch_names)
    if len(names) != data.shape[0]:
        names = names[: data.shape[0]]
    if data.shape[0] != len(names):
        raise ValueError(f"{data.shape[0]} signals for {len(ch_names)} channel names")
    info = create_info(names, sfreq, "eeg")
    return mne.io.RawArray(data, info, first_samp=first_samp, verbose="ERROR")


def _sine(
    seconds: float = 20.0, freq: float = 10.0, amplitude: float = 100.0, phase: float = 0.0
) -> np.ndarray:
    times = np.arange(int(seconds * _SFREQ)) / _SFREQ
    return amplitude * np.sin(2 * np.pi * freq * times + phase)


def _multi_channel(signal: np.ndarray) -> np.ndarray:
    """Stack one signal into the three fixture channels (phase-shifted copies)."""
    return np.vstack([signal, np.roll(signal, 7), np.roll(signal, 13)])


def _bursty(seed: int = 7) -> np.ndarray:
    """0.6 s of 10 Hz at 100 uV every 2 s, 1 uV background noise in between."""
    rng = np.random.default_rng(seed)
    times = np.arange(int(20 * _SFREQ)) / _SFREQ
    envelope = np.zeros_like(times)
    for start in np.arange(0.5, 19.5, 2.0):
        envelope[(times >= start) & (times < start + 0.6)] = 1.0
    return 100.0 * envelope * np.sin(2 * np.pi * 10 * times) + rng.standard_normal(
        times.size
    )


def _noise(seed: int = 7) -> np.ndarray:
    return 5.0 * np.random.default_rng(seed).standard_normal(int(20 * _SFREQ))


def _low_oscillation() -> np.ndarray:
    """Non-burst control: low-amplitude oscillation buried in the same noise."""
    times = np.arange(int(20 * _SFREQ)) / _SFREQ
    noise = np.random.default_rng(7).standard_normal(times.size)
    return 3.0 * np.sin(2 * np.pi * 10 * times) + noise


def _cycles(raw: mne.io.RawArray | None = None, **kwargs) -> pd.DataFrame:
    """bycycle_raw with the pipeline defaults for the synthetic fixtures."""
    params = {
        "subject": "001",
        "f_range": _F_RANGE,
        "features": _FEATURES,
        "burst_detection_kwargs": _THRESHOLDS,
        **kwargs,
    }
    return bycycle_raw(raw if raw is not None else _raw(_multi_channel(_sine())), **params)


# --- Stage 1: continuous extraction -----------------------------------------


def test_clean_oscillation_schema_and_timing() -> None:
    """AC: long cycle table with subject, channel, timing, features, burst flag."""
    cycles = _cycles()

    assert len(cycles) > 100
    assert list(cycles.columns) == [
        "subject",
        "channel",
        "sample_start",
        "sample_mid",
        "sample_end",
        "time_start",
        "time_mid",
        "time_end",
        "is_burst",
        *_FEATURES,
    ]
    assert set(cycles["subject"]) == {"001"}
    assert set(cycles["channel"]) == set(_CH_NAMES)
    assert cycles["is_burst"].dtype == "boolean"
    # One cycle per period, ordered start <= mid <= end, 10 Hz -> ~50 samples.
    assert (cycles["sample_start"] <= cycles["sample_mid"]).all()
    assert (cycles["sample_mid"] <= cycles["sample_end"]).all()
    assert np.allclose(cycles["sample_mid"], 0.5 * (cycles["sample_start"] + cycles["sample_end"]))
    assert np.allclose(cycles["time_mid"], cycles["sample_mid"] / _SFREQ)
    period = cycles["period"].median()
    assert 45.0 <= period <= 55.0
    # Symmetry features are fractions of a cycle.
    assert cycles["time_rdsym"].between(0.0, 1.0).all()
    assert cycles["time_ptsym"].between(0.0, 1.0).all()
    # A clean oscillation is a consistent oscillation -> most cycles are bursts.
    assert cycles.groupby("channel")["is_burst"].mean().min() > 0.5


def test_feature_selection_controls_persisted_columns() -> None:
    """Config features decide the persisted columns; timing stays always."""
    cycles = _cycles(features=("time_rdsym",))

    assert list(cycles.columns) == [
        "subject",
        "channel",
        "sample_start",
        "sample_mid",
        "sample_end",
        "time_start",
        "time_mid",
        "time_end",
        "is_burst",
        "time_rdsym",
    ]


def test_bursty_rate_exceeds_non_burst_control() -> None:
    """AC: fixed thresholds separate a burst train from non-bursting input."""
    bursty = _cycles(_raw(_bursty()))
    noise = _cycles(_raw(_multi_channel(_noise())))
    low_oscillation = _cycles(_raw(_low_oscillation()))

    bursty_rate = float(bursty["is_burst"].mean())
    assert bursty_rate > 0.1
    assert float(noise["is_burst"].mean()) < 0.05
    assert float(low_oscillation["is_burst"].mean()) < 0.05
    assert bursty_rate > float(low_oscillation["is_burst"].mean())


def test_noise_returns_low_burst_result() -> None:
    """Non-oscillatory input yields cycles with (nearly) no bursts, no fabrication."""
    cycles = _cycles(_raw(_multi_channel(_noise())))

    assert len(cycles) > 0
    assert float(cycles["is_burst"].mean()) < 0.05
    summary = summarize_cycles(cycles, channels=_CH_NAMES, features=_FEATURES, scope="recording")
    assert (summary["n_cycles"] > 0).all()
    assert summary["burst_rate"].notna().all()


def test_flat_recording_yields_typed_zero_cycle_table() -> None:
    """AC: a recording without cycles still yields a typed, empty table."""
    with pytest.warns(RuntimeWarning, match="no cycles"):
        cycles = _cycles(_raw(np.zeros((len(_CH_NAMES), int(5 * _SFREQ)))))

    assert len(cycles) == 0
    assert list(cycles.columns) == [
        "subject",
        "channel",
        "sample_start",
        "sample_mid",
        "sample_end",
        "time_start",
        "time_mid",
        "time_end",
        "is_burst",
        *_FEATURES,
    ]
    assert (cycles["sample_mid"].dtype, cycles["is_burst"].dtype) == ("float64", "boolean")

    # No rows exist for a cycle-free recording, so the summary is header-only
    # (typed, no fabricated subject row) rather than invented zero-cycle rows.
    summary = summarize_cycles(cycles, channels=_CH_NAMES, features=("period",), scope="recording")
    assert len(summary) == 0
    assert list(summary.columns) == [
        "subject",
        "channel",
        "n_cycles",
        "burst_rate",
        "n_burst_valid",
        "period_median",
        "period_iqr",
        "period_n_valid",
    ]
    assert summary["n_cycles"].dtype == "int64"


def test_read_only_raw_data_is_processed() -> None:
    """AC: the project's read-only-array stack must not break extraction."""
    raw = _raw(_sine())
    raw._data.setflags(write=False)

    assert len(_cycles(raw)) > 100


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"subject": "  "}, "subject"),
        ({"f_range": (12.0, 8.0)}, "f_range"),
        ({"f_range": (8.0, 300.0)}, "f_range"),
        ({"f_range": (8.0,)}, "f_range"),
        ({"center_extrema": "middle"}, "center_extrema"),
        ({"burst_detection_method": "magic"}, "burst_detection_method"),
        ({"features": ("period", "not_a_feature")}, "unsupported feature"),
        ({"features": ()}, "at least one"),
        ({"features": ("period", "period")}, "duplicates"),
        ({"burst_detection_kwargs": {"nope": 1}}, "unsupported burst_detection_kwargs"),
        ({"burst_detection_kwargs": {"amp_fraction_threshold": 1.5}}, "\\[0, 1\\]"),
        ({"burst_detection_kwargs": {"min_n_cycles": 0}}, "min_n_cycles"),
        ({"burst_detection_kwargs": {"min_n_cycles": 2.5}}, "min_n_cycles"),
    ],
)
def test_invalid_arguments_fail_loudly(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises((ValueError, TypeError), match=match):
        _cycles(**kwargs)


def test_non_finite_raw_fails_loudly() -> None:
    data = _sine()
    data[10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _cycles(_raw(data))


def test_non_raw_object_fails_loudly() -> None:
    with pytest.raises(TypeError, match="BaseRaw"):
        bycycle_raw(np.zeros((1, 100)), subject="001", f_range=_F_RANGE, features=_FEATURES)


def test_parameters_reach_bycycle_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC: a spy proves f_range / center / method / thresholds pass through."""
    from bycycle.group import compute_features_2d as real_compute

    import p0ly_eeg.analysis.bycycle as module

    calls: list[dict[str, object]] = []

    def spy(sigs, fs, f_range, **kwargs):  # type: ignore[no-untyped-def]
        calls.append({"shape": sigs.shape, "fs": fs, "f_range": f_range, **kwargs})
        return real_compute(sigs, fs, f_range, **kwargs)

    monkeypatch.setattr(module, "compute_features_2d", spy)
    raw = _raw(_multi_channel(_sine()))
    _cycles(raw, center_extrema="trough", burst_detection_kwargs=_THRESHOLDS)

    assert len(calls) == 1, "bycycle must run once over the whole continuous Raw"
    assert calls[0]["shape"] == (len(_CH_NAMES), int(20 * _SFREQ))
    assert calls[0]["fs"] == _SFREQ
    assert calls[0]["f_range"] == _F_RANGE
    assert calls[0]["n_jobs"] == 1
    assert calls[0]["axis"] == 0
    assert calls[0]["compute_features_kwargs"] == {
        "center_extrema": "trough",
        "burst_method": "cycles",
        "threshold_kwargs": _THRESHOLDS,
    }


def test_trough_centered_cycles_use_peak_boundaries() -> None:
    """Preflight orientation: trough-centered cycles span peak-to-peak."""
    cycles = _cycles(center_extrema="trough")

    assert len(cycles) > 100
    # Peak boundaries sit one half-cycle apart from the peak-center samples.
    assert (cycles["sample_end"] > cycles["sample_start"]).all()
    assert 40.0 <= cycles["period"].median() <= 60.0


# --- Stage 2: window assignment ---------------------------------------------


def _s2_raw(signals: np.ndarray | None = None, first_samp: int = 0) -> mne.io.RawArray:
    return _raw(
        signals if signals is not None else np.zeros((len(_S2_CH_NAMES), int(10 * _S2_SFREQ))),
        ch_names=_S2_CH_NAMES,
        sfreq=_S2_SFREQ,
        first_samp=first_samp,
    )


def _events(samples: list[int], first_samp: int = 0) -> np.ndarray:
    samples_array = np.asarray(samples, dtype=int) + first_samp
    return np.column_stack(
        [samples_array, np.zeros(samples_array.size, dtype=int), np.ones(samples_array.size, dtype=int)]
    )


def _s2_epochs(
    raw: mne.io.RawArray,
    samples: list[int],
    metadata: pd.DataFrame | None = None,
    first_samp: int = 0,
    tmin: float = -0.1,
    tmax: float = 0.1,
) -> mne.Epochs:
    events = _events(samples, first_samp)
    return mne.Epochs(
        raw,
        events,
        {"stim": 1},
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=False,
        metadata=metadata,
        verbose="ERROR",
    )


def _hand_cycles(times: list[float], channel: str = "Fp1") -> pd.DataFrame:
    """Minimal hand-labelled cycle table: only the mapping columns."""
    return pd.DataFrame(
        {"subject": ["001"] * len(times), "channel": [channel] * len(times), "time_mid": times}
    )


def test_inside_and_outside_window_assignment() -> None:
    """AC: only the cycle inside an epoch window is assigned."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500], metadata=pd.DataFrame({"Correct": [True]}))
    cycles = _hand_cycles([1.0, 5.0, 9.9])

    out = assign_cycle_conditions(
        cycles, raw, epochs, {"correct_trials": "Correct == True"}, timelock="stim"
    )

    assert list(out["assignment_status"]) == ["outside_epochs", "assigned", "outside_epochs"]
    assert out["condition"].tolist()[1] == "correct_trials"
    assert pd.isna(out["condition"].iloc[0]) and pd.isna(out["condition"].iloc[2])
    assert out["n_matching_epochs"].tolist() == [0, 1, 0]
    assert list(out["timelock"]) == ["stim"] * 3
    # Cycle order and the original columns survive.
    assert out["time_mid"].tolist() == [1.0, 5.0, 9.9]


def test_inclusive_window_boundaries() -> None:
    """AC: `start <= midpoint <= end` is inclusive on both ends."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500], metadata=pd.DataFrame({"Correct": [True]}))
    start, end = 5.0 - 0.1, 5.0 + 0.1
    cycles = _hand_cycles([start, end, start - 0.01, end + 0.01])

    out = assign_cycle_conditions(
        cycles, raw, epochs, {"correct_trials": "Correct == True"}, timelock="stim"
    )

    assert list(out["assignment_status"]) == [
        "assigned",
        "assigned",
        "outside_epochs",
        "outside_epochs",
    ]


def test_overlapping_windows_same_condition_stay_assigned() -> None:
    """AC: overlap within one configured label is still a single assignment."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500, 505], metadata=pd.DataFrame({"Correct": [True, True]}))
    cycles = _hand_cycles([5.02])

    out = assign_cycle_conditions(
        cycles, raw, epochs, {"correct_trials": "Correct == True"}, timelock="stim"
    )

    assert out.loc[0, "assignment_status"] == "assigned"
    assert out.loc[0, "condition"] == "correct_trials"
    assert out.loc[0, "n_matching_epochs"] == 2
    assert out.loc[0, "n_matching_conditions"] == 1
    assert out.loc[0, "matching_conditions"] == "correct_trials"


def test_overlapping_windows_different_conditions_conflict() -> None:
    """AC: overlap across labels is `conflicting` and excluded from conditions."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500, 505], metadata=pd.DataFrame({"Correct": [True, False]}))
    cycles = _hand_cycles([5.02])

    out = assign_cycle_conditions(
        cycles,
        raw,
        epochs,
        {"correct_trials": "Correct == True", "incorrect_trials": "Correct == False"},
        timelock="stim",
    )

    assert out.loc[0, "assignment_status"] == "conflicting"
    assert pd.isna(out.loc[0, "condition"])
    assert out.loc[0, "n_matching_conditions"] == 2
    assert out.loc[0, "matching_conditions"] == "correct_trials|incorrect_trials"


def test_inside_epoch_without_matching_query_is_no_condition() -> None:
    """AC: a window whose trial matches no configured query is `no_condition`."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500], metadata=pd.DataFrame({"Correct": [False]}))
    cycles = _hand_cycles([5.0])

    out = assign_cycle_conditions(
        cycles, raw, epochs, {"correct_trials": "Correct == True"}, timelock="stim"
    )

    assert out.loc[0, "assignment_status"] == "no_condition"
    assert out.loc[0, "n_matching_epochs"] == 0
    assert pd.isna(out.loc[0, "condition"])


def test_dropped_epoch_creates_no_window() -> None:
    """AC: dropped bad trials are absent from ``epochs.events`` -> no window."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [200, 500], metadata=pd.DataFrame({"Correct": [True, True]}))
    epochs.drop([0], reason="artefact")
    cycles = _hand_cycles([2.0, 5.0])

    out = assign_cycle_conditions(
        cycles, raw, epochs, {"correct_trials": "Correct == True"}, timelock="stim"
    )

    assert list(out["assignment_status"]) == ["outside_epochs", "assigned"]


def test_nonzero_first_samp_alignment() -> None:
    """Alignment risk: `raw.first_samp` must offset event samples."""
    first_samp = 1000
    raw = _s2_raw(np.zeros((len(_S2_CH_NAMES), int(20 * _S2_SFREQ))), first_samp=first_samp)
    epochs = _s2_epochs(
        raw, [500], metadata=pd.DataFrame({"Correct": [True]}), first_samp=first_samp
    )
    cycles = _hand_cycles([5.0])

    out = assign_cycle_conditions(
        cycles, raw, epochs, {"correct_trials": "Correct == True"}, timelock="stim"
    )

    assert out.loc[0, "assignment_status"] == "assigned"
    assert out.loc[0, "n_matching_epochs"] == 1


def test_unsorted_events_keep_cycle_order() -> None:
    """AC: interval searches sort windows, never the cycle rows."""
    raw = _s2_raw()
    events = _events([800, 200, 500])
    epochs = mne.Epochs(
        raw,
        events,
        {"stim": 1},
        tmin=-0.1,
        tmax=0.1,
        baseline=None,
        preload=False,
        metadata=pd.DataFrame({"Correct": [True, False, True]}),
        verbose="ERROR",
    )
    cycles = _hand_cycles([8.0, 2.0, 5.0])

    out = assign_cycle_conditions(
        cycles,
        raw,
        epochs,
        {"correct_trials": "Correct == True", "incorrect_trials": "Correct == False"},
        timelock="stim",
    )

    assert out["time_mid"].tolist() == [8.0, 2.0, 5.0]
    assert out["assignment_status"].tolist() == ["assigned", "assigned", "assigned"]
    assert out["condition"].tolist() == ["correct_trials", "incorrect_trials", "correct_trials"]


def test_empty_query_mapping_recording_only() -> None:
    """An empty query mapping leaves statuses but no labels / condition rows."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500], metadata=pd.DataFrame({"Correct": [True]}))
    cycles = _hand_cycles([1.0, 5.0]).assign(is_burst=True, period=50.0)

    out = assign_cycle_conditions(cycles, raw, epochs, {}, timelock="stim")

    assert out["assignment_status"].tolist() == ["outside_epochs", "no_condition"]
    assert out["condition"].isna().all()
    assert out["matching_conditions"].tolist() == ["", ""]

    condition_summary = summarize_cycles(
        out, channels=_S2_CH_NAMES, features=("period",), scope="condition"
    )
    assert len(condition_summary) == 0
    assert "n_cycles" in condition_summary.columns


@pytest.mark.parametrize(
    ("queries", "metadata", "match"),
    [
        ({"all_trials": "Correct == True"}, pd.DataFrame({"Correct": [True]}), "reserved"),
        ({"a|b": "Correct == True"}, pd.DataFrame({"Correct": [True]}), "must not contain"),
        ({"": "Correct == True"}, pd.DataFrame({"Correct": [True]}), "non-empty"),
        ({"c": "Missing == True"}, pd.DataFrame({"Correct": [True]}), "failed on the epoch"),
        ({"c": "Correct == True"}, None, "metadata, but"),
    ],
)
def test_assignment_guards(
    queries: dict[str, str], metadata: pd.DataFrame | None, match: str
) -> None:
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500], metadata=metadata)

    with pytest.raises(ValueError, match=match):
        assign_cycle_conditions(_hand_cycles([5.0]), raw, epochs, queries, timelock="stim")


def test_assignment_rejects_sfreq_mismatch_and_foreign_channels() -> None:
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500], metadata=pd.DataFrame({"Correct": [True]}))
    other_raw = _raw(np.zeros((2, 500)), ch_names=_S2_CH_NAMES, sfreq=200.0)

    with pytest.raises(ValueError, match="sampling rate"):
        assign_cycle_conditions(
            _hand_cycles([5.0]), other_raw, epochs, {"c": "Correct == True"}, timelock="stim"
        )
    with pytest.raises(ValueError, match="absent from the Raw"):
        assign_cycle_conditions(
            _hand_cycles([5.0], channel="Pz"),
            raw,
            epochs,
            {"c": "Correct == True"},
            timelock="stim",
        )
    with pytest.raises(ValueError, match="time_mid"):
        assign_cycle_conditions(
            pd.DataFrame({"subject": ["001"], "channel": ["Fp1"]}),
            raw,
            epochs,
            {"c": "Correct == True"},
            timelock="stim",
        )


def test_condition_path_never_extracts_epoch_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC: assignment uses events/times/metadata only — never epoch voltage."""
    raw = _s2_raw()
    epochs = _s2_epochs(raw, [500], metadata=pd.DataFrame({"Correct": [True]}))

    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("assign_cycle_conditions must not read epoch data")

    monkeypatch.setattr(mne.BaseEpochs, "get_data", boom)
    out = assign_cycle_conditions(
        _hand_cycles([5.0]), raw, epochs, {"c": "Correct == True"}, timelock="stim"
    )
    assert out.loc[0, "assignment_status"] == "assigned"


# --- Stage 2: summaries ------------------------------------------------------


def _summary_cycles() -> pd.DataFrame:
    """Two subjects (unequal cycle counts), one excluded cycle, one NaN feature."""
    return pd.DataFrame(
        {
            "subject": ["001", "001", "001", "001", "002", "002"],
            "channel": ["Fp1"] * 6,
            "condition": pd.Series(
                ["a", "a", "b", "b", "a", pd.NA], dtype="string"
            ),
            "assignment_status": pd.Series(
                [
                    "assigned",
                    "assigned",
                    "assigned",
                    "conflicting",
                    "assigned",
                    "outside_epochs",
                ],
                dtype="string",
            ),
            "is_burst": pd.Series([True, False, True, True, True, pd.NA], dtype="boolean"),
            "volt_amp": [1.0, 2.0, 3.0, 4.0, 10.0, np.nan],
        }
    )


def test_summary_exact_statistics() -> None:
    """Known values produce exact median/IQR/burst-rate/valid counts."""
    cycles = pd.DataFrame(
        {
            "subject": ["001"] * 4,
            "channel": ["Fp1"] * 4,
            "is_burst": pd.Series([True, False, True, False], dtype="boolean"),
            "volt_amp": [1.0, 2.0, 3.0, 4.0],
        }
    )

    out = summarize_cycles(
        cycles, channels=("Fp1", "Fp2"), features=("volt_amp",), scope="recording"
    )

    assert len(out) == 2
    row = out.set_index("channel").loc["Fp1"]
    assert row["n_cycles"] == 4
    assert row["n_burst_valid"] == 4
    assert row["burst_rate"] == pytest.approx(0.5)
    assert row["volt_amp_median"] == pytest.approx(2.5)
    assert row["volt_amp_iqr"] == pytest.approx(1.5)
    assert row["volt_amp_n_valid"] == 4
    silent = out.set_index("channel").loc["Fp2"]
    assert silent["n_cycles"] == 0
    assert silent["n_burst_valid"] == 0
    assert np.isnan(silent["burst_rate"])
    assert np.isnan(silent["volt_amp_median"])


def test_summary_counts_valid_values_only() -> None:
    """NaN/inf features keep explicit valid counts and never fabricate values."""
    cycles = pd.DataFrame(
        {
            "subject": ["001", "001", "001"],
            "channel": ["Fp1"] * 3,
            "is_burst": pd.Series([pd.NA, pd.NA, pd.NA], dtype="boolean"),
            "volt_amp": [1.0, np.nan, np.inf],
        }
    )

    out = summarize_cycles(
        cycles, channels=("Fp1",), features=("volt_amp",), scope="recording"
    )

    assert out.loc[0, "n_cycles"] == 3
    assert out.loc[0, "volt_amp_n_valid"] == 1
    assert out.loc[0, "volt_amp_median"] == pytest.approx(1.0)
    assert out.loc[0, "n_burst_valid"] == 0
    assert pd.isna(out.loc[0, "burst_rate"])


def test_scope_specific_cycle_membership() -> None:
    """AC: recording keeps every cycle, condition keeps assigned cycles only."""
    cycles = _summary_cycles()

    recording = summarize_cycles(
        cycles, channels=("Fp1",), features=("volt_amp",), scope="recording"
    )
    condition = summarize_cycles(
        cycles,
        channels=("Fp1",),
        features=("volt_amp",),
        scope="condition",
        conditions=("a", "b", "absent"),
    )

    assert recording.set_index("subject")["n_cycles"].to_dict() == {"001": 4, "002": 2}
    per_condition = condition.set_index(["subject", "condition"])["n_cycles"].to_dict()
    assert per_condition[("001", "a")] == 2
    assert per_condition[("001", "b")] == 1  # the conflicting cycle is excluded
    assert per_condition[("001", "absent")] == 0
    assert per_condition[("002", "a")] == 1
    assert per_condition[("002", "b")] == 0


def test_condition_summary_requires_condition_column() -> None:
    cycles = _summary_cycles().drop(columns=["condition"])
    with pytest.raises(ValueError, match="condition"):
        summarize_cycles(cycles, channels=("Fp1",), features=("volt_amp",), scope="condition")
    with pytest.raises(ValueError, match="scope"):
        summarize_cycles(cycles, channels=("Fp1",), features=("volt_amp",), scope="cohort")
    with pytest.raises(ValueError, match="column"):
        summarize_cycles(cycles, channels=("Fp1",), features=("band_amp",), scope="recording")
    with pytest.raises(ValueError, match="channels"):
        summarize_cycles(cycles, channels=(), features=("volt_amp",), scope="recording")


def test_assignment_counts_complete_grid() -> None:
    """AC: every subject × channel × status row exists, absent ones filled with 0."""
    cycles = _hand_cycles([1.0, 5.0])
    cycles["assignment_status"] = pd.Series(["outside_epochs", "assigned"], dtype="string")

    out = cycle_assignment_counts(cycles, channels=_S2_CH_NAMES)

    assert list(out.columns) == ["subject", "channel", "assignment_status", "n_cycles"]
    assert len(out) == len(_S2_CH_NAMES) * len(ASSIGNMENT_STATUSES)
    assert out["n_cycles"].dtype.kind == "i"
    grid = out.set_index(["channel", "assignment_status"])["n_cycles"].to_dict()
    assert grid[("Fp1", "assigned")] == 1
    assert grid[("Fp1", "outside_epochs")] == 1
    assert grid[("Fp2", "assigned")] == 0
    assert grid[("Fp1", "no_condition")] == 0


def test_assignment_counts_guards_and_empty_grid() -> None:
    with pytest.raises(ValueError, match="assignment_status"):
        cycle_assignment_counts(_hand_cycles([1.0]), channels=_S2_CH_NAMES)

    empty = _hand_cycles([])
    empty["assignment_status"] = pd.Series([], dtype="string")
    out = cycle_assignment_counts(empty, channels=_S2_CH_NAMES)
    assert len(out) == 0
    assert list(out.columns) == ["subject", "channel", "assignment_status", "n_cycles"]


# --- Stage 3: cohort aggregation --------------------------------------------


def _subject_summaries() -> pd.DataFrame:
    """Two subjects, deliberately unequal cycle counts and different medians."""
    return pd.DataFrame(
        {
            "subject": ["001", "001", "002", "002", "003", "003"],
            "channel": ["Fp1", "Fp2", "Fp1", "Fp2", "Fp1", "Fp2"],
            "n_cycles": [400, 4, 2, 0, 0, 0],
            "burst_rate": [0.6, 0.2, 0.1, np.nan, np.nan, np.nan],
            "n_burst_valid": [400, 4, 2, 0, 0, 0],
            "volt_amp_median": [4.0, 8.0, 6.0, np.nan, np.nan, np.nan],
            "volt_amp_iqr": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan],
            "volt_amp_n_valid": [400, 4, 2, 0, 0, 0],
        }
    )


def test_cohort_weights_subjects_equally() -> None:
    """AC: cohort means use one value per subject, never cycle counts."""
    out = group_cycle_summaries(_subject_summaries(), features=("volt_amp",), scope="recording")

    fp1 = out.set_index("channel").loc["Fp1"]
    assert fp1["n_subjects"] == 3
    assert fp1["n_cycles_total"] == 402
    assert fp1["n_cycles_per_subject_mean"] == pytest.approx(402 / 3)
    # Unweighted mean of 4.0 / 6.0 — cycle-weighted would sit near 4.01.
    assert fp1["volt_amp_median"] == pytest.approx(5.0)
    assert fp1["volt_amp_median_n_subjects_valid"] == 2
    assert fp1["volt_amp_iqr"] == pytest.approx(2.0)
    assert fp1["burst_rate"] == pytest.approx(0.35)
    assert fp1["burst_rate_n_subjects_valid"] == 2
    # The zero-cycle subject 003 stays in the membership count.
    fp2 = out.set_index("channel").loc["Fp2"]
    assert fp2["n_subjects"] == 3
    assert fp2["volt_amp_median_n_subjects_valid"] == 1


def test_cohort_single_subject_is_identity() -> None:
    """A one-subject cohort returns that subject's own values."""
    single = _subject_summaries().query("subject == '001'")

    out = group_cycle_summaries(single, features=("volt_amp",), scope="recording")

    assert len(out) == 2
    row = out.set_index("channel").loc["Fp1"]
    assert row["n_subjects"] == 1
    assert row["volt_amp_median"] == pytest.approx(4.0)
    assert row["burst_rate"] == pytest.approx(0.6)


def test_cohort_condition_scope_and_empty_input() -> None:
    """Condition scope groups by (channel, condition); empty input stays typed."""
    summaries = _subject_summaries()
    summaries["condition"] = pd.Series(["a", "a", "a", "a", "b", "b"], dtype="string")

    out = group_cycle_summaries(summaries, features=("volt_amp",), scope="condition")

    assert list(out.columns)[:2] == ["channel", "condition"]
    keys = set(zip(out["channel"], out["condition"], strict=True))
    assert keys == {("Fp1", "a"), ("Fp1", "b"), ("Fp2", "a"), ("Fp2", "b")}

    empty = group_cycle_summaries(summaries.iloc[0:0], features=("volt_amp",), scope="condition")
    assert len(empty) == 0
    assert "n_subjects" in empty.columns and "volt_amp_median" in empty.columns


def test_cohort_guards() -> None:
    """Missing columns, unknown scope, and scope/frame mismatches fail loudly."""
    summaries = _subject_summaries()

    with pytest.raises(ValueError, match="scope"):
        group_cycle_summaries(summaries, features=("volt_amp",), scope="cohort")
    with pytest.raises(ValueError, match="lack column"):
        group_cycle_summaries(summaries, features=("band_amp",), scope="recording")
    with pytest.raises(ValueError, match="lack column"):
        group_cycle_summaries(summaries, features=("volt_amp",), scope="condition")
    with pytest.raises(ValueError, match="lack column"):
        group_cycle_summaries(
            summaries.drop(columns=["n_cycles"]), features=("volt_amp",), scope="recording"
        )
