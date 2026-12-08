"""Cycle-by-cycle waveform features from continuous Raw (US-028).

Design (recorded in ``scrum/01_Backlog/US-028_bycycle-waveforms.md``):

- **Continuous-input contract.** bycycle sees the cleaned continuous
  ``(n_channels, n_raw_times)`` data of an :class:`mne.io.BaseRaw` — epochs are
  *metadata and window* inputs only. :func:`assign_cycle_conditions` reads
  ``epochs.events`` / ``epochs.times`` / ``epochs.metadata`` and never touches
  epoch voltage, so cycles are never computed on an epoch-concatenated
  surrogate.
- **Dependency** (2026-12-08). PyPI ``bycycle`` 1.2.0 (newest release; upstream
  ``main`` unchanged since) is incompatible with pandas >= 3 copy-on-write:
  ``bycycle/burst/cycle.py`` writes ``is_burst[0] = False`` into the read-only
  array returned by ``Series.to_numpy()`` (``ValueError: assignment destination
  is read-only``) for ``burst_method="cycles"``, and ``recompute_edge`` uses
  chained assignment that silently writes nothing. Upstream tracks this as
  issue #167 and capped ``pandas<3`` in PR #166. The project depends on a
  patched fork (``fbaumgardt/bycycle`` ``main``, commit
  ``545f8e07b3f4``: ``to_numpy(copy=True)`` + ``.loc`` assignment); the read-only
  array is created inside bycycle, so no caller-side copy can avoid it. Do not
  monkeypatch bycycle; switch back to a PyPI pin once upstream releases the
  fix.
- **API orientation** (verified against the pinned build):
  ``bycycle.group.compute_features_2d(sigs, fs, f_range,
  compute_features_kwargs=..., axis=0, n_jobs=1)`` is the vectorized entry
  point. It returns a **list of per-row DataFrames** in row order and does not
  label them, so the caller attaches ``raw.ch_names`` positionally; each row is
  processed by one ``compute_features`` call inside a
  ``multiprocessing.Pool`` (``n_jobs=1`` keeps that single-process).
  Burst thresholds are forwarded as ``compute_features(threshold_kwargs=...)``;
  accepted keys are ``amp_fraction_threshold``, ``amp_consistency_threshold``,
  ``period_consistency_threshold``, ``monotonicity_threshold`` and
  ``min_n_cycles`` for ``burst_method="cycles"``, and
  ``burst_fraction_threshold`` / ``min_n_cycles`` for ``burst_method="amp"``.
  Returned boundary columns are trough-to-trough for ``center_extrema="peak"``
  (``sample_last_trough`` / ``sample_next_trough``) and peak-to-peak for
  ``center_extrema="trough"`` (``sample_last_peak`` / ``sample_next_peak``);
  ``is_burst`` is a plain ``bool``. For input without cycles bycycle *raises*
  (``find_extrema`` on an empty extrema array) instead of returning an empty
  frame — :func:`bycycle_raw` maps exactly those errors onto the typed
  zero-cycle table and re-raises anything else.
- **Timing.** Cycle samples index the continuous Raw array (``0`` = first
  sample, matching ``raw.get_data()``), so times are Raw-relative seconds
  (``raw.times``). Epoch windows are converted with ``raw.first_samp`` —
  ``(event_sample - first_samp) / sfreq + epochs.times``. Midpoints are the
  boundary midpoint (``(start + end) / 2``), never the center-extremum sample.
- All functions are pure: no filesystem access, no I/O, no config reads.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import mne
import numpy as np
import pandas as pd
from bycycle.group import compute_features_2d

__all__ = [
    "ASSIGNMENT_STATUSES",
    "assign_cycle_conditions",
    "bycycle_raw",
    "cycle_assignment_counts",
    "group_cycle_summaries",
    "summarize_cycles",
]

ASSIGNMENT_STATUSES: tuple[str, ...] = (
    "assigned",
    "outside_epochs",
    "no_condition",
    "conflicting",
)
"""Cycle-to-condition outcomes, in summary/report order."""

_RESERVED_CONDITION = "all_trials"
_CONDITION_SEPARATOR = "|"

_CENTER_EXTREMA: tuple[str, ...] = ("peak", "trough")
#: Boundary sample columns per center extrema (verified in the preflight).
_BOUNDARY_COLUMNS: dict[str, tuple[str, str]] = {
    "peak": ("sample_last_trough", "sample_next_trough"),
    "trough": ("sample_last_peak", "sample_next_peak"),
}
#: Accepted ``burst_detection_kwargs`` per bycycle burst method.
_BURST_THRESHOLDS: dict[str, tuple[str, ...]] = {
    "cycles": (
        "amp_fraction_threshold",
        "amp_consistency_threshold",
        "period_consistency_threshold",
        "monotonicity_threshold",
        "min_n_cycles",
    ),
    "amp": ("burst_fraction_threshold", "min_n_cycles"),
}
#: bycycle messages for "this signal has no cycles" (empty extrema array).
_NO_CYCLE_ERRORS: tuple[str, ...] = (
    "attempt to get argmax of an empty sequence",
    "index 0 is out of bounds for axis 0 with size 0",
)
#: Feature columns a caller may select (everything bycycle's feature frame
#: carries besides the timing columns this module re-derives).
_ALLOWED_FEATURES: tuple[str, ...] = (
    "period",
    "time_peak",
    "time_trough",
    "time_decay",
    "time_rise",
    "volt_peak",
    "volt_trough",
    "volt_decay",
    "volt_rise",
    "volt_amp",
    "band_amp",
    "time_rdsym",
    "time_ptsym",
    "amp_fraction",
    "amp_consistency",
    "period_consistency",
    "monotonicity",
    "burst_fraction",
)

_IDENTIFICATION_COLUMNS: tuple[str, ...] = (
    "subject",
    "channel",
    "sample_start",
    "sample_mid",
    "sample_end",
    "time_start",
    "time_mid",
    "time_end",
    "is_burst",
)
_SAMPLE_COLUMNS: tuple[str, ...] = ("sample_start", "sample_mid", "sample_end")
_TIME_COLUMNS: tuple[str, ...] = ("time_start", "time_mid", "time_end")


# --- Schema helpers ---------------------------------------------------------


def _check_features(features: Sequence[str]) -> tuple[str, ...]:
    """Validate a feature selection against the bycycle feature allow-list."""
    names = tuple(str(name) for name in features)
    if not names:
        raise ValueError("features must name at least one bycycle feature column")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"features contains duplicates: {duplicates}")
    unknown = sorted(set(names) - set(_ALLOWED_FEATURES))
    if unknown:
        raise ValueError(
            f"unsupported feature(s) {unknown}; allowed features are "
            f"{list(_ALLOWED_FEATURES)}"
        )
    return names


def _cycle_schema(features: Sequence[str]) -> list[str]:
    return [*_IDENTIFICATION_COLUMNS, *features]


def _finalize_cycles(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Cast a cycle frame to the deterministic long-format schema."""
    out = frame.reindex(columns=_cycle_schema(features))
    out["subject"] = out["subject"].astype("object")
    out["channel"] = out["channel"].astype("object")
    numeric = [*_SAMPLE_COLUMNS, *_TIME_COLUMNS, *features]
    out[numeric] = out[numeric].astype("float64")
    out["is_burst"] = out["is_burst"].astype("boolean")
    return out.reset_index(drop=True)


def _empty_cycles(subject: str, features: Sequence[str]) -> pd.DataFrame:
    """Typed, header-only cycle table for a recording without cycles."""
    frame = pd.DataFrame(columns=_cycle_schema(features), index=pd.RangeIndex(0))
    frame["subject"] = pd.Series([subject] * 0, dtype="object")
    return _finalize_cycles(frame, features)


# --- Continuous cycle extraction --------------------------------------------


def bycycle_raw(
    raw: mne.io.BaseRaw,
    *,
    subject: str,
    f_range: tuple[float, float],
    features: Sequence[str],
    center_extrema: str = "peak",
    burst_detection_method: str = "cycles",
    burst_detection_kwargs: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Run bycycle once over continuous Raw data and return every cycle.

    The signal is never segmented, concatenated, or reshaped: bycycle receives
    the Raw's full ``(n_channels, n_times)`` array in one vectorized call.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Cleaned continuous recording. Data must be finite and non-empty.
    subject : str
        Subject label stamped onto every cycle row.
    f_range : tuple of float
        Oscillation band ``(fmin, fmax)`` in Hz, with
        ``0 < fmin < fmax < sfreq / 2``.
    features : sequence of str
        bycycle feature columns to persist (subset of
        :data:`_ALLOWED_FEATURES`). Selection controls the returned/summarized
        columns only — bycycle always computes its full feature frame
        internally, which burst detection needs.
    center_extrema : {"peak", "trough"}
        Cycle center. ``peak`` yields trough-to-trough cycles, ``trough``
        yields peak-to-peak cycles.
    burst_detection_method : {"cycles", "amp"}
        bycycle burst detector (``cycles`` = amplitude/period/monotonicity
        consistency, ``amp`` = dual amplitude threshold).
    burst_detection_kwargs : mapping of str to object, optional
        Thresholds forwarded unchanged to bycycle's ``threshold_kwargs``.
        Unknown keys or out-of-range values raise.

    Returns
    -------
    pandas.DataFrame
        Long cycle table, one row per cycle, shape ``(n_cycles, n_columns)``
        with ``n_columns = 9 + len(features)``. Columns in order: ``subject``,
        ``channel``, ``sample_start``, ``sample_mid``, ``sample_end``,
        ``time_start``, ``time_mid``, ``time_end``, ``is_burst``, then the
        selected features. Samples index the continuous Raw array; times are
        Raw-relative seconds. Numeric columns are float (``period`` is in
        samples), ``is_burst`` is nullable boolean, ``subject``/``channel``
        are strings. A recording without cycles yields this header-only table
        (``n_cycles = 0``), never fabricated values.
    """
    feature_names = _check_features(features)
    if not isinstance(raw, mne.io.BaseRaw):
        raise TypeError(f"bycycle_raw expects an mne.io.BaseRaw, got {type(raw).__name__}")
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError(f"subject must be a non-empty string, got {subject!r}")

    sfreq = float(raw.info["sfreq"])
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(f"raw sampling rate must be positive and finite, got {sfreq}")

    bounds = [float(bound) for bound in f_range]
    if len(bounds) != 2:
        raise ValueError(f"f_range must be a (fmin, fmax) pair, got {tuple(f_range)}")
    fmin, fmax = bounds
    if not 0 < fmin < fmax < sfreq / 2:
        raise ValueError(
            f"f_range must satisfy 0 < fmin < fmax < Nyquist ({sfreq / 2} Hz), got {tuple(f_range)}"
        )

    if center_extrema not in _CENTER_EXTREMA:
        raise ValueError(
            f"center_extrema must be one of {list(_CENTER_EXTREMA)}, got {center_extrema!r}"
        )
    if burst_detection_method not in _BURST_THRESHOLDS:
        raise ValueError(
            f"burst_detection_method must be one of {list(_BURST_THRESHOLDS)}, "
            f"got {burst_detection_method!r}"
        )

    thresholds = dict(burst_detection_kwargs or {})
    allowed = _BURST_THRESHOLDS[burst_detection_method]
    unknown = sorted(set(thresholds) - set(allowed))
    if unknown:
        raise ValueError(
            f"unsupported burst_detection_kwargs {unknown} for method "
            f"{burst_detection_method!r}; allowed keys are {list(allowed)}"
        )
    for key, value in thresholds.items():
        if key == "min_n_cycles":
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"min_n_cycles must be an integer >= 1, got {value!r}")
        elif not 0.0 <= float(value) <= 1.0:  # type: ignore[arg-type]
            raise ValueError(f"{key} must lie within [0, 1], got {value!r}")

    data = raw.get_data()
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError(f"raw must hold >= 1 sample in 2-D (n_channels, n_times), got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(
            "raw data contain non-finite values — interpolate or drop bad channels before "
            "computing bycycle features"
        )

    try:
        frames = compute_features_2d(
            data,
            sfreq,
            (fmin, fmax),
            n_jobs=1,
            axis=0,
            compute_features_kwargs={
                "center_extrema": center_extrema,
                "burst_method": burst_detection_method,
                "threshold_kwargs": thresholds,
            },
        )
    except (ValueError, IndexError) as exc:
        if not any(signature in str(exc) for signature in _NO_CYCLE_ERRORS):
            raise
        warnings.warn(
            f"bycycle detected no cycles in subject {subject!r}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return _empty_cycles(subject, feature_names)

    channel_names = [str(name) for name in raw.ch_names]
    if len(frames) != len(channel_names):
        raise RuntimeError(
            f"bycycle returned {len(frames)} feature frames for {len(channel_names)} channels"
        )
    cycles = pd.concat(dict(zip(channel_names, frames, strict=True)), names=["channel"])
    cycles = cycles.reset_index(level="channel")

    start_column, end_column = _BOUNDARY_COLUMNS[center_extrema]
    cycles["sample_start"] = cycles[start_column].to_numpy(dtype="float64")
    cycles["sample_end"] = cycles[end_column].to_numpy(dtype="float64")
    cycles["sample_mid"] = 0.5 * (cycles["sample_start"] + cycles["sample_end"])
    cycles["time_start"] = cycles["sample_start"] / sfreq
    cycles["time_mid"] = cycles["sample_mid"] / sfreq
    cycles["time_end"] = cycles["sample_end"] / sfreq
    cycles["subject"] = subject
    return _finalize_cycles(cycles, feature_names)


# --- Epoch-window condition assignment --------------------------------------


def _query_mask(epochs: mne.BaseEpochs, query: str, name: str) -> np.ndarray:
    """Evaluate one metadata query to a per-epoch boolean mask."""
    # len(epochs) is unknown for un-preloaded epochs; the retained event count
    # is what defines windows and what metadata is aligned to.
    n_epochs = len(epochs.events)
    metadata = epochs.metadata
    if metadata is None:
        raise ValueError(
            f"condition {name!r} needs epochs metadata, but the epochs carry none — "
            "did the pipeline's metadata step run?"
        )
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"condition {name!r} query must be a non-empty string, got {query!r}")
    try:
        mask = metadata.eval(query)
    except Exception as exc:  # pandas raises NameError/SyntaxError subclasses here
        raise ValueError(
            f"condition {name!r} query {query!r} failed on the epoch metadata: {exc}"
        ) from exc
    if isinstance(mask, bool) or not hasattr(mask, "to_numpy"):
        raise ValueError(
            f"condition {name!r} query {query!r} did not evaluate to one boolean per epoch"
        )
    values = mask.to_numpy(dtype=bool)
    if len(values) != n_epochs:
        raise ValueError(
            f"condition {name!r} query {query!r} produced {len(values)} values for "
            f"{n_epochs} retained epochs"
        )
    return values


def _interval_counts(
    midpoints: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    """Count inclusive windows ``start <= midpoint <= end`` per midpoint.

    Windows may overlap arbitrarily: every window with ``end < midpoint`` is
    also counted among ``start <= midpoint``, so the difference counts exactly
    the windows containing the midpoint (inclusive on both ends).
    """
    if starts.size == 0:
        return np.zeros(midpoints.shape, dtype="int64")
    counts = np.searchsorted(np.sort(starts), midpoints, side="right") - np.searchsorted(
        np.sort(ends), midpoints, side="left"
    )
    return counts.astype("int64")


def assign_cycle_conditions(
    cycles: pd.DataFrame,
    raw: mne.io.BaseRaw,
    epochs: mne.BaseEpochs,
    condition_queries: Mapping[str, str],
    *,
    timelock: str,
) -> pd.DataFrame:
    """Assign each cycle's midpoint to the active timelock's epoch windows.

    Only ``events``, ``times``, and ``metadata`` of ``epochs`` are read — epoch
    voltage never enters this function.

    Parameters
    ----------
    cycles : pandas.DataFrame
        Long cycle table from :func:`bycycle_raw` (at least ``subject``,
        ``channel``, ``time_mid``). Row order is preserved.
    raw : mne.io.BaseRaw
        The recording the cycles were computed on; supplies ``first_samp`` and
        the sampling rate.
    epochs : mne.BaseEpochs
        Retained epochs of the same recording. ``epochs.events`` defines the
        windows (dropped trials are absent and therefore create none).
    condition_queries : mapping of str to str
        Condition name → ``DataFrame.eval`` query on ``epochs.metadata``.
        Names must be unique, non-empty, free of ``|``, and not the reserved
        ``all_trials`` (the recording-level output already covers all cycles).
        An empty mapping is valid: cycles still get a window status but no
        label.
    timelock : str
        Timelock label stamped onto every row.

    Returns
    -------
    pandas.DataFrame
        ``cycles`` with six appended columns (input columns unchanged):
        ``condition`` (nullable string, set only for a single matching label),
        ``assignment_status`` (``assigned`` / ``outside_epochs`` /
        ``no_condition`` / ``conflicting``), ``n_matching_epochs`` (matching
        windows across all configured conditions containing the midpoint),
        ``n_matching_conditions``, ``matching_conditions``
        (``|``-joined labels, configured order) and ``timelock``.
    """
    for column in ("subject", "channel", "time_mid"):
        if column not in cycles.columns:
            raise ValueError(
                f"cycles table lacks the {column!r} column — pass the bycycle_raw output"
            )
    if not isinstance(raw, mne.io.BaseRaw):
        raise TypeError(
            f"assign_cycle_conditions expects an mne.io.BaseRaw, got {type(raw).__name__}"
        )
    if not isinstance(epochs, mne.BaseEpochs):
        raise TypeError(
            f"assign_cycle_conditions expects mne BaseEpochs, got {type(epochs).__name__}"
        )
    if not isinstance(timelock, str) or not timelock.strip():
        raise ValueError(f"timelock must be a non-empty string, got {timelock!r}")

    raw_sfreq = float(raw.info["sfreq"])
    epochs_sfreq = float(epochs.info["sfreq"])
    if not np.isclose(raw_sfreq, epochs_sfreq):
        raise ValueError(
            f"Raw sampling rate ({raw_sfreq} Hz) and Epochs sampling rate "
            f"({epochs_sfreq} Hz) differ — cycles and epochs must come from the same recording"
        )

    queries = dict(condition_queries)
    for name in queries:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"condition names must be non-empty strings, got {name!r}")
        if name == _RESERVED_CONDITION:
            raise ValueError(
                f"condition name {_RESERVED_CONDITION!r} is reserved — the recording-level "
                "output already covers all cycles"
            )
        if _CONDITION_SEPARATOR in name:
            raise ValueError(
                f"condition name {name!r} must not contain {_CONDITION_SEPARATOR!r} "
                "(used to join audit labels)"
            )

    unknown_channels = sorted(set(cycles["channel"].astype(str)) - set(raw.ch_names))
    if unknown_channels:
        raise ValueError(
            f"cycles reference channels {unknown_channels} absent from the Raw — "
            "the cycle table and Raw come from different recordings"
        )

    masks = [_query_mask(epochs, query, name) for name, query in queries.items()]

    # Absolute (Raw-relative) inclusive window of every *retained* epoch.
    event_samples = np.asarray(epochs.events[:, 0], dtype="float64")
    offset = float(raw.first_samp) / raw_sfreq
    starts = event_samples / raw_sfreq - offset + float(epochs.times[0])
    ends = event_samples / raw_sfreq - offset + float(epochs.times[-1])

    midpoints = cycles["time_mid"].to_numpy(dtype="float64")
    labels = list(queries)
    overall = _interval_counts(midpoints, starts, ends)
    per_condition = (
        np.vstack([_interval_counts(midpoints, starts[mask], ends[mask]) for mask in masks])
        if masks
        else np.zeros((0, midpoints.size), dtype="int64")
    )

    hit = per_condition > 0
    n_matching_conditions = hit.sum(axis=0).astype("int64")
    matched = np.full(midpoints.shape, "", dtype=object)
    for position, label in enumerate(labels):
        matched = np.where(
            hit[position],
            np.where(matched == "", label, matched + _CONDITION_SEPARATOR + label),
            matched,
        )
    single_label = (
        np.asarray(labels, dtype=object)[hit.argmax(axis=0)]
        if labels
        else np.full(midpoints.shape, "", dtype=object)
    )
    condition = np.where(n_matching_conditions == 1, single_label, pd.NA)
    status = np.where(
        overall == 0,
        "outside_epochs",
        np.where(
            n_matching_conditions == 0,
            "no_condition",
            np.where(n_matching_conditions == 1, "assigned", "conflicting"),
        ),
    )

    return cycles.assign(
        condition=pd.Series(condition, index=cycles.index, dtype="string"),
        assignment_status=pd.Series(status, index=cycles.index, dtype="string"),
        n_matching_epochs=pd.Series(
            per_condition.sum(axis=0), index=cycles.index, dtype="int64"
        ),
        n_matching_conditions=pd.Series(n_matching_conditions, index=cycles.index, dtype="int64"),
        matching_conditions=pd.Series(matched, index=cycles.index, dtype="string"),
        timelock=timelock,
    )


# --- Subject summaries ------------------------------------------------------


def _iqr(values: pd.Series) -> float:
    """Interquartile range ``q75 - q25`` (NaN for an empty/all-NaN series)."""
    return float(values.quantile(0.75) - values.quantile(0.25))


def _summary_columns(features: Sequence[str]) -> list[str]:
    columns = ["n_cycles", "burst_rate", "n_burst_valid"]
    for feature in features:
        columns += [f"{feature}_median", f"{feature}_iqr", f"{feature}_n_valid"]
    return columns


def _empty_summary(features: Sequence[str], keys: Sequence[str]) -> pd.DataFrame:
    frame = pd.DataFrame(columns=[*keys, *_summary_columns(features)])  # type: ignore[arg-type]
    for column in keys:
        frame[column] = pd.Series(dtype="object")
    frame[[*_summary_columns(features)]] = frame[[*_summary_columns(features)]].astype("float64")
    return frame


def summarize_cycles(
    cycles: pd.DataFrame,
    *,
    channels: Sequence[str],
    features: Sequence[str],
    scope: str,
    conditions: Sequence[str] = (),
) -> pd.DataFrame:
    """Summarize the cycle table per subject recording or per condition.

    Parameters
    ----------
    cycles : pandas.DataFrame
        Long cycle table, typically the :func:`assign_cycle_conditions` output.
        Must carry ``subject``, ``channel``, ``is_burst`` and every feature.
        For ``scope="condition"`` it must also carry ``condition``; rows whose
        ``assignment_status`` is not ``assigned`` are excluded from the
        condition summary (they stay in the recording summary).
    channels : sequence of str
        Full channel set of the Raw; the output is reindexed over it so silent
        channels keep explicit zero-count rows even for a zero-cycle table.
    features : sequence of str
        Feature columns to summarize (median / IQR / valid count each).
    scope : {"recording", "condition"}
        ``recording`` groups by ``(subject, channel)`` over **all** cycles;
        ``condition`` groups by ``(subject, channel, condition)`` over assigned
        cycles only.
    conditions : sequence of str, optional
        Configured condition labels for the condition scope; the output is
        reindexed over every channel × condition. Empty yields a header-only
        table.

    Returns
    -------
    pandas.DataFrame
        Shape ``(n_subject_channels [× n_conditions], 3 + 3 * len(features))``
        beyond the group keys. Columns: group keys, ``n_cycles``,
        ``burst_rate`` (``mean(is_burst)`` over valid flags), ``n_burst_valid``,
        then ``<feature>_median``, ``<feature>_iqr`` (``q75 - q25``),
        ``<feature>_n_valid`` per feature. Only finite feature values enter the
        statistics; medians/IQR/burst rate are NaN where no value is valid.
        Channels (and conditions) without cycles get explicit zero-count rows;
        a cycle table with no rows at all sums to a header-only table (no
        subject is known, so none is invented).
    """
    if scope not in {"recording", "condition"}:
        raise ValueError(f"scope must be 'recording' or 'condition', got {scope!r}")
    feature_names = tuple(str(feature) for feature in features)
    channel_names = tuple(str(channel) for channel in channels)
    if not channel_names:
        raise ValueError("channels must list at least one channel")
    keys = ["subject", "channel"] if scope == "recording" else ["subject", "channel", "condition"]

    required = [*keys, "is_burst", *feature_names]
    missing = [column for column in required if column not in cycles.columns]
    if missing:
        raise ValueError(
            f"cycle table lacks column(s) {missing} for a {scope!r} summary — "
            "select the features that were computed"
        )

    frame = cycles.copy()
    frame[list(feature_names)] = frame[list(feature_names)].astype("float64")
    frame[list(feature_names)] = frame[list(feature_names)].where(
        np.isfinite(frame[list(feature_names)].to_numpy(dtype="float64"))
    )
    frame["is_burst"] = frame["is_burst"].astype("boolean")

    if scope == "condition":
        if "assignment_status" in frame.columns:
            frame = frame[frame["assignment_status"] == "assigned"]
        frame = frame[frame["condition"].notna()]

    subjects = pd.Index(sorted(frame["subject"].astype(str).unique()), name="subject")
    levels = [subjects, pd.Index(channel_names, name="channel")]
    if scope == "condition":
        levels.append(pd.Index([str(name) for name in conditions], name="condition"))
    full_index = pd.MultiIndex.from_product(levels)

    if len(frame) == 0:
        out = _empty_summary(feature_names, keys).set_index(keys).reindex(full_index)
        return _fill_summary_counts(out, feature_names).reset_index()

    named: dict[str, pd.NamedAgg] = {
        "n_cycles": pd.NamedAgg(column="is_burst", aggfunc="size"),
        "burst_rate": pd.NamedAgg(column="is_burst", aggfunc="mean"),
        "n_burst_valid": pd.NamedAgg(column="is_burst", aggfunc="count"),
    }
    for feature in feature_names:
        named[f"{feature}_median"] = pd.NamedAgg(column=feature, aggfunc="median")
        named[f"{feature}_iqr"] = pd.NamedAgg(column=feature, aggfunc=_iqr)
        named[f"{feature}_n_valid"] = pd.NamedAgg(column=feature, aggfunc="count")

    grouped = frame.groupby(keys, dropna=False, sort=True, observed=True)
    out = grouped.agg(**named).reindex(columns=_summary_columns(feature_names))
    out = out.reindex(full_index)
    return _fill_summary_counts(out, feature_names).reset_index()


def _fill_summary_counts(out: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Cast summary columns and fill count columns with 0 for absent groups."""
    count_columns = [
        "n_cycles",
        "n_burst_valid",
        *(f"{feature}_n_valid" for feature in features),
    ]
    out[count_columns] = out[count_columns].fillna(0).astype("int64")
    other = [column for column in out.columns if column not in count_columns]
    out[other] = out[other].astype("float64")
    return out


def group_cycle_summaries(
    subject_summaries: pd.DataFrame,
    *,
    features: Sequence[str],
    scope: str,
) -> pd.DataFrame:
    """Aggregate subject summaries into cohort summaries with equal weights.

    Every subject contributes one value per metric: cohort medians/IQRs/burst
    rates are plain means over the subjects that have a defined value, never
    cycle-count weighted. Zero-cycle subjects stay in ``n_subjects``.

    Parameters
    ----------
    subject_summaries : pandas.DataFrame
        One or more :func:`summarize_cycles` outputs (``scope`` matches).
    features : sequence of str
        Feature names whose ``<feature>_median`` / ``<feature>_iqr`` columns
        are averaged.
    scope : {"recording", "condition"}
        ``recording`` groups by ``channel``; ``condition`` by
        ``(channel, condition)``.

    Returns
    -------
    pandas.DataFrame
        Columns: group keys, ``n_subjects``, then per metric the equal-weight
        mean and ``<metric>_n_subjects_valid``, then the informational
        ``n_cycles_total`` and ``n_cycles_per_subject_mean``.
    """
    if scope not in {"recording", "condition"}:
        raise ValueError(f"scope must be 'recording' or 'condition', got {scope!r}")
    feature_names = tuple(str(feature) for feature in features)
    keys = ["channel"] if scope == "recording" else ["channel", "condition"]
    metrics = ["burst_rate"]
    for feature in feature_names:
        metrics += [f"{feature}_median", f"{feature}_iqr"]

    required = [*keys, "n_cycles", *metrics]
    missing = [column for column in required if column not in subject_summaries.columns]
    if missing:
        raise ValueError(
            f"subject summaries lack column(s) {missing} for a {scope!r} cohort summary — "
            "check scope and feature selection"
        )

    frame = subject_summaries.copy()
    frame["n_cycles"] = frame["n_cycles"].astype("int64")
    frame[metrics] = frame[metrics].astype("float64")

    columns = [*keys, "n_subjects"]
    named: dict[str, pd.NamedAgg] = {
        "n_subjects": pd.NamedAgg(column="n_cycles", aggfunc="size"),
    }
    for metric in metrics:
        named[metric] = pd.NamedAgg(column=metric, aggfunc="mean")
        named[f"{metric}_n_subjects_valid"] = pd.NamedAgg(column=metric, aggfunc="count")
        columns += [metric, f"{metric}_n_subjects_valid"]
    named["n_cycles_total"] = pd.NamedAgg(column="n_cycles", aggfunc="sum")
    named["n_cycles_per_subject_mean"] = pd.NamedAgg(column="n_cycles", aggfunc="mean")
    columns += ["n_cycles_total", "n_cycles_per_subject_mean"]

    if len(frame) == 0:
        empty = pd.DataFrame(columns=columns)
        for column in keys:
            empty[column] = pd.Series(dtype="object")
        return empty

    out = (
        frame.groupby(keys, sort=True, observed=True)
        .agg(**named)
        .reindex(columns=columns[len(keys) :])
    )
    count_like = [
        "n_subjects",
        *(f"{metric}_n_subjects_valid" for metric in metrics),
        "n_cycles_total",
    ]
    out[count_like] = out[count_like].fillna(0).astype("int64")
    return out.reset_index()


def cycle_assignment_counts(
    cycles: pd.DataFrame, *, channels: Sequence[str]
) -> pd.DataFrame:
    """Count cycles per subject × channel × assignment status.

    Parameters
    ----------
    cycles : pandas.DataFrame
        The :func:`assign_cycle_conditions` output (needs ``subject``,
        ``channel``, ``assignment_status``).
    channels : sequence of str
        Full channel set, so silent channels keep explicit zero rows.

    Returns
    -------
    pandas.DataFrame
        Complete ``(n_subjects × n_channels × 4)`` grid, columns ``subject``,
        ``channel``, ``assignment_status``, ``n_cycles`` (absent combinations
        filled with 0). Header-only for a zero-cycle table.
    """
    for column in ("subject", "channel", "assignment_status"):
        if column not in cycles.columns:
            raise ValueError(
                f"cycles table lacks the {column!r} column — pass the "
                "assign_cycle_conditions output"
            )
    channel_names = tuple(str(channel) for channel in channels)
    if not channel_names:
        raise ValueError("channels must list at least one channel")
    unknown = sorted(set(cycles["assignment_status"].astype(str)) - set(ASSIGNMENT_STATUSES))
    if unknown:
        raise ValueError(
            f"unknown assignment status(es) {unknown}; expected a subset of "
            f"{list(ASSIGNMENT_STATUSES)}"
        )

    columns = ["subject", "channel", "assignment_status", "n_cycles"]
    subjects = pd.Index(sorted(cycles["subject"].astype(str).unique()), name="subject")
    if len(cycles) == 0 or len(subjects) == 0:
        empty = pd.DataFrame(columns=columns)
        empty["subject"] = pd.Series(dtype="object")
        empty["channel"] = pd.Series(dtype="object")
        empty["assignment_status"] = pd.Series(dtype="object")
        empty["n_cycles"] = pd.Series(dtype="int64")
        return empty

    full_index = pd.MultiIndex.from_product(
        [
            subjects,
            pd.Index(channel_names, name="channel"),
            pd.Index(ASSIGNMENT_STATUSES, name="assignment_status"),
        ]
    )
    counts = (
        cycles.groupby(["subject", "channel", "assignment_status"], sort=True, observed=True)
        .size()
        .rename("n_cycles")
    )
    return (
        counts.reindex(full_index, fill_value=0).astype("int64").reset_index()
    )
