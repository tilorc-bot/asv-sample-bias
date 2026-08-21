"""Positional (warm-up) bias in asv benchmark samples.

Background
----------
`asv` (airspeed velocity) runs every benchmark in ``rounds`` *separate
processes*.  Within one round it collects up to ``cap_per_round`` raw timing
samples.  The ``samples`` list stored in a result blob is the plain
concatenation of the per-round lists, **with no round boundary marker** and no
other per-round information anywhere in the file.

The question this module answers: is the *n*-th sample within a round
systematically slower than its neighbours (cold caches, CPU frequency ramp,
page faults)?

The metric, for a 1-based position ``n``: for every round-block,

    ratio = block[n - 1] / median(block with element n - 1 removed)

Ratios are pooled per benchmark into an observation count, a median ratio, the
share of observations that are slower than their neighbours, and a median bias
percentage.

Recovering the round boundary
-----------------------------
The boundary is not in the file, so it has to be reconstructed from the asv
configuration.  For asv 0.6.6 / asv_runner 0.3.1 with ``repeat == 0`` (the
default) and ``rounds > 1``::

    n_rounds      = processes = 2            (asv defaults)
    max_repeat    = 10                       (asv_runner, repeat == 0)
    cap_per_round = max_repeat // n_rounds    -> 5

A round can end early because it ran out of its wall-clock budget
(``sample_time`` budget / ``n_rounds``), so short lists exist -- and short
lists are therefore the *slow* benchmarks, not corrupt ones.

That gives the split rule implemented in :func:`split_rounds`:

* ``n_total == n_rounds * cap_per_round``  -> deterministic equal split.
* ``n_total`` divisible by ``n_rounds``    -> equal split (a shortened but
  symmetric run).
* ``n_total`` **not** divisible           -> the split is genuinely *not*
  recoverable from the file.  Excluded by default; :class:`OddStrategy.SSE`
  opts in to resolving the boundary per case by minimising the within-block
  sum of squared errors, and records that the boundary was inferred.
* ``n_total < n_rounds * MIN_BLOCK_LEN``   -> cannot form blocks large enough
  to have a "median of the others"; excluded.

Block 0 is the first-executed round, block ``n_rounds - 1`` the final one.

Nothing here hardcodes 10 or 5: everything derives from :class:`RoundConfig`,
so a different ``rounds``, an explicit ``repeat``, or ``--quick`` (which forces
``rounds = 1`` and lifts the cap to ``max_repeat``) keeps working.  Data that
contradicts the configured model is *excluded and loudly reported*, never
silently mis-split.

Honesty about exclusions
------------------------
Every row and every parameter-combination case lands in exactly one bucket, and
every bucket is counted and surfaced by :func:`diagnostics_report`.  Silent
dropping was the original analysis's sin; if a future asv config change makes
the data stop matching the model, the report says so instead of quietly
producing a smaller number.

Usage
-----
::

    import nth_sample_bias as nsb

    dataset = nsb.load_dataset()            # network + on-disk cache
    nsb.nth_sample_bias(1, dataset)         # per-benchmark table for position 1
    nsb.position_sweep(dataset)             # all positions 1..cap_per_round
    print(nsb.format_report(dataset))       # diagnostics

Or from the command line::

    python nth_sample_bias.py
"""

from __future__ import annotations

import json
import math
import numbers
import os
import re
import statistics
import warnings
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence
from urllib.parse import unquote, urljoin

import pandas as pd

__all__ = [
    "DEFAULT_BASE_URL",
    "ASV_MAX_REPEAT",
    "ASV_DEFAULT_ROUNDS",
    "MIN_BLOCK_LEN",
    "TIMING_PREFIXES",
    "RoundConfig",
    "DEFAULT_CONFIG",
    "OddStrategy",
    "RowStatus",
    "CaseStatus",
    "SplitError",
    "RoundSplit",
    "SampleCase",
    "Diagnostics",
    "Dataset",
    "split_rounds",
    "median_of_others",
    "position_ratio",
    "build_dataset",
    "load_dataset",
    "observation_frame",
    "nth_sample_bias",
    "position_sweep",
    "diagnostics_report",
    "format_report",
    "benchmark_kind",
    "is_timing_benchmark",
    "iter_rows",
    "list_result_urls",
    "fetch_blobs",
    "load_cached_blobs",
    "parse_blob_text",
    "default_cache_dir",
    "CACHE_ENV_VAR",
    "MACHINE_FILE",
]


# --------------------------------------------------------------------------
# Configuration constants
# --------------------------------------------------------------------------

#: Directory listing of asv result blobs for the Raspberry Pi 3B machine.
DEFAULT_BASE_URL = "https://tilorc.com/sympy_benchmarks/results/tilos_pi3B/"

#: Hardware metadata, not a result blob -- always excluded.
MACHINE_FILE = "machine.json"

#: Environment variable that overrides the on-disk blob cache location.
CACHE_ENV_VAR = "NTH_SAMPLE_BIAS_CACHE"

#: asv_runner's ``max_repeat`` when the benchmark leaves ``repeat == 0``.
ASV_MAX_REPEAT = 10

#: asv's ``rounds`` default, which itself defaults to ``processes`` (= 2).
ASV_DEFAULT_ROUNDS = 2

#: A block needs at least this many samples for "median of the others" to exist.
MIN_BLOCK_LEN = 2

#: asv name prefixes that denote a wall-clock timing benchmark.  Everything
#: else (``peakmem_``, ``mem_``, ``track_``) measures something that is not a
#: duration and must never enter a timing-bias statistic.
TIMING_PREFIXES = ("time_", "timeraw_")


def benchmark_kind(name: str) -> str:
    """Return the asv measurement kind of ``name``.

    The kind is the prefix of the final dotted component, e.g.
    ``"large_exprs.TimeLargeExpressionOperations.peakmem_subs"`` -> ``"peakmem"``.
    Unrecognised names yield ``"unknown"``.
    """
    leaf = name.rsplit(".", 1)[-1]
    for prefix in ("timeraw_", "time_", "peakmem_", "mem_", "track_"):
        if leaf.startswith(prefix):
            return prefix.rstrip("_")
    return "unknown"


def is_timing_benchmark(name: str) -> bool:
    """True if ``name`` is an asv wall-clock timing benchmark."""
    leaf = name.rsplit(".", 1)[-1]
    return leaf.startswith(TIMING_PREFIXES)


@dataclass(frozen=True)
class RoundConfig:
    """The asv round structure the analysis assumes.

    Parameters
    ----------
    n_rounds:
        Number of separate processes asv used per benchmark (asv's ``rounds``,
        defaulting to ``processes``).
    max_repeat:
        asv_runner's ceiling on the *total* number of samples across all
        rounds when the benchmark leaves ``repeat == 0``.
    """

    n_rounds: int = ASV_DEFAULT_ROUNDS
    max_repeat: int = ASV_MAX_REPEAT

    def __post_init__(self) -> None:
        if self.n_rounds < 1:
            raise ValueError(f"n_rounds must be >= 1, got {self.n_rounds}")
        if self.max_repeat < 1:
            raise ValueError(f"max_repeat must be >= 1, got {self.max_repeat}")
        if self.cap_per_round < MIN_BLOCK_LEN:
            raise ValueError(
                f"cap_per_round={self.cap_per_round} < MIN_BLOCK_LEN={MIN_BLOCK_LEN}: "
                f"no ratio is computable with n_rounds={self.n_rounds} and "
                f"max_repeat={self.max_repeat}"
            )

    @property
    def cap_per_round(self) -> int:
        """Maximum samples collected in one round.

        With more than one round asv divides its repeat budget between them;
        with a single round (``--quick``) the whole budget is available.
        """
        if self.n_rounds > 1:
            return self.max_repeat // self.n_rounds
        return self.max_repeat

    @property
    def max_total_samples(self) -> int:
        """Largest merged-sample-list length the configuration can produce."""
        return self.n_rounds * self.cap_per_round

    @property
    def min_total_samples(self) -> int:
        """Smallest merged length that can still be split into usable blocks."""
        return self.n_rounds * MIN_BLOCK_LEN

    @property
    def positions(self) -> tuple[int, ...]:
        """The 1-based within-round positions this configuration can hold."""
        return tuple(range(1, self.cap_per_round + 1))


#: The configuration that matches the observed sympy_benchmarks Pi 3B data.
DEFAULT_CONFIG = RoundConfig()


class OddStrategy(str, Enum):
    """What to do when the merged length is not divisible by ``n_rounds``.

    ``EXCLUDE``
        Default.  The boundary is not recoverable from the file, so the case is
        dropped and counted under :attr:`CaseStatus.INDIVISIBLE_LENGTH`.
    ``SSE``
        Opt in to inferring the boundary: pick the cut that minimises the total
        within-block sum of squared errors.  Only defined for two rounds; the
        inferred split is flagged on the resulting :class:`SampleCase`.
    """

    EXCLUDE = "exclude"
    SSE = "sse"


class RowStatus(str, Enum):
    """Disposition of one ``results[<benchmark>]`` row in one blob."""

    HAS_SAMPLES = "has_samples"
    NOT_A_TIMING_BENCHMARK = "not_a_timing_benchmark"
    SKIPPED = "skipped"
    FAILED = "failed"
    SAMPLES_NOT_RECORDED = "samples_not_recorded"
    MALFORMED_ROW = "malformed_row"


class CaseStatus(str, Enum):
    """Disposition of one parameter-combination case within a sampled row."""

    INCLUDED = "included"
    FAILED_CASE = "failed_case"
    NOT_A_LIST = "not_a_list"
    EMPTY = "empty"
    NON_FINITE_SAMPLE = "non_finite_sample"
    REPEAT_MISMATCH = "repeat_mismatch"
    OVERSIZED = "oversized"
    TOO_FEW_SAMPLES = "too_few_samples"
    INDIVISIBLE_LENGTH = "indivisible_length"
    INDIVISIBLE_UNSUPPORTED = "indivisible_unsupported"


class SplitError(Exception):
    """Raised by :func:`split_rounds` when a list cannot be split.

    Carries the :class:`CaseStatus` that explains why, so the caller can put
    the case in the right diagnostics bucket.
    """

    def __init__(self, status: CaseStatus, message: str):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# Round splitting
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundSplit:
    """A merged sample list cut back into its per-round blocks."""

    blocks: tuple[tuple[float, ...], ...]
    #: Cut indices into the merged list, e.g. ``(5,)`` for a 5+5 split.
    boundaries: tuple[int, ...]
    #: True when the boundary was *inferred* (SSE) rather than derived
    #: arithmetically from the round configuration.
    inferred: bool = False

    @property
    def block_lengths(self) -> tuple[int, ...]:
        return tuple(len(b) for b in self.blocks)


def _sum_squared_error(values: Sequence[float]) -> float:
    """Within-block sum of squared deviations from the block mean."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values)


def _equal_split(samples: Sequence[float], n_rounds: int) -> tuple[tuple[int, ...], tuple[tuple[float, ...], ...]]:
    size = len(samples) // n_rounds
    boundaries = tuple(i * size for i in range(1, n_rounds))
    blocks = tuple(tuple(samples[i * size:(i + 1) * size]) for i in range(n_rounds))
    return boundaries, blocks


def split_rounds(
    samples: Sequence[float],
    config: RoundConfig = DEFAULT_CONFIG,
    odd_strategy: OddStrategy = OddStrategy.EXCLUDE,
) -> RoundSplit:
    """Split a merged asv sample list back into per-round blocks.

    Raises
    ------
    SplitError
        If the list is too short, oversized for the configuration, or of a
        length whose boundary cannot be recovered under ``odd_strategy``.
        The exception's ``status`` says which.
    """
    n_total = len(samples)

    if n_total > config.max_total_samples:
        raise SplitError(
            CaseStatus.OVERSIZED,
            f"{n_total} samples exceeds the configured maximum of "
            f"{config.max_total_samples} (n_rounds={config.n_rounds}, "
            f"cap_per_round={config.cap_per_round}); the asv configuration "
            f"that produced this data does not match RoundConfig",
        )

    if n_total < config.min_total_samples:
        raise SplitError(
            CaseStatus.TOO_FEW_SAMPLES,
            f"{n_total} samples cannot form {config.n_rounds} blocks of at "
            f"least {MIN_BLOCK_LEN}",
        )

    if n_total % config.n_rounds == 0:
        boundaries, blocks = _equal_split(samples, config.n_rounds)
        return RoundSplit(blocks=blocks, boundaries=boundaries, inferred=False)

    # Not divisible: the boundary is genuinely absent from the file.
    if odd_strategy is OddStrategy.EXCLUDE:
        raise SplitError(
            CaseStatus.INDIVISIBLE_LENGTH,
            f"{n_total} samples is not divisible by n_rounds="
            f"{config.n_rounds}; the round boundary is not recoverable",
        )

    if config.n_rounds != 2:
        raise SplitError(
            CaseStatus.INDIVISIBLE_UNSUPPORTED,
            f"OddStrategy.SSE resolves a single boundary and so only supports "
            f"n_rounds=2, not {config.n_rounds}",
        )

    # Two rounds, odd total: the cut is either just below or just above the
    # midpoint.  Choose whichever gives the tighter blocks.  Ties keep the
    # smaller first block, which is what the real data shows (L=9 is 4+5, i.e.
    # the *smaller* block first -- the opposite of numpy.array_split).
    half = n_total // 2
    candidates = [k for k in (half, half + 1)
                  if k >= MIN_BLOCK_LEN and n_total - k >= MIN_BLOCK_LEN]
    if not candidates:
        raise SplitError(
            CaseStatus.TOO_FEW_SAMPLES,
            f"{n_total} samples admits no 2-way split with blocks of at least "
            f"{MIN_BLOCK_LEN}",
        )
    best_k = min(
        candidates,
        key=lambda k: (_sum_squared_error(samples[:k]) + _sum_squared_error(samples[k:]), k),
    )
    blocks = (tuple(samples[:best_k]), tuple(samples[best_k:]))
    return RoundSplit(blocks=blocks, boundaries=(best_k,), inferred=True)


# --------------------------------------------------------------------------
# The metric
# --------------------------------------------------------------------------


def median_of_others(block: Sequence[float], index: int) -> float:
    """Median of ``block`` with element ``index`` (0-based) removed.

    Uses :func:`statistics.median`, so an even number of remaining elements
    gives the mean of the middle two.
    """
    if not 0 <= index < len(block):
        raise IndexError(f"index {index} out of range for block of length {len(block)}")
    others = [v for i, v in enumerate(block) if i != index]
    if not others:
        raise ValueError("block must have at least 2 elements to have 'others'")
    return statistics.median(others)


def position_ratio(block: Sequence[float], n: int) -> float | None:
    """Ratio of the ``n``-th (1-based) sample to the median of its neighbours.

    Returns ``None`` when the block is shorter than ``n``, has fewer than
    :data:`MIN_BLOCK_LEN` samples, or when the reference median is not a
    usable positive finite number.
    """
    if n < 1:
        raise ValueError(f"n must be 1-based and >= 1, got {n}")
    if len(block) < MIN_BLOCK_LEN or n > len(block):
        return None
    reference = median_of_others(block, n - 1)
    value = block[n - 1]
    if not math.isfinite(reference) or reference <= 0 or not math.isfinite(value):
        return None
    return value / reference


# --------------------------------------------------------------------------
# Blob parsing
# --------------------------------------------------------------------------


def parse_blob_text(text: str) -> dict:
    """Parse an asv result blob.

    asv writes bare ``NaN`` tokens (its marker for a *skipped* benchmark; a
    *failed* one is ``null``).  ``NaN`` is not part of RFC 8259 -- a strict
    parser such as JavaScript's ``JSON.parse`` rejects it -- but Python's
    :mod:`json` accepts it by default, so no preprocessing is needed here.
    Note the capitalisation: it is ``NaN``, not ``nan``, and Python's parser
    matches that token case-sensitively.
    """
    return json.loads(text)


def _is_number(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _is_nan(value: object) -> bool:
    return _is_number(value) and math.isnan(float(value))


def _at(column: object, index: int) -> object:
    """Positional lookup into a per-parameter column, tolerating short/absent columns."""
    if isinstance(column, list) and index < len(column):
        return column[index]
    return None


def iter_rows(blobs: Iterable[Mapping]) -> Iterator[tuple[str, str, dict, int]]:
    """Yield ``(commit_hash, benchmark_name, row_mapping, raw_row_length)``.

    Column positions are read from *each blob's own* ``result_columns``, never
    hardcoded.  asv's serialiser strips trailing ``None`` values from a row
    (``while row and row[-1] is None: row.pop()``) and collapses an all-``None``
    row to ``None``, so a short row means "those columns were None", not
    corrupt data -- hence ``dict(zip(...))`` plus ``.get()``.
    """
    for blob in blobs:
        columns = blob.get("result_columns")
        if not columns:
            raise ValueError("blob has no 'result_columns'")
        commit = blob.get("commit_hash", "")
        for name, row in (blob.get("results") or {}).items():
            if row is None:
                yield commit, name, {}, 0
            elif isinstance(row, list):
                yield commit, name, dict(zip(columns, row)), len(row)
            else:
                yield commit, name, {}, -1


# --------------------------------------------------------------------------
# Dataset assembly
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleCase:
    """One parameter combination of one benchmark at one commit, split into rounds."""

    benchmark: str
    commit: str
    param_index: int
    samples: tuple[float, ...]
    split: RoundSplit

    @property
    def n_total(self) -> int:
        return len(self.samples)

    @property
    def blocks(self) -> tuple[tuple[float, ...], ...]:
        return self.split.blocks

    @property
    def inferred_boundary(self) -> bool:
        return self.split.inferred


@dataclass
class Diagnostics:
    """Counts for every row and every case, including all exclusions."""

    n_blobs: int = 0
    n_rows: int = 0
    n_cases: int = 0
    row_status: Counter = field(default_factory=Counter)
    row_length: Counter = field(default_factory=Counter)
    case_status: Counter = field(default_factory=Counter)
    #: Merged-list length -> count, over every case that carried a list.
    sample_length: Counter = field(default_factory=Counter)
    #: Merged-list length -> count, over included cases only.
    included_sample_length: Counter = field(default_factory=Counter)
    benchmarks_seen: set = field(default_factory=set)
    benchmarks_included: set = field(default_factory=set)
    commits_seen: set = field(default_factory=set)
    commits_with_samples: set = field(default_factory=set)
    #: Deduplicated messages for conditions that contradict the round model.
    anomalies: Counter = field(default_factory=Counter)

    def check_consistency(self) -> None:
        """Assert that every row and case landed in exactly one bucket."""
        row_total = sum(self.row_status.values())
        if row_total != self.n_rows:
            raise AssertionError(
                f"row buckets sum to {row_total} but {self.n_rows} rows were seen"
            )
        case_total = sum(self.case_status.values())
        if case_total != self.n_cases:
            raise AssertionError(
                f"case buckets sum to {case_total} but {self.n_cases} cases were seen"
            )
        length_total = sum(self.sample_length.values())
        listed = self.n_cases - self.case_status.get(CaseStatus.FAILED_CASE, 0) \
            - self.case_status.get(CaseStatus.NOT_A_LIST, 0)
        if length_total != listed:
            raise AssertionError(
                f"length histogram sums to {length_total} but {listed} cases carried a list"
            )

    @property
    def n_included(self) -> int:
        return self.case_status.get(CaseStatus.INCLUDED, 0)


@dataclass
class Dataset:
    """Parsed, split, analysis-ready sample cases plus their diagnostics."""

    cases: list[SampleCase]
    diagnostics: Diagnostics
    config: RoundConfig = DEFAULT_CONFIG
    odd_strategy: OddStrategy = OddStrategy.EXCLUDE

    def __len__(self) -> int:
        return len(self.cases)

    def filter_cases(self, predicate) -> "Dataset":
        """A new Dataset holding only the cases satisfying ``predicate``.

        Diagnostics are carried over unchanged: they describe the *source*
        data, and a subset is a view of the analysis, not of the input.
        """
        return Dataset(
            cases=[c for c in self.cases if predicate(c)],
            diagnostics=self.diagnostics,
            config=self.config,
            odd_strategy=self.odd_strategy,
        )

    def full_length_only(self) -> "Dataset":
        """Only cases whose merged list is the full ``n_rounds * cap_per_round``.

        This is the subset the original one-liner analysis silently restricted
        itself to, kept so the generalised numbers can be compared against it.
        """
        return self.filter_cases(lambda c: c.n_total == self.config.max_total_samples)


def _warn_anomaly(diagnostics: Diagnostics, message: str) -> None:
    first_time = message not in diagnostics.anomalies
    diagnostics.anomalies[message] += 1
    if first_time:
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _classify_row(row: Mapping, name: str, has_samples_column: bool) -> RowStatus:
    """Row-level disposition, checked in a fixed order so buckets are exclusive."""
    if not is_timing_benchmark(name):
        return RowStatus.NOT_A_TIMING_BENCHMARK
    if has_samples_column:
        return RowStatus.HAS_SAMPLES

    result = row.get("result")
    if result is None:
        # An all-None row is serialised as None, and a failed benchmark stores
        # null results.  Either way there is nothing measured here.
        return RowStatus.FAILED
    values = result if isinstance(result, list) else [result]
    if values and all(_is_nan(v) for v in values):
        # asv marks a *skipped* benchmark with nan and a *failed* one with null.
        return RowStatus.SKIPPED
    if values and all(v is None for v in values):
        return RowStatus.FAILED
    return RowStatus.SAMPLES_NOT_RECORDED


def _classify_case(
    inner: object,
    repeat: object,
    config: RoundConfig,
    odd_strategy: OddStrategy,
    diagnostics: Diagnostics,
    where: str,
) -> tuple[CaseStatus, RoundSplit | None]:
    """Case-level disposition, checked in a fixed order so buckets are exclusive."""
    if inner is None:
        # Whole-case failure (e.g. a timeout on one parameter combination).
        # Sibling parameters of the same row stay valid.
        return CaseStatus.FAILED_CASE, None
    if not isinstance(inner, (list, tuple)):
        _warn_anomaly(diagnostics, f"samples entry is not a list ({type(inner).__name__})")
        return CaseStatus.NOT_A_LIST, None

    diagnostics.sample_length[len(inner)] += 1

    if len(inner) == 0:
        _warn_anomaly(diagnostics, "empty samples list")
        return CaseStatus.EMPTY, None
    if not all(_is_number(v) and math.isfinite(float(v)) for v in inner):
        _warn_anomaly(diagnostics, "non-finite or non-numeric value inside a samples list")
        return CaseStatus.NON_FINITE_SAMPLE, None

    # stats_repeat is the length of the *merged* list, so it is a consistency
    # check only -- it carries no per-round information.
    if _is_number(repeat) and int(repeat) != len(inner):
        _warn_anomaly(
            diagnostics,
            f"stats_repeat != len(samples) (e.g. {int(repeat)} != {len(inner)} at {where})",
        )
        return CaseStatus.REPEAT_MISMATCH, None

    try:
        split = split_rounds(inner, config, odd_strategy)
    except SplitError as exc:
        if exc.status in (CaseStatus.OVERSIZED, CaseStatus.INDIVISIBLE_UNSUPPORTED):
            _warn_anomaly(diagnostics, f"{exc} (e.g. at {where})")
        return exc.status, None

    return CaseStatus.INCLUDED, split


def build_dataset(
    blobs: Iterable[Mapping],
    config: RoundConfig = DEFAULT_CONFIG,
    odd_strategy: OddStrategy = OddStrategy.EXCLUDE,
) -> Dataset:
    """Turn parsed result blobs into split :class:`SampleCase` objects.

    Pure and offline: it never touches the network, so tests and repeated
    analyses can feed it fixtures or cached blobs directly.
    """
    blobs = list(blobs)
    diagnostics = Diagnostics(n_blobs=len(blobs))
    cases: list[SampleCase] = []

    for commit, name, row, raw_len in iter_rows(blobs):
        diagnostics.n_rows += 1
        diagnostics.row_length[raw_len] += 1
        diagnostics.benchmarks_seen.add(name)
        diagnostics.commits_seen.add(commit)

        samples = row.get("samples")
        has_samples_column = samples is not None
        status = _classify_row(row, name, has_samples_column)
        diagnostics.row_status[status] += 1
        if status is not RowStatus.HAS_SAMPLES:
            continue

        if not isinstance(samples, (list, tuple)):
            # The samples column exists but is not the expected list-of-lists.
            _warn_anomaly(diagnostics, f"samples column is not a list ({type(samples).__name__})")
            diagnostics.n_cases += 1
            diagnostics.case_status[CaseStatus.NOT_A_LIST] += 1
            continue

        diagnostics.commits_with_samples.add(commit)
        repeats = row.get("stats_repeat")

        for index, inner in enumerate(samples):
            diagnostics.n_cases += 1
            where = f"{commit[:8]}/{name}[{index}]"
            case_status, split = _classify_case(
                inner, _at(repeats, index), config, odd_strategy, diagnostics, where
            )
            diagnostics.case_status[case_status] += 1
            if case_status is not CaseStatus.INCLUDED or split is None:
                continue
            diagnostics.included_sample_length[len(inner)] += 1
            diagnostics.benchmarks_included.add(name)
            cases.append(
                SampleCase(
                    benchmark=name,
                    commit=commit,
                    param_index=index,
                    samples=tuple(float(v) for v in inner),
                    split=split,
                )
            )

    diagnostics.check_consistency()
    return Dataset(cases=cases, diagnostics=diagnostics, config=config, odd_strategy=odd_strategy)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


_OBSERVATION_COLUMNS = [
    "benchmark", "commit", "param_index", "round_index",
    "n_total", "block_len", "value", "reference", "ratio", "inferred_boundary",
]


def observation_frame(dataset: Dataset, n: int) -> pd.DataFrame:
    """Tidy per-block observations of the position-``n`` ratio.

    One row per (case, round-block) that actually contains position ``n``.
    Blocks shorter than ``n`` -- which happens when a run was cut short, or on
    the smaller half of an inferred odd split -- simply contribute nothing.
    """
    if n < 1 or n > dataset.config.cap_per_round:
        raise ValueError(
            f"n must be in 1..{dataset.config.cap_per_round} for "
            f"n_rounds={dataset.config.n_rounds}, got {n}"
        )

    records = []
    for case in dataset.cases:
        for round_index, block in enumerate(case.blocks):
            ratio = position_ratio(block, n)
            if ratio is None:
                continue
            records.append(
                (
                    case.benchmark, case.commit, case.param_index, round_index,
                    case.n_total, len(block), block[n - 1],
                    median_of_others(block, n - 1), ratio, case.inferred_boundary,
                )
            )
    return pd.DataFrame.from_records(records, columns=_OBSERVATION_COLUMNS)


def nth_sample_bias(
    n: int,
    dataset: Dataset,
    *,
    min_observations: int = 1,
) -> pd.DataFrame:
    """Per-benchmark positional bias for the ``n``-th sample of a round.

    Parameters
    ----------
    n:
        1-based position within a round, in ``1..config.cap_per_round``.
    dataset:
        A :class:`Dataset` from :func:`build_dataset` or :func:`load_dataset`.
    min_observations:
        Drop benchmarks with fewer than this many observations.

    Returns
    -------
    DataFrame indexed by benchmark with columns ``observations``,
    ``median_ratio``, ``sample_slower_share`` and ``median_bias_pct``, sorted
    by ``median_bias_pct`` descending.
    """
    observations = observation_frame(dataset, n)
    if observations.empty:
        return pd.DataFrame(
            columns=["observations", "median_ratio", "sample_slower_share", "median_bias_pct"],
            index=pd.Index([], name="benchmark"),
        )

    grouped = observations.groupby("benchmark")["ratio"]
    table = pd.DataFrame(
        {
            "observations": grouped.size(),
            "median_ratio": grouped.median(),
            "sample_slower_share": grouped.apply(lambda s: float((s > 1).mean())),
        }
    )
    table["median_bias_pct"] = (table["median_ratio"] - 1.0) * 100.0
    table = table[table["observations"] >= min_observations]
    return table.sort_values("median_bias_pct", ascending=False)


def position_sweep(
    dataset: Dataset,
    positions: Sequence[int] | None = None,
    *,
    min_observations: int = 1,
) -> pd.DataFrame:
    """Summarise every within-round position ``1..cap_per_round``.

    ``share_benchmarks_slower`` -- the share of benchmarks whose *median*
    ratio exceeds 1 -- is the headline number the original analysis reported.
    """
    positions = tuple(positions) if positions is not None else dataset.config.positions
    records = []
    for n in positions:
        table = nth_sample_bias(n, dataset, min_observations=min_observations)
        observations = int(table["observations"].sum()) if not table.empty else 0
        if table.empty:
            records.append((n, 0, 0, float("nan"), float("nan"), float("nan")))
            continue
        slower = float((table["median_ratio"] > 1).mean())
        median_ratio = float(table["median_ratio"].median())
        records.append(
            (n, len(table), observations, slower, median_ratio, (median_ratio - 1.0) * 100.0)
        )
    return pd.DataFrame.from_records(
        records,
        columns=[
            "position", "benchmarks", "observations",
            "share_benchmarks_slower", "median_ratio", "median_bias_pct",
        ],
    ).set_index("position")


def diagnostics_report(dataset: Dataset) -> dict[str, pd.DataFrame]:
    """Tables covering every row, every case and every exclusion reason.

    Returns a dict with keys ``rows``, ``cases``, ``lengths``, ``anomalies``
    and ``summary``.  Because each row and each case falls into exactly one
    bucket, a future asv configuration change shows up as a bucket moving
    rather than as silently smaller statistics.
    """
    diagnostics = dataset.diagnostics

    rows = pd.DataFrame(
        [(status.value, count) for status, count in diagnostics.row_status.most_common()],
        columns=["row_status", "rows"],
    ).set_index("row_status")
    rows["share"] = rows["rows"] / max(diagnostics.n_rows, 1)

    cases = pd.DataFrame(
        [(status.value, count) for status, count in diagnostics.case_status.most_common()],
        columns=["case_status", "cases"],
    ).set_index("case_status")
    cases["share"] = cases["cases"] / max(diagnostics.n_cases, 1)

    lengths = pd.DataFrame(
        [
            (length, count, diagnostics.included_sample_length.get(length, 0))
            for length, count in sorted(diagnostics.sample_length.items())
        ],
        columns=["n_samples", "cases", "included"],
    ).set_index("n_samples")
    lengths["share"] = lengths["cases"] / max(sum(diagnostics.sample_length.values()), 1)

    anomalies = pd.DataFrame(
        list(diagnostics.anomalies.items()) or [],
        columns=["anomaly", "occurrences"],
    )
    if not anomalies.empty:
        anomalies = anomalies.set_index("anomaly")

    row_lengths = pd.DataFrame(
        sorted(diagnostics.row_length.items()), columns=["row_length", "rows"]
    ).set_index("row_length")

    summary = pd.DataFrame(
        [
            ("blobs", diagnostics.n_blobs),
            ("benchmarks_seen", len(diagnostics.benchmarks_seen)),
            ("benchmarks_included", len(diagnostics.benchmarks_included)),
            ("commits_seen", len(diagnostics.commits_seen)),
            ("commits_with_samples", len(diagnostics.commits_with_samples)),
            ("rows", diagnostics.n_rows),
            ("cases", diagnostics.n_cases),
            ("cases_included", diagnostics.n_included),
            ("n_rounds", dataset.config.n_rounds),
            ("cap_per_round", dataset.config.cap_per_round),
            ("odd_strategy", dataset.odd_strategy.value),
        ],
        columns=["metric", "value"],
    ).set_index("metric")

    return {
        "summary": summary,
        "rows": rows,
        "row_lengths": row_lengths,
        "cases": cases,
        "lengths": lengths,
        "anomalies": anomalies,
    }


def format_report(dataset: Dataset) -> str:
    """Human-readable rendering of :func:`diagnostics_report`."""
    report = diagnostics_report(dataset)
    parts = []
    for title, key in [
        ("SUMMARY", "summary"),
        ("ROW DISPOSITION", "rows"),
        ("RAW ROW LENGTHS", "row_lengths"),
        ("CASE DISPOSITION", "cases"),
        ("SAMPLE-LENGTH DISTRIBUTION", "lengths"),
        ("ANOMALIES", "anomalies"),
    ]:
        frame = report[key]
        parts.append(f"== {title} ==")
        parts.append("(none)" if frame.empty else frame.to_string())
        parts.append("")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# Data loading (network + on-disk cache), kept separate from analysis
# --------------------------------------------------------------------------


def default_cache_dir() -> Path:
    """Blob cache location: ``$NTH_SAMPLE_BIAS_CACHE`` or a dir beside this module."""
    override = os.environ.get(CACHE_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent / ".nth_sample_bias_cache"


def _http_get(url: str, timeout: float) -> str:
    """Fetch ``url`` as text.  ``requests`` is imported lazily so that importing
    this module -- and running the whole offline test suite -- never needs it."""
    import requests

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


_HREF_RE = re.compile(r'href="([^"?]+\.json)"', re.IGNORECASE)


def list_result_urls(base_url: str = DEFAULT_BASE_URL, *, timeout: float = 30.0) -> list[str]:
    """Absolute URLs of the result blobs in an asv results directory listing.

    ``machine.json`` is hardware metadata, not a result blob, and is excluded.
    """
    html = _http_get(base_url, timeout)
    urls = []
    for href in _HREF_RE.findall(html):
        if unquote(href).rsplit("/", 1)[-1] == MACHINE_FILE:
            continue
        urls.append(urljoin(base_url, href))
    return sorted(set(urls))


def _cache_path(cache_dir: Path, url: str) -> Path:
    return cache_dir / unquote(url.rsplit("/", 1)[-1])


def fetch_blobs(
    base_url: str = DEFAULT_BASE_URL,
    *,
    cache_dir: Path | str | None = None,
    refresh: bool = False,
    timeout: float = 30.0,
) -> list[dict]:
    """Download the result blobs, caching each one on disk.

    Cached files are reused unless ``refresh`` is true, so repeated analyses do
    not hammer the server.
    """
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)

    blobs = []
    for url in list_result_urls(base_url, timeout=timeout):
        path = _cache_path(cache, url)
        if refresh or not path.exists():
            path.write_text(_http_get(url, timeout), encoding="utf-8")
        blobs.append(parse_blob_text(path.read_text(encoding="utf-8")))
    return blobs


def load_cached_blobs(cache_dir: Path | str | None = None) -> list[dict]:
    """Parse every cached blob without touching the network."""
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    if not cache.is_dir():
        raise FileNotFoundError(f"no blob cache at {cache}")
    blobs = []
    for path in sorted(cache.glob("*.json")):
        if path.name == MACHINE_FILE:
            continue
        blobs.append(parse_blob_text(path.read_text(encoding="utf-8")))
    if not blobs:
        raise FileNotFoundError(f"blob cache at {cache} is empty")
    return blobs


def load_dataset(
    base_url: str = DEFAULT_BASE_URL,
    *,
    config: RoundConfig = DEFAULT_CONFIG,
    odd_strategy: OddStrategy = OddStrategy.EXCLUDE,
    cache_dir: Path | str | None = None,
    refresh: bool = False,
    offline: bool = False,
    timeout: float = 30.0,
) -> Dataset:
    """Load blobs (cache first, network as needed) and build a :class:`Dataset`."""
    if offline:
        blobs = load_cached_blobs(cache_dir)
    else:
        blobs = fetch_blobs(base_url, cache_dir=cache_dir, refresh=refresh, timeout=timeout)
    return build_dataset(blobs, config=config, odd_strategy=odd_strategy)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--offline", action="store_true", help="use only cached blobs")
    parser.add_argument("--refresh", action="store_true", help="re-download every blob")
    parser.add_argument("--rounds", type=int, default=ASV_DEFAULT_ROUNDS)
    parser.add_argument("--max-repeat", type=int, default=ASV_MAX_REPEAT)
    parser.add_argument(
        "--odd-strategy",
        choices=[s.value for s in OddStrategy],
        default=OddStrategy.EXCLUDE.value,
    )
    parser.add_argument("--top", type=int, default=15, help="rows of the position-1 table")
    args = parser.parse_args(argv)

    dataset = load_dataset(
        args.base_url,
        config=RoundConfig(n_rounds=args.rounds, max_repeat=args.max_repeat),
        odd_strategy=OddStrategy(args.odd_strategy),
        cache_dir=args.cache_dir,
        refresh=args.refresh,
        offline=args.offline,
    )

    print(format_report(dataset))
    pd.set_option("display.width", 140)

    print("== POSITION SWEEP (all usable cases) ==")
    print(position_sweep(dataset).to_string())
    print()

    full = dataset.full_length_only()
    print(f"== POSITION SWEEP (full-length {dataset.config.max_total_samples}-sample cases only) ==")
    print(position_sweep(full).to_string())
    print()

    print(f"== TOP {args.top} BENCHMARKS AT POSITION 1 ==")
    print(nth_sample_bias(1, dataset).head(args.top).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
