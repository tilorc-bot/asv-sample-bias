"""Offline unit tests for :mod:`nth_sample_bias`.

Everything here runs against synthetic blob fixtures built in-process, so the
suite never touches the network.  The single integration test that does hit the
real server is marked ``network`` and deselected by default (see ``pytest.ini``);
run it with ``pytest -m network``.
"""

from __future__ import annotations

import math
import warnings

import pytest

from nth_sample_bias import (
    ASV_MAX_REPEAT,
    DEFAULT_BASE_URL,
    DEFAULT_CONFIG,
    MIN_BLOCK_LEN,
    CaseStatus,
    Dataset,
    OddStrategy,
    RoundConfig,
    RowStatus,
    SplitError,
    benchmark_kind,
    build_dataset,
    diagnostics_report,
    format_report,
    is_timing_benchmark,
    median_of_others,
    nth_sample_bias,
    observation_frame,
    position_ratio,
    position_sweep,
    split_rounds,
)

# --------------------------------------------------------------------------
# Fixture helpers: build asv result blobs exactly the way asv serialises them
# --------------------------------------------------------------------------

COLUMNS = [
    "result", "params", "version", "started_at", "duration",
    "stats_ci_99_a", "stats_ci_99_b", "stats_q_25", "stats_q_75",
    "stats_number", "stats_repeat", "samples", "profile",
]


def make_row(**values):
    """Positional row with trailing ``None`` columns stripped, like asv does.

    asv's serialiser runs ``while row and row[-1] is None: row.pop()`` and
    collapses an all-``None`` row to ``None``.
    """
    unknown = set(values) - set(COLUMNS)
    assert not unknown, f"unknown columns: {unknown}"
    row = [values.get(column) for column in COLUMNS]
    while row and row[-1] is None:
        row.pop()
    return row or None


def sampled_row(sample_lists, *, repeat=None, number=None):
    """A row that carries ``samples`` (a list of lists, one per param combo)."""
    if repeat is None:
        repeat = [None if s is None else len(s) for s in sample_lists]
    if number is None:
        number = [1] * len(sample_lists)
    return make_row(
        result=[None if s is None else (sum(s) / len(s) if s else None) for s in sample_lists],
        params=[],
        version="v",
        started_at=0,
        duration=1.0,
        stats_number=number,
        stats_repeat=repeat,
        samples=sample_lists,
    )


def stats_only_row(result=(1.0,)):
    """A length-11 row: statistics present, ``samples`` absent (no --record-samples)."""
    return make_row(
        result=list(result), params=[], version="v", started_at=0, duration=1.0,
        stats_ci_99_a=[0.9], stats_ci_99_b=[1.1], stats_q_25=[0.95], stats_q_75=[1.05],
        stats_number=[10], stats_repeat=[10],
    )


def bare_row(result):
    """A length-5 row: no stats, no samples (peakmem results, or skips/failures)."""
    return make_row(result=list(result), params=[], version="v", started_at=0, duration=1.0)


def make_blob(results, commit="0123456789abcdef", columns=None):
    return {
        "commit_hash": commit,
        "result_columns": list(COLUMNS if columns is None else columns),
        "results": results,
    }


def build_quiet(blobs, **kwargs) -> Dataset:
    """build_dataset with the deliberate anomaly warnings silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return build_dataset(blobs, **kwargs)


def ramp(n, start=1.0, step=0.0):
    return [start + i * step for i in range(n)]


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


class TestRoundConfig:
    def test_defaults_match_asv(self):
        assert DEFAULT_CONFIG.n_rounds == 2
        assert DEFAULT_CONFIG.max_repeat == ASV_MAX_REPEAT
        assert DEFAULT_CONFIG.cap_per_round == 5
        assert DEFAULT_CONFIG.max_total_samples == 10
        assert DEFAULT_CONFIG.positions == (1, 2, 3, 4, 5)

    def test_single_round_lifts_the_cap(self):
        """--quick forces rounds=1, and the whole repeat budget goes to it."""
        config = RoundConfig(n_rounds=1)
        assert config.cap_per_round == ASV_MAX_REPEAT
        assert config.max_total_samples == ASV_MAX_REPEAT

    def test_three_rounds(self):
        config = RoundConfig(n_rounds=3)
        assert config.cap_per_round == 3
        assert config.max_total_samples == 9

    def test_explicit_repeat(self):
        config = RoundConfig(n_rounds=2, max_repeat=8)
        assert config.cap_per_round == 4
        assert config.max_total_samples == 8

    @pytest.mark.parametrize("kwargs", [
        {"n_rounds": 0},
        {"max_repeat": 0},
        {"n_rounds": 9},          # cap_per_round would be 1: no ratio computable
    ])
    def test_invalid_configs_rejected(self, kwargs):
        with pytest.raises(ValueError):
            RoundConfig(**kwargs)


# --------------------------------------------------------------------------
# Benchmark kind classification
# --------------------------------------------------------------------------


class TestBenchmarkKind:
    @pytest.mark.parametrize("name,kind,timing", [
        ("baseline.TimeBaseline.time_noop", "time", True),
        ("a.b.timeraw_thing", "timeraw", True),
        ("large_exprs.TimeLargeExpressionOperations.peakmem_subs", "peakmem", False),
        ("large_exprs.TimeLargeExpressionOperations.peakmem_jacobian_wrt_symbols", "peakmem", False),
        ("mod.Cls.track_count", "track", False),
        ("mod.Cls.mem_object", "mem", False),
        ("mod.Cls.weird", "unknown", False),
    ])
    def test_kind(self, name, kind, timing):
        assert benchmark_kind(name) == kind
        assert is_timing_benchmark(name) is timing

    def test_class_name_does_not_fool_the_classifier(self):
        """The class is called TimeLargeExpressionOperations but the method is peakmem_."""
        name = "large_exprs.TimeLargeExpressionOperations.peakmem_subs"
        assert not is_timing_benchmark(name)


# --------------------------------------------------------------------------
# The metric itself
# --------------------------------------------------------------------------


class TestMedianOfOthers:
    def test_odd_number_of_others(self):
        # drop index 0 -> [2, 3, 4, 100] has 4 elements -> mean of middle two
        assert median_of_others([1, 2, 3, 4, 100], 0) == pytest.approx(3.5)

    def test_even_count_median_is_mean_of_middle_two(self):
        # drop index 2 -> [1, 2, 4] -> plain middle element
        assert median_of_others([1, 2, 3, 4], 2) == pytest.approx(2.0)
        # drop index 0 -> [2, 4, 6, 8] -> (4 + 6) / 2
        assert median_of_others([1, 2, 4, 6, 8], 0) == pytest.approx(5.0)

    def test_excludes_only_the_named_index(self):
        block = [5.0, 5.0, 5.0]
        assert median_of_others(block, 1) == pytest.approx(5.0)

    def test_index_out_of_range(self):
        with pytest.raises(IndexError):
            median_of_others([1.0, 2.0], 2)
        with pytest.raises(IndexError):
            median_of_others([1.0, 2.0], -1)


class TestPositionRatio:
    def test_hand_computed(self):
        # position 1 of [2, 1, 1, 1, 1]: median of [1,1,1,1] is 1.0 -> ratio 2.0
        assert position_ratio([2.0, 1.0, 1.0, 1.0, 1.0], 1) == pytest.approx(2.0)
        # position 3 of [1, 1, 3, 1, 1]: median of [1,1,1,1] is 1.0 -> ratio 3.0
        assert position_ratio([1.0, 1.0, 3.0, 1.0, 1.0], 3) == pytest.approx(3.0)
        # position 2 of [10, 6, 2, 4]: median of [10, 2, 4] is 4.0 -> 6/4
        assert position_ratio([10.0, 6.0, 2.0, 4.0], 2) == pytest.approx(1.5)

    def test_is_one_based(self):
        block = [7.0, 3.0, 1.0, 1.0]
        # n=1 takes the 7.0; median([3, 1, 1]) == 1.0
        assert position_ratio(block, 1) == pytest.approx(7.0)
        # n=2 takes the 3.0 (a 0-based reading would take the 1.0 and give 1/3)
        assert position_ratio(block, 2) == pytest.approx(3.0)

    def test_position_beyond_block_returns_none(self):
        assert position_ratio([1.0, 2.0, 3.0], 4) is None

    def test_block_too_short_returns_none(self):
        assert position_ratio([1.0], 1) is None
        assert position_ratio([], 1) is None

    def test_zero_or_negative_n_raises(self):
        with pytest.raises(ValueError):
            position_ratio([1.0, 2.0], 0)
        with pytest.raises(ValueError):
            position_ratio([1.0, 2.0], -1)

    def test_non_positive_reference_returns_none(self):
        assert position_ratio([1.0, 0.0, 0.0], 1) is None
        assert position_ratio([1.0, -1.0, -1.0], 1) is None

    def test_non_finite_returns_none(self):
        assert position_ratio([math.inf, 1.0, 1.0], 1) is None
        assert position_ratio([1.0, math.inf, math.inf], 1) is None


# --------------------------------------------------------------------------
# Round splitting
# --------------------------------------------------------------------------


class TestSplitRounds:
    def test_full_length_splits_in_half(self):
        split = split_rounds(ramp(10))
        assert split.block_lengths == (5, 5)
        assert split.boundaries == (5,)
        assert split.inferred is False
        assert split.blocks[0] == tuple(ramp(10)[:5])
        assert split.blocks[1] == tuple(ramp(10)[5:])

    @pytest.mark.parametrize("n_total,lengths", [(8, (4, 4)), (6, (3, 3)), (4, (2, 2))])
    def test_short_even_lengths_split_in_half(self, n_total, lengths):
        split = split_rounds(ramp(n_total))
        assert split.block_lengths == lengths
        assert split.inferred is False

    @pytest.mark.parametrize("n_total", [0, 1, 2, 3])
    def test_too_few_samples(self, n_total):
        """Fewer than n_rounds * MIN_BLOCK_LEN cannot form two usable blocks."""
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(n_total))
        assert info.value.status is CaseStatus.TOO_FEW_SAMPLES

    def test_length_three_is_too_few_not_indivisible(self):
        """L=3 is odd *and* short; the harder constraint wins so buckets stay exclusive."""
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(3), odd_strategy=OddStrategy.SSE)
        assert info.value.status is CaseStatus.TOO_FEW_SAMPLES

    def test_odd_length_excluded_by_default(self):
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(9))
        assert info.value.status is CaseStatus.INDIVISIBLE_LENGTH

    def test_oversized_rejected(self):
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(11))
        assert info.value.status is CaseStatus.OVERSIZED

    def test_first_block_is_the_first_executed_round(self):
        samples = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        split = split_rounds(samples)
        assert split.blocks[0][0] == 0.0
        assert split.blocks[-1][-1] == 9.0


class TestSseStrategy:
    def test_l9_level_shift_picks_four_plus_five(self):
        """Ground truth: L=9 is 4+5 -- the *smaller* block first."""
        samples = [10.0, 10.1, 9.9, 10.05, 5.0, 5.1, 4.9, 5.05, 5.0]
        split = split_rounds(samples, odd_strategy=OddStrategy.SSE)
        assert split.block_lengths == (4, 5)
        assert split.boundaries == (4,)
        assert split.inferred is True

    def test_sse_can_also_pick_the_larger_block_first(self):
        """The strategy follows the data, it does not hardcode 4+5."""
        samples = [10.0, 10.1, 9.9, 10.05, 10.0, 5.0, 5.1, 4.9, 5.05]
        split = split_rounds(samples, odd_strategy=OddStrategy.SSE)
        assert split.block_lengths == (5, 4)

    def test_tie_prefers_smaller_first_block(self):
        """Matches the observed 4+5 ordering, the opposite of numpy.array_split."""
        split = split_rounds([1.0] * 5, odd_strategy=OddStrategy.SSE)
        assert split.block_lengths == (2, 3)

    def test_sse_unsupported_for_more_than_two_rounds(self):
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(8), RoundConfig(n_rounds=3), OddStrategy.SSE)
        assert info.value.status is CaseStatus.INDIVISIBLE_UNSUPPORTED


class TestSplitGeneralisation:
    def test_single_round_keeps_everything_in_one_block(self):
        config = RoundConfig(n_rounds=1)
        split = split_rounds(ramp(10), config)
        assert split.block_lengths == (10,)
        assert split.boundaries == ()

    def test_single_round_short_list(self):
        config = RoundConfig(n_rounds=1)
        assert split_rounds(ramp(7), config).block_lengths == (7,)

    def test_three_rounds_full_length(self):
        config = RoundConfig(n_rounds=3)
        split = split_rounds(ramp(9), config)
        assert split.block_lengths == (3, 3, 3)
        assert split.boundaries == (3, 6)

    def test_three_rounds_short_but_divisible(self):
        config = RoundConfig(n_rounds=3)
        assert split_rounds(ramp(6), config).block_lengths == (2, 2, 2)

    def test_three_rounds_rejects_ten(self):
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(10), RoundConfig(n_rounds=3))
        assert info.value.status is CaseStatus.OVERSIZED

    def test_three_rounds_indivisible(self):
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(8), RoundConfig(n_rounds=3))
        assert info.value.status is CaseStatus.INDIVISIBLE_LENGTH

    def test_explicit_repeat_config(self):
        config = RoundConfig(n_rounds=2, max_repeat=8)
        assert split_rounds(ramp(8), config).block_lengths == (4, 4)
        with pytest.raises(SplitError) as info:
            split_rounds(ramp(10), config)
        assert info.value.status is CaseStatus.OVERSIZED


# --------------------------------------------------------------------------
# Row / case classification over the full anomaly taxonomy
# --------------------------------------------------------------------------


class TestRowClassification:
    def test_short_row_means_samples_not_recorded(self):
        blob = make_blob({"m.C.time_a": stats_only_row()})
        dataset = build_quiet([blob])
        assert dataset.diagnostics.row_length == {11: 1}
        assert dataset.diagnostics.row_status[RowStatus.SAMPLES_NOT_RECORDED] == 1
        assert dataset.cases == []

    def test_peakmem_is_classified_by_prefix_not_by_failure(self):
        blob = make_blob({
            "large_exprs.TimeLargeExpressionOperations.peakmem_subs": bare_row([1234.0]),
            "large_exprs.TimeLargeExpressionOperations.peakmem_jacobian_wrt_symbols": bare_row([99.0]),
            "large_exprs.TimeLargeExpressionOperations.peakmem_jacobian_wrt_functions": bare_row([98.0]),
        })
        dataset = build_quiet([blob])
        assert dataset.diagnostics.row_status[RowStatus.NOT_A_TIMING_BENCHMARK] == 3
        assert dataset.diagnostics.row_status[RowStatus.SAMPLES_NOT_RECORDED] == 0
        assert dataset.diagnostics.row_length == {5: 3}

    def test_nan_result_is_a_skip_not_a_failure(self):
        blob = make_blob({"solve.TimeSolveLinSys.time_solve_lin_sys": bare_row([float("nan")])})
        dataset = build_quiet([blob])
        assert dataset.diagnostics.row_status[RowStatus.SKIPPED] == 1
        assert dataset.diagnostics.row_status[RowStatus.FAILED] == 0

    def test_null_result_is_a_failure_not_a_skip(self):
        blob = make_blob({"m.C.time_a": make_row(result=[None], params=[], version="v")})
        dataset = build_quiet([blob])
        assert dataset.diagnostics.row_status[RowStatus.FAILED] == 1
        assert dataset.diagnostics.row_status[RowStatus.SKIPPED] == 0

    def test_entirely_null_row(self):
        blob = make_blob({"m.C.time_a": None})
        dataset = build_quiet([blob])
        assert dataset.diagnostics.row_length == {0: 1}
        assert dataset.diagnostics.row_status[RowStatus.FAILED] == 1

    def test_column_positions_come_from_each_blob(self):
        """Never hardcode indices: a reordered result_columns must still work."""
        reordered = ["samples", "stats_repeat", "result", "params", "version"]
        blob = make_blob({"m.C.time_a": [[ramp(10)], [10], [1.0], [], "v"]}, columns=reordered)
        dataset = build_dataset([blob])
        assert len(dataset.cases) == 1
        assert dataset.cases[0].n_total == 10


class TestCaseClassification:
    def test_null_case_keeps_valid_siblings(self):
        """manualintegrate param 0 timed out; params 1..5 are still good data."""
        row = sampled_row([None, ramp(10), ramp(10)])
        blob = make_blob({"manualintegrate.C.time_manualintegrate": row})
        dataset = build_quiet([blob])
        assert dataset.diagnostics.case_status[CaseStatus.FAILED_CASE] == 1
        assert dataset.diagnostics.case_status[CaseStatus.INCLUDED] == 2
        assert [c.param_index for c in dataset.cases] == [1, 2]

    @pytest.mark.parametrize("length,status", [
        (10, CaseStatus.INCLUDED),
        (8, CaseStatus.INCLUDED),
        (6, CaseStatus.INCLUDED),
        (4, CaseStatus.INCLUDED),
        (3, CaseStatus.TOO_FEW_SAMPLES),
        (2, CaseStatus.TOO_FEW_SAMPLES),
        (9, CaseStatus.INDIVISIBLE_LENGTH),
    ])
    def test_every_observed_length_class(self, length, status):
        blob = make_blob({"m.C.time_a": sampled_row([ramp(length)])})
        dataset = build_quiet([blob])
        assert dataset.diagnostics.case_status[status] == 1

    def test_odd_length_included_under_sse(self):
        samples = [10.0, 10.1, 9.9, 10.05, 5.0, 5.1, 4.9, 5.05, 5.0]
        blob = make_blob({"m.C.time_a": sampled_row([samples])})
        dataset = build_quiet([blob], odd_strategy=OddStrategy.SSE)
        assert dataset.diagnostics.case_status[CaseStatus.INCLUDED] == 1
        assert dataset.cases[0].inferred_boundary is True
        assert dataset.cases[0].split.block_lengths == (4, 5)

    def test_oversized_is_excluded_and_warns(self):
        blob = make_blob({"m.C.time_a": sampled_row([ramp(12)])})
        with pytest.warns(RuntimeWarning, match="exceeds the configured maximum"):
            dataset = build_dataset([blob])
        assert dataset.diagnostics.case_status[CaseStatus.OVERSIZED] == 1
        assert dataset.cases == []

    def test_repeat_mismatch_is_excluded_and_warns(self):
        row = sampled_row([ramp(10)], repeat=[7])
        blob = make_blob({"m.C.time_a": row})
        with pytest.warns(RuntimeWarning, match="stats_repeat != len"):
            dataset = build_dataset([blob])
        assert dataset.diagnostics.case_status[CaseStatus.REPEAT_MISMATCH] == 1

    def test_empty_inner_list(self):
        blob = make_blob({"m.C.time_a": sampled_row([[]])})
        with pytest.warns(RuntimeWarning, match="empty samples list"):
            dataset = build_dataset([blob])
        assert dataset.diagnostics.case_status[CaseStatus.EMPTY] == 1

    def test_non_list_inner(self):
        row = sampled_row([ramp(10)])
        row[COLUMNS.index("samples")] = [1.234]
        blob = make_blob({"m.C.time_a": row})
        with pytest.warns(RuntimeWarning, match="not a list"):
            dataset = build_dataset([blob])
        assert dataset.diagnostics.case_status[CaseStatus.NOT_A_LIST] == 1

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "x"])
    def test_non_finite_inside_a_list(self, bad):
        samples = ramp(10)
        samples[3] = bad
        row = sampled_row([ramp(10)])
        row[COLUMNS.index("samples")] = [samples]
        blob = make_blob({"m.C.time_a": row})
        with pytest.warns(RuntimeWarning, match="non-finite"):
            dataset = build_dataset([blob])
        assert dataset.diagnostics.case_status[CaseStatus.NON_FINITE_SAMPLE] == 1

    def test_missing_stats_repeat_does_not_exclude(self):
        row = sampled_row([ramp(10)], repeat=None)
        row[COLUMNS.index("stats_repeat")] = None
        blob = make_blob({"m.C.time_a": row})
        dataset = build_quiet([blob])
        assert dataset.diagnostics.case_status[CaseStatus.INCLUDED] == 1


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def taxonomy_blob(commit="cafebabe"):
    """One blob exercising every class in the anomaly taxonomy."""
    return make_blob({
        "m.C.time_len10": sampled_row([ramp(10)]),
        "m.C.time_len8": sampled_row([ramp(8)]),
        "m.C.time_len6": sampled_row([ramp(6)]),
        "m.C.time_len4": sampled_row([ramp(4)]),
        "m.C.time_len3": sampled_row([ramp(3)]),
        "m.C.time_len2": sampled_row([ramp(2)]),
        "m.C.time_len9": sampled_row([ramp(9)]),
        "m.C.time_oversized": sampled_row([ramp(12)]),
        "m.C.time_repeat_mismatch": sampled_row([ramp(10)], repeat=[7]),
        "m.C.time_empty": sampled_row([[]]),
        "m.C.time_null_case": sampled_row([None, ramp(10)]),
        "m.C.time_not_recorded": stats_only_row(),
        "m.C.time_skipped": bare_row([float("nan")]),
        "m.C.time_failed": make_row(result=[None], params=[], version="v"),
        "large.C.peakmem_subs": bare_row([1234.0]),
    }, commit=commit)


class TestDiagnostics:
    def test_every_row_and_case_lands_in_exactly_one_bucket(self):
        dataset = build_quiet([taxonomy_blob()])
        diagnostics = dataset.diagnostics
        diagnostics.check_consistency()          # raises if any bucket is missed
        assert sum(diagnostics.row_status.values()) == diagnostics.n_rows == 15
        assert sum(diagnostics.case_status.values()) == diagnostics.n_cases

    def test_bucket_counts(self):
        diagnostics = build_quiet([taxonomy_blob()]).diagnostics
        assert diagnostics.case_status[CaseStatus.INCLUDED] == 5      # 10, 8, 6, 4, sibling 10
        assert diagnostics.case_status[CaseStatus.TOO_FEW_SAMPLES] == 2   # 3 and 2
        assert diagnostics.case_status[CaseStatus.INDIVISIBLE_LENGTH] == 1
        assert diagnostics.case_status[CaseStatus.OVERSIZED] == 1
        assert diagnostics.case_status[CaseStatus.REPEAT_MISMATCH] == 1
        assert diagnostics.case_status[CaseStatus.EMPTY] == 1
        assert diagnostics.case_status[CaseStatus.FAILED_CASE] == 1
        assert diagnostics.row_status[RowStatus.SAMPLES_NOT_RECORDED] == 1
        assert diagnostics.row_status[RowStatus.SKIPPED] == 1
        assert diagnostics.row_status[RowStatus.FAILED] == 1
        assert diagnostics.row_status[RowStatus.NOT_A_TIMING_BENCHMARK] == 1

    def test_length_histogram_covers_every_listed_case(self):
        diagnostics = build_quiet([taxonomy_blob()]).diagnostics
        listed = diagnostics.n_cases - diagnostics.case_status[CaseStatus.FAILED_CASE]
        assert sum(diagnostics.sample_length.values()) == listed
        assert diagnostics.included_sample_length == {10: 2, 8: 1, 6: 1, 4: 1}

    def test_report_tables(self):
        dataset = build_quiet([taxonomy_blob("aaaa"), taxonomy_blob("bbbb")])
        report = diagnostics_report(dataset)
        assert set(report) == {"summary", "rows", "row_lengths", "cases", "lengths", "anomalies"}
        assert int(report["rows"]["rows"].sum()) == dataset.diagnostics.n_rows
        assert int(report["cases"]["cases"].sum()) == dataset.diagnostics.n_cases
        assert report["summary"].loc["blobs", "value"] == 2
        assert report["summary"].loc["commits_with_samples", "value"] == 2
        assert not report["anomalies"].empty

    def test_format_report_is_printable(self):
        text = format_report(build_quiet([taxonomy_blob()]))
        assert "CASE DISPOSITION" in text
        assert "SAMPLE-LENGTH DISTRIBUTION" in text

    def test_anomalies_are_recorded_even_when_warnings_are_muted(self):
        diagnostics = build_quiet([taxonomy_blob()]).diagnostics
        assert sum(diagnostics.anomalies.values()) >= 3


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


class TestNthSampleBias:
    def test_hand_computed_single_case(self):
        # both rounds have a 2x spike at position 1
        samples = [2.0, 1.0, 1.0, 1.0, 1.0] + [4.0, 2.0, 2.0, 2.0, 2.0]
        dataset = build_quiet([make_blob({"m.C.time_a": sampled_row([samples])})])
        table = nth_sample_bias(1, dataset)
        assert list(table.index) == ["m.C.time_a"]
        row = table.loc["m.C.time_a"]
        assert row["observations"] == 2
        assert row["median_ratio"] == pytest.approx(2.0)
        assert row["sample_slower_share"] == pytest.approx(1.0)
        assert row["median_bias_pct"] == pytest.approx(100.0)

    def test_position_two_of_the_same_case(self):
        samples = [2.0, 1.0, 1.0, 1.0, 1.0] + [4.0, 2.0, 2.0, 2.0, 2.0]
        dataset = build_quiet([make_blob({"m.C.time_a": sampled_row([samples])})])
        # block 0 position 2: median of [2, 1, 1, 1] == 1.0 -> ratio 1.0
        assert nth_sample_bias(2, dataset).loc["m.C.time_a", "median_ratio"] == pytest.approx(1.0)

    def test_sorted_by_bias_descending(self):
        blob = make_blob({
            "m.C.time_slow_first": sampled_row([[3.0, 1.0, 1.0, 1.0, 1.0] * 2]),
            "m.C.time_flat": sampled_row([[1.0] * 10]),
            "m.C.time_fast_first": sampled_row([[0.5, 1.0, 1.0, 1.0, 1.0] * 2]),
        })
        table = nth_sample_bias(1, build_quiet([blob]))
        assert list(table.index) == ["m.C.time_slow_first", "m.C.time_flat", "m.C.time_fast_first"]
        assert table["median_bias_pct"].is_monotonic_decreasing

    def test_observations_pool_across_commits_and_params(self):
        blobs = [
            make_blob({"m.C.time_a": sampled_row([ramp(10), ramp(10)])}, commit="a"),
            make_blob({"m.C.time_a": sampled_row([ramp(10)])}, commit="b"),
        ]
        table = nth_sample_bias(1, build_quiet(blobs))
        assert table.loc["m.C.time_a", "observations"] == 6   # 3 cases x 2 rounds

    def test_min_observations_filter(self):
        blob = make_blob({
            "m.C.time_many": sampled_row([ramp(10), ramp(10)]),
            "m.C.time_few": sampled_row([ramp(10)]),
        })
        dataset = build_quiet([blob])
        table = nth_sample_bias(1, dataset, min_observations=3)
        assert list(table.index) == ["m.C.time_many"]

    @pytest.mark.parametrize("n", [0, -1, 6, 99])
    def test_n_out_of_range_raises(self, n):
        dataset = build_quiet([make_blob({"m.C.time_a": sampled_row([ramp(10)])})])
        with pytest.raises(ValueError):
            nth_sample_bias(n, dataset)
        with pytest.raises(ValueError):
            observation_frame(dataset, n)

    def test_empty_dataset_returns_empty_frame(self):
        dataset = build_quiet([make_blob({"m.C.time_a": stats_only_row()})])
        table = nth_sample_bias(1, dataset)
        assert table.empty
        assert list(table.columns) == [
            "observations", "median_ratio", "sample_slower_share", "median_bias_pct",
        ]

    def test_short_blocks_contribute_only_where_the_position_exists(self):
        """A 4-sample case splits 2+2, so positions 3..5 see nothing from it."""
        blob = make_blob({"m.C.time_short": sampled_row([ramp(4)])})
        dataset = build_quiet([blob])
        assert not observation_frame(dataset, 2).empty
        assert observation_frame(dataset, 3).empty


class TestObservationFrame:
    def test_columns_and_content(self):
        samples = [2.0, 1.0, 1.0, 1.0, 1.0] * 2
        dataset = build_quiet([make_blob({"m.C.time_a": sampled_row([samples])}, commit="dead")])
        frame = observation_frame(dataset, 1)
        assert len(frame) == 2
        assert list(frame["round_index"]) == [0, 1]
        assert set(frame["commit"]) == {"dead"}
        assert frame["value"].iloc[0] == pytest.approx(2.0)
        assert frame["reference"].iloc[0] == pytest.approx(1.0)
        assert frame["ratio"].iloc[0] == pytest.approx(2.0)
        assert not frame["inferred_boundary"].any()

    def test_inferred_boundary_is_flagged(self):
        samples = [10.0, 10.1, 9.9, 10.05, 5.0, 5.1, 4.9, 5.05, 5.0]
        blob = make_blob({"m.C.time_a": sampled_row([samples])})
        dataset = build_quiet([blob], odd_strategy=OddStrategy.SSE)
        assert observation_frame(dataset, 1)["inferred_boundary"].all()


class TestPositionSweep:
    def test_shape_and_columns(self):
        blob = make_blob({"m.C.time_a": sampled_row([[2.0, 1.0, 1.0, 1.0, 1.0] * 2])})
        sweep = position_sweep(build_quiet([blob]))
        assert list(sweep.index) == [1, 2, 3, 4, 5]
        assert list(sweep.columns) == [
            "benchmarks", "observations", "share_benchmarks_slower",
            "median_ratio", "median_bias_pct",
        ]

    def test_detects_a_planted_first_sample_penalty(self):
        results = {}
        for i in range(20):
            block = [1.5, 1.0, 1.0, 1.0, 1.0]
            results[f"m.C.time_b{i}"] = sampled_row([block * 2])
        sweep = position_sweep(build_quiet([make_blob(results)]))
        assert sweep.loc[1, "share_benchmarks_slower"] == pytest.approx(1.0)
        assert sweep.loc[1, "median_bias_pct"] == pytest.approx(50.0)
        assert sweep.loc[3, "share_benchmarks_slower"] == pytest.approx(0.0)

    def test_explicit_positions(self):
        blob = make_blob({"m.C.time_a": sampled_row([ramp(10)])})
        sweep = position_sweep(build_quiet([blob]), positions=[1, 5])
        assert list(sweep.index) == [1, 5]


class TestFullLengthSubset:
    def test_subset_keeps_only_full_length_cases(self):
        blob = make_blob({
            "m.C.time_full": sampled_row([ramp(10)]),
            "m.C.time_short": sampled_row([ramp(6)]),
        })
        dataset = build_quiet([blob])
        assert len(dataset.cases) == 2
        subset = dataset.full_length_only()
        assert len(subset.cases) == 1
        assert subset.cases[0].benchmark == "m.C.time_full"
        # diagnostics describe the source data and are carried over unchanged
        assert subset.diagnostics is dataset.diagnostics


# --------------------------------------------------------------------------
# Generalisation: a different asv configuration must need no code changes
# --------------------------------------------------------------------------


class TestConfigGeneralisation:
    def test_single_round_dataset(self):
        """--quick: rounds=1, cap=10, so positions 1..10 all exist."""
        config = RoundConfig(n_rounds=1)
        samples = [5.0] + [1.0] * 9
        blob = make_blob({"m.C.time_a": sampled_row([samples])})
        dataset = build_quiet([blob], config=config)
        assert dataset.cases[0].split.block_lengths == (10,)
        assert nth_sample_bias(1, dataset).loc["m.C.time_a", "median_ratio"] == pytest.approx(5.0)
        assert list(position_sweep(dataset).index) == list(range(1, 11))
        assert nth_sample_bias(10, dataset).loc["m.C.time_a", "observations"] == 1

    def test_three_round_dataset(self):
        config = RoundConfig(n_rounds=3)
        samples = ([3.0, 1.0, 1.0]) * 3
        blob = make_blob({"m.C.time_a": sampled_row([samples])})
        dataset = build_quiet([blob], config=config)
        assert dataset.cases[0].split.block_lengths == (3, 3, 3)
        table = nth_sample_bias(1, dataset)
        assert table.loc["m.C.time_a", "observations"] == 3
        assert table.loc["m.C.time_a", "median_ratio"] == pytest.approx(3.0)
        assert list(position_sweep(dataset).index) == [1, 2, 3]

    def test_ten_sample_case_is_rejected_under_three_rounds(self):
        blob = make_blob({"m.C.time_a": sampled_row([ramp(10)])})
        with pytest.warns(RuntimeWarning):
            dataset = build_dataset([blob], config=RoundConfig(n_rounds=3))
        assert dataset.cases == []
        assert dataset.diagnostics.case_status[CaseStatus.OVERSIZED] == 1

    def test_explicit_repeat_dataset(self):
        config = RoundConfig(n_rounds=2, max_repeat=8)
        blob = make_blob({"m.C.time_a": sampled_row([[2.0, 1.0, 1.0, 1.0] * 2])})
        dataset = build_quiet([blob], config=config)
        assert dataset.cases[0].split.block_lengths == (4, 4)
        assert list(position_sweep(dataset).index) == [1, 2, 3, 4]


# --------------------------------------------------------------------------
# JSON quirks
# --------------------------------------------------------------------------


class TestBlobParsing:
    def test_bare_nan_token_is_accepted(self):
        """asv emits bare ``NaN`` (not RFC 8259, but Python's json takes it)."""
        from nth_sample_bias import parse_blob_text

        blob = parse_blob_text('{"result_columns": ["result"], "results": {"a.b.time_c": [[NaN]]}}')
        assert math.isnan(blob["results"]["a.b.time_c"][0][0])

    def test_lowercase_nan_is_not_json(self):
        """Guard against the token being mis-remembered as lowercase."""
        import json

        from nth_sample_bias import parse_blob_text

        with pytest.raises(json.JSONDecodeError):
            parse_blob_text('{"results": {"a.b.time_c": [[nan]]}}')

    def test_blob_without_result_columns_is_an_error(self):
        with pytest.raises(ValueError, match="result_columns"):
            build_dataset([{"results": {}}])


# --------------------------------------------------------------------------
# Network integration test -- deselected by default, run with `pytest -m network`
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def blobs():
    """Live result blobs, reusing (and populating) the on-disk cache."""
    pytest.importorskip("requests")
    from nth_sample_bias import fetch_blobs

    return fetch_blobs(DEFAULT_BASE_URL)


@pytest.mark.network
class TestLiveData:
    """Asserts the ground truth established for tilos_pi3B against the live site."""

    def test_machine_json_is_excluded(self):
        from nth_sample_bias import list_result_urls

        pytest.importorskip("requests")
        urls = list_result_urls(DEFAULT_BASE_URL)
        assert urls
        assert not any(url.endswith("machine.json") for url in urls)

    def test_result_columns_identical_across_blobs(self, blobs):
        assert len({tuple(b["result_columns"]) for b in blobs}) == 1
        assert tuple(blobs[0]["result_columns"]) == tuple(COLUMNS)

    def test_ground_truth_counts(self, blobs):
        dataset = build_quiet(blobs)
        diagnostics = dataset.diagnostics
        diagnostics.check_consistency()

        assert diagnostics.n_blobs == 38
        assert len(diagnostics.benchmarks_seen) == 187
        assert diagnostics.n_rows == 38 * 187 == 7106
        assert dict(diagnostics.row_length) == {11: 5950, 12: 700, 5: 456}
        assert diagnostics.row_status[RowStatus.SAMPLES_NOT_RECORDED] == 5950
        assert diagnostics.row_status[RowStatus.SKIPPED] == 342     # 9 solve benchmarks x 38
        assert diagnostics.row_status[RowStatus.NOT_A_TIMING_BENCHMARK] == 114  # 3 peakmem x 38

        assert len(diagnostics.commits_with_samples) == 4
        assert {c[:8] for c in diagnostics.commits_with_samples} == {
            "132d4975", "2a700df5", "3be1c836", "81b519fa",
        }

        assert diagnostics.n_cases == 1616
        assert diagnostics.sample_length[10] == 1485
        assert dict(diagnostics.sample_length) == {10: 1485, 2: 67, 4: 36, 8: 12, 6: 8, 9: 3, 3: 1}
        assert diagnostics.case_status[CaseStatus.FAILED_CASE] == 4
        assert diagnostics.case_status[CaseStatus.INCLUDED] == 1541

    def test_stats_repeat_invariant_holds_everywhere(self, blobs):
        """stats_repeat == len(samples) in all 1612 non-null cases."""
        dataset = build_quiet(blobs)
        assert dataset.diagnostics.case_status[CaseStatus.REPEAT_MISMATCH] == 0

    def test_no_scattered_nulls_or_nans_inside_lists(self, blobs):
        diagnostics = build_quiet(blobs).diagnostics
        assert diagnostics.case_status[CaseStatus.NON_FINITE_SAMPLE] == 0
        assert diagnostics.case_status[CaseStatus.NOT_A_LIST] == 0
        assert diagnostics.case_status[CaseStatus.EMPTY] == 0
        assert diagnostics.case_status[CaseStatus.OVERSIZED] == 0

    def test_null_cases_are_the_manualintegrate_timeout(self, blobs):
        """All 4 whole-case nulls are param 0 of one benchmark, one per sampled commit."""
        target = "manualintegrate.TimeManualIntegrateSpecialFunction.time_manualintegrate"
        found = 0
        for blob in blobs:
            columns = blob["result_columns"]
            row = blob["results"].get(target)
            if not isinstance(row, list):
                continue
            samples = dict(zip(columns, row)).get("samples")
            if samples is None:
                continue
            assert samples[0] is None
            assert any(s is not None for s in samples[1:])   # siblings survive
            found += 1
        assert found == 4

    def test_original_full_length_numbers_are_reproduced(self, blobs):
        """The original analysis's len-10-only sweep: 0.807 down to 0.265."""
        sweep = position_sweep(build_quiet(blobs).full_length_only())
        expected = {1: 0.807, 2: 0.572, 3: 0.428, 4: 0.373, 5: 0.265}
        for position, share in expected.items():
            assert sweep.loc[position, "share_benchmarks_slower"] == pytest.approx(share, abs=0.001)
        assert (sweep["benchmarks"] == 166).all()

    def test_sse_resolves_the_real_l9_cases_as_four_plus_five(self, blobs):
        dataset = build_quiet(blobs, odd_strategy=OddStrategy.SSE)
        inferred = [c for c in dataset.cases if c.inferred_boundary]
        assert len(inferred) == 3
        assert all(c.n_total == 9 for c in inferred)
        assert all(c.split.block_lengths == (4, 5) for c in inferred)
