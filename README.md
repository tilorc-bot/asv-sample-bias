# nth_sample_bias

Measures **positional (warm-up) bias** in [asv](https://asv.readthedocs.io) benchmark
timings — is the *n*-th sample inside a round systematically slower than its
neighbours (cold caches, CPU frequency ramp)? Built for the SymPy benchmark
results collected on a Raspberry Pi 3B at
`https://tilorc.com/sympy_benchmarks/results/tilos_pi3B/`.

```
nth_sample_bias.py        the module (self-contained)
test_nth_sample_bias.py   unit tests (offline) + one network-marked integration test
pytest.ini                marker registration; deselects the network test by default
colab_analysis.ipynb      ready-to-run Colab notebook
```

Requires `pandas`; `requests` is imported lazily and only for downloading.

## Install

```bash
pip install "asv-sample-bias[download] @ git+https://github.com/tilorc-bot/asv-sample-bias.git"
```

The `download` extra pulls in `requests`; omit it if you only analyse blobs you
already have. Installing exposes the module as `nth_sample_bias` and a CLI as
`asv-sample-bias`.

### In Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tilorc-bot/asv-sample-bias/blob/main/colab_analysis.ipynb)

`colab_analysis.ipynb` in this repo is a ready-to-run notebook: install, load,
diagnostics, the position sweep, a chart, and the comparison against the
length-10-only subset. Point the blob cache at a writable directory first:

```python
!pip install --quiet "asv-sample-bias[download] @ git+https://github.com/tilorc-bot/asv-sample-bias.git"
import os
os.environ["NTH_SAMPLE_BIAS_CACHE"] = "/content/asv_cache"
```

## Usage

```python
import nth_sample_bias as nsb

dataset = nsb.load_dataset()          # downloads, caching each blob on disk
print(nsb.format_report(dataset))     # diagnostics: where every row and case went
nsb.position_sweep(dataset)           # share of benchmarks slower at each position
nsb.nth_sample_bias(1, dataset)       # per-benchmark table for position 1
```

```bash
python nth_sample_bias.py                      # download (or reuse cache) and report
python nth_sample_bias.py --offline            # cache only, no network
python nth_sample_bias.py --odd-strategy sse   # opt in to inferred odd-length splits
python nth_sample_bias.py --rounds 1           # a --quick asv run: one round, cap 10
```

Blobs are cached under `.nth_sample_bias_cache/` next to the module; set
`NTH_SAMPLE_BIAS_CACHE` or pass `cache_dir=` to move it. Analysis functions
(`build_dataset`, `nth_sample_bias`, `position_sweep`, `diagnostics_report`)
take pre-parsed blobs, so nothing in the analysis path touches the network.

## The metric

For a 1-based position `n`, each round-block contributes one observation:

```
ratio = block[n-1] / median(block with element n-1 removed)
```

Ratios are pooled per benchmark into `observations`, `median_ratio`,
`sample_slower_share` (fraction of observations above 1) and `median_bias_pct`,
sorted by bias descending.

## Round structure: why this is the hard part

asv runs each benchmark in `rounds` **separate processes** and concatenates the
per-round sample lists with **no boundary marker**. Nothing else in the file
helps: `stats_repeat` is the length of the *merged* list, `stats_number` is the
inner-loop count of the *final* round only, and `result` / `stats_q_*` /
`stats_ci_99_*` are all computed over the merged list. There is zero per-round
information in the file, so the boundary must be reconstructed from the asv
configuration.

For asv 0.6.6 / asv_runner 0.3.1, with `repeat == 0` (the default) and
`rounds > 1`:

```
n_rounds      = processes = 2
max_repeat    = 10
cap_per_round = max_repeat // n_rounds     -> 5
```

sympy_benchmarks overrides none of `repeat`/`number`/`rounds`/`processes`/
`warmup_time`/`sample_time`/`min_run_count`, and `asv.conf.json` sets no
relevant knob — so 2 rounds of at most 5 is the model. A round can end early
when it exhausts its wall-clock budget (`sample_time` budget ÷ rounds), which
is why short lists exist: **short lists are the slow benchmarks, not corrupt
ones.**

`split_rounds` therefore applies:

| merged length | handling |
| --- | --- |
| `n_rounds * cap_per_round` (10) | deterministic equal split — 10 is only reachable as 5+5 |
| divisible by `n_rounds` (8, 6, 4) | equal split; a shortened but symmetric run |
| not divisible (9, and 3) | boundary genuinely **not recoverable**; excluded by default |
| `< n_rounds * 2` (3, 2) | cannot form blocks with a "median of the others"; excluded |

Block 0 is the first-executed round, block `n_rounds - 1` the final one.

The half-split for short even lengths is confirmed empirically by
median-normalised position profiles over the real data: L=10 peaks at positions
0 and 5, L=8 at 4, L=6 dips at 0 and 3, L=4 breaks at 2.

### Odd lengths

L=9 is genuinely ambiguous from the file alone. `OddStrategy.SSE` opts in to
resolving it per case by minimising the total within-block sum of squared
errors over `k ∈ {n//2, n//2+1}`; ties keep the **smaller block first**. On the
three real L=9 cases this picks **4+5** — smaller block first, i.e. the
*opposite* of `numpy.array_split` — by an SSE margin of 200–500×. Cases split
this way are flagged (`SampleCase.inferred_boundary`, and the
`inferred_boundary` column of `observation_frame`) so inferred data is never
silently mixed with derived data.

### Nothing is hardcoded

`RoundConfig(n_rounds, max_repeat)` derives `cap_per_round`,
`max_total_samples` and the position list. A different `rounds`, an explicit
`repeat`, or `--quick` (which forces `rounds=1` and lifts the cap to
`max_repeat`) all work without code changes; the test suite covers
`n_rounds ∈ {1, 2, 3}` and `max_repeat=8`. Data that contradicts the configured
model — a list longer than `max_total_samples`, or `stats_repeat != len(samples)`
— is **excluded with a loud warning**, never silently mis-split.

## Honest exclusions

Every row and every parameter-combination case lands in **exactly one** bucket,
and `Diagnostics.check_consistency()` asserts the buckets sum back to the
totals. `diagnostics_report(dataset)` returns tables of row dispositions, raw
row lengths, case dispositions, the sample-length histogram, and anomaly
counts. Silent dropping was the original analysis's sin; here a future asv
config change moves a bucket instead of quietly shrinking the statistics.

Row-level dispositions distinguish, on the real data:

- `samples_not_recorded` (5950) — commit not run with `--record-samples`. asv's
  serialiser strips trailing `None` columns, so these rows are simply *short*;
  the module reads column positions from each blob's own `result_columns` and
  uses `dict(zip(...)) + .get()` rather than fixed indices.
- `not_a_timing_benchmark` (114) — the three `peakmem_*` benchmarks, classified
  by **name prefix**, not by looking like a failure. (Their class is called
  `TimeLargeExpressionOperations`, which is exactly the trap.)
- `skipped` (342) — the nine `solve.TimeSolveLinSys*` benchmarks. asv marks a
  *skip* with `NaN` and a *failure* with `null`; these are counted separately.
- `has_samples` (700).

Case-level: `failed_case` (4 — one `manualintegrate` parameter that timed out;
its sibling parameters are kept), `too_few_samples` (68), `indivisible_length`
(3), `included` (1541).

## Results

Over 38 blobs × 187 benchmarks = 7106 rows → 1616 cases → 1541 usable.

Share of benchmarks whose median ratio exceeds 1, by within-round position:

| position | generalised (all usable cases) | original (length-10 cases only) |
| --- | --- | --- |
| 1 | 0.801 (171 benchmarks, 3082 obs) | 0.807 (166, 2970) |
| 2 | 0.573 | 0.572 |
| 3 | 0.435 | 0.428 |
| 4 | 0.369 | 0.373 |
| 5 | 0.265 | 0.265 |

The bias is real but **small in magnitude**: the median first-sample ratio is
1.0018, i.e. ≈ +0.18%. The monotone decline across positions is the substantive
finding — the first sample of a round is slower about 80% of the time and the
fifth is slower only 27% of the time — and it survives generalisation from the
length-10 subset to all usable cases, which is the main thing the honest
version buys you.

Per-benchmark, the effect is concentrated in a few benchmarks with large real
warm-up costs: `core.arit.Time_Arit.time_Add_thousands` is 3.7× slower on the
first sample of a round, `matrices.TimeMatrixPower.time_Case2` 1.20×,
`time_Case3` 1.17×.

## Testing

```bash
pytest              # 103 offline tests; network test deselected
pytest -m network   # 8 integration tests against the live server
```

Offline tests build synthetic blob dicts covering every anomaly class — short
rows, missing samples, peakmem, `NaN`-skipped, `null` case with valid siblings,
lengths 10/9/8/6/4/3/2, oversized, `stats_repeat` mismatch, empty inner list,
non-list inner, non-finite values, reordered `result_columns` — plus
hand-computed ratios and the `n_rounds ∈ {1, 3}` generalisation. The network
tests assert the ground-truth counts (1616 cases, 1485 at length 10, four
sample-bearing commits, the four null cases, the `stats_repeat == len(samples)`
invariant) and that the original 0.807 → 0.265 numbers are reproduced.
