# Assignment 4 -- Distributed block matrix multiplication with PySpark (local mode)

Author: June Argoitia -- BIG DATA 2026-27, Grado en Ciencia e Ingenieria de Datos, ULPGC.

**Research question.** How does a Spark block matrix multiplication scale with the number of worker slots in
`local[k]` mode, and how large are the framework costs compared with the arithmetic?

> **Environment label.** All measurements use Spark `local[k]`: *k task slots inside one JVM on one Windows laptop*
> (AMD Ryzen 3 3200U, 2 physical cores / 4 logical processors, 6.9 GiB RAM). They show framework and process overhead.
> They say **nothing** about network performance or multi-machine memory capacity.

## Result in one paragraph
All 135 measured runs finished and match the Assignment 3 checksums. Strong scaling was negative: the Spark time grew
almost linearly with k (speedup S_4 = 0.27-0.42, efficiency <= ~0.10), and Spark was slower than single-process
blocked NumPy at every size (about 3x at n = 2000, k = 1). At n = 400 (arithmetic: 0.06 s) a job costs 10.6-11.5 s per
worker slot, so framework overhead dominates. The evidence is consistent with PySpark starting a Python process per
task on Windows; that cause was **not** isolated. See the report (`report/main.tex`) for details and limitations.

## Method in brief
1. Driver generates int64 matrices A, B (Xorshift32, seed 42, values 1..10; identical to Assignment 3) and splits them into
   blocks of size `b = ceil(n / r)`, r in {4, 12}.
2. Records `(k, (i, A_ik))` and `(k, (j, B_kj))` -> `parallelize` -> `cogroup` by the inner index k -> `flatMap` block
   products (NumPy int64) -> `reduceByKey` (sum) -> `collect`; the driver assembles C.
3. Partitions = `min(blocks per dimension, k)`. Parallelism is bounded by `S_k <= nb / ceil(nb / k)`.
4. Baselines: NumPy `a @ b` (1 thread), blocked NumPy in one process (same blocks, no Spark), and the Assignment 3
   C/OpenMP results (float64, same machine, same logical inputs).
5. Correctness: 11 pytest tests; every run is checked against the reference (full matrix for n = 400, trace + total sum for
   n = 1000, 2000) and against the Assignment 3 checksums (`data/a3_checksums.json`).
6. Protocol: 5 measured repetitions per configuration, each in a fresh process (fresh JVM) after 1 warm-up in the same
   process; randomised run order (seed 42); 15 s pause between runs; 600 s timeout per run; median and IQR.
7. Timing boundary (main metric `spark_action_s`): `parallelize` -> end of `collect`. JVM/session set-up (`setup_s`,
   ~16 s) is reported separately; block splitting and assembly are outside the main metric. Memory = peak RSS of the whole
   process tree (driver Python + JVM + Python workers), sampled every 50 ms. Shuffle bytes come from the Spark REST API
   (difference of two snapshots, so the warm-up is excluded). Overlapping times are never added.

## Repository layout
```
assignment_4/
  src/            block_matmul.py (blocked baseline), matrix_utils.py (generator, checksums, blocks),
                  spark_matmul.py (Spark implementation, RSS sampler), system_info.py
  scripts/        run_benchmark.py, summarize_results.py, plot_results.py, make_a3_checksums.py, make_report_tables.py
  tests/          test_correctness.py, test_spark_matmul.py
  data/           a3_checksums.json (from Assignment 3);  data/cache/ is generated and git-ignored
  results/tables/ benchmark_raw.csv (one row per run), benchmark_summary.csv, system_info.json
  results/figures/ six PNG figures
  report/         main.tex (Overleaf project), tables/ (generated), figures/ (copies of results/figures)
  requirements.txt, requirements-lock.txt
```
It reuses Assignment 3 (`../assignment_3`): the generator definition and the reference checksums.

## Requirements
* Python 3.10+ and a **Java JDK** (tested with OpenJDK 25.0.2; PySpark officially targets 17/21).
* `pip install -r requirements.txt` (exact versions used: `requirements-lock.txt`; PySpark 4.3.0).
* **Windows:** keep the project in a path with **only ASCII characters** (no accents or `n-tilde`); otherwise Spark fails
  with `JAVA_GATEWAY_EXITED` / `ClassNotFoundException: SparkSubmit`.

## How to run (Windows PowerShell, from `assignment_4/`)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts\make_a3_checksums.py                 # data\a3_checksums.json from ..\assignment_3\results
python -m pytest -q tests                           # 11 tests, a few minutes

# pilot (about 10 minutes)
python scripts\run_benchmark.py --sizes 400 --repetitions 1 --pause-s 0 --output-csv results\pilot\raw.csv

# full campaign used in the report: 135 runs, about 2.6 h; do not use the computer meanwhile
python scripts\run_benchmark.py --sizes 400,1000,2000 --workers-list 1,2,4 --pause-s 15
#   add --resume (same arguments) to continue an interrupted campaign

python scripts\summarize_results.py                 # results\tables\benchmark_summary.csv
python scripts\plot_results.py                      # results\figures\*.png
python scripts\make_report_tables.py                # report\tables\*.tex + key_numbers.json
```
On Linux/macOS the same commands work with `/` instead of `\` and `source .venv/bin/activate`.
The report is built from `report/` (copy `results/figures/*.png` to `report/figures/`; upload the folder to Overleaf or
run `latexmk -pdf main.tex` inside `report/`). Defaults of `run_benchmark.py`: block ratios 4,12; 5 repetitions;
1 warm-up; driver memory 2g.

## Raw data columns (`benchmark_raw.csv`)
`method`, `n`, `block_size`, `workers`, `repetition`, `num_partitions`, `warmup_runs_before`, `setup_s`, `spark_action_s`,
`end_to_end_s`, `peak_rss_mb`, `rest_shuffle_read_bytes`, `rest_shuffle_write_bytes`, `rest_stage_run_time_ms`, checksums
(`trace`, `total_sum`), `verification_mode`, `verified_exact`, `matches_a3_checksum`, `status`. Numeric type is always int64.

## Limitations
Single machine, local mode, Windows; no network or memory-capacity test; 2 physical cores (k = 4 uses SMT);
k = 3 and n > 2000 not run; no weak scaling; int64 here versus float64 in Assignments 1-3; for n >= 1000 correctness uses
checksums, not the full matrix; the cause of the per-slot overhead is a hypothesis.

## Generative AI disclosure
Tool: Claude (Anthropic). Purpose: code and results review, debugging, and help writing scripts, tests, this README and the
report. Affected parts: the Assignment 4 benchmark and analysis scripts, parts of `src/`, the tests, this README, the report
text/LaTeX, and the review and README of Assignment 3. I ran all measurements myself and am responsible for the code,
the measurements and the conclusions.
