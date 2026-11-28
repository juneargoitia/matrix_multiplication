# Assignment 3 – Parallel Matrix Multiplication with OpenMP

BIG DATA · Grado en Ciencia e Ingeniería de Datos · ULPGC · 2026-2027

**Research question.** How do the number of threads `p` and the memory-access strategy (`ikj` loop
reordering vs. cache tiling) affect the runtime, speedup, parallel efficiency and memory use of a
shared-memory OpenMP dense matrix multiplication, for matrix sizes n = 100 … 2000, and when does the
parallel version beat an equivalent sequential baseline?

All numbers in this repository were measured on one machine (details in
[`environment.md`](environment.md)): **AMD Ryzen 3 3200U** (2 physical cores, 4 logical processors),
6.9 GiB RAM, Windows 11, GCC 16.1.0 (MSYS2). The optional vectorisation extension was **not** studied.

**Reused from earlier assignments.** The `ikj` loop reordering and the tiled kernel come from
Assignment 2, and the input generator (Xorshift32, seed 42, three draws per cell) is the one used in
Assignments 1–2. They are re-implemented here in `src/common.h` with OpenMP added; nothing is imported from
the other folders.

---

## 1. Repository layout

```
assignment_3/
├── src/
│   ├── common.h            Xorshift32 generator, matrix allocation, peak-memory query, and the two kernels
│   │                       (ikj and tiled), each with an OpenMP branch and a serial branch (#ifdef _OPENMP)
│   ├── run_matmul.c        command-line runner: one multiplication, one timed run, one output line
│   └── test.c              correctness tests (built twice: with and without OpenMP)
├── scripts/
│   ├── benchmark.py        experiment driver (runs every configuration, writes the raw CSV incrementally)
│   ├── make_report_assets.py   summary.csv, tables and figures from the raw CSV
│   ├── collect_environment.py  writes environment.md
│   └── validate_numpy.py   independent NumPy reference values used by the tests
├── results/
│   ├── raw_data_detailed.csv   every run, including warm-ups (980 rows, all with Status = OK)
│   ├── summary.csv             median, quartiles, IQR, speedup, efficiency, overhead, memory per configuration
│   ├── tables/                 CSV and LaTeX tables
│   └── *.png                   figures (runtime, speedup/efficiency, by-size plots, 1-thread overhead)
├── environment.md          hardware and software of the measurement machine
├── requirements.txt        Python packages (versions used are listed in environment.md)
├── Makefile
└── README.md
```

---

## 2. Requirements

| Component | Used |
|---|---|
| OS | Windows 11 (the runner uses `windows.h` / `psapi.h` for peak memory, so it builds on Windows only) |
| C compiler | GCC 16.1.0 (MSYS2), with `libgomp` for OpenMP |
| Build tool | `mingw32-make` (from MSYS2) |
| Python | 3.13, packages in `requirements.txt` (numpy, pandas, matplotlib, psutil) |

Python is used only outside the timed region: NumPy to compute reference values, pandas/matplotlib for the
analysis, `psutil` to read the machine topology.

---

## 3. Build, test and run

From the `assignment_3/` folder:

```bash
pip install -r requirements.txt
mingw32-make            # builds run_matmul_seq.exe, run_matmul_omp.exe, test_seq.exe, test_omp.exe
mingw32-make check      # runs both test suites; each must end with "SUCCESS"
```

If `mingw32-make` is not on the `PATH`, the same four binaries can be built directly:

```bash
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off src/run_matmul.c -o run_matmul_seq.exe -lpsapi
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off -fopenmp src/run_matmul.c -o run_matmul_omp.exe -lpsapi
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off src/test.c -o test_seq.exe -lpsapi
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off -fopenmp src/test.c -o test_omp.exe -lpsapi
```

Reference values, environment record, benchmark and analysis:

```bash
python scripts/validate_numpy.py        # trace 124175 and sum 7926400 for n = 64 (used by the tests)
python scripts/collect_environment.py   # writes environment.md
python scripts/benchmark.py             # full experiment, writes results/raw_data_detailed.csv (~40 min)
python scripts/make_report_assets.py    # summary.csv, tables/ and figures in results/
```

Useful options of `benchmark.py`: `--sizes`, `--reps`, `--timeout`, `--cooldown`, `--results-dir`
(e.g. `python scripts/benchmark.py --sizes 200 400 --reps 3 --results-dir results_test` for a quick pilot).
Run a single configuration by hand with `run_matmul_omp.exe <n> <ikj|tile> <threads> [block]`.

---

## 4. Experimental design

| Parameter | Configuration |
|---|---|
| **Algorithms** | `ikj`: i-k-j loop order (skips `A[i][k] == 0`). `tile`: the same arithmetic blocked with B = 64 over (ii, kk, jj). |
| **Baseline** | The *same source* compiled **without** `-fopenmp` (`run_matmul_seq.exe`): a serial branch instead of the OpenMP pragmas. Same algorithm, type, storage and inputs as the parallel build. |
| **Numeric type / storage** | IEEE `double`, row-pointer storage (`double **`, one `malloc` per row). |
| **Inputs** | Xorshift32, seed 42, three draws per cell: A is dense with integer values 1…10; B uses the same value range with sparsity p = 0 (dense). The same matrices are produced for every method and thread count. Integer-valued entries keep every sum exact in `double` (all sums < 2^53), so results do not depend on the summation order. |
| **Sizes** | n ∈ {100, 200, 400, 800, 1000, 1500, 2000}; dense n×n matrices. |
| **Threads** | Sequential build, and OpenMP build with p ∈ {1, 2, 3, 4, 6, 8}. Machine: 2 physical cores, 4 logical processors, so p = 6 and 8 are **oversubscribed** and labelled so in the data. Strong scaling: n is fixed while p grows. |
| **OpenMP control** | The thread count is set per run with `num_threads(p)` (not through an environment variable); `OMP_NUM_THREADS` is removed from the environment and `OMP_DYNAMIC=FALSE`. The program reports `ActualThreads` and the driver marks any run whose actual count differs from the requested one (`THREAD_MISMATCH`). Loop schedule: `static`, fixed in the source. Thread affinity is **not** controlled (`OMP_PROC_BIND` / `OMP_PLACES` unset). No numerical library is used in the timed code, so no library creates internal threads. |
| **Parallelisation** | `ikj`: parallel for over the rows of C. `tile`: parallel for over block rows (⌈n/64⌉ work units). Zeroing of C is done in parallel inside the same parallel region. |
| **Timed region** | One multiplication, **including** the zeroing of C and the OpenMP region start-up. Allocation, input generation and checksum computation are outside. Timer: `clock_gettime(CLOCK_MONOTONIC)`. The result is consumed: trace and full sum of C are computed and printed. |
| **Warm-up** | Each process runs one untimed multiplication before the timed one. In addition, repetition 0 of every configuration is a warm-up and is excluded from the statistics (it stays in the raw CSV with `IsWarmup = Yes`). |
| **Repetitions** | 10 repetitions per configuration and size: 1 warm-up + **9 measured**. Each repetition is a separate process. |
| **Order and cooling** | In every repetition the 98 (configuration, size) tasks are run in a random order (seeded with `42 + repetition`, stored in `ShuffleOrderIndex`), and the driver waits `--cooldown` seconds (default 30) between repetitions. After the run it prints a drift check (median time relative to the first measured repetition). |
| **Timeout** | 60 s per process. No run timed out. |
| **Statistics** | Median and IQR (Q75 − Q25) of the 9 measured runs. S(p) = median T_seq / median T_p (same size and variant, sequential build as reference); E(p) = S(p) / p. The 1-thread overhead is T(omp, p=1) / T(seq) − 1. |
| **Memory metric** | Peak working set of the whole process (`PeakWorkingSetSize` from `GetProcessMemoryInfo`), in KB. It includes the three matrices, the pointer arrays and the runtime. It is compared with the array footprint 3·8·n² bytes. |
| **Compiler flags** | `-O3 -std=c11 -Wall -Wextra -ffp-contract=off` (+ `-fopenmp` for the OpenMP builds). |

### Raw data columns

`Size, Build (seq|omp), Method, Variant (ikj|tile), BlockSize, RequestedThreads, ActualThreads, Repetition,
ShuffleOrderIndex, IsWarmup, TimeSeconds, PeakMemoryKB, ChecksumTrace, ChecksumFull, Status`.
`Status` is `OK`, `TIMEOUT`, `SKIPPED_AFTER_TIMEOUT`, `PARSE_ERROR`, `THREAD_MISMATCH_…`, `CHECKSUM_MISMATCH` or an error.
In the committed data all 980 rows are `OK`.

### Correctness validation

1. **Test suite (`src/test.c`, built with and without OpenMP).** The reference is an independent i-j-k triple loop. Checks:
   the 2×2 case computed by hand; identity (A·I = A) and zero (A·0 = 0) for both variants and p ∈ {1, 2, 3, 4, 8};
   sizes n ∈ {1, 3, 7, 65, 70} with p ∈ {1, 2, 3, 4, 8} and block sizes {1, 16, 64} (repeated runs, with C filled
   with garbage before each call); trace and full sum for n = 64 against NumPy (124175 and 7926400);
   and that the OpenMP runtime really delivers the requested thread count. Tolerance 1e-9 (absolute); results are
   exact for integer-valued inputs, so the tolerance is only a safety margin.
2. **Checksums in every benchmark run.** The full sum of C is compared with the first value seen for the same n
   (relative tolerance 1e-6); because all values are exact, any difference would indicate a race condition or a bug.

---

## 5. Results

Figures are in `results/`, tables in `results/tables/`. Medians of 9 runs; variability is the IQR relative to the
median (RelIQR).

**Sequential baselines.** `ikj` reaches 4.9–6.6 GFLOP/s for n ≤ 400 and drops to about 3.3 GFLOP/s for n ≥ 800;
`tile` stays at about 4.1 GFLOP/s for n ≥ 800.

**Speedup S(p) at n = 2000**

| p | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| `ikj` | 1.01 | 1.57 | 1.51 | 1.68 | 1.71 | 1.67 |
| `tile` | 1.07 | 1.60 | 1.63 | 1.72 | 1.75 | 1.77 |

* **Scaling.** At p = 2 (the two physical cores) efficiency is 0.77–0.87 for n ≥ 200 (`ikj` n = 800: 0.86). Going to
  p = 4 (SMT) adds little: the best speedups are 2.15 (`ikj`, n = 800, p = 8) and 2.14 (`ikj`, n = 1000, p = 4);
  for n ≥ 1500 both variants stay at 1.7–1.8. Efficiency at p = 4 is 0.42–0.54 for n ≥ 800.
* **Oversubscription (p = 6, 8).** No gain over p = 4: the medians at p = 4, 6 and 8 differ by less than the variability
  (n = 2000, `ikj`: 2.90 s, 2.85 s, 2.93 s).
* **`tile` at small n.** Its parallelism is limited to ⌈n/64⌉ block rows (2 for n = 100, 4 for n = 200, 7 for n = 400),
  and speedups for n = 100 stay at or below 1.27.
* **Overhead with one thread.** For `ikj` the OpenMP build with p = 1 is between −0.9 % and +6.2 % slower than the
  sequential build (below 1.3 % for n ≥ 1000). For `tile` it is **faster** than the sequential build for most sizes
  (−2 % to −21 %; −6.8 % and −8.3 % for n = 2000 and 1500, larger than the variability of 4–6 %). This is
  unexplained here: the arithmetic is identical, so it points to a difference in the code generated for the two builds;
  it was not investigated (no assembly or counter inspection), so it is not claimed as a real parallel "gain".
* **Memory.** At n = 2000 the peak working set is 102 536 KB (sequential) and 103 072 KB (OpenMP, p = 8), against
  93 750 KiB of matrix data (3·8·n²). Threads add well under 1 MB because all matrices are shared.

---

## 6. Limitations

* **Variability.** The median RelIQR is about 20 % at n = 100 and about 6 % for n ≥ 800; 49 % of all configurations
  exceed 10 %. Differences smaller than about 10 % should not be interpreted, and results for n ≤ 200 (runs of
  milliseconds, process start-up) are indicative only. The drift check shows the runs becoming up to 13 % slower
  relative to the first measured repetition (median over configurations), so some thermal or power effect remains
  despite the cooling pauses. The power plan recorded in `environment.md` is "Balanced".
* **One machine, 2 physical cores.** The scaling ceiling of about 1.7–2.1 and the weak gain from SMT are consistent with
  shared execution units and memory bandwidth, but no hardware counters were used, so these explanations are hypotheses.
  Cache sizes were not recorded.
* **Affinity** was left to the operating system.
* **Timing boundary.** Speedups refer to the multiplication including zeroing of C and OpenMP start-up; allocation and
  input generation are excluded, so they are not end-to-end speedups of the whole program.
* **Vectorisation** was not studied as a separate factor; both builds are compiled with `-O3`, which allows GCC's
  automatic vectorisation, and its effect was not measured separately.

---

## 7. Generative AI disclosure

Course policy: AI tools may support explanation, planning, debugging or language revision; the student must disclose
the tool, purpose and affected parts of the work.

* **Tool:** Claude (Anthropic).
* **Purpose and affected parts:** planning the experimental design; reviewing the code and scripts over several rounds
  and reporting defects; writing corrected versions of `src/common.h`, `src/run_matmul.c`, `src/test.c`, the `Makefile`,
  `scripts/benchmark.py`, `scripts/make_report_assets.py`, `scripts/collect_environment.py` and
  `scripts/validate_numpy.py`; and drafting this README.
* **What the AI did not do:** no measurement in this repository was produced by an AI tool. All timings in `results/`
  come from running `scripts/benchmark.py` on my own laptop (see `environment.md`); the AI only ran short test runs in its
  own sandbox to check that the code works, and those data are not part of the results.
* **Responsibility:** I ran the tests and the experiments, and I am responsible for understanding the code, validating
  the measurements and defending the conclusions.
