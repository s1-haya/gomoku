# Python Performance Profiling with cProfile

## 1. What is cProfile?

`cProfile` is a built-in Python profiler that measures how often functions are called and how much time they consume during program execution. It helps developers identify performance bottlenecks and prioritize optimization based on measured data rather than assumptions.

No additional installation is required.

## 2. How to use cProfile

Run a Python script:

``` bash
python -m cProfile -s cumulative main.py
```

Run Gomoku as a module from the repository root:

``` bash
python -m cProfile -s cumulative -m srcs.main_loop
```

Save the profiling results:

``` bash
python -m cProfile -o profile.prof -m srcs.main_loop
```

Open the saved results using `pstats`:

``` bash
python -m pstats profile.prof
```

## 3. Understanding profiling parameters

| Parameter                   | Meaning                                                                                                               |
|-----------------------------|-----------------------------------------------------------------------------------------------------------------------|
| `ncalls`                    | Total number of function calls. For recursive functions, total calls / primitive (non-recursive) calls are displayed. |
| `tottime`                   | Time spent inside the function itself, excluding its callees.                                                         |
| First `percall`             | `tottime / total calls`.                                                                                              |
| `cumtime`                   | Cumulative time spent in the function and its callees.                                                                |
| Second `percall`            | `cumtime / primitive calls`.                                                                                          |
| `filename:lineno(function)` | Source file, line number and function name.                                                                           |

All time columns are measured in seconds. Small per-call values may be rounded to `0.000`.

### Internal time vs. cumulative time

Suppose function A performs one second of its own work, calls function B for three seconds and function C for two seconds.

``` text
function A (cumtime: 6 s)
├── Own processing (tottime: 1 s)
├── function B (3 s)
└── function C (2 s)
```

A high `cumtime` identifies an expensive processing path. A high `tottime` identifies expensive work inside a function. Do not add cumulative times of parent and child functions because they overlap.

## 4. Useful pstats commands

| Command                      | Purpose                                            |
|------------------------------|----------------------------------------------------|
| `sort cumulative`            | Sort by cumulative time.                           |
| `sort time`                  | Sort by internal time.                             |
| `sort calls`                 | Sort by call frequency.                            |
| `stats 20`                   | Display the top 20 entries in the current order.   |
| `stats check_three_double`   | Filter entries by function name.                   |
| `callers _extract_line`      | Identify functions that call `_extract_line`.      |
| `callees check_three_double` | Identify functions called by `check_three_double`. |
| `quit`                       | Exit the statistics browser.                       |

## 5. How to identify performance bottlenecks

1.  Sort by `cumtime` to identify expensive subsystems.
2.  Sort by `tottime` to identify expensive function bodies.
3.  Examine `ncalls` and `percall` to distinguish excessive call frequency from expensive individual operations.
4.  Use `callers` and `callees` to investigate the root cause.
5.  Optimize one component at a time and measure again under the same conditions.

The fundamental relationship is:

``` text
Total internal time = Number of calls × Average internal time per call
```

Reducing unnecessary computations can be more effective than making each computation faster.

## 6. Case study: Gomoku AI

The following results were collected during a game containing 20 AI searches at depth 2, with cProfile enabled.

| Function             |    ncalls | tottime (s) | cumtime (s) |
|----------------------|----------:|------------:|------------:|
| `get_move`           |        20 |       0.004 |     180.264 |
| `_minimax`           | 8541/1244 |       0.054 |     175.818 |
| `is_legal_move`      |    100716 |       0.184 |     150.613 |
| `check_three_double` |    100755 |       7.559 |     150.239 |
| `_extract_line`      |  11284560 |      85.185 |     132.392 |
| `score_board`        |      6976 |       0.005 |      19.336 |

The main observed bottleneck is double-three validation. `_extract_line` was called more than 11 million times, consuming 85.185 seconds of internal time, or approximately 7.55 microseconds per call.

The ratio of line extractions to double-three checks is exactly 112, matching the number of horizontal, vertical and diagonal lines on a 19 × 19 board. This suggests repeated full-board scanning. Confirm the call relationships and implementation before changing the algorithm.

The proposed optimization is to reduce unnecessary line extraction and investigate local or incremental validation. Capture-induced changes and all game rules must remain correctly handled. This optimization has not yet been measured.

## 7. Profile only the AI search

Profiling the entire game also measures rendering, event handling and FPS-related waiting. To isolate the AI, the following example assumes `ai` and `game_state` have already been initialized in a benchmark script:

``` python
import cProfile
import pstats

with cProfile.Profile() as profiler:
    move = ai.get_move(game_state)

profiler.dump_stats("ai_search.prof")
pstats.Stats(profiler).sort_stats("cumulative").print_stats(20)
```

## 8. Profiling vs. benchmarking

- **Profiling:** Why is the AI slow? Identify expensive functions and unnecessary calls.
- **Benchmarking:** How fast is the AI? Measure elapsed time, explored nodes, cutoffs, best score, completed depth, nodes per second and time per node.

cProfile introduces measurement overhead. Use ordinary, unprofiled benchmark runs on identical board positions and search settings to measure actual speedups and progress toward the 500 ms response-time and depth-10 goals.

## References

- [Python documentation: The Python Profilers](https://docs.python.org/3/library/profile.html)
