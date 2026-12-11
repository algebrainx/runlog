# runlog

[![test](https://github.com/algebrainx/runlog/actions/workflows/test.yml/badge.svg)](https://github.com/algebrainx/runlog/actions/workflows/test.yml)

A zero-dependency, local experiment tracker for ML engineers. One Python file, no server, no account.
Every run is a folder inside `.runlog/` that you can commit, grep, or ignore.

Its main trick: `runlog compare A B` answers **"why do these two runs differ?"** - parameters,
metrics, git commit, uncommitted changes, installed packages, Python and GPU, side by side.

## Why

You trained something good last Tuesday and now cannot reproduce it. Was it the learning rate? A
different commit? A `pip install` in between? Heavy trackers solve this with servers and logins;
a spreadsheet solves it with discipline you will not keep. runlog records the boring facts
automatically and gives you one command to diff them.

## Quickstart (30 seconds)

```bash
# 1. copy runlog.py next to your code
# 2. wrap any command, no code changes needed:
python runlog.py wrap --param lr=0.1 --parse "loss=(?P<loss>[\d.]+)" -- python train.py --lr 0.1
python runlog.py wrap --param lr=0.3 --parse "loss=(?P<loss>[\d.]+)" -- python train.py --lr 0.3

python runlog.py ls
python runlog.py summary         # compact overview: status counts, time, per project, latest runs
```

```
id                    project         status    time  params                     last metrics
--------------------  --------------  --------  ----  -------------------------  -------------------------------------------------
20261204-152339-66b9  toy-regression  finished  0.9s  lr=0.1, epochs=5, seed=42  loss=0.4714, val_acc=0.8115, best_val_acc=0.8115
20261204-152341-911f  toy-regression  finished  0.9s  lr=0.3, epochs=8, seed=42  loss=0.01392, val_acc=0.9944, best_val_acc=0.9944
```

(Output of `examples/train_example.py`.) Run IDs can be abbreviated to any unique prefix.

## Library

```python
from runlog import Run

with Run("my-project", params={"lr": 1e-3, "seed": 42}, tags=["baseline"]) as run:
    for step in range(100):
        run.log(loss=0.5, step=step)       # one line in metrics.jsonl per call
    run.log(val_acc=0.9)                    # step defaults to a counter
    run.set_summary(best_val_acc=0.91)      # overrides "final" in ls/compare/export
    run.save_artifact_path("model.pt")      # stores path + sha256 + size, not the file
```

If the block raises, the run is marked `failed` and the traceback is stored; the exception propagates.

Decorator / helper form:

```python
import runlog

@runlog.track("my-project", lr=1e-3, seed=42)   # keyword args become params
def train():
    runlog.log(loss=0.4)                         # logs to the active run
    return {"val_acc": 0.9}                      # numeric dict -> summary

with runlog.track("my-project", lr=1e-3) as run:  # also works as a context manager
    run.log(loss=0.4)
```

Storage directory: `Run(..., root="path")`, else `$RUNLOG_DIR`, else `./.runlog`.

## CLI

| Command | What it does |
|---|---|
| `ls [--project P] [--tag T] [--status S]` | table of runs: id, project, status, time, key params, last metrics |
| `show ID` | full detail of one run (params, metrics, git, env, artifacts, error) |
| `compare A B` | param diff, final and best metric deltas, git/env diff |
| `best --metric M --min\|--max [--project P] [--top N]` | rank runs by a metric |
| `tail ID [-n N]` | latest logged metric lines |
| `export [--csv FILE]` | one row per run: flattened params + final metrics (stdout if no file) |
| `gc --mark-crashed` | persist `status=crashed` for runs that were hard-killed (see below) |
| `rm ID` | delete a run |
| `wrap [--project P] [--param k=v] [--tag T] [--parse REGEX] -- CMD...` | run any command as a tracked run |

Global option: `--root DIR`. Run `python runlog.py <cmd> -h` for details.

`wrap` records exit code, status (`failed` on non-zero), duration and the last 20 output lines.
Named groups in `--parse` become metrics: `--parse "loss=(?P<loss>[\d.]+)"` logs `loss` for every
matching output line (numbers are converted to float). The child process gets `RUNLOG_RUN_ID` in its environment.

Colors are used only on a TTY and `NO_COLOR` is respected. Output is UTF-8 on Windows too.

## Crashed runs

While a `Run` is active, a background thread touches `heartbeat` in the run directory every
5 seconds (`Run(..., heartbeat=SECONDS)` or `RUNLOG_HEARTBEAT=SECONDS`; `0` disables it).
A run whose status is still `running`, whose heartbeat is older than 3x its interval and, if it was started
on this host, whose pid no longer exists, is shown as `crashed` by `ls`, `show` and `--status crashed`.
This detection is read-only; `runlog gc --mark-crashed` writes `status=crashed` into `meta.json`.
A process that is stalled but alive (for example suspended) is not flagged. Runs from older versions have no heartbeat and are never flagged.

## What is stored

```
.runlog/runs/20261204-152339-66b9/
  meta.json       id, project, params, tags, status, error, start/end/duration, command,
                  script, summary, artifacts, git {commit, branch, dirty, diff_hash},
                  python, platform, pip {hash, count}, gpus, seed env vars
  heartbeat       touched every few seconds while the run is active (mtime is what counts)
  metrics.jsonl   {"ts": ..., "step": 3, "values": {"loss": 0.41}} per log call
```

Writes to `meta.json` are atomic (temp file + rename). `metrics.jsonl` is append-only, and every run gets
its own directory with a unique random suffix, so parallel processes do not clobber each other.
The pip hash comes from `python -m pip freeze`, GPU names from `nvidia-smi` - both are skipped silently if unavailable.

## compare example

```
$ python runlog.py compare 20261204-1523-66b9 20261204-1541-911f
A = 20261204-152339-66b9  [toy-regression, finished]
B = 20261204-152341-911f  [toy-regression, finished]

Parameters (2 differ, 1 identical)
param   A    B
------  ---  ---
epochs  5    8
lr      0.1  0.3

Metrics (final = last logged or summary; best = min for loss/error-like names, else max)
metric   final A  final B  delta             best A  best B   delta
-------  -------  -------  ----------------  ------  -------  ----------------
loss     0.4714   0.01392  -0.4574 (-97.0%)  0.4714  0.01392  -0.4574 (-97.0%)
val_acc  0.8115   0.9944   +0.183 (+22.5%)   0.8115  0.9944   +0.183 (+22.5%)

Environment / code
field            A           B
---------------  ----------  ----------
git commit       3f9a1c07d2  b81e44a0c9
git dirty        false       true
git diff hash    -           5c2e0a91b7
pip freeze hash  9d41f0aa12  e07b33c8f5

Note: different git commits: code changed between runs; uncommitted changes differ; installed packages differ.
```

(The Environment block above is illustrative; in the demo runs both used the same code, so it printed "identical".)

## runlog vs. MLflow / W&B

- MLflow and W&B give you dashboards, team sharing, model registries and hosted storage; runlog gives you none of that.
- runlog needs no server, account, network or install, and its data is plain JSON you can diff and commit.
- Pick runlog for solo work, small teams and "what changed between these two runs?"; pick the others when you need a shared UI.

## Limitations

- No UI and no plots; it is a CLI and a JSON folder.
- "Best" metric direction is guessed from the name (`loss`, `err`, `mse`... = lower is better) in `compare`; `best` takes explicit `--min/--max`.
- Artifacts are referenced (path, hash, size), not copied or versioned.
- `pip freeze` adds roughly a second at run start; pass `capture_env=False` to `Run` to skip git/pip/GPU capture.
- Git info is taken from the current working directory. Hard-killed runs are detected through the heartbeat (see above); detection needs up to 3 heartbeat intervals and cannot check pids of other hosts.
- Concurrency safety relies on separate run directories and atomic renames; it is not designed for network filesystems.

## Development

```bash
python -m unittest discover -s tests
```

Python 3.8+, standard library only. MIT licensed. https://github.com/algebrainx/runlog

## Docker

A ready-made image is published on the GitHub Container Registry:

```sh
docker run --rm -v "$PWD:/work" ghcr.io/algebrainx/runlog ls
```

The image contains only Python and this tool, runs as a non-root user and needs no network access.

**Windows:** in PowerShell write `${PWD}` instead of `$PWD`. In Git Bash set `MSYS_NO_PATHCONV=1` and mount `$(pwd -W)`, otherwise Docker may mount an empty folder.
Build it yourself with `docker build -t runlog .`.
