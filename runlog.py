#!/usr/bin/env python3
"""runlog - a zero-dependency, local-first experiment tracker.

Library:
    from runlog import Run
    with Run("proj", params={"lr": 1e-3}) as run:
        run.log(loss=0.5, step=1)

CLI:
    python runlog.py ls | summary | show | compare | best | tail | export | gc | rm | wrap

Everything lives in a ``.runlog/`` folder (override with RUNLOG_DIR or root=).
Python 3.8+, standard library only.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import secrets
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime

__version__ = "0.1.0"
__all__ = ["Run", "track", "log", "load_runs", "load_metrics", "main"]

HEARTBEAT_FILE = "heartbeat"
DEFAULT_HEARTBEAT = 5.0
STALE_FACTOR = 3

SEED_VARS = ("PYTHONHASHSEED", "SEED", "RANDOM_SEED", "CUDA_VISIBLE_DEVICES")

# ----------------------------------------------------------------- helpers


def default_root():
    return os.environ.get("RUNLOG_DIR") or os.path.join(os.getcwd(), ".runlog")


def _atomic_write(path, text):
    tmp = "%s.%d.%s.tmp" % (path, os.getpid(), secrets.token_hex(3))
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def _dumps(obj, **kw):
    return json.dumps(obj, default=str, ensure_ascii=False, **kw)


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _cmd(args, cwd=None, timeout=20):
    """Run a command, return stdout text or None on any failure."""
    try:
        p = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout.decode("utf-8", "replace")


def _git_info(cwd):
    commit = _cmd(["git", "rev-parse", "HEAD"], cwd)
    if commit is None:
        return None
    branch = (_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd) or "").strip()
    status = _cmd(["git", "status", "--porcelain"], cwd) or ""
    diff = _cmd(["git", "diff", "HEAD"], cwd) or ""
    return {
        "commit": commit.strip(),
        "branch": branch,
        "dirty": bool(status.strip()),
        "diff_hash": _sha256_text(diff)[:16] if diff else None,
    }


def _pip_info():
    out = _cmd([sys.executable, "-m", "pip", "freeze"], timeout=60)
    if out is None:
        return None
    lines = sorted(l.strip() for l in out.splitlines() if l.strip())
    return {"hash": _sha256_text("\n".join(lines))[:16], "count": len(lines)}


def _gpu_info():
    out = _cmd(["nvidia-smi", "--query-gpu=name,memory.total",
                "--format=csv,noheader"], timeout=10)
    if not out:
        return []
    return [l.strip() for l in out.splitlines() if l.strip()]


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _rel_script(cwd):
    argv0 = sys.argv[0] if sys.argv and sys.argv[0] else None
    if not argv0 or argv0 in ("-c", "-m"):
        return None
    try:
        return os.path.relpath(os.path.abspath(argv0), cwd).replace("\\", "/")
    except ValueError:
        return os.path.abspath(argv0)


def _pid_alive(pid):
    """True/False if the pid can be checked on this OS, None if unknown."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = ctypes.c_void_p
            h = k32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
            if not h:
                # 5 = access denied: the process exists but is not ours
                return True if ctypes.GetLastError() == 5 else False
            try:
                code = ctypes.c_ulong()
                if not k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code)):
                    return None
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(ctypes.c_void_p(h))
        except Exception:
            return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def _heartbeat_interval(value):
    if value is None:
        env = os.environ.get("RUNLOG_HEARTBEAT")
        try:
            value = float(env) if env else DEFAULT_HEARTBEAT
        except ValueError:
            value = DEFAULT_HEARTBEAT
    return max(float(value), 0.0)


def heartbeat_state(meta, now=None):
    """Return (crashed, last_heartbeat_ts) for a run loaded from disk.

    A run is considered crashed when its status is ``running``, its heartbeat
    file is older than 3x the run's heartbeat interval, and - if the run was
    started on this host - its pid no longer exists. Runs without a heartbeat
    file (older runlog versions, or heartbeat disabled) are never flagged.
    """
    if meta.get("status") != "running" or not meta.get("heartbeat_interval"):
        return False, None
    d = meta.get("_dir")
    try:
        last = os.path.getmtime(os.path.join(d, HEARTBEAT_FILE))
    except (OSError, TypeError):
        return False, None
    age = (time.time() if now is None else now) - last
    if age <= STALE_FACTOR * float(meta["heartbeat_interval"]):
        return False, last
    if meta.get("host") == platform.node() and _pid_alive(meta.get("pid")) is True:
        return False, last  # stalled but still alive (e.g. suspended)
    return True, last


# --------------------------------------------------------------------- Run

_stack = []


class Run:
    """One tracked run. Use as a context manager or call finish() yourself."""

    def __init__(self, project, params=None, tags=None, root=None,
                 command=None, capture_env=True, heartbeat=None):
        self.project = str(project)
        self.params = dict(params or {})
        self.tags = list(tags or [])
        self.root = os.path.abspath(root or default_root())
        self.summary = {}
        self.artifacts = []
        self._command = command
        self._capture_env = capture_env
        self._step = 0
        self._t0 = time.monotonic()
        self.status = "running"
        self.error = None
        self.exit_code = None
        self._finished = False
        self._meta_extra = {}
        self._end = None
        self._duration = None
        self.heartbeat_interval = _heartbeat_interval(heartbeat)
        self._hb_stop = threading.Event()
        self._hb_thread = None

        runs_dir = os.path.join(self.root, "runs")
        os.makedirs(runs_dir, exist_ok=True)
        for _ in range(200):
            self.id = "%s-%s" % (datetime.now().strftime("%Y%m%d-%H%M%S"),
                                 secrets.token_hex(2))
            self.dir = os.path.join(runs_dir, self.id)
            try:
                os.mkdir(self.dir)
                break
            except FileExistsError:
                continue
        else:  # pragma: no cover
            raise RuntimeError("could not allocate a unique run directory")
        self.start = _now_iso()
        self._env = self._collect_env()
        self._write_meta()
        self._start_heartbeat()

    # -- context manager
    def __enter__(self):
        _stack.append(self)
        return self

    def __exit__(self, et, ev, tb):
        if _stack and _stack[-1] is self:
            _stack.pop()
        if et is not None:
            text = "".join(traceback.format_exception(et, ev, tb))
            self.finish("failed", error=text[-4000:])
        else:
            self.finish("finished")
        return False

    # -- public API
    def log(self, step=None, **values):
        """Append one metrics line. ``step`` defaults to a running counter."""
        if step is None:
            self._step += 1
            step = self._step
        else:
            self._step = step
        line = _dumps({"ts": time.time(), "step": step, "values": values})
        # single write in append mode: atomic enough for concurrent appenders
        with open(os.path.join(self.dir, "metrics.jsonl"), "a",
                  encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    def set_summary(self, **values):
        self.summary.update(values)
        self._write_meta()

    def save_artifact_path(self, path):
        """Record path, sha256 and size of a file (the file is not copied)."""
        p = os.path.abspath(path)
        info = {"path": os.path.relpath(p, os.getcwd()).replace("\\", "/")
                if os.path.splitdrive(p)[0] == os.path.splitdrive(os.getcwd())[0]
                else p}
        if os.path.isfile(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            info["sha256"] = h.hexdigest()
            info["size"] = os.path.getsize(p)
        else:
            info["sha256"] = None
            info["size"] = None
        self.artifacts.append(info)
        self._write_meta()
        return info

    def finish(self, status="finished", error=None, exit_code=None):
        if self._finished:
            return
        self._finished = True
        self._stop_heartbeat()
        self._end = _now_iso()
        self._duration = time.monotonic() - self._t0
        self.status = status
        self.error = error
        self.exit_code = exit_code
        self._write_meta()

    # -- internals
    def _beat(self):
        p = os.path.join(self.dir, HEARTBEAT_FILE)
        try:
            if os.path.exists(p):
                os.utime(p, None)
            else:
                with open(p, "w", encoding="utf-8") as f:
                    f.write("%.3f\n" % time.time())
        except OSError:
            pass

    def _start_heartbeat(self):
        if not self.heartbeat_interval:
            return
        self._beat()

        def loop():
            while not self._hb_stop.wait(self.heartbeat_interval):
                self._beat()
        self._hb_thread = threading.Thread(target=loop, name="runlog-heartbeat",
                                           daemon=True)
        self._hb_thread.start()

    def _stop_heartbeat(self):
        self._hb_stop.set()
        t = self._hb_thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2)

    def _collect_env(self):
        cwd = os.getcwd()
        env = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "git": None, "pip": None, "gpus": [],
            "seed_env": {k: os.environ[k] for k in SEED_VARS if k in os.environ},
        }
        if self._capture_env:
            env["git"] = _git_info(cwd)
            env["pip"] = _pip_info()
            env["gpus"] = _gpu_info()
        return env

    def meta(self):
        cwd = os.getcwd()
        m = {
            "id": self.id, "project": self.project, "params": self.params,
            "tags": self.tags, "status": self.status, "error": self.error,
            "exit_code": self.exit_code,
            "start": self.start, "end": self._end,
            "duration": round(self._dur(), 3),
            "command": self._command or [sys.executable] + sys.argv,
            "script": _rel_script(cwd), "cwd": cwd,
            "summary": self.summary, "artifacts": self.artifacts,
            "pid": os.getpid(), "host": platform.node(),
            "heartbeat_interval": self.heartbeat_interval or None,
        }
        m.update(self._meta_extra)
        m.update(self._env)
        return m

    def _dur(self):
        if self._duration is not None:
            return self._duration
        return time.monotonic() - self._t0

    def _write_meta(self):
        _atomic_write(os.path.join(self.dir, "meta.json"),
                      _dumps(self.meta(), indent=2) + "\n")


def log(step=None, **values):
    """Log to the innermost active ``with Run(...)`` / ``track`` block."""
    if not _stack:
        raise RuntimeError("runlog.log() called outside of an active run")
    _stack[-1].log(step=step, **values)


class track:
    """``@track("proj", lr=1e-3)`` decorator or ``with track("proj", lr=1e-3) as run``.

    A decorated function that returns a dict of numbers has it stored as summary.
    Keyword args other than root/tags become params.
    """

    def __init__(self, project, root=None, tags=None, **params):
        self._project, self._root, self._tags, self._params = project, root, tags, params
        self._run = None

    def _new(self):
        return Run(self._project, params=self._params, tags=self._tags, root=self._root)

    def __enter__(self):
        self._run = self._new()
        return self._run.__enter__()

    def __exit__(self, et, ev, tb):
        return self._run.__exit__(et, ev, tb)

    def __call__(self, fn):
        import functools

        @functools.wraps(fn)
        def wrapper(*a, **kw):
            with self._new() as run:
                result = fn(*a, **kw)
                if isinstance(result, dict):
                    nums = {k: v for k, v in result.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)}
                    if nums:
                        run.set_summary(**nums)
                return result
        return wrapper


# ----------------------------------------------------------------- reading


def load_runs(root=None):
    runs_dir = os.path.join(os.path.abspath(root or default_root()), "runs")
    out = []
    if not os.path.isdir(runs_dir):
        return out
    for name in sorted(os.listdir(runs_dir)):
        p = os.path.join(runs_dir, name, "meta.json")
        try:
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        m["_dir"] = os.path.join(runs_dir, name)
        crashed, last = heartbeat_state(m)
        if crashed:
            m["status"] = "crashed"
            m["_last_heartbeat"] = last
            if not m.get("error"):
                m["error"] = ("no heartbeat since %s; process ended without finishing"
                              % datetime.fromtimestamp(last).astimezone().isoformat(timespec="seconds"))
        out.append(m)
    return out


def load_metrics(run_meta):
    """Return list of {'ts','step','values'} (corrupt lines skipped)."""
    p = os.path.join(run_meta["_dir"], "metrics.jsonl")
    rows = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _series(rows):
    s = {}
    for r in rows:
        for k, v in (r.get("values") or {}).items():
            if _is_num(v):
                s.setdefault(k, []).append(v)
    return s


def _default_mode(name):
    n = name.lower()
    return "min" if any(w in n for w in ("loss", "err", "perplex", "mse", "mae", "rmse")) else "max"


def _final_metrics(m):
    """last logged value per metric, overridden by explicit summary."""
    out = {k: v[-1] for k, v in _series(load_metrics(m)).items()}
    out.update({k: v for k, v in (m.get("summary") or {}).items() if _is_num(v)})
    return out


def _best_metrics(m):
    out = {}
    for k, vals in _series(load_metrics(m)).items():
        out[k] = min(vals) if _default_mode(k) == "min" else max(vals)
    for k, v in (m.get("summary") or {}).items():
        if _is_num(v):
            out.setdefault(k, v)
    return out


def resolve(runs, prefix):
    hits = [r for r in runs if r["id"] == prefix] or \
           [r for r in runs if r["id"].startswith(prefix)]
    if not hits:
        raise SystemExit("error: no run matches %r" % prefix)
    if len(hits) > 1:
        raise SystemExit("error: %r is ambiguous (%d matches)" % (prefix, len(hits)))
    return hits[0]


# -------------------------------------------------------------- formatting


def _color_on():
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _paint(text, code):
    return "\033[%sm%s\033[0m" % (code, text) if _color_on() else text


_STATUS_COLOR = {"finished": "32", "failed": "31", "crashed": "31", "running": "33"}


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return "%.4g" % v
    if isinstance(v, (dict, list)):
        return _dumps(v)
    return str(v)


def fmt_duration(s):
    if s is None:
        return "-"
    s = float(s)
    if s < 60:
        return "%.1fs" % s
    if s < 3600:
        return "%dm%02ds" % (s // 60, s % 60)
    return "%dh%02dm" % (s // 3600, (s % 3600) // 60)


def _trunc(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n - 1] + "~"


def table(headers, rows, colorize=None):
    """Fixed-width table. colorize: {col_index: fn(cell)->ansi code or None}."""
    rows = [[str(c) for c in r] for r in rows]
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    def line(cells, head=False):
        parts = []
        for i, c in enumerate(cells):
            pad = c.ljust(widths[i])
            if head:
                pad = _paint(pad, "1")
            elif colorize and i in colorize:
                code = colorize[i](c)
                if code:
                    pad = _paint(pad, code)
            parts.append(pad)
        return "  ".join(parts).rstrip()
    out = [line(headers, True), "  ".join("-" * w for w in widths)]
    out += [line(r) for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- commands


def _filter(runs, args):
    if getattr(args, "project", None):
        runs = [r for r in runs if r.get("project") == args.project]
    if getattr(args, "tag", None):
        runs = [r for r in runs if args.tag in (r.get("tags") or [])]
    if getattr(args, "status", None):
        runs = [r for r in runs if r.get("status") == args.status]
    return runs


def cmd_ls(args):
    runs = _filter(load_runs(args.root), args)
    if not runs:
        print("no runs found")
        return 0
    rows = []
    for m in runs:
        params = ", ".join("%s=%s" % (k, fmt(v)) for k, v in list((m.get("params") or {}).items())[:3])
        fin = _final_metrics(m)
        metrics = ", ".join("%s=%s" % (k, fmt(v)) for k, v in list(fin.items())[:3])
        rows.append([m["id"], _trunc(m.get("project", ""), 20), m.get("status", "?"),
                     fmt_duration(m.get("duration")), _trunc(params, 40) or "-",
                     _trunc(metrics, 50) or "-"])
    print(table(["id", "project", "status", "time", "params", "last metrics"], rows,
                {2: lambda c: _STATUS_COLOR.get(c.strip())}))
    return 0


def cmd_summary(args):
    runs = _filter(load_runs(args.root), args)
    if not runs:
        print("no runs found")
        return 0
    runs = sorted(runs, key=lambda m: m.get("start") or "")
    counts = {}
    for m in runs:
        counts[m.get("status", "?")] = counts.get(m.get("status", "?"), 0) + 1
    print("%d run(s): %s" % (len(runs), ", ".join("%d %s" % (n, s) for s, n in sorted(counts.items()))))
    durs = [m["duration"] for m in runs if isinstance(m.get("duration"), (int, float))]
    if durs:
        print("time: total %s, average %s, longest %s" % (
            fmt_duration(sum(durs)), fmt_duration(sum(durs) / len(durs)), fmt_duration(max(durs))))
    projects = {}
    for m in runs:
        projects.setdefault(m.get("project", ""), []).append(m)
    rows = []
    for name, ms in sorted(projects.items()):
        ok = sum(1 for m in ms if m.get("status") == "finished")
        rows.append([_trunc(name, 24), str(len(ms)), "%d%%" % round(100.0 * ok / len(ms)), ms[-1]["id"]])
    print()
    print(table(["project", "runs", "finished", "latest"], rows))
    last = runs[-args.last:]
    print("\nlatest %d:" % len(last))
    for m in reversed(last):
        fin = _final_metrics(m)
        metrics = ", ".join("%s=%s" % (k, fmt(v)) for k, v in list(fin.items())[:3])
        print("  %s  %-9s %s" % (m["id"], m.get("status", "?"), metrics or "-"))
    return 0


def cmd_show(args):
    m = resolve(load_runs(args.root), args.id)
    print(_paint("Run %s" % m["id"], "1"))
    for k in ("project", "status", "tags", "start", "end", "duration", "exit_code",
              "script", "command", "python", "platform", "gpus", "seed_env"):
        v = m.get(k)
        if k == "duration":
            v = fmt_duration(v)
        if v not in (None, [], {}):
            print("  %-10s %s" % (k, fmt(v) if not isinstance(v, list) else " ".join(map(str, v))))
    g = m.get("git")
    if g:
        print("  %-10s %s (%s)%s" % ("git", g["commit"][:10], g.get("branch"),
                                     " dirty diff=" + str(g.get("diff_hash")) if g.get("dirty") else ""))
    p = m.get("pip")
    if p:
        print("  %-10s %s (%d packages)" % ("pip", p["hash"], p["count"]))
    if m.get("params"):
        print("Params")
        for k, v in m["params"].items():
            print("  %-16s %s" % (k, fmt(v)))
    fin, best = _final_metrics(m), _best_metrics(m)
    if fin:
        print("Metrics")
        print(table(["name", "final", "best"],
                    [[k, fmt(v), fmt(best.get(k))] for k, v in fin.items()]))
    if m.get("artifacts"):
        print("Artifacts")
        for a in m["artifacts"]:
            print("  %s  %s  %s bytes" % (a["path"], (a.get("sha256") or "-")[:12], a.get("size")))
    if m.get("error"):
        print(_paint("Error", "31"))
        print(m["error"].rstrip())
    return 0


def _diff_rows(a, b):
    rows = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if va != vb:
            rows.append([k, fmt(va) if k in a else "(unset)", fmt(vb) if k in b else "(unset)"])
    return rows


def _env_view(m):
    g = m.get("git") or {}
    p = m.get("pip") or {}
    return {
        "git commit": (g.get("commit") or "")[:10] or None,
        "git branch": g.get("branch"),
        "git dirty": g.get("dirty"),
        "git diff hash": g.get("diff_hash"),
        "pip freeze hash": p.get("hash"),
        "pip packages": p.get("count"),
        "python": m.get("python"),
        "platform": m.get("platform"),
        "gpus": "; ".join(m.get("gpus") or []) or None,
        "script": m.get("script"),
        "seed env": m.get("seed_env") or None,
    }


def _delta(a, b):
    if a is None or b is None:
        return "-"
    d = b - a
    pct = " (%+.1f%%)" % (100.0 * d / abs(a)) if a else ""
    return ("%+.4g" % d) + pct


def cmd_compare(args):
    runs = load_runs(args.root)
    a, b = resolve(runs, args.a), resolve(runs, args.b)
    print("A = %s  [%s, %s]" % (a["id"], a.get("project"), a.get("status")))
    print("B = %s  [%s, %s]" % (b["id"], b.get("project"), b.get("status")))
    print()
    pa, pb = a.get("params") or {}, b.get("params") or {}
    rows = _diff_rows(pa, pb)
    same = len(set(pa) & set(pb)) - len([r for r in rows if r[1] != "(unset)" and r[2] != "(unset)"])
    print(_paint("Parameters", "1") + " (%d differ, %d identical)" % (len(rows), max(same, 0)))
    print(table(["param", "A", "B"], rows) if rows else "  identical")
    print()
    fa, fb = _final_metrics(a), _final_metrics(b)
    ba, bb = _best_metrics(a), _best_metrics(b)
    names = sorted(set(fa) | set(fb))
    print(_paint("Metrics", "1") + " (final = last logged or summary; best = min for loss/error-like names, else max)")
    if names:
        mrows = [[n, fmt(fa.get(n)), fmt(fb.get(n)), _delta(fa.get(n), fb.get(n)),
                  fmt(ba.get(n)), fmt(bb.get(n)), _delta(ba.get(n), bb.get(n))] for n in names]
        print(table(["metric", "final A", "final B", "delta", "best A", "best B", "delta"], mrows))
    else:
        print("  no metrics")
    print()
    ea, eb = _env_view(a), _env_view(b)
    erows = [[k, fmt(ea[k]), fmt(eb[k])] for k in ea if ea[k] != eb[k]]
    print(_paint("Environment / code", "1"))
    print(table(["field", "A", "B"], erows) if erows else "  identical")
    hints = []
    ga, gb = a.get("git") or {}, b.get("git") or {}
    if ga.get("commit") and gb.get("commit") and ga["commit"] != gb["commit"]:
        hints.append("different git commits: code changed between runs")
    if ga.get("diff_hash") != gb.get("diff_hash") and (ga.get("dirty") or gb.get("dirty")):
        hints.append("uncommitted changes differ")
    if (a.get("pip") or {}).get("hash") != (b.get("pip") or {}).get("hash"):
        hints.append("installed packages differ")
    if hints:
        print("\nNote: " + "; ".join(hints) + ".")
    return 0


def _metric_value(m, name, mode):
    series = _series(load_metrics(m)).get(name)
    if series:
        return min(series) if mode == "min" else max(series)
    v = (m.get("summary") or {}).get(name)
    return v if _is_num(v) else None


def cmd_best(args):
    mode = "min" if args.min else "max"
    scored = []
    for m in _filter(load_runs(args.root), args):
        v = _metric_value(m, args.metric, mode)
        if v is not None:
            scored.append((v, m))
    if not scored:
        print("no runs with metric %r" % args.metric)
        return 1
    scored.sort(key=lambda t: t[0], reverse=(mode == "max"))
    rows = [[i + 1, m["id"], m.get("project"), fmt(v),
             _trunc(", ".join("%s=%s" % (k, fmt(x)) for k, x in (m.get("params") or {}).items()), 50)]
            for i, (v, m) in enumerate(scored[:args.top])]
    print(table(["#", "id", "project", args.metric + " (%s)" % mode, "params"], rows))
    return 0


def cmd_tail(args):
    m = resolve(load_runs(args.root), args.id)
    rows = load_metrics(m)[-args.n:]
    if not rows:
        print("no metrics logged yet")
        return 0
    for r in rows:
        vals = "  ".join("%s=%s" % (k, fmt(v)) for k, v in (r.get("values") or {}).items())
        print("step %-6s %s  %s" % (r.get("step"), datetime.fromtimestamp(r.get("ts", 0)).strftime("%H:%M:%S"), vals))
    return 0


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def cmd_export(args):
    runs = _filter(load_runs(args.root), args)
    data, pcols, mcols = [], [], []
    for m in runs:
        p = _flatten(m.get("params"))
        f = _final_metrics(m)
        for k in p:
            if k not in pcols:
                pcols.append(k)
        for k in f:
            if k not in mcols:
                mcols.append(k)
        data.append((m, p, f))
    head = ["id", "project", "status", "start", "duration", "tags", "git_commit", "git_dirty"] \
        + ["param." + k for k in pcols] + ["metric." + k for k in mcols]
    out = open(args.csv, "w", encoding="utf-8", newline="") if args.csv else sys.stdout
    try:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(head)
        for m, p, f in data:
            g = m.get("git") or {}
            w.writerow([m["id"], m.get("project"), m.get("status"), m.get("start"),
                        m.get("duration"), ";".join(m.get("tags") or []),
                        g.get("commit", ""), g.get("dirty", "")]
                       + [p.get(k, "") for k in pcols] + [f.get(k, "") for k in mcols])
    finally:
        if args.csv:
            out.close()
    if args.csv:
        print("wrote %d runs to %s" % (len(data), args.csv))
    return 0


def cmd_gc(args):
    if not args.mark_crashed:
        print("nothing to do: pass --mark-crashed to persist crashed runs", file=sys.stderr)
        return 2
    n = 0
    for m in load_runs(args.root):
        if m.get("status") != "crashed" or "_last_heartbeat" not in m:
            continue
        last = m.pop("_last_heartbeat")
        d = m.pop("_dir")
        m["status"] = "crashed"
        m["end"] = datetime.fromtimestamp(last).astimezone().isoformat(timespec="seconds")
        _atomic_write(os.path.join(d, "meta.json"), _dumps(m, indent=2) + "\n")
        print("marked %s as crashed" % m["id"])
        n += 1
    print("%d run(s) marked crashed" % n)
    return 0


def cmd_rm(args):
    import shutil
    m = resolve(load_runs(args.root), args.id)
    shutil.rmtree(m["_dir"])
    print("removed %s" % m["id"])
    return 0


def _coerce(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def cmd_wrap(args):
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("error: wrap needs a command, e.g. runlog.py wrap -- python train.py", file=sys.stderr)
        return 2
    params = {}
    for kv in args.param or []:
        if "=" not in kv:
            print("error: --param expects k=v, got %r" % kv, file=sys.stderr)
            return 2
        k, v = kv.split("=", 1)
        params[k] = _coerce(v)
    try:
        rx = re.compile(args.parse) if args.parse else None
    except re.error as e:
        print("error: bad --parse regex: %s" % e, file=sys.stderr)
        return 2
    project = args.project or os.path.basename(cmd[0])
    run = Run(project, params=params, tags=args.tag_list, root=args.root, command=cmd)
    tail = []
    code = 1
    err = None
    try:
        env = dict(os.environ, PYTHONUNBUFFERED="1", RUNLOG_RUN_ID=run.id)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        for raw in iter(p.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            print(line)
            tail.append(line)
            del tail[:-20]
            if rx:
                mt = rx.search(line)
                if mt and mt.groupdict():
                    vals = {}
                    for k, v in mt.groupdict().items():
                        if v is None:
                            continue
                        try:
                            vals[k] = float(v)
                        except ValueError:
                            vals[k] = v
                    if vals:
                        run.log(**vals)
        p.stdout.close()
        code = p.wait()
    except OSError as e:
        err = "could not start command: %s" % e
        print("error: " + err, file=sys.stderr)
        code = 127
    except KeyboardInterrupt:
        err = "interrupted"
        code = 130
        try:
            p.terminate()
        except Exception:
            pass
    if code != 0 and not err:
        err = "exit code %d\n--- stdout tail ---\n%s" % (code, "\n".join(tail))
    run._meta_extra["stdout_tail"] = tail
    run.summary.setdefault("exit_code", code)
    run.finish("finished" if code == 0 else "failed", error=err, exit_code=code)
    print("[runlog] %s %s (exit %d, %s)" % (run.id, run.status, code, fmt_duration(run._dur())),
          file=sys.stderr)
    return code


# -------------------------------------------------------------------- main


def build_parser():
    ap = argparse.ArgumentParser(prog="runlog", description="Local experiment tracker.")
    ap.add_argument("--root", help="runlog directory (default: $RUNLOG_DIR or ./.runlog)")
    ap.add_argument("--version", action="version", version="runlog " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def filters(p):
        p.add_argument("--project")
        p.add_argument("--tag")
        p.add_argument("--status", choices=["running", "finished", "failed", "crashed"])

    p = sub.add_parser("ls", help="list runs"); filters(p); p.set_defaults(fn=cmd_ls)
    p = sub.add_parser("summary", help="compact overview of recent runs"); filters(p)
    p.add_argument("--last", type=int, default=5, help="how many latest runs to list (default 5)")
    p.set_defaults(fn=cmd_summary)
    p = sub.add_parser("show", help="show one run"); p.add_argument("id"); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("compare", help="why do these two runs differ?")
    p.add_argument("a"); p.add_argument("b"); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("best", help="rank runs by a metric"); filters(p)
    p.add_argument("--metric", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--min", action="store_true"); g.add_argument("--max", action="store_true")
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(fn=cmd_best)
    p = sub.add_parser("tail", help="latest metrics of a run"); p.add_argument("id")
    p.add_argument("-n", type=int, default=10); p.set_defaults(fn=cmd_tail)
    p = sub.add_parser("export", help="CSV, one row per run"); filters(p)
    p.add_argument("--csv", metavar="FILE", help="output file (default: stdout)")
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("gc", help="housekeeping for runs that died without finishing")
    p.add_argument("--mark-crashed", action="store_true",
                   help="persist status=crashed for runs with a stale heartbeat")
    p.set_defaults(fn=cmd_gc)
    p = sub.add_parser("rm", help="delete a run"); p.add_argument("id"); p.set_defaults(fn=cmd_rm)
    p = sub.add_parser("wrap", help="run any command as a tracked run")
    p.add_argument("--project"); p.add_argument("--param", action="append", metavar="k=v")
    p.add_argument("--tag", action="append", dest="tag_list")
    p.add_argument("--parse", metavar="REGEX", help="named groups become logged metrics")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_wrap)
    return ap


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
