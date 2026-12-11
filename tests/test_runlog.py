import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import runlog  # noqa: E402
from runlog import Run  # noqa: E402


def cli(*argv, root=None):
    buf = io.StringIO()
    args = (["--root", root] if root else []) + list(argv)
    with contextlib.redirect_stdout(buf):
        code = runlog.main(args)
    return code, buf.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = os.path.realpath(self._td.name)
        self.root = os.path.join(self.tmp, ".runlog")
        self._cwd = os.getcwd()
        os.chdir(self.tmp)
        os.environ.pop("RUNLOG_DIR", None)

    def tearDown(self):
        os.chdir(self._cwd)
        self._td.cleanup()

    def make(self, project="p", params=None, **kw):
        kw.setdefault("capture_env", False)
        return Run(project, params=params, root=self.root, **kw)


class TestRun(Base):
    def test_basic_run_files(self):
        with self.make(params={"lr": 0.1}, tags=["baseline"]) as r:
            r.log(loss=0.5, step=1)
            r.log(val_acc=0.9)
            r.set_summary(best_val_acc=0.91)
        meta = json.load(open(os.path.join(r.dir, "meta.json"), encoding="utf-8"))
        self.assertEqual(meta["status"], "finished")
        self.assertEqual(meta["params"], {"lr": 0.1})
        self.assertEqual(meta["tags"], ["baseline"])
        self.assertEqual(meta["summary"], {"best_val_acc": 0.91})
        self.assertIsNotNone(meta["end"])
        self.assertRegex(meta["id"], r"^\d{8}-\d{6}-[0-9a-f]{4}$")
        lines = open(os.path.join(r.dir, "metrics.jsonl"), encoding="utf-8").read().splitlines()
        self.assertEqual(len(lines), 2)
        first = json.loads(lines[0])
        self.assertEqual(first["step"], 1)
        self.assertEqual(first["values"], {"loss": 0.5})
        self.assertIn("ts", first)

    def test_failed_run_captures_exception(self):
        with self.assertRaises(ValueError):
            with self.make() as r:
                raise ValueError("boom")
        meta = json.load(open(os.path.join(r.dir, "meta.json"), encoding="utf-8"))
        self.assertEqual(meta["status"], "failed")
        self.assertIn("ValueError: boom", meta["error"])

    def test_running_status_before_finish(self):
        r = self.make()
        meta = json.load(open(os.path.join(r.dir, "meta.json"), encoding="utf-8"))
        self.assertEqual(meta["status"], "running")
        r.finish()

    def test_artifact(self):
        with open("model.pt", "wb") as f:
            f.write(b"abc")
        with self.make() as r:
            info = r.save_artifact_path("model.pt")
        self.assertEqual(info["size"], 3)
        self.assertEqual(info["sha256"],
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        self.assertEqual(info["path"], "model.pt")

    def test_runlog_dir_env(self):
        d = os.path.join(self.tmp, "elsewhere")
        os.environ["RUNLOG_DIR"] = d
        try:
            r = Run("p", capture_env=False)
            r.finish()
        finally:
            del os.environ["RUNLOG_DIR"]
        self.assertTrue(os.path.isfile(os.path.join(d, "runs", r.id, "meta.json")))

    def test_track_decorator_and_module_log(self):
        @runlog.track("deco", root=self.root, lr=3)
        def train():
            runlog.log(loss=1.0)
            return {"acc": 0.8, "name": "x"}
        os.environ["RUNLOG_DIR"] = self.root
        try:
            self.assertEqual(train()["acc"], 0.8)
        finally:
            del os.environ["RUNLOG_DIR"]
        runs = runlog.load_runs(self.root)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["params"], {"lr": 3})
        self.assertEqual(runs[0]["summary"], {"acc": 0.8})

    def test_env_capture_no_crash(self):
        r = Run("p", root=self.root)  # real capture incl. pip freeze / nvidia-smi
        r.finish()
        m = runlog.load_runs(self.root)[0]
        self.assertIn("python", m)
        self.assertIn("platform", m)
        self.assertIn("gpus", m)

    def test_concurrent_threads_distinct_dirs(self):
        ids = []
        def work():
            with self.make() as r:
                r.log(x=1)
                ids.append(r.id)
        ts = [threading.Thread(target=work) for _ in range(12)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(set(ids)), 12)
        self.assertEqual(len(runlog.load_runs(self.root)), 12)

    def test_concurrent_processes(self):
        code = ("import sys; sys.path.insert(0, %r)\n"
                "from runlog import Run\n"
                "with Run('c', capture_env=False) as r:\n"
                "    for i in range(20): r.log(i=i)\n") % ROOT
        env = dict(os.environ, RUNLOG_DIR=self.root)
        procs = [subprocess.Popen([sys.executable, "-c", code], env=env) for _ in range(5)]
        for p in procs:
            self.assertEqual(p.wait(), 0)
        runs = runlog.load_runs(self.root)
        self.assertEqual(len(runs), 5)
        for m in runs:
            self.assertEqual(m["status"], "finished")
            self.assertEqual(len(runlog.load_metrics(m)), 20)


@unittest.skipUnless(subprocess.call(["git", "--version"], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL) == 0, "git missing")
class TestGit(Base):
    def git(self, *a):
        subprocess.check_call(["git", "-c", "user.name=t", "-c", "user.email=t@t"] + list(a),
                              cwd=self.tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def test_commit_and_dirty(self):
        self.git("init", "-q")
        with open("a.txt", "w") as f:
            f.write("one\n")
        self.git("add", "a.txt")
        self.git("commit", "-q", "-m", "init")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.tmp).decode().strip()
        r = Run("g", root=self.root)
        r.finish()
        g = runlog.load_runs(self.root)[0]["git"]
        self.assertEqual(g["commit"], head)
        self.assertFalse(g["dirty"])
        self.assertIsNone(g["diff_hash"])
        with open("a.txt", "w") as f:
            f.write("two\n")
        r2 = Run("g", root=self.root)
        r2.finish()
        g2 = [m for m in runlog.load_runs(self.root) if m["id"] == r2.id][0]["git"]
        self.assertTrue(g2["dirty"])
        self.assertTrue(g2["diff_hash"])
        self.assertEqual(g2["commit"], head)


class TestCli(Base):
    def two_runs(self):
        with self.make("m", {"lr": 0.1, "seed": 1, "same": "x"}) as a:
            a.log(loss=1.0); a.log(loss=0.5, val_acc=0.7)
        with self.make("m", {"lr": 0.01, "seed": 1, "same": "x", "wd": 0.1}) as b:
            b.log(loss=0.8); b.log(loss=0.2, val_acc=0.9)
        return a, b

    def test_ls_filters(self):
        a, b = self.two_runs()
        with self.make("other", tags=["t1"]):
            pass
        with self.assertRaises(RuntimeError):
            with self.make("bad"):
                raise RuntimeError("x")
        _, out = cli("ls", root=self.root)
        self.assertIn(a.id, out)
        self.assertIn("lr=0.1", out)
        self.assertIn("loss=0.5", out)
        _, out = cli("ls", "--project", "m", root=self.root)
        self.assertNotIn("other", out)
        _, out = cli("ls", "--tag", "t1", root=self.root)
        self.assertIn("other", out)
        self.assertNotIn(a.id, out)
        _, out = cli("ls", "--status", "failed", root=self.root)
        self.assertIn("bad", out)
        self.assertNotIn(a.id, out)

    def test_summary(self):
        a, b = self.two_runs()
        with self.assertRaises(RuntimeError):
            with self.make("bad"):
                raise RuntimeError("x")
        code, out = cli("summary", root=self.root)
        self.assertEqual(code, 0)
        self.assertIn("3 run(s)", out)
        self.assertIn("1 failed", out)
        self.assertIn("2 finished", out)
        self.assertIn(a.id, out)
        _, out = cli("summary", "--project", "bad", "--last", "1", root=self.root)
        self.assertIn("1 run(s)", out)
        self.assertNotIn(a.id, out)
        code, out = cli("summary", "--project", "nope", root=self.root)
        self.assertIn("no runs found", out)

    def test_show_prefix_and_ambiguous(self):
        a, b = self.two_runs()
        _, out = cli("show", a.id, root=self.root)
        self.assertIn("lr", out)
        self.assertIn("val_acc", out)
        with self.assertRaises(SystemExit):
            cli("show", "2", root=self.root)  # matches both -> ambiguous
        with self.assertRaises(SystemExit):
            cli("show", "nope", root=self.root)

    def test_compare(self):
        a, b = self.two_runs()
        # make the environments differ
        mp = os.path.join(b.dir, "meta.json")
        m = json.load(open(mp))
        m["git"] = {"commit": "b" * 40, "branch": "main", "dirty": True, "diff_hash": "dd"}
        m["pip"] = {"hash": "pip2", "count": 3}
        json.dump(m, open(mp, "w"))
        ma = os.path.join(a.dir, "meta.json")
        m = json.load(open(ma))
        m["git"] = {"commit": "a" * 40, "branch": "main", "dirty": False, "diff_hash": None}
        m["pip"] = {"hash": "pip1", "count": 3}
        json.dump(m, open(ma, "w"))
        code, out = cli("compare", a.id, b.id, root=self.root)
        self.assertEqual(code, 0)
        self.assertIn("lr", out)
        self.assertIn("wd", out)
        self.assertIn("(unset)", out)
        self.assertNotIn("same", out.split("Metrics")[0].split("Parameters")[1].split("\n", 2)[2])
        self.assertIn("val_acc", out)
        self.assertIn("-0.3", out)  # final loss delta 0.2 - 0.5
        self.assertIn("git commit", out)
        self.assertIn("pip freeze hash", out)
        self.assertIn("different git commits", out)
        self.assertIn("installed packages differ", out)

    def test_best(self):
        a, b = self.two_runs()
        _, out = cli("best", "--metric", "loss", "--min", root=self.root)
        self.assertLess(out.index(b.id), out.index(a.id))
        _, out = cli("best", "--metric", "val_acc", "--max", "--top", "1", root=self.root)
        self.assertIn(b.id, out)
        self.assertNotIn(a.id, out)
        code, _ = cli("best", "--metric", "zzz", "--max", root=self.root)
        self.assertEqual(code, 1)

    def test_tail(self):
        a, _ = self.two_runs()
        _, out = cli("tail", a.id, root=self.root)
        self.assertIn("loss=0.5", out)

    def test_export_csv(self):
        a, b = self.two_runs()
        path = os.path.join(self.tmp, "out.csv")
        cli("export", "--csv", path, root=self.root)
        rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
        self.assertEqual(len(rows), 2)
        by = {r["id"]: r for r in rows}
        self.assertEqual(by[a.id]["param.lr"], "0.1")
        self.assertEqual(by[b.id]["param.wd"], "0.1")
        self.assertEqual(by[a.id]["param.wd"], "")
        self.assertEqual(by[b.id]["metric.loss"], "0.2")

    def test_rm(self):
        a, b = self.two_runs()
        cli("rm", a.id, root=self.root)
        self.assertFalse(os.path.exists(a.dir))
        self.assertTrue(os.path.exists(b.dir))

    def test_wrap_with_parse(self):
        prog = "for i in range(3): print('epoch', i, 'loss=%.2f' % (1/(i+1)))"
        code, out = cli("wrap", "--project", "w", "--param", "lr=0.5", "--parse",
                        r"loss=(?P<loss>[\d.]+)", "--", sys.executable, "-c", prog,
                        root=self.root)
        self.assertEqual(code, 0)
        self.assertIn("epoch 2", out)
        m = runlog.load_runs(self.root)[0]
        self.assertEqual(m["status"], "finished")
        self.assertEqual(m["params"], {"lr": 0.5})
        self.assertEqual(m["exit_code"], 0)
        vals = [r["values"]["loss"] for r in runlog.load_metrics(m)]
        self.assertEqual(vals, [1.0, 0.5, 0.33])

    def test_wrap_failure(self):
        code, _ = cli("wrap", "--", sys.executable, "-c",
                      "print('hello'); raise SystemExit(3)", root=self.root)
        self.assertEqual(code, 3)
        m = runlog.load_runs(self.root)[0]
        self.assertEqual(m["status"], "failed")
        self.assertEqual(m["exit_code"], 3)
        self.assertIn("hello", m["error"])
        self.assertEqual(m["stdout_tail"], ["hello"])

    def test_wrap_missing_command(self):
        code, _ = cli("wrap", "--", "definitely-not-a-real-binary-xyz", root=self.root)
        self.assertNotEqual(code, 0)
        self.assertEqual(runlog.load_runs(self.root)[0]["status"], "failed")

    def test_no_color_when_not_tty(self):
        self.two_runs()
        _, out = cli("ls", root=self.root)
        self.assertNotIn("\033", out)


class TestCrashDetection(Base):
    def _fake_run(self, age, pid, host=None, interval=5.0, with_hb=True):
        import platform
        import time
        d = os.path.join(self.root, "runs", "20260101-000000-abcd")
        os.makedirs(d)
        meta = {"id": "20260101-000000-abcd", "project": "p", "status": "running",
                "pid": pid, "host": host or platform.node(),
                "heartbeat_interval": interval, "params": {}, "start": "x", "end": None}
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        if with_hb:
            hb = os.path.join(d, "heartbeat")
            open(hb, "w").close()
            t = time.time() - age
            os.utime(hb, (t, t))
        return d

    def test_heartbeat_file_created_and_updated(self):
        import time
        r = self.make(heartbeat=0.05)
        hb = os.path.join(r.dir, "heartbeat")
        self.assertTrue(os.path.exists(hb))
        first = os.path.getmtime(hb)
        deadline = time.time() + 5
        while os.path.getmtime(hb) == first and time.time() < deadline:
            time.sleep(0.05)
        self.assertGreater(os.path.getmtime(hb), first)
        r.finish()
        self.assertFalse(r._hb_thread.is_alive())

    def test_heartbeat_disabled(self):
        r = self.make(heartbeat=0)
        self.assertFalse(os.path.exists(os.path.join(r.dir, "heartbeat")))
        r.finish()

    def test_stale_heartbeat_dead_pid_is_crashed(self):
        self._fake_run(age=60, pid=2 ** 22 + 12345)
        code, out = cli("ls", root=self.root)
        self.assertIn("crashed", out)
        code, out = cli("ls", "--status", "crashed", root=self.root)
        self.assertIn("20260101-000000-abcd", out)
        code, out = cli("show", "2026", root=self.root)
        self.assertIn("crashed", out)

    def test_fresh_heartbeat_is_running(self):
        self._fake_run(age=1, pid=2 ** 22 + 12345)
        self.assertEqual(runlog.load_runs(self.root)[0]["status"], "running")

    def test_stale_but_pid_alive_not_crashed(self):
        self._fake_run(age=60, pid=os.getpid())
        self.assertEqual(runlog.load_runs(self.root)[0]["status"], "running")

    def test_other_host_stale_is_crashed(self):
        self._fake_run(age=60, pid=os.getpid(), host="some-other-host")
        self.assertEqual(runlog.load_runs(self.root)[0]["status"], "crashed")

    def test_no_heartbeat_file_never_flagged(self):
        self._fake_run(age=0, pid=2 ** 22 + 1, with_hb=False)
        self.assertEqual(runlog.load_runs(self.root)[0]["status"], "running")

    def test_gc_mark_crashed_persists(self):
        d = self._fake_run(age=60, pid=2 ** 22 + 12345)
        code, out = cli("gc", "--mark-crashed", root=self.root)
        self.assertEqual(code, 0)
        self.assertIn("1 run(s)", out)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        self.assertEqual(meta["status"], "crashed")
        self.assertIsNotNone(meta["end"])
        self.assertNotIn("_dir", meta)
        code, out = cli("gc", "--mark-crashed", root=self.root)
        self.assertIn("0 run(s)", out)

    def test_gc_requires_flag(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code, _ = cli("gc", root=self.root)
        self.assertEqual(code, 2)

    def test_finished_run_is_not_touched(self):
        with self.make(heartbeat=0.05):
            pass
        self.assertEqual(runlog.load_runs(self.root)[0]["status"], "finished")

    def test_real_process_terminated_mid_run(self):
        import time
        code = ("import sys, time; sys.path.insert(0, %r)\n"
                "from runlog import Run\n"
                "r = Run('p', root=%r, capture_env=False, heartbeat=0.2)\n"
                "print('ready', flush=True)\n"
                "time.sleep(60)\n" % (ROOT, self.root))
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
        try:
            self.assertEqual(p.stdout.readline().strip(), b"ready")
            self.assertEqual(runlog.load_runs(self.root)[0]["status"], "running")
            p.terminate()
            p.wait(timeout=10)
        finally:
            if p.poll() is None:
                p.kill()
            p.stdout.close()
        deadline = time.time() + 10
        status = None
        while time.time() < deadline:
            status = runlog.load_runs(self.root)[0]["status"]
            if status == "crashed":
                break
            time.sleep(0.1)
        self.assertEqual(status, "crashed")
        cli("gc", "--mark-crashed", root=self.root)
        meta = runlog.load_runs(self.root)[0]
        self.assertEqual(meta["status"], "crashed")
        self.assertNotIn("_last_heartbeat", json.load(
            open(os.path.join(meta["_dir"], "meta.json"), encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
