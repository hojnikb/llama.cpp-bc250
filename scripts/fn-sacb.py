#!/usr/bin/env python3
# fn-sacb.py - two GGUFs against each other on SACB (Simple Agent Coding Benchmark), started by fn-sacb-test.sh
#
# SACB (huggingface.co/datasets/ilintar/SACB, MIT): 60 bug reports for small repositories in Python and TypeScript. The model
# reads, searches and edits files through tool calls, can only run a linter, and hidden tests grade what it leaves behind.
# The episodes, tools and grading are llama.cpp's own (llama-eval/agentic_eval.py and eval_sandbox.py, unchanged, from
# examples/llama-eval). This file adds what a night on the BC-250 needs: both files in turn in small blocks, a result kept
# after every task, going on after an interruption, a check of the tests before the start, and a task-by-task comparison.
#
# What the model wrote runs only inside bubblewrap: no network, no home folder, the system read-only. No bubblewrap, no run.
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "llama-eval"))
sys.dont_write_bytecode = True
import agentic_eval as ae  # noqa: E402
from eval_sandbox import Sandbox  # noqa: E402

DATA_REV = "0ad74f6dbeb1020d9a325acde541ab2bfcffd617"
DATA_URL = "https://huggingface.co/datasets/ilintar/SACB/resolve/%s/data/test-00000-of-00001.parquet" % DATA_REV
DATA_SHA = "f48d36f3be81205e27f84f69dd2769928236fba1cb6d19d9c6066ab414e606f2"
TAGS = ("a", "b")
# if the installed Node.js cannot run TypeScript tests in the sandbox, this release is used, inside the test's own cache
NODE_PKG = "node-linux-x64@24.24.0"
NODE_SHA = "33a44002e9325102d5c6b62ded489d780fa5de598991538bc3c83187718ce48f"


def say(*a):
    print(*a, flush=True)


def die(msg):
    say("ERROR: " + msg)
    sys.exit(2)


class ServerDown(Exception):
    """the server is gone or does not answer: not the model's fault, the task is repeated"""


# ---------------------------------------------------------------------------------------------------------- the tasks

def load_tasks(a):
    """the test split as JSON lines, downloaded and converted once"""
    jl = a.cache / ("sacb-%s.jsonl" % DATA_REV[:12])
    src = Path(a.data) if a.data else None
    if src and src.suffix == ".jsonl":
        jl = src
    elif not jl.exists() or src:
        if not src:
            src = a.cache / "sacb-test.parquet"
            say("# downloading SACB (0.5 MB)")
            try:
                with urllib.request.urlopen(DATA_URL, timeout=120) as r:
                    blob = r.read()
            except OSError as e:
                die("SACB could not be downloaded (%s). Get %s yourself and set FN_SACB_DATA=/path/to/the.parquet" % (e, DATA_URL))
            if hashlib.sha256(blob).hexdigest() != DATA_SHA:
                die("the downloaded SACB file is not the expected version (sha256 differs)")
            src.write_bytes(blob)
        code = ("import json, sys\nimport pyarrow.parquet as pq\n"
                "with open(sys.argv[2], 'w') as f:\n    for r in pq.read_table(sys.argv[1]).to_pylist():\n        f.write(json.dumps(r) + '\\n')\n")
        py = sys.executable
        if subprocess.run([py, "-c", "import pyarrow"], capture_output=True).returncode != 0:
            venv = a.cache / "parquet-venv"
            py = str(venv / "bin" / "python")
            if subprocess.run([py, "-c", "import pyarrow"], capture_output=True).returncode != 0 if venv.exists() else True:
                say("# installing pyarrow into %s (to read the dataset)" % venv)
                shutil.rmtree(venv, ignore_errors=True)
                for cmd in ([sys.executable, "-m", "venv", str(venv)], [py, "-m", "pip", "install", "--quiet", "pyarrow"]):
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    if r.returncode != 0:
                        die("pyarrow could not be installed: " + (r.stderr or r.stdout)[-600:])
        tmp = jl.with_suffix(".tmp")
        r = subprocess.run([py, "-c", code, str(src), str(tmp)], capture_output=True, text=True)
        if r.returncode != 0:
            die("the dataset could not be read: " + r.stderr[-600:])
        tmp.replace(jl)
    tasks = [ae.AgenticTask.from_record(json.loads(x)) for x in jl.read_text().splitlines() if x.strip()]
    if a.lang != "all":
        tasks = [t for t in tasks if t.lang == a.lang]
    tasks.sort(key=lambda t: t.task_id)
    random.Random(1234).shuffle(tasks)  # the same order every time: the first N are a fair sample of all
    return (tasks[:a.tasks] if a.tasks else tasks), hashlib.sha256(jl.read_bytes()).hexdigest()


class LoudSandbox(Sandbox):
    """keeps the output of the last command: when a check fails, its reason is shown"""
    last = ""

    def run_argv(self, *args, **kw):
        r = super().run_argv(*args, **kw)
        self.last = "%s\n%s" % (r.stdout, r.stderr)
        return r


def reason(out):
    """the line that says why, from the output of a failed test run"""
    ls = [x.strip(" #\t") for x in out.splitlines()]
    for rx in (r"ERR_[A-Z_]+", r"^\w*(Error|Exception)\b", r"(?i)error|cannot|not found|killed"):
        for x in ls:
            if re.search(rx, x) and "ERR_TEST_FAILURE" not in x:
                return x[:220]
    return " | ".join(x for x in ls if x)[-220:] or "no output"


def keep_output(a, what, out):
    """the whole output of a failed check goes into the results folder, and so into the archive"""
    with open(a.dir / "check-output.txt", "a") as f:
        f.write("===== %s, %s\nPATH=%s\n%s\n" % (time.strftime("%F %T"), what, os.environ.get("PATH"), out[-20000:]))


def lints(a, lang, box):
    """'' if the linter finds a planted type error in the sandbox, else the reason"""
    w = a.work / "lint"
    shutil.rmtree(w, ignore_errors=True)
    ae.materialise({"bad.py": 'x: int = "text"\n'} if lang == "python" else {"bad.ts": 'export const x: number = "text";\n'}, w)
    out = ae.Runner(box, ae.LANGS[lang]).lint(w)
    if ("[assignment]" if lang == "python" else "TS2322") in out:
        return ""
    keep_output(a, "%s linter" % lang, out)
    return reason(out)


def runs_typescript(a, box):
    """'' if the node on PATH runs a small TypeScript test in the sandbox the way the benchmark does, else the reason"""
    w = a.work / "node-check"
    shutil.rmtree(w, ignore_errors=True)
    ae.materialise({"src/a.ts": "export function inc(x: number): number { return x + 1; }\n",
                    "tests/a.test.ts": "import { test } from 'node:test';\nimport assert from 'node:assert';\n"
                                       "import { inc } from '../src/a.ts';\ntest('inc', () => { assert.equal(inc(1), 2); });\n"}, w)
    r = ae.Runner(box, ae.LANGS["typescript"]).test(w)
    if r["tests"].get("inc") == "pass":
        return lints(a, "typescript", box)
    keep_output(a, "node %s, small TypeScript test: %s" % (shutil.which("node"), r), box.last)
    return reason(box.last)


def own_node(a):
    """an official Node.js build from npm in the cache, first on this process's PATH; the system's node stays as it is"""
    d = a.cache / "node"
    node = d / "node_modules" / "node-linux-x64" / "bin" / "node"
    if not node.exists():
        say("# installing %s into %s (about 190 MB; your system's node is not changed)" % (NODE_PKG, d))
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        r = subprocess.run(["npm", "install", "--silent", "--no-audit", "--no-fund", "--ignore-scripts", "--prefix", str(d), NODE_PKG],
                           capture_output=True, text=True, cwd=str(d))
        if r.returncode != 0 or not node.exists():
            shutil.rmtree(d, ignore_errors=True)
            die("%s could not be installed: %s" % (NODE_PKG, (r.stderr or r.stdout)[-500:]))
    if hashlib.sha256(node.read_bytes()).hexdigest() != NODE_SHA:
        shutil.rmtree(d, ignore_errors=True)
        die("the downloaded %s is not the build this test was checked with; start it again" % NODE_PKG)
    os.environ["PATH"] = "%s:%s" % (node.parent, os.environ.get("PATH", "/usr/bin:/bin"))


def sandboxes(a, langs):
    if not shutil.which("bwrap"):
        die("bubblewrap is needed to run the model's code safely: sudo pacman -S bubblewrap")
    if "typescript" in langs and not (shutil.which("node") and shutil.which("npm")):
        die("the TypeScript tasks need node and npm: sudo pacman -S nodejs npm, or FN_SACB_LANG=python for the Python tasks only")
    boxes = {}
    for lang in sorted(langs):
        try:
            s = ae.make_sandbox(lang, LoudSandbox, cache_root=a.cache)
            s.ensure()
        except (RuntimeError, subprocess.SubprocessError, OSError) as e:
            die("the %s tools could not be installed: %s" % (lang, e))
        if s.isolation != "bwrap":
            die("bubblewrap is installed but does not work here (got '%s'); see: bwrap --ro-bind / / --unshare-all true" % s.isolation)
        boxes[lang] = s
    if "python" in langs:
        why = lints(a, "python", boxes["python"])
        if why:
            die("the Python linter does not run in the sandbox: %s" % why)
    if "typescript" in langs:
        # Node reserves 10 GB and more of address space (not memory) for WebAssembly, which reads the TypeScript. The
        # evaluator's limit of 16 GB is close to that; the board has 16 GB of memory, so 64 protects just as well
        boxes["typescript"].address_space_limit = 64 << 30
        ver = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
        why = runs_typescript(a, boxes["typescript"])
        if why:
            say("# the system's node %s (%s) cannot run TypeScript tests in the sandbox: %s" % (ver or "(does not start)", shutil.which("node"), why))
            own_node(a)
            why = runs_typescript(a, boxes["typescript"])
            if why:
                die("the TypeScript tests do not run with %s either: %s" % (NODE_PKG, why))
        say("# TypeScript tests run with node %s (%s)" % (subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip(),
            shutil.which("node")))
    return boxes


def node_id():
    return "%s %s" % (shutil.which("node"), subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip())


def done_node(f):
    """a run with the Python tasks only leaves the TypeScript results of an earlier check alone"""
    return json.loads(f.read_text())["key"].get("node") if f.exists() else None


def check_tasks(a, tasks, boxes, data_sha):
    """Every task's hidden tests have to pass with the reference fix and fail without it, on this machine, and the linter has
    to run: otherwise a broken setup would look like a bad model."""
    f = a.dir / "checked.json"
    key = {"data": data_sha, "py": sys.version, "node": node_id() if "typescript" in boxes else done_node(f)}
    done = json.loads(f.read_text()) if f.exists() else {}
    if done.get("key") != key:
        done = {"key": key, "ok": [], "bad": {}}
    done["bad"] = {}  # what failed before is tried again
    todo = [t for t in tasks if t.task_id not in done["ok"] and t.task_id not in done["bad"]]
    if todo:
        say("# checking the hidden tests of %d tasks with the reference fix and without" % len(todo))
    for t in todo:
        w = a.work / "check"
        shutil.rmtree(w, ignore_errors=True)
        r = ae.Runner(boxes[t.lang], t.spec)
        good = ae.score(t, ae.run_tests_against({**t.files, **t.gold}, t, r, w, "gold"))
        bad = ae.score(t, ae.run_tests_against(t.files, t, r, w, "broken"))
        if good["resolved"] and not bad["resolved"]:
            done["ok"].append(t.task_id)
        else:
            ae.run_tests_against({**t.files, **t.gold}, t, r, w, "gold")  # once more, for its output
            keep_output(a, "%s with the reference fix, target tests: %s" % (t.task_id, t.fail_to_pass[:3]), boxes[t.lang].last)
            done["bad"][t.task_id] = "reference fix: %d/%d target tests, %d broken; %s" % (
                good["f2p_passed"], good["f2p_total"], good["n_regressions"], reason(boxes[t.lang].last) if not good["resolved"] else
                "the tests pass without the fix")
    f.write_text(json.dumps(done, indent=1))
    bad = {t.task_id: done["bad"][t.task_id] for t in tasks if t.task_id in done["bad"]}
    for k, v in bad.items():
        say("#   left out for both files, its tests do not work here: %s (%s)" % (k, v))
    broken = [t for t in tasks if t.task_id in bad and t.lang == "typescript"]
    if len(broken) > 1 and not str(shutil.which("node")).startswith(str(a.cache)):
        say("# %d TypeScript tasks do not work with the system's node, trying another one" % len(broken))
        own_node(a)
        why = runs_typescript(a, boxes["typescript"])
        if why:
            die("the TypeScript tests do not run with %s either: %s" % (NODE_PKG, why))
        return check_tasks(a, tasks, boxes, data_sha)
    if len(bad) > max(1, len(tasks)//10):
        die("%d of %d tasks do not work on this machine, so something is wrong with the setup. All the output is in %s" % (len(bad), len(tasks), a.dir / "check-output.txt"))
    return [t for t in tasks if t.task_id not in bad]


# --------------------------------------------------------------------------------------------------------- the server

def sendable(messages):
    """The server refuses every request whose history has a tool call with broken JSON, for example one cut off at the token
    limit. The model has been told about the error in the next message, so an empty call stands in for it."""
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        if calls:
            fixed = []
            for c in calls:
                f = c.get("function") or {}
                try:
                    ok = isinstance(f.get("arguments"), dict) or isinstance(json.loads(f.get("arguments") or "{}"), dict)
                except ValueError:
                    ok = False
                fixed.append(c if ok else {**c, "function": {**f, "arguments": "{}"}})
            m = {**m, "tool_calls": fixed}
        out.append(m)
    return out


class Server:
    def __init__(self, a, tag, model):
        self.a, self.tag, self.model = a, tag, model
        self.proc = None

    def start(self):
        port = self.a.port
        while port < self.a.port + 50:  # never talk to a server that is not ours
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2).close()
                port += 1
            except urllib.error.HTTPError:
                port += 1
            except OSError:
                break
        self.url = "http://127.0.0.1:%d" % port
        env = dict(os.environ, FLASHNEXT_HOT_LIST=str(self.a.dir / ("%s.hot" % self.tag)))
        self.log = self.a.dir / ("server-%s-%s.log" % (self.tag, time.strftime("%m%d-%H%M%S")))
        cmd = [str(HERE / "llama-server"), "-m", self.model, "--host", "127.0.0.1", "--port", str(port), "--no-webui", "-np", "1",
               "-c", str(self.a.ctx)] + self.a.server_args.split()
        with open(self.log, "w") as f:
            self.proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return True
            except OSError:
                pass
            time.sleep(1)
        say("#   the server did not start: " + " | ".join(self.log.read_text(errors="replace").splitlines()[-3:])[:400])
        self.stop()
        return False

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(30)
                except subprocess.TimeoutExpired:
                    die("the server cannot be stopped (stuck in the GPU driver); reboot, then start the test again to go on")
        self.proc = None

    def chat(self, stats):
        def f(messages, tools):
            body = {"model": "llama", "messages": sendable(messages), "tools": tools, "tool_choice": "auto", "max_tokens": self.a.max_tokens,
                    "temperature": self.a.temperature}
            if self.a.effort:
                body["chat_template_kwargs"] = {"reasoning_effort": self.a.effort}
            why = ""
            for attempt in range(3):
                try:
                    q = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                    with urllib.request.urlopen(q, timeout=1800) as r:
                        d = json.load(r)
                    t = d.get("timings") or {}
                    stats["gen_n"] += t.get("predicted_n", 0)
                    stats["gen_ms"] += t.get("predicted_ms", 0.0)
                    stats["pp_n"] += t.get("prompt_n", 0)
                    stats["pp_ms"] += t.get("prompt_ms", 0.0)
                    return d
                except urllib.error.HTTPError as e:  # the server works but refuses: a reply it cannot parse, a full context
                    why = "HTTP %d: %s" % (e.code, e.read().decode(errors="replace")[:300])
                    stats["refused"] += 1
                    if e.code < 500:
                        break
                except (OSError, ValueError) as e:
                    time.sleep(3)
                    if not self.alive() or isinstance(e, TimeoutError) or "timed out" in str(e):
                        stats["down"] = "%s: %s" % (type(e).__name__, e)
                        raise ServerDown(stats["down"])
                    why = "%s: %s" % (type(e).__name__, e)
            if why.startswith("HTTP"):
                raise RuntimeError(why)
            stats["down"] = why
            raise ServerDown(why)
        return f


class SafeToolBox(ae.ToolBox):
    """a search pattern of the model must not hang the night"""
    def _t_search(self, a):
        def alarm(*_):
            raise TimeoutError("the search took too long; use a simpler pattern")
        old = signal.signal(signal.SIGALRM, alarm)
        signal.alarm(20)
        try:
            return super()._t_search(a)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


# ------------------------------------------------------------------------------------------------------------ the run

def results(a):
    out = {t: {} for t in TAGS}
    f = a.dir / "results.jsonl"
    if f.exists():
        for x in f.read_text().splitlines():
            try:
                r = json.loads(x)
                out[r["tag"]][r["task_id"]] = r
            except (ValueError, KeyError):  # the line that was being written when the power went
                pass
    return out


def one_task(a, srv, task, box):
    stats = {"gen_n": 0, "gen_ms": 0.0, "pp_n": 0, "pp_ms": 0.0, "refused": 0, "down": ""}
    t0 = time.time()
    r = ae.run_task(task, srv.chat(stats), box, workroot=a.work, max_turns=a.max_turns, context_limit=a.ctx - a.max_tokens)
    if stats["down"]:
        raise ServerDown(stats["down"])
    msgs = r.pop("messages")
    r.update(tag=srv.tag, seconds=round(time.time() - t0, 1), stats=stats)
    ep = r["episode"]
    ae.write_transcript(msgs, a.dir / "transcripts" / srv.tag / re.sub(r"[^\w.-]", "_", task.task_id), "%s, %s" % (a.names[srv.tag], task.task_id),
                        "%s, target tests %d/%d, %d broken, %s, %d turns" % ("RESOLVED" if r["resolved"] else "not resolved", r["f2p_passed"],
                        r["f2p_total"], r["n_regressions"], ep["stop_reason"], ep["turns"]))
    return r


def run(a):
    a.dir.mkdir(parents=True, exist_ok=True)
    a.cache.mkdir(parents=True, exist_ok=True)
    a.work = a.dir / "work"
    shutil.rmtree(a.work, ignore_errors=True)
    a.work.mkdir()
    (a.dir / "check-output.txt").unlink(missing_ok=True)
    ae.ToolBox = SafeToolBox
    tasks, data_sha = load_tasks(a)
    if not tasks:
        die("no tasks selected")
    boxes = sandboxes(a, {t.lang for t in tasks})
    tasks = check_tasks(a, tasks, boxes, data_sha)
    ver = subprocess.run([str(HERE / "llama-server"), "--version"], capture_output=True, text=True)
    ver = (re.findall(r"version: ([^\n]*)", ver.stderr + ver.stdout) or ["?"])[0]
    setup = {"data": data_sha, "server": ver, "args": a.server_args, "ctx": a.ctx, "temperature": a.temperature, "effort": a.effort,
             "max_tokens": a.max_tokens, "max_turns": a.max_turns}
    for t in TAGS:
        setup[t] = "%s, %d bytes" % (os.path.basename(a.model[t]), os.stat(a.model[t]).st_size)
    sf = a.dir / "setup.json"
    if sf.exists():
        old = json.loads(sf.read_text())
        diff = [k for k in setup if old.get(k) != setup[k]]
        if diff:
            for k in diff:
                say("#   %s: before %r, now %r" % (k, old.get(k), setup[k]))
            die("the results in %s are from another setup (above). Set FN_SACB_DIR to a new folder, or move the old one away" % a.dir)
    sf.write_text(json.dumps(setup, indent=1))
    rf = a.dir / "results.jsonl"
    if rf.exists() and not rf.read_bytes().endswith(b"\n"):  # a line torn by a crash must not swallow the next result
        with open(rf, "a") as f:
            f.write("\n")
    done = results(a)
    say("# %d tasks for each file; done so far: %s" % (len(tasks), ", ".join("%s %d" % (a.names[t], sum(x.task_id in done[t] for x in tasks)) for t in TAGS)))
    t0, n_run, t_run, srv = time.time(), 0, 0.0, None
    stopped = ""
    try:
        for bi in range(0, len(tasks), a.block):
            block = tasks[bi:bi + a.block]
            if all(x.task_id in done[t] for t in TAGS for x in block):
                continue
            if a.hours and time.time() - t0 > a.hours*3600:
                stopped = "the %g hours are over" % a.hours
                break
            for t in (TAGS if (bi//a.block) % 2 == 0 else TAGS[::-1]):
                todo = [x for x in block if x.task_id not in done[t]]
                if not todo:
                    continue
                srv = Server(a, t, a.model[t])
                if not srv.start() and not srv.start():
                    die("the server for %s does not start, see %s" % (a.names[t], srv.log))
                for x in todo:
                    r = None
                    for attempt in (1, 2):
                        try:
                            r = one_task(a, srv, x, boxes[x.lang])
                            break
                        except ServerDown as e:
                            say("#   %s, %s: the server failed (%s)%s" % (a.names[t], x.task_id, str(e)[:120], ", once more" if attempt == 1 else
                                "; left for the next start of this test"))
                            srv.stop()
                            time.sleep(10)
                            if not srv.start():
                                die("the server does not come back, see %s" % srv.log)
                    if r is None:
                        continue
                    with open(a.dir / "results.jsonl", "a") as f:
                        f.write(json.dumps(r) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    done[t][x.task_id] = r
                    n_run, t_run = n_run + 1, t_run + r["seconds"]
                    left = sum(y.task_id not in done[u] for u in TAGS for y in tasks)
                    ep, st = r["episode"], r["stats"]
                    say("%s  %-14s %-28s %-8s tests %2d/%-2d %s %2d turns %6d tok %5.1f tok/s %5.1f min | %s | %d left, ~%.1f h" % (
                        time.strftime("%H:%M"), a.names[t], x.task_id[:28], "RESOLVED" if r["resolved"] else "no", r["f2p_passed"], r["f2p_total"],
                        "%d broken" % r["n_regressions"] if r["n_regressions"] else "        ", ep["turns"], ep["completion_tokens"],
                        1000*st["gen_n"]/st["gen_ms"] if st["gen_ms"] else 0.0, r["seconds"]/60,
                        ", ".join("%s %d/%d" % (a.names[u], sum(v["resolved"] for v in done[u].values()), len(done[u])) for u in TAGS),
                        left, left*t_run/n_run/3600))
                srv.stop()
                srv = None
    except KeyboardInterrupt:
        stopped = "interrupted"
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if srv is not None:
            srv.stop()
        shutil.rmtree(a.work, ignore_errors=True)
    left = sum(x.task_id not in done[t] for t in TAGS for x in tasks)
    if left:
        say("# stopped%s: %d of %d runs are left. Start the same command again to go on" % (": " + stopped if stopped else "", left, 2*len(tasks)))
    report(a)


# --------------------------------------------------------------------------------------------------------- the report

def sign_test(n1, n2):
    """two-sided exact test on the tasks only one of the two solved"""
    n, k = n1 + n2, min(n1, n2)
    return min(1.0, 2*sum(math.comb(n, i) for i in range(k + 1))/2**n) if n else 1.0


def report(a):
    done = results(a)
    both = sorted(set(done["a"]) & set(done["b"]))
    say("")
    say("# SACB: %s against %s, the %d tasks both have done" % (a.names["a"], a.names["b"], len(both)))
    if not both:
        say("# nothing to compare yet")
        return
    A, B = [[done[t][k] for k in both] for t in TAGS]

    def total(rs, f):
        return sum(f(r) for r in rs)

    def line(what, f, fm="%.1f"):
        say("    %-40s %16s %16s" % (what, fm % f(A), fm % f(B)))
    n = len(both)
    say("    %-40s %16s %16s" % ("", a.names["a"], a.names["b"]))
    line("tasks resolved", lambda x: total(x, lambda r: r["resolved"]), "%d of " + str(n))
    for lang in sorted({r["lang"] for r in A}):
        m = sum(r["lang"] == lang for r in A)
        line("  " + lang, lambda x: total(x, lambda r: r["resolved"] and r["lang"] == lang), "%d of " + str(m))
    line("hidden target tests passed, mean of tasks", lambda x: 100*total(x, lambda r: r["partial"])/n, "%.1f%%")
    line("tasks where working tests were broken", lambda x: total(x, lambda r: r["n_regressions"] > 0), "%d")
    line("tool calls a task", lambda x: total(x, lambda r: r["episode"]["tool_calls"])/n)
    line("  of them rejected", lambda x: 100*total(x, lambda r: r["episode"]["tool_errors"])/max(1, total(x, lambda r: r["episode"]["tool_calls"])), "%.1f%%")
    line("  with invalid JSON (all tasks)", lambda x: total(x, lambda r: r["episode"]["bad_tool_json"]), "%d")
    line("replies without a tool call (all tasks)", lambda x: total(x, lambda r: r["episode"]["nudges"]), "%d")
    line("replies cut off at the limit (all tasks)", lambda x: total(x, lambda r: r["episode"]["truncated_turns"]), "%d")
    line("replies the server refused (all tasks)", lambda x: total(x, lambda r: r["stats"]["refused"]), "%d")
    line("tasks not finished by the model itself", lambda x: total(x, lambda r: not r["episode"]["finished"]), "%d")
    line("turns a task", lambda x: total(x, lambda r: r["episode"]["turns"])/n)
    line("generated tokens a task", lambda x: total(x, lambda r: r["episode"]["completion_tokens"])/n, "%.0f")
    line("largest context", lambda x: max(r["episode"]["peak_context"] for r in x), "%d")
    line("decoding, tok/s", lambda x: 1000*total(x, lambda r: r["stats"]["gen_n"])/max(1e-9, total(x, lambda r: r["stats"]["gen_ms"])))
    line("prompts, tok/s", lambda x: 1000*total(x, lambda r: r["stats"]["pp_n"])/max(1e-9, total(x, lambda r: r["stats"]["pp_ms"])))
    line("minutes a task", lambda x: total(x, lambda r: r["seconds"])/n/60)
    only_a = [k for k in both if done["a"][k]["resolved"] and not done["b"][k]["resolved"]]
    only_b = [k for k in both if done["b"][k]["resolved"] and not done["a"][k]["resolved"]]
    p = sign_test(len(only_a), len(only_b))
    say("# resolved only by %s: %d, only by %s: %d; a gap like this comes up by chance in %.0f%% of runs with equal files: %s" % (
        a.names["a"], len(only_a), a.names["b"], len(only_b), 100*p, "a clear difference" if p < 0.05 else "no clear difference"))
    d = [y["partial"] - x["partial"] for x, y in zip(A, B)]
    if n > 1:
        m = sum(d)/n
        err = math.sqrt(sum((x - m)**2 for x in d)/(n - 1)/n)
        say("# target tests passed, %s minus %s: %+.1f ± %.1f points: %s" % (a.names["b"], a.names["a"], 100*m, 100*err,
            "a clear difference" if n >= 10 and abs(m) > 2*err else "no clear difference"))
    if n < 30:
        say("# only %d tasks: enough to see that the test works, not to judge the files" % n)
    diff = [k for k in both if done["a"][k]["resolved"] != done["b"][k]["resolved"] or done["a"][k]["f2p_passed"] != done["b"][k]["f2p_passed"]]
    if diff:
        say("# tasks with different results (target tests passed, * = resolved); transcripts in %s" % (a.dir / "transcripts"))
        for k in diff:
            x, y = done["a"][k], done["b"][k]
            say("    %-34s %-12s %16s %16s" % (k, x["category"], *("%d/%d%s" % (r["f2p_passed"], r["f2p_total"], "*" if r["resolved"] else " ") for r in (x, y))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "report"])
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "fn-sacb")
    p.add_argument("--model-a", default="")
    p.add_argument("--model-b", default="")
    p.add_argument("--name-a", default="A")
    p.add_argument("--name-b", default="B")
    p.add_argument("--data", default="")
    p.add_argument("--lang", choices=["all", "python", "typescript"], default="all")
    p.add_argument("--tasks", type=int, default=0, help="only the first N (0 = all 60)")
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--hours", type=float, default=0, help="start no new block after this many hours (0 = no limit)")
    p.add_argument("--ctx", type=int, default=65536)
    p.add_argument("--max-tokens", type=int, default=16384, help="a turn, so a reply stuck in a loop ends")
    p.add_argument("--max-turns", type=int, default=50)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--effort", default="", help="reasoning_effort for the chat template (default: the model's own)")
    p.add_argument("--server-args", default="--nvme-mode on --moe-preset quality")
    p.add_argument("--port", type=int, default=8399)
    a = p.parse_args()
    a.dir, a.cache = a.dir.resolve(), a.cache.resolve()
    a.model, a.names = {"a": a.model_a, "b": a.model_b}, {"a": a.name_a, "b": a.name_b}
    if a.cmd == "report":
        report(a)
    else:
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        run(a)


if __name__ == "__main__":
    main()
