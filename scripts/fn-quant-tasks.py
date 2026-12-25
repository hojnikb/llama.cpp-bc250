#!/usr/bin/env python3
# fn-quant-tasks.py - everyday requests with checkable answers, and the report of fn-quant-test.sh
#
#   python3 fn-quant-tasks.py ask PORT LABEL OUT.json [--effort low|high] [--max-tokens N]
#   python3 fn-quant-tasks.py report OUT.tsv TAG=NAME TAG=NAME
#
# ask: 12 requests of the kind a coding agent or a chat gets (tool calls, reading code and logs, JSON, dates, a long
# config to look things up in). Every answer is checked against the known result; nothing the model writes is executed.
# 12 answers show a broken quant, not a slightly worse one: one more or less is chance. The KLD rows tell quants apart.
import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.request

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file of the project",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"},
                       "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the project's files with a regular expression",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                       "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in the project folder",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]


def long_config():
    rnd = random.Random(5)
    names = ["cache", "worker", "socket", "queue", "index", "backup", "session", "upload", "render", "audit"]
    keys = ["timeout_ms", "max_items", "retry_limit", "buffer_kib", "poll_interval_ms"]
    lines, val = [], {}
    for i in range(36):
        sec = "%s_%02d" % (names[i % 10], i)
        lines.append("[%s]" % sec)
        for k in keys:
            val[sec, k] = rnd.randint(100, 9999)
            lines.append("%s = %d" % (k, val[sec, k]))
    return "\n".join(lines), val


CONFIG, CONFIG_VAL = long_config()
LOG = """12:01:07 INFO  api      started, version 4.2.0
12:01:09 INFO  db       pool ready, 8 connections
12:03:41 WARN  api      slow request GET /orders 2140 ms
12:04:02 ERROR storage  E1187 no space left on device: /var/lib/app/wal
12:04:02 ERROR db       E2031 write failed, transaction rolled back
12:04:03 ERROR api      E5000 POST /orders returned 500
12:04:03 WARN  queue    retry 1/3 for job 88121
12:04:09 ERROR db       E2031 write failed, transaction rolled back
12:04:09 ERROR queue    E3310 job 88121 failed after 3 retries
12:04:10 ERROR api      E5000 POST /orders returned 500"""


def last_line(t):
    ls = [x.strip() for x in t.strip().splitlines() if x.strip()]
    return ls[-1] if ls else ""


def number(want):
    # the number must be the last one in the last line (17 in "Answer: 17"), thousands separators allowed
    def f(text, calls):
        n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", last_line(text).replace("**", ""))
        return bool(n) and float(n[-1].replace(",", "")) == float(want)
    return f


def word(rx):
    return lambda text, calls: re.search(rx, last_line(text), re.I) is not None


def call(name, check):
    def f(text, calls):
        if len(calls) != 1 or calls[0][0] != name:
            return False
        try:
            return check(json.loads(calls[0][1]))
        except (ValueError, TypeError, AttributeError, KeyError):
            return False
    return f


def json_is(want):
    def f(text, calls):
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            return json.loads(t) == want
        except ValueError:
            return False
    return f


def three_bullets(text, calls):
    ls = [x for x in text.strip().splitlines() if x.strip()]
    return len(ls) == 3 and all(re.match(r"[-*] \S", x) for x in ls)


# name, request, check, with tools
TASKS = [
    ("tool: read lines", "Show me lines 40 to 60 of src/config.py, I want to see how the defaults are loaded.",
     call("read_file", lambda a: a["path"].lstrip("./") == "src/config.py" and a.get("start_line") == 40 and a.get("end_line") == 60), True),
    ("tool: search", "Where in the src folder is the function parse_header used? Search for it.",
     call("grep", lambda a: "parse_header" in a["pattern"]), True),
    ("python: output", "What does this program print?\n\n```python\ndef f(xs, seen=[]):\n    for x in xs:\n        if x not in seen:\n"
     "            seen.append(x)\n    return len(seen)\n\nprint(f([1, 2, 2]) * 10 + f([2, 3, 4]))\n```\n\nEnd with a line that has only the printed number.",
     number(24), False),
    ("python: find the bug", "This binary search sometimes never returns. Which line has the bug?\n\n```\n1 def find(a, x):\n2     lo, hi = 0, len(a)\n"
     "3     while lo < hi:\n4         mid = (lo + hi) // 2\n5         if a[mid] < x:\n6             lo = mid\n7         else:\n8             hi = mid\n"
     "9     return lo\n```\n\nExplain briefly and end with a line that has only the line number.", number(6), False),
    ("C: struct size", "On x86-64 Linux with gcc, what is sizeof(struct s) for\n\n```c\nstruct s { char a; double b; int c; short d; char e[3]; };\n```\n\n"
     "End with a line that has only the number.", number(32), False),
    ("shell: pipeline", "A file words.txt has these lines: pear, apple, fig, apple, pear, apple, kiwi (one word a line). What does\n\n"
     "```\nsort words.txt | uniq -c | sort -rn | head -n 2 | awk '{s += $1} END {print s}'\n```\n\nprint? End with a line that has only the number.",
     number(5), False),
    ("log: root cause", "Here is a log:\n\n```\n" + LOG + "\n```\n\nWhich error code is the root cause of the failed orders? End with a line that has only the code.",
     word(r"^\W*E1187\W*$"), False),
    ("JSON: extract", "Extract the data from this message as JSON with exactly the keys customer (string), items (list of objects with name and "
     "quantity), express (boolean). Reply with the JSON only.\n\n\"Hi, this is Marta Novak. Please send me two boxes of M6 bolts and one torque "
     "wrench. No rush, normal shipping is fine.\" Use the names \"M6 bolts\" and \"torque wrench\".",
     json_is({"customer": "Marta Novak", "items": [{"name": "M6 bolts", "quantity": 2}, {"name": "torque wrench", "quantity": 1}],
              "express": False}), False),
    ("config: look up", "Here is a configuration file:\n\n```\n" + CONFIG + "\n```\n\nWhat is retry_limit in the section session_26 plus max_items in "
     "the section queue_13? End with a line that has only the sum.",
     number(CONFIG_VAL["session_26", "retry_limit"] + CONFIG_VAL["queue_13", "max_items"]), False),
    ("math: battery", "A battery pack has 13 cells in series and 4 in parallel. Each cell has 3.6 V and 3.5 Ah. A scooter needs 14 Wh per km. How many "
     "full kilometres does it go with 90% of the pack's energy? End with a line that has only the whole number.", number(42), False),
    ("date", "An invoice from 20 November 2026 is due after 45 days. On which date is it due? End with a line that has only the date as YYYY-MM-DD.",
     word(r"^\W*2027-01-04\W*$"), False),
    ("format: 3 points", "Give me the three most important reasons to keep backups in another building. Reply with exactly three lines, each starting "
     "with \"- \", and nothing else.", three_bullets, False),
]


def ask(a):
    res, t_all = [], time.time()
    for name, req, check, tools in TASKS:
        body = {"messages": [{"role": "user", "content": req}], "max_tokens": a.max_tokens, "temperature": 0, "cache_prompt": False,
                "chat_template_kwargs": {"reasoning_effort": a.effort}}
        if tools:
            body["tools"] = TOOLS
        r = {"task": name, "ok": False, "why": "", "text": "", "calls": []}
        try:
            q = urllib.request.Request("http://localhost:%d/v1/chat/completions" % a.port, json.dumps(body).encode(),
                                       {"Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=a.timeout) as f:
                d = json.load(f)
            c = d["choices"][0]
            m, t = c["message"], d.get("timings", {})
            r["text"] = m.get("content") or ""
            r["reasoning"] = m.get("reasoning_content") or ""
            r["calls"] = [(x["function"]["name"], x["function"]["arguments"]) for x in m.get("tool_calls") or []]
            r["n"], r["tok_s"] = t.get("predicted_n", 0), t.get("predicted_per_second", 0.0)
            r["ok"] = bool(check(r["text"], r["calls"]))
            if not r["ok"]:
                r["why"] = "cut off at %d tokens" % a.max_tokens if c.get("finish_reason") == "length" else "wrong"
        except Exception as e:  # a dead server or a bad reply is a failed task, the others still run
            r["why"] = "no answer: %s" % e
        res.append(r)
        shown = r["text"] or " ".join("%s(%s)" % tuple(x) for x in r["calls"])
        print("#   %s %-22s %-5s %5d tok %6.1f tok/s  %s" % (a.label, name, "ok" if r["ok"] else "FAIL", r.get("n", 0), r.get("tok_s", 0.0),
              (r["why"] + ": " if r["why"] else "") + last_line(shown)[:90]), flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("#   %s: %d/%d right in %.0f s" % (a.label, sum(r["ok"] for r in res), len(res), time.time() - t_all))


def read(p):
    try:
        with open(p, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def chunks(t):
    """per chunk: KLD and top-1 (the log has running means)"""
    rows = re.findall(r"^\s*(\d+)\s+[-\d.]+ ±\s+[-\d.]+\s+[-\d.]+ ±\s+[-\d.]+\s+([-\d.]+) ±\s+[-\d.]+\s+[-\d.]+ ±\s+[-\d.]+ %\s+([\d.]+) ±", t, re.M)
    if [int(r[0]) for r in rows] != list(range(1, len(rows) + 1)):
        return []
    cum = [(0.0, 0.0)] + [((i + 1)*float(k), (i + 1)*float(p)) for i, (_, k, p) in enumerate(rows)]
    return [(b[0] - a[0], b[1] - a[1]) for a, b in zip(cum, cum[1:])]


def mean(x):
    return sum(x)/len(x)


def report(a):
    out, (ta, na), (tb, nb) = a.tsv, *[x.split("=", 1) for x in a.pair]
    rows = {}
    for line in read(out).splitlines():
        f = line.split("\t")
        if len(f) >= 6 and f[1] in ("1", "2", "3"):
            try:
                rows.setdefault(f[0], []).append((float(f[2]), float(f[4])))
            except ValueError:
                pass
    print("# %s against %s" % (na, nb))
    print("    %-34s %16s %16s   %s" % ("", na, nb, "difference"))

    def line(what, va, vb, fa, note):
        print("    %-34s %16s %16s   %s" % (what, fa % va if va is not None else "-", fa % vb if vb is not None else "-", note))

    noisy = False
    for key, what, col in (("quality", "quality, tok/s", 1), ("balanced", "balanced, tok/s", 1), ("64k", "~9,500-token prompt, tok/s", 0),
                           ("64k", "  reply after it, tok/s", 1)):
        r = {}
        for t in (ta, tb):
            r[t] = [mean([x[col] for x in rows["%s-%s%d" % (t, key, i)]]) for i in (1, 2) if rows.get("%s-%s%d" % (t, key, i))]
        va, vb = [mean(r[t]) if r[t] else None for t in (ta, tb)]
        if va is None and vb is None:
            continue
        note = ""
        if va and vb:
            note = "%+.0f%%" % (100*(vb/va - 1))
            if len(r[ta]) == 2 and len(r[tb]) == 2:
                spread = max(100*abs(r[t][0]/r[t][1] - 1) for t in (ta, tb))
                clear = min(r[ta]) > max(r[tb]) or min(r[tb]) > max(r[ta])
                note += ", equal rows differ by up to %.0f%%%s" % (spread, "" if clear else ": no clear difference")
                noisy |= not clear
        line(what, va, vb, "%.1f", note)
    total = {}
    for key, what in (("exact", "the quant alone"), ("quality", "quality"), ("balanced", "balanced")):
        both = {ta: [], tb: []}
        for text, tname in (("text", "documentation"), ("code", "code and agent text")):
            c = {t: chunks(read("%s.kld-%s-%s-%s.log" % (out, t, key, text))) for t in (ta, tb)}
            if not c[ta] and not c[tb]:
                continue
            for i, how, fm in ((0, "KLD", "%.4f"), (1, "top-1", "%.1f%%")):
                va, vb = [mean([x[i] for x in c[t]]) if c[t] else None for t in (ta, tb)]
                line("%s, %s, %s" % (how, what, "docs" if text == "text" else "code"), va, vb, fm,
                     ("%+.0f%%" % (100*(vb/va - 1)) if i == 0 else "%+.1f points" % (vb - va)) if va is not None and vb is not None and (i or va > 0) else "")
            if len(c[ta]) == len(c[tb]):
                both[ta] += c[ta]
                both[tb] += c[tb]
        if both[ta]:
            total[key] = (mean([x[0] for x in both[ta]]), mean([x[0] for x in both[tb]]), [y[0] - x[0] for x, y in zip(both[ta], both[tb])])
    if total:
        print("# KLD over both texts, chunk by chunk (lower is closer to the reference)")
        for k, (ka, kb, d) in total.items():
            better = sum(x < 0 for x in d)
            err = math.sqrt(sum((x - mean(d))**2 for x in d)/(len(d) - 1)/len(d)) if len(d) > 1 else float("nan")
            clear = len(d) >= 4 and abs(mean(d)) > 2*err
            print("    %-10s %.4f -> %.4f, difference %+.4f ± %.4f, %s closer in %d of %d chunks: %s" % (
                k, ka, kb, mean(d), err, nb, better, len(d), ("%s is closer" % (nb if mean(d) < 0 else na)) if clear else "no clear difference"))
    tk = {}
    for t in (ta, tb):
        try:
            tk[t] = json.loads(read("%s.%s-tasks.json" % (out, t)))
        except ValueError:
            pass
    if tk:
        print("# tasks: " + ", ".join("%s %d/%d" % (n, sum(r["ok"] for r in tk[t]), len(tk[t])) for t, n in ((ta, na), (tb, nb)) if t in tk) +
              " (one or two apart is chance)")
        if len(tk) == 2:
            for x, y in zip(tk[ta], tk[tb]):
                if x["ok"] != y["ok"]:
                    print("    only %s got it: %s (the other: %s)" % (na if x["ok"] else nb, x["task"], (y if x["ok"] else x)["why"]))


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("ask")
    q.add_argument("port", type=int)
    q.add_argument("label")
    q.add_argument("out")
    q.add_argument("--effort", default="low")
    q.add_argument("--max-tokens", type=int, default=3000)
    q.add_argument("--timeout", type=float, default=600)
    q = s.add_parser("report")
    q.add_argument("tsv")
    q.add_argument("pair", nargs=2)
    a = p.parse_args()
    ask(a) if a.cmd == "ask" else report(a)


if __name__ == "__main__":
    main()
