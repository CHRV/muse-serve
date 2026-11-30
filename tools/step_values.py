"""The decode step's values from a run of the step-timing patch (patches/step_timing.diff).

    python3 tools/step_values.py JOB          # okc serve status JOB --json
    python3 tools/step_values.py FILE         # a saved --json output, or a plain log

The patch logs, per verify block (8, 32, 128, 256 tokens = 1, 4, 16, 32 users), the time of one
replay of the draft graph and of the target-verify graph at several context lengths, and the
device kernels of one eager step.  This prints them as tables, the draft + verify sum, the cost
of 1 000 tokens of context, and, where the run has a load's throughput, the step the judge saw
(accepted tokens / tokens a second per user) with the graphs' share of it.

The context is read from ONE KV page (see the patch's docstring): the long-context times count
attention's arithmetic, not its memory traffic.  They are a lower bound of a real step."""

import collections
import json
import os
import re
import subprocess
import sys

REPLAY = re.compile(r"Step timing: (\w+) verify, (\d+) tokens: (context .*)$")
CONTEXT = re.compile(r"context (\d+): ([\d.]+) ms a replay \(slowest block ([\d.]+)\)")
EAGER = re.compile(r"Step timing: (\w+) verify, (\d+) tokens, context (\d+): one eager step ran (\d+) kernels for ([\d.]+) ms")
KERNELS = re.compile(r"Step timing: (\w+) verify, (\d+) tokens, context (\d+): (\d.*%.*)$")
KERNEL = re.compile(r"([\d.]+)% ([\d.]+) ms x(\d+) (.*)")


def load(arg):
    """(log text, the result's rungs or [])."""
    if os.path.exists(arg):
        text = open(arg).read()
    else:
        text = subprocess.run(["okc", "serve", "status", arg, "--json"], capture_output=True, text=True, check=True).stdout
    try:
        result = json.loads(text)["result"]
        return result["startup_log"]["text"], result.get("rungs") or []
    except (ValueError, KeyError):
        return text, []


def parse(log):
    """({(role, tokens): {context: (ms, slowest block)}}, {(role, tokens): (context, kernels, ms, [(%, ms, n, name)])})."""
    replays, eager = {}, {}
    for line in log.splitlines():
        if m := EAGER.search(line):
            eager[(m[1], int(m[2]))] = [int(m[3]), int(m[4]), float(m[5]), []]
        elif m := KERNELS.search(line):
            cells = [KERNEL.match(c.strip()) for c in m[4].split(" | ")]
            eager[(m[1], int(m[2]))][3] += [(float(c[1]), float(c[2]), int(c[3]), c[4]) for c in cells if c]
        elif m := REPLAY.search(line):
            replays[(m[1], int(m[2]))] = {int(c): (float(ms), float(slow)) for c, ms, slow in CONTEXT.findall(m[3])}
    return replays, eager


def report(replays, eager, rungs):
    if not replays:
        print("no 'Step timing' line in this log (was the patch in the run? was the log cut before it?)")
        return
    contexts = sorted({c for v in replays.values() for c in v})
    judge = {8 * r["concurrency"]: 1e3 * r["acceptance"] / r["tok_s_per_user_p50"] for r in rungs
             if r.get("tok_s_per_user_p50") and r.get("acceptance")}
    print("ms a graph replay (min of the timed blocks); context = tokens each request attends to\n")
    print(f"{'tokens':>6} {'graph':>7} " + " ".join(f"{'ctx ' + str(c):>10}" for c in contexts) + f" {'per 1k ctx':>11}")
    for tokens in sorted({t for _, t in replays}):
        total = collections.Counter()
        for role in ("draft", "target"):
            row = replays.get((role, tokens), {})
            lo, hi = min(row, default=0), max(row, default=0)
            slope = 1e3 * (row[hi][0] - row[lo][0]) / (hi - lo) if hi > lo else 0
            print(f"{tokens:>6} {role:>7} " + " ".join(f"{row[c][0]:>10.3f}" if c in row else f"{'-':>10}" for c in contexts)
                  + f" {slope:>11.4f}")
            for c in row:
                total[c] += row[c][0]
        line = f"{tokens:>6} {'sum':>7} " + " ".join(f"{total[c]:>10.3f}" if c in total else f"{'-':>10}" for c in contexts)
        if tokens in judge:
            line += f"   judge's step ~{judge[tokens]:.1f} ms: the graphs are {100 * max(total.values()) / judge[tokens]:.0f} % of it"
        print(line + "\n")
    for (role, tokens), (context, n, ms, kernels) in sorted(eager.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"{role} verify, {tokens} tokens, context {context}: {n} kernels, {ms:.3f} ms in one eager step")
        for pct, kms, count, name in kernels:
            print(f"   {pct:5.1f} %  {kms:9.3f} ms  x{count:<5} {name}")


def main():
    log, rungs = load(sys.argv[1])
    report(*parse(log), rungs)


if __name__ == "__main__":
    main()
