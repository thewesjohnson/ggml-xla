"""Rank what a profiled run spends its time on: the host's phases per call (calls.jsonl) and the TPU's time per op,
summed by the ggml node and translation step each op carries as its name (ggml_stablehlo's locations).
  python costs.py <GGML_XLA_PROFILE dir> [top]
Prints COST lines, most time first: ms per decode call and share of the step, for every host phase and step.
"""
import collections
import glob
import json
import re
import statistics
import sys


def host_costs(d):
    calls = [json.loads(l) for l in open(f"{d}/calls.jsonl")]
    dec = [c for c in calls if c["nodes"] and c["call"] > 1] or calls   # the first call is the prompt's
    gaps = [(b["start_us"] - a["start_us"]) for a, b in zip(dec, dec[1:])]
    med = lambda k: statistics.median(c[k] for c in dec) / 1e3
    step = statistics.median(gaps) / 1e3 if gaps else sum(med(k) for k in ("prep_us", "upload_us", "exec_us", "download_us"))
    out = {f"host {k[:-3]}": med(k) for k in ("prep_us", "upload_us", "download_us", "get_us", "set_us")}
    out["device (exec)"] = med("exec_us")
    out["llama.cpp between calls"] = max(0.0, step - sum(out.values()))
    return out, step, len(dec)


def device_costs(d):
    from xprof.convert import raw_to_tool_data
    xs = sorted(glob.glob(f"{d}/xspace_*.pb"))
    a, b = map(int, re.search(r"xspace_(\d+)_(\d+)", xs[0]).group(1, 2))
    data, _ = raw_to_tool_data.xspace_to_tool_data(xs, "hlo_stats", {})
    if not data:   # the plugin's buffer ends in one byte xprof won't parse (tpu.md, run 12): read it without that byte
        trimmed = f"{d}/trimmed_{a}_{b}.xplane.pb"
        open(trimmed, "wb").write(open(xs[0], "rb").read()[:-1])
        data, _ = raw_to_tool_data.xspace_to_tool_data([trimmed], "hlo_stats", {})
    table = json.loads(data)
    cols = [c["label"] if isinstance(c, dict) else c for c in table["cols"]]
    t_col = next(i for i, c in enumerate(cols) if "self time" in c.lower() and "us" in c.lower() and "total" in c.lower())
    by_label = collections.Counter()
    for row in table["rows"]:
        cells = [c.get("v") if isinstance(c, dict) else c for c in row["c"]]
        label = next((s for s in cells if isinstance(s, str) and "|" in s and not s.startswith("%")), None)
        by_label[label or "(no label: " + str(cells[cols.index(next(c for c in cols if "category" in c.lower()))]) + ")"] += cells[t_col]
    return by_label, b - a


def step_of(label):   # "ffn_down-3|MUL_MAT/unpack q4_0" -> ("MUL_MAT", "unpack q4_0"); layer numbers dropped
    label = (label or "").split(";")[0]   # a fusion's name joins its ops' names: the first one names it
    m = re.match(r"(.*?)\|(\w+)((?:/[^/:]*)*)", label)
    if not m: return label, ""
    steps = [re.sub(r"(-|_l)\d+\b", "", s) for s in m.group(3).split("/")[1:]]   # a layer's number, not q6_K's
    return m.group(2), "/".join(steps) or "compute"


def xfer(d):   # the decode calls' host-to-device transfers: their count, bytes and time, inside upload_us
    calls = [json.loads(l) for l in open(f"{d}/calls.jsonl")]
    dec = [c for c in calls if c["nodes"] and c["call"] > 1 and "xfer_n" in c]
    if not dec:
        return
    med = lambda k: statistics.median(c[k] for c in dec)
    slow = collections.Counter(c["xfer_slowest"] for c in dec).most_common(1)[0][0]
    print(f"XFER {med('xfer_n'):.0f} transfers, {med('xfer_bytes') / 1e3:.1f} KB, {med('xfer_us') / 1e3:.3f} ms of upload "
          f"{med('upload_us') / 1e3:.3f} ms per decode call; slowest {med('xfer_slowest_us') / 1e3:.3f} ms, most often {slow}")


def main():
    d = sys.argv[1]
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    host, step_ms, n = host_costs(d)
    print(f"STEP {step_ms:.2f} ms per decode call, median of {n} calls")
    xfer(d)
    rows = [(ms, "host", k) for k, ms in host.items() if k != "device (exec)"]
    try:
        by_label, n_prof = device_costs(d)
        total_us = sum(by_label.values())
        exec_ms = host["device (exec)"]
        steps = collections.Counter()
        for label, us in by_label.items():
            op, st = step_of(label)
            steps[f"{op} {st}"] += us
        # the trace's TPU time, scaled to the median exec: idle gaps inside exec stay unattributed
        for k, us in steps.items():
            rows.append((us / n_prof / 1e3, "device", k))
        print(f"TRACE {total_us / n_prof / 1e3:.2f} ms of TPU op time per call over {n_prof} calls; exec {exec_ms:.2f} ms")
        for label, us in by_label.most_common(60):   # 60 covers both ffn_out and attn_output in large traces
            print(f"  TOP_OP {us / n_prof / 1e3:8.3f} ms  {label}")
    except Exception as e:   # no trace, or xprof absent: the host phases still rank
        print("NO_DEVICE_TRACE", type(e).__name__, str(e)[:200])
        rows.append((host["device (exec)"], "device", "(exec, unattributed)"))
    for ms, where, what in sorted(rows, reverse=True)[:top]:
        print(f"COST {ms:9.3f} ms  {100 * ms / step_ms:5.1f}%  {where:6s} {what}")


if __name__ == "__main__":
    main()
