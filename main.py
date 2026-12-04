#!/usr/bin/env python3
"""Vibration trend classifier (original, Python stdlib only).

Reads one JSON line per case from MAKEFUN_INPUT_DIR, writes one JSON line
per case to MAKEFUN_OUTPUT_DIR: {"label": ..., "onset_time": ...}.
Method: work in log10 amplitude. Separate low inactive floor readings by
the largest log gap, drop isolated glitches, then find the best change
point on binned medians and tell a step (flat new plateau), a sustained
rise (level keeps climbing), a spike (peak then return to baseline) and
no change apart, with the insufficient-data rules from the brief.
"""
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(xs):
    return statistics.median(xs)


def active_split(t, v):
    """Return (active_idx, inactive_idx).

    Inactive floor readings sit far below the operating level. Two
    detectors, either may mark a reading inactive: (a) a large gap in
    sorted log values with a tight low cluster far below the rest;
    (b) the 10th percentile far below the median, with the threshold
    at their geometric mean.
    """
    y = [math.log10(x) if x > 0 else None for x in v]
    inactive = set(i for i, yy in enumerate(y) if yy is None)
    fin = sorted((yy, i) for i, yy in enumerate(y) if yy is not None)
    for _ in range(2):
        rest = [(yy, i) for yy, i in fin if i not in inactive]
        if len(rest) < 6:
            break
        gaps = [(rest[k + 1][0] - rest[k][0], k) for k in range(len(rest) - 1)]
        g, k = max(gaps)
        if g <= 0.45:
            break
        low = rest[:k + 1]
        high = rest[k + 1:]
        if len(low) < 2 or len(high) < 3:
            break
        if med([yy for yy, _ in low]) > med([yy for yy, _ in high]) - 0.45:
            break
        inactive.update(i for _, i in low)
    pos = sorted(x for x in v if x > 0)
    if len(pos) >= 10:
        p10 = pos[int(0.10 * (len(pos) - 1))]
        m = statistics.median(pos)
        if p10 < 0.4 * m:
            thr = math.sqrt(p10 * m)
            inactive.update(i for i, x in enumerate(v) if x < thr)
    active = [i for i in range(len(t)) if i not in inactive]
    return active, inactive


def glitches(t, y):
    """Indices whose log value is isolated from both neighbours."""
    bad = set()
    n = len(y)
    for i in range(n):
        nb = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n and j != i:
                nb.append(y[j])
        if len(nb) < 2:
            continue
        m = med(nb)
        if abs(y[i] - m) > 0.55 and max(nb) - min(nb) < 0.35:
            bad.add(i)
    return bad


def classify(t, v):
    act, _ = active_split(t, v)
    if len(act) < 15 or t[act[-1]] - t[act[0]] < 14:
        return "insufficient_data", None
    ta = [t[i] for i in act]
    ya = [math.log10(v[i]) for i in act]
    bad = glitches(ta, ya)
    tc = [x for k, x in enumerate(ta) if k not in bad]
    yc = [x for k, x in enumerate(ya) if k not in bad]
    if len(tc) < 15:
        return "insufficient_data", None
    # noise from successive diffs
    diffs = sorted(abs(yc[i + 1] - yc[i]) for i in range(len(yc) - 1)
                   if tc[i + 1] - tc[i] < 3 * med([tc[j + 1] - tc[j]
                   for j in range(len(tc) - 1)]) or True)
    sig = max(0.02, (med(diffs) / 0.6745 / math.sqrt(2)) if diffs else 0.05)
    # equal-count bins (median level per bin)
    nb = max(6, min(24, len(tc) // 4))
    bs = len(tc) // nb
    bins = []
    for b in range(nb):
        s = b * bs
        e = len(tc) if b == nb - 1 else (b + 1) * bs
        bins.append((med(tc[s:e]), med(yc[s:e]), e - s, s, e))
    bt = [b[0] for b in bins]
    by = [b[1] for b in bins]
    pre_lvl = med(by[:3])
    end_lvl = med(by[-3:])
    peak_i = max(range(len(by)), key=lambda i: by[i])
    peak_lvl = by[peak_i]
    # rule C: tail-only departure, 2-5 elevated readings, <7 days.
    # Only when the readings just before the tail are NOT elevated:
    # a departure that built up earlier is a real change, not rule C.
    tail = [i for i in range(len(tc) - 1, max(-1, len(tc) - 6), -1)
            if yc[i] > pre_lvl + 0.3]
    if 2 <= len(tail) <= 5:
        first_tail = min(tail)
        last_pre = first_tail - 1
        if last_pre >= 0:
            before = yc[max(0, last_pre - 4):last_pre + 1]
            if before and med(before) < pre_lvl + 0.15:
                mid = (tc[last_pre] + tc[first_tail]) / 2
                if tc[-1] - mid < 7:
                    return "insufficient_data", None
    # spike: peak well above baseline, end back near baseline
    if (peak_lvl - pre_lvl > 0.22 and end_lvl - pre_lvl < 0.15
            and peak_i < len(by) - 2):
        after = by[peak_i + 1:]
        if after and med(after[-2:]) - pre_lvl < 0.18:
            # onset: first bin reaching halfway to the peak
            on = None
            for i in range(peak_i + 1):
                if by[i] > pre_lvl + 0.5 * (peak_lvl - pre_lvl):
                    on = bins[i][3]
                    break
            if on is None:
                on = bins[peak_i][3]
            onset = (tc[on - 1] + tc[on]) / 2 if on > 0 else tc[0]
            return "spike_recovery", onset
    # best single split over bins
    best = None
    for s in range(2, len(bins) - 1):
        pre_n = sum(b[2] for b in bins[:s])
        post_n = sum(b[2] for b in bins[s:])
        if pre_n < 6 or post_n < 7:
            continue
        if bt[s - 1] - bt[0] < 10 or bt[-1] - bt[s] < 14:
            continue
        d = med(by[s:]) - med(by[:s])
        if d <= 0:
            continue
        z = d / (sig * math.sqrt(1 / pre_n + 1 / post_n) + 0.03)
        jump = med(by[s:s + 2]) - med(by[max(0, s - 2):s])
        if best is None or z > best[0]:
            best = (z, d, jump, s)
    if best and best[0] > 2.5 and best[1] > 0.06 and best[2] > 0.4 * best[1]:
        _, d, _, s = best
        first = bins[s][3]
        onset = (tc[first - 1] + tc[first]) / 2 if first > 0 else tc[0]
        # rise vs step: does the post-onset level keep climbing?
        post = by[s:]
        post_t = bt[s:]
        if len(post) >= 3:
            # slope of post bins (dex per day)
            mt, my = med(post_t), med(post)
            num = sum((a - mt) * (b - my) for a, b in zip(post_t, post))
            den = sum((a - mt) ** 2 for a in post_t) or 1
            slope = num / den
            post_rise = slope * (post_t[-1] - post_t[0])
            if post_rise > 0.25 and post_rise > 0.5 * d:
                return "sustained_rise", onset
        return "step_stable", onset
    # gradual rise with no clean step
    if len(bt) >= 3:
        mt, my = med(bt), med(by)
        num = sum((a - mt) * (b - my) for a, b in zip(bt, by))
        den = sum((a - mt) ** 2 for a in bt) or 1
        slope = num / den
        if slope * (bt[-1] - bt[0]) > 0.30:
            # onset: first bin clearly above baseline
            on = None
            for i in range(len(by)):
                if by[i] > pre_lvl + 0.15:
                    on = bins[i][3]
                    break
            if on is not None and on > 0:
                return "sustained_rise", (tc[on - 1] + tc[on]) / 2
    return "no_change", None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = sorted(f for f in os.listdir(inp) if f.endswith(".in")) \
        if os.path.isdir(inp) else []
    if not files:  # stdin fallback: one JSON line in, one out
        line = sys.stdin.readline()
        if not line.strip():
            return
        d = json.loads(line)
        label, onset = classify(d["timestamps"], d["values"])
        sys.stdout.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
        return
    os.makedirs(outp, exist_ok=True)
    for f in files:
        with open(os.path.join(inp, f), encoding="utf-8") as fh:
            d = json.loads(fh.read())
        label, onset = classify(d["timestamps"], d["values"])
        stem = f[:-3]
        with open(os.path.join(outp, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
