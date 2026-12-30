"""Summarize device-level W&B samples separately from PyTorch tensor memory."""

import math
import statistics


def summarize(events, max_gap=30.1):
    fields = ("gpu", "memoryAllocatedBytes", "temp", "powerWatts", "energyJoules")
    rows = []
    for event in events:
        if "_timestamp" not in event:
            continue
        values = {key: event.get("system.gpu.0." + key) for key in fields}
        clean = {k: v for k, v in values.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        if clean:
            rows.append(dict(time=event["_timestamp"], **clean))
    if not rows:
        return {}
    rows.sort(key=lambda row: row["time"])
    result = dict(samples=len(rows), sampled_span_s=rows[-1]["time"] - rows[0]["time"])
    for key, name, scale in (
        ("gpu", "utilization_pct", 1),
        ("memoryAllocatedBytes", "used_gib", 2**30),
        ("temp", "temperature_c", 1),
        ("powerWatts", "power_w", 1),
    ):
        vals = [r[key] / scale for r in rows if key in r]
        if vals:
            result.update(
                {
                    name + "_n": len(vals),
                    name + "_mean": statistics.fmean(vals),
                    name + "_median": statistics.median(vals),
                    name + "_max": max(vals),
                }
            )
    # Omit telemetry gaps (for example, profiling while a training run is paused)
    # and resets. This measures card energy within the covered periods only.
    seconds = joules = 0.0
    for a, b in zip(rows, rows[1:]):
        dt = b["time"] - a["time"]
        if 0 < dt <= max_gap and "energyJoules" in a and "energyJoules" in b:
            energy = b["energyJoules"] - a["energyJoules"]
            if energy >= 0:
                seconds += dt
                joules += energy
    if seconds:
        result.update(covered_s=seconds, gpu_kwh=joules / 3_600_000)
    return result
