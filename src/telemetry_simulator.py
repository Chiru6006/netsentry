"""
telemetry_simulator.py

Generates synthetic time-series telemetry for a simulated fleet of network
devices (switches, routers, SD-WAN edge nodes). Mimics the kind of metrics
you'd pull from SolarWinds / NetScout / SNMP polling in a real environment:
CPU load, memory utilization, interface error rate, latency, packet loss,
and chassis temperature.

A configurable number of devices are seeded with "degrading" failure
patterns (slow drift toward failure) so the anomaly detector has real
signal to find -- this mirrors real hardware degradation (failing fans,
flapping optics, memory leaks) rather than pure random noise.
"""

import numpy as np
import pandas as pd


DEVICE_ROLES = ["core-switch", "access-switch", "edge-router", "sdwan-node"]


def _healthy_series(n_points: int, base: float, noise: float, rng: np.random.Generator) -> np.ndarray:
    """Stable metric fluctuating around a baseline with normal noise."""
    return base + rng.normal(0, noise, n_points)


def _degrading_series(n_points: int, base: float, noise: float, onset: int,
                       severity: float, rng: np.random.Generator) -> np.ndarray:
    """
    Metric that stays healthy until `onset`, then drifts upward
    (e.g. rising error rate / temperature / CPU as hardware degrades).
    """
    values = base + rng.normal(0, noise, n_points)
    if onset < n_points:
        ramp = np.linspace(0, severity, n_points - onset)
        values[onset:] += ramp
    return values


def generate_fleet_telemetry(
    num_devices: int = 40,
    hours: int = 72,
    samples_per_hour: int = 4,
    failing_device_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Build a long-format DataFrame of fleet telemetry.

    Returns columns:
        timestamp, device_id, device_role,
        cpu_pct, mem_pct, iface_error_rate, latency_ms, pkt_loss_pct, temp_c,
        is_failing_device (ground truth label, for evaluating the detector)
    """
    rng = np.random.default_rng(seed)
    n_points = hours * samples_per_hour
    timestamps = pd.date_range("2026-07-01", periods=n_points, freq=f"{60 // samples_per_hour}min")

    num_failing = max(1, int(num_devices * failing_device_ratio))
    failing_ids = set(rng.choice(num_devices, size=num_failing, replace=False))

    rows = []
    for dev_idx in range(num_devices):
        device_id = f"dev-{dev_idx:03d}"
        role = rng.choice(DEVICE_ROLES)
        is_failing = dev_idx in failing_ids

        if is_failing:
            onset = int(rng.uniform(0.4, 0.75) * n_points)  # failure starts partway through the window
            cpu = _degrading_series(n_points, base=35, noise=4, onset=onset, severity=45, rng=rng)
            mem = _degrading_series(n_points, base=40, noise=3, onset=onset, severity=35, rng=rng)
            err = _degrading_series(n_points, base=0.02, noise=0.01, onset=onset, severity=2.5, rng=rng)
            lat = _degrading_series(n_points, base=8, noise=1.5, onset=onset, severity=40, rng=rng)
            loss = _degrading_series(n_points, base=0.01, noise=0.01, onset=onset, severity=3.0, rng=rng)
            temp = _degrading_series(n_points, base=42, noise=1.5, onset=onset, severity=18, rng=rng)
        else:
            cpu = _healthy_series(n_points, base=30, noise=5, rng=rng)
            mem = _healthy_series(n_points, base=38, noise=4, rng=rng)
            err = np.clip(_healthy_series(n_points, base=0.02, noise=0.01, rng=rng), 0, None)
            lat = _healthy_series(n_points, base=8, noise=1.5, rng=rng)
            loss = np.clip(_healthy_series(n_points, base=0.01, noise=0.01, rng=rng), 0, None)
            temp = _healthy_series(n_points, base=41, noise=1.5, rng=rng)

        for i, ts in enumerate(timestamps):
            rows.append({
                "timestamp": ts,
                "device_id": device_id,
                "device_role": role,
                "cpu_pct": round(float(np.clip(cpu[i], 0, 100)), 2),
                "mem_pct": round(float(np.clip(mem[i], 0, 100)), 2),
                "iface_error_rate": round(float(max(err[i], 0)), 4),
                "latency_ms": round(float(max(lat[i], 0)), 2),
                "pkt_loss_pct": round(float(np.clip(loss[i], 0, 100)), 3),
                "temp_c": round(float(temp[i]), 1),
                "is_failing_device": is_failing,
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_fleet_telemetry()
    out_path = "data/fleet_telemetry.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} telemetry rows for {df['device_id'].nunique()} devices -> {out_path}")
    print(f"Failing devices (ground truth): {sorted(df[df.is_failing_device].device_id.unique())}")
