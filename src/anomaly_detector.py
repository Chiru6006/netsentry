"""
anomaly_detector.py

Predictive failure detection for fleet telemetry.

Approach mirrors what's described in the JD's "Fleet Health & Predictive
Infrastructure" section: correlate multiple telemetry signals per device,
score anomaly severity, and surface devices trending toward failure BEFORE
they cause customer impact -- rather than alerting only after a hard
threshold breach.

Two complementary techniques are combined:
  1. Isolation Forest (unsupervised ML) -- learns what "normal" telemetry
     looks like across the fleet and scores how much of an outlier each
     device's current behavior is.
  2. Rolling z-score trend detection -- flags devices whose metrics are
     drifting away from their own recent baseline, which catches slow
     degradation (failing fan, flapping optic, memory leak) even before
     it looks anomalous relative to the rest of the fleet.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLS = ["cpu_pct", "mem_pct", "iface_error_rate", "latency_ms", "pkt_loss_pct", "temp_c"]


@dataclass
class DeviceRiskScore:
    device_id: str
    device_role: str
    anomaly_score: float       # higher = more anomalous (Isolation Forest, rescaled 0-100)
    trend_score: float         # higher = faster degradation trend (0-100)
    predictive_risk: float     # blended score used for triage priority
    severity: str              # LOW / MEDIUM / HIGH / CRITICAL
    top_signal: str            # which metric is driving the score


def _latest_window(df: pd.DataFrame, device_id: str, window: int = 12) -> pd.DataFrame:
    return df[df.device_id == device_id].sort_values("timestamp").tail(window)


def _rolling_trend_score(df: pd.DataFrame, device_id: str, window: int = 12) -> tuple[float, str]:
    """
    Compares the most recent window's mean against the device's own
    earlier baseline. Returns a 0-100 trend severity and the metric
    most responsible for it.
    """
    dev_df = df[df.device_id == device_id].sort_values("timestamp")
    if len(dev_df) < window * 2:
        return 0.0, "n/a"

    baseline = dev_df.iloc[: -window][FEATURE_COLS].mean()
    recent = dev_df.iloc[-window:][FEATURE_COLS].mean()
    std = dev_df.iloc[: -window][FEATURE_COLS].std().replace(0, 1e-6)

    z = ((recent - baseline) / std).clip(lower=0)  # only care about degradation direction
    top_signal = z.idxmax()
    trend_score = float(np.clip(z.max() * 12, 0, 100))  # rescale into a readable 0-100 band
    return trend_score, top_signal


def score_fleet(df: pd.DataFrame, contamination: float = 0.15) -> list[DeviceRiskScore]:
    """
    Fits an Isolation Forest on the latest snapshot per device, blends it
    with a per-device trend score, and returns a ranked risk list.
    """
    latest = (
        df.sort_values("timestamp")
        .groupby("device_id")
        .tail(1)
        .set_index("device_id")
    )

    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    iso.fit(latest[FEATURE_COLS])
    raw_scores = -iso.score_samples(latest[FEATURE_COLS])  # higher = more anomalous
    anomaly_scaled = 100 * (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9)

    results = []
    for i, device_id in enumerate(latest.index):
        trend_score, top_signal = _rolling_trend_score(df, device_id)
        anomaly_score = float(anomaly_scaled[i])
        # Blend: anomaly score catches "looks weird right now", trend score
        # catches "getting worse over time" -- weighting trend slightly
        # higher since it's the earlier warning signal.
        predictive_risk = round(0.45 * anomaly_score + 0.55 * trend_score, 1)

        if predictive_risk >= 70:
            severity = "CRITICAL"
        elif predictive_risk >= 45:
            severity = "HIGH"
        elif predictive_risk >= 20:
            severity = "MEDIUM"
        else:
            severity = "LOW"

        results.append(DeviceRiskScore(
            device_id=device_id,
            device_role=latest.loc[device_id, "device_role"],
            anomaly_score=round(anomaly_score, 1),
            trend_score=round(trend_score, 1),
            predictive_risk=predictive_risk,
            severity=severity,
            top_signal=top_signal,
        ))

    return sorted(results, key=lambda r: r.predictive_risk, reverse=True)


if __name__ == "__main__":
    telemetry = pd.read_csv("data/fleet_telemetry.csv", parse_dates=["timestamp"])
    ranked = score_fleet(telemetry)
    print(f"{'DEVICE':<10}{'ROLE':<15}{'RISK':<8}{'SEVERITY':<10}{'TOP SIGNAL':<18}")
    for r in ranked[:15]:
        print(f"{r.device_id:<10}{r.device_role:<15}{r.predictive_risk:<8}{r.severity:<10}{r.top_signal:<18}")
