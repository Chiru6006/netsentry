import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.telemetry_simulator import generate_fleet_telemetry
from src.anomaly_detector import score_fleet
from src.alert_engine import triage, summarize


def test_telemetry_shape():
    df = generate_fleet_telemetry(num_devices=10, hours=24)
    assert df["device_id"].nunique() == 10
    assert set(["cpu_pct", "mem_pct", "iface_error_rate", "latency_ms",
                "pkt_loss_pct", "temp_c", "is_failing_device"]).issubset(df.columns)


def test_score_fleet_returns_all_devices():
    df = generate_fleet_telemetry(num_devices=15, hours=24, seed=7)
    scores = score_fleet(df)
    assert len(scores) == 15
    assert all(0 <= s.predictive_risk <= 100 for s in scores)


def test_detector_flags_at_least_one_known_failing_device():
    df = generate_fleet_telemetry(num_devices=20, hours=72, failing_device_ratio=0.2, seed=3)
    scores = score_fleet(df)
    results = triage(scores)
    flagged = {r.device_id for r in results if r.severity in ("HIGH", "CRITICAL")}

    truth = df.groupby("device_id")["is_failing_device"].any()
    true_failing = set(truth[truth].index)

    assert len(flagged & true_failing) > 0


def test_summary_keys():
    df = generate_fleet_telemetry(num_devices=10, hours=24, seed=1)
    scores = score_fleet(df)
    results = triage(scores)
    summary = summarize(results)
    assert set(["fleet_size", "critical_count", "high_count", "auto_escalated", "healthy_pct"]) == set(summary.keys())


if __name__ == "__main__":
    test_telemetry_shape()
    test_score_fleet_returns_all_devices()
    test_detector_flags_at_least_one_known_failing_device()
    test_summary_keys()
    print("All tests passed.")
