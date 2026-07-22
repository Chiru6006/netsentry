"""
main.py

End-to-end pipeline:
  1. Generate (or load) fleet telemetry
  2. Score devices for predictive failure risk
  3. Run rule-based triage
  4. Print a fleet health report and render a dashboard PNG

Run with:  python -m src.main
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.telemetry_simulator import generate_fleet_telemetry
from src.anomaly_detector import score_fleet
from src.alert_engine import triage, summarize


def render_dashboard(telemetry: pd.DataFrame, ranked_scores, out_path: str):
    top5 = [s.device_id for s in ranked_scores[:5]]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    # Top panel: risk score bar chart for the highest-risk devices
    ax0 = axes[0]
    top_n = ranked_scores[:12]
    colors = {"CRITICAL": "#c0392b", "HIGH": "#e67e22", "MEDIUM": "#f1c40f", "LOW": "#27ae60"}
    ax0.barh(
        [s.device_id for s in top_n][::-1],
        [s.predictive_risk for s in top_n][::-1],
        color=[colors[s.severity] for s in top_n][::-1],
    )
    ax0.set_xlabel("Predictive Risk Score (0-100)")
    ax0.set_title("Fleet Health: Top At-Risk Devices")
    ax0.set_xlim(0, 100)

    # Bottom panel: CPU trend over time for the top 5 riskiest devices
    ax1 = axes[1]
    for device_id in top5:
        dev_df = telemetry[telemetry.device_id == device_id].sort_values("timestamp")
        ax1.plot(dev_df["timestamp"], dev_df["cpu_pct"], label=device_id)
    ax1.set_title("CPU Utilization Trend — Top 5 At-Risk Devices")
    ax1.set_ylabel("CPU %")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Dashboard saved -> {out_path}")


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    print("Generating simulated fleet telemetry...")
    telemetry = generate_fleet_telemetry(num_devices=40, hours=72)
    telemetry.to_csv("data/fleet_telemetry.csv", index=False)

    print("Scoring fleet for predictive failure risk...")
    ranked = score_fleet(telemetry)

    print("Running triage engine...")
    triage_results = triage(ranked)
    fleet_summary = summarize(triage_results)

    print("\n=== FLEET HEALTH SUMMARY ===")
    for k, v in fleet_summary.items():
        print(f"{k:>16}: {v}")

    print("\n=== TOP AT-RISK DEVICES ===")
    print(f"{'DEVICE':<10}{'RISK':<7}{'SEVERITY':<10}{'FAULT DOMAIN':<16}{'ACTION'}")
    for t in triage_results[:10]:
        print(f"{t.device_id:<10}{t.predictive_risk:<7}{t.severity:<10}{t.fault_domain:<16}{t.recommended_action}")

    render_dashboard(telemetry, ranked, "docs/fleet_dashboard.png")

    # sanity check against ground truth labels baked in by the simulator
    truth = telemetry.groupby("device_id")["is_failing_device"].any()
    predicted_at_risk = {t.device_id for t in triage_results if t.severity in ("HIGH", "CRITICAL")}
    true_failing = set(truth[truth].index)
    caught = predicted_at_risk & true_failing
    print(f"\nDetector caught {len(caught)}/{len(true_failing)} simulated failing devices "
          f"({len(predicted_at_risk)} total flagged HIGH/CRITICAL).")


if __name__ == "__main__":
    main()
