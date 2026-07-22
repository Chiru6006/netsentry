"""
alert_engine.py

Rule-based triage layer on top of the predictive risk scores. This is a
small step toward the "zero-touch operations" idea in the JD: rather than
just paging a human with a raw anomaly score, the engine classifies the
likely fault domain and suggests a first remediation action, the way a
level-1 automated triage system would before escalating to an engineer.
"""

from dataclasses import dataclass

from src.anomaly_detector import DeviceRiskScore

SIGNAL_PLAYBOOK = {
    "cpu_pct": ("compute", "Check for runaway processes / control-plane flood; consider process restart."),
    "mem_pct": ("compute", "Possible memory leak; schedule graceful reload during maintenance window."),
    "iface_error_rate": ("physical-layer", "Inspect optics/cabling on affected interface; check for CRC errors."),
    "latency_ms": ("network-path", "Check upstream path / QoS queues; correlate with WAN circuit health."),
    "pkt_loss_pct": ("network-path", "Check for interface flapping or congestion; verify BFD/routing neighbor state."),
    "temp_c": ("hardware", "Check fan tray / airflow; correlate with datacenter thermal telemetry."),
    "n/a": ("unknown", "Insufficient trend history yet; continue monitoring."),
}


@dataclass
class TriageResult:
    device_id: str
    severity: str
    predictive_risk: float
    fault_domain: str
    recommended_action: str
    auto_escalate: bool


def triage(scores: list[DeviceRiskScore]) -> list[TriageResult]:
    results = []
    for s in scores:
        fault_domain, action = SIGNAL_PLAYBOOK.get(s.top_signal, ("unknown", "Manual investigation required."))
        auto_escalate = s.severity in ("HIGH", "CRITICAL")
        results.append(TriageResult(
            device_id=s.device_id,
            severity=s.severity,
            predictive_risk=s.predictive_risk,
            fault_domain=fault_domain,
            recommended_action=action,
            auto_escalate=auto_escalate,
        ))
    return results


def summarize(results: list[TriageResult]) -> dict:
    """Fleet-level rollup metrics -- the kind of numbers you'd put on a dashboard."""
    total = len(results)
    critical = sum(1 for r in results if r.severity == "CRITICAL")
    high = sum(1 for r in results if r.severity == "HIGH")
    escalated = sum(1 for r in results if r.auto_escalate)
    return {
        "fleet_size": total,
        "critical_count": critical,
        "high_count": high,
        "auto_escalated": escalated,
        "healthy_pct": round(100 * (total - critical - high) / total, 1) if total else 0.0,
    }
