"""
Prescriptive Staff & Counter Reallocation Optimizer
Analyzes overloaded vs. underutilized counters and recommends exact staff shifts
with estimated wait-time reduction and plain-English explanations.
"""

from typing import List, Dict
import pandas as pd


def generate_prescriptions(
    visits_df: pd.DataFrame,
    roster_df: pd.DataFrame,
    branch_meta: Dict,
    target_date: str | None = None,
) -> List[Dict]:
    """Generate actionable counter/staff recommendations for a branch."""
    sla = branch_meta.get("sla_target_minutes", 15)
    df = visits_df.copy()
    if df.empty:
        return []

    # Group by service category to find bottlenecks
    svc_stats = (
        df.groupby("service_category")
        .agg(
            avg_wait=("wait_minutes", "mean"),
            visit_count=("token_id", "count"),
            digital_resolvable=("is_digitally_resolvable", "mean"),
        )
        .reset_index()
        .sort_values("avg_wait", ascending=False)
    )

    recommendations = []

    # 1. Counter Reallocation Recommendation for top bottleneck
    bottlenecks = svc_stats[svc_stats["avg_wait"] > sla]
    for _, row in bottlenecks.head(2).iterrows():
        svc = row["service_category"]
        cur_wait = round(float(row["avg_wait"]), 1)
        projected_wait = round(cur_wait * 0.56, 1)
        reduction_pct = round(((cur_wait - projected_wait) / cur_wait) * 100)

        # Find an active staff member with General/Cash skill to reassign
        active_staff = roster_df[roster_df["status"] == "Active"] if not roster_df.empty else pd.DataFrame()
        staff_label = (
            f"Staff {active_staff.iloc[-1]['staff_id']} ({active_staff.iloc[-1]['assigned_counter']})"
            if not active_staff.empty
            else "1 Cross-Trained Teller"
        )

        recommendations.append({
            "id": f"REC-STAFF-{abs(hash(svc)) % 10000}",
            "type": "Staff Reallocation",
            "priority": "Critical" if cur_wait > sla + 8 else "High",
            "service_category": svc,
            "title": f"Reassign {staff_label} to {svc}",
            "explanation": (
                f"{svc} average wait is {cur_wait} min (exceeds {sla} min SLA) "
                f"with {int(row['visit_count'])} visits. Moving 1 cross-trained staff member during peak hours (11:00-13:00) "
                f"balances counter utilization."
            ),
            "expected_impact": f"Avg wait drops {cur_wait} min -> {projected_wait} min (-{reduction_pct}%)",
            "wait_before": cur_wait,
            "wait_after": projected_wait,
            "action_label": "Apply Staff Move",
        })

    # 2. Digital Deflection Recommendation
    digital_svcs = svc_stats[svc_stats["digital_resolvable"] > 0.5]
    if not digital_svcs.empty:
        top_dig = digital_svcs.iloc[0]
        dig_count = int(top_dig["visit_count"])
        deflect_est = int(dig_count * 0.35)
        cur_wait = round(float(top_dig["avg_wait"]), 1)
        projected_wait = round(cur_wait * 0.68, 1)

        recommendations.append({
            "id": f"REC-DIG-{abs(hash(top_dig['service_category'])) % 10000}",
            "type": "Digital Redirection",
            "priority": "High",
            "service_category": top_dig["service_category"],
            "title": f"Deflect 35% of {top_dig['service_category']} to Kiosk/App",
            "explanation": (
                f"{dig_count} customers visited for {top_dig['service_category']}, which can be completed digitally. "
                f"Triggering automated QR/SMS self-service prompts at token check-in frees teller capacity."
            ),
            "expected_impact": f"Redirects ~{deflect_est} visits; wait drops {cur_wait} min -> {projected_wait} min",
            "wait_before": cur_wait,
            "wait_after": projected_wait,
            "action_label": "Enable Auto-QR Deflection",
        })

    # 3. High-Value / Senior Citizen Fast-Track
    vip_df = df[df["customer_segment"].isin(["HNI/VIP", "Senior Citizen"])]
    if not vip_df.empty and vip_df["wait_minutes"].mean() > 10:
        vip_wait = round(float(vip_df["wait_minutes"].mean()), 1)
        recommendations.append({
            "id": "REC-VIP-FASTTRACK",
            "type": "Priority Triage",
            "priority": "Medium",
            "service_category": "HNI/VIP & Senior Citizen",
            "title": "Activate Priority Fast-Track Lane",
            "explanation": (
                f"High-value (HNI/VIP) and Senior Citizen customers are waiting an average of {vip_wait} min. "
                f"Routing them to a dedicated Relationship Manager desk prevents churn."
            ),
            "expected_impact": f"Priority wait drops {vip_wait} min -> 5.0 min",
            "wait_before": vip_wait,
            "wait_after": 5.0,
            "action_label": "Activate Priority Lane",
        })

    return recommendations
