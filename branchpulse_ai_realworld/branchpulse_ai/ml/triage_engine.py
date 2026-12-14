"""
Smart Triage & Digital Deflection Engine
Evaluates incoming tokens and classifies them into:
- Digital Deflect (QR/App/Kiosk)
- Priority Fast-Track (HNI/VIP, Senior Citizen, SME Loan)
- Standard Counter Queue
"""

from typing import List, Dict
import pandas as pd


def evaluate_live_queue(visits_df: pd.DataFrame, limit: int = 20) -> List[Dict]:
    if visits_df.empty:
        return []

    recent = visits_df.tail(limit).copy()
    triage_list = []

    for _, row in recent.iterrows():
        seg = row["customer_segment"]
        svc = row["service_category"]
        is_digital = bool(row["is_digitally_resolvable"])
        wait = float(row["wait_minutes"])

        if seg in ("HNI/VIP", "Senior Citizen") or (seg == "SME" and "Loan" in svc):
            triage_tag = "Priority Fast-Track"
            recommended_channel = "Dedicated RM / Priority Desk"
            action_btn = "Notify RM"
        elif is_digital and wait >= 10.0:
            triage_tag = "Digital Deflect"
            recommended_channel = "Mobile App / Self-Service Kiosk"
            action_btn = "Send QR SMS"
        else:
            triage_tag = "Standard Queue"
            recommended_channel = f"Counter {row['counter_id']}"
            action_btn = "In Queue"

        triage_list.append({
            "token_id": row["token_id"],
            "customer_segment": seg,
            "service_category": svc,
            "wait_minutes": round(wait, 1),
            "triage_tag": triage_tag,
            "recommended_channel": recommended_channel,
            "action_btn": action_btn,
        })

    return list(reversed(triage_list))
