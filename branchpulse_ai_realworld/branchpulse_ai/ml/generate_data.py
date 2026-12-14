"""
Synthetic Banking Branch Data Generator
Generates 30 days of realistic operational data across 5 branches:
- branch_metadata.csv
- branch_visits_tokens.csv
- staff_rosters.csv
- appointments.csv
- customer_feedback.csv
"""

import os
import hashlib
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

BRANCHES = [
    {"branch_id": "BR001", "branch_name": "Metro Main Branch", "city_zone": "Central", "total_counters": 8, "kiosk_count": 3, "sla_target_minutes": 15, "base_daily_visits": 260},
    {"branch_id": "BR002", "branch_name": "Tech Park Hub", "city_zone": "IT Corridor", "total_counters": 6, "kiosk_count": 4, "sla_target_minutes": 12, "base_daily_visits": 210},
    {"branch_id": "BR003", "branch_name": "Suburban Market", "city_zone": "West", "total_counters": 5, "kiosk_count": 2, "sla_target_minutes": 18, "base_daily_visits": 190},
    {"branch_id": "BR004", "branch_name": "Old Town Square", "city_zone": "Heritage", "total_counters": 6, "kiosk_count": 1, "sla_target_minutes": 15, "base_daily_visits": 230},
    {"branch_id": "BR005", "branch_name": "University Campus", "city_zone": "North", "total_counters": 4, "kiosk_count": 3, "sla_target_minutes": 15, "base_daily_visits": 150},
]

SERVICES = [
    {"name": "Cash Deposit/Withdrawal", "digital": False, "avg_service_min": 6, "weight": 0.28},
    {"name": "Passbook Print & Statement", "digital": True, "avg_service_min": 4, "weight": 0.20},
    {"name": "KYC & Address Update", "digital": True, "avg_service_min": 14, "weight": 0.18},
    {"name": "Loan & Mortgage Inquiry", "digital": False, "avg_service_min": 22, "weight": 0.14},
    {"name": "Account Opening", "digital": False, "avg_service_min": 18, "weight": 0.10},
    {"name": "Card / Cheque / NetBanking", "digital": True, "avg_service_min": 8, "weight": 0.10},
]

SEGMENTS = ["Retail", "Senior Citizen", "HNI/VIP", "SME"]
SEGMENT_WEIGHTS = [0.64, 0.16, 0.10, 0.10]

POSITIVE_COMMENTS = [
    "Quick service at the counter, staff was very polite.",
    "Digital kiosk helped me print my statement in 2 minutes.",
    "Relationship manager handled my loan query smoothly.",
    "Short wait time even during morning hours.",
]

NEGATIVE_COMMENTS = {
    "KYC & Address Update": [
        "Waited 38 minutes just for a simple KYC update, only one desk open.",
        "Very slow KYC verification process during lunch hour.",
        "Long queue at KYC counter, staff seemed overloaded.",
    ],
    "Passbook Print & Statement": [
        "Stood in line for 25 minutes just to update my passbook.",
        "Kiosk was out of paper so everyone crowded the teller counter.",
    ],
    "Cash Deposit/Withdrawal": [
        "Too much rush at cash counter on Monday morning, 30 min wait.",
        "Only two cash tellers active while queue kept growing.",
    ],
    "Loan & Mortgage Inquiry": [
        "No dedicated loan officer available, had to wait over 35 minutes.",
        "High-value loan discussion delayed because of general queue.",
    ],
    "Account Opening": [
        "Account opening desk took too long, unclear token movement.",
    ],
    "Card / Cheque / NetBanking": [
        "Could have done this on the app if someone guided me earlier.",
    ],
}


def anonymize_id(raw_str: str) -> str:
    return hashlib.sha256(raw_str.encode()).hexdigest()[:12]


def generate_all(days: int = 30):
    end_date = datetime(2026, 12, 14)
    start_date = end_date - timedelta(days=days - 1)

    # 1. Branch metadata
    branch_df = pd.DataFrame(BRANCHES)
    branch_df.to_csv(os.path.join(DATA_DIR, "branch_metadata.csv"), index=False)

    visits = []
    rosters = []
    appointments = []
    feedbacks = []

    token_counter = 1000
    appt_counter = 5000
    fb_counter = 8000

    for day_offset in range(days):
        cur_date = start_date + timedelta(days=day_offset)
        if cur_date.weekday() == 6:  # Sunday closed
            continue

        is_monday = cur_date.weekday() == 0
        is_saturday = cur_date.weekday() == 5
        is_month_start = cur_date.day <= 5

        for b in BRANCHES:
            bid = b["branch_id"]
            total_counters = b["total_counters"]

            # Generate staff roster for the day
            leave_count = 1 if np.random.rand() < 0.28 else 0
            active_staff = max(2, total_counters - leave_count)

            skills_pool = ["Cash", "KYC", "Loans", "General"]
            for s_idx in range(total_counters):
                status = "On Leave" if s_idx >= active_staff else "Active"
                rosters.append({
                    "staff_id": f"{bid}_STF_{s_idx+1:02d}",
                    "branch_id": bid,
                    "date": cur_date.strftime("%Y-%m-%d"),
                    "shift_start": "09:30",
                    "shift_end": "16:30" if not is_saturday else "13:30",
                    "assigned_counter": f"C{s_idx+1}",
                    "primary_skill": skills_pool[s_idx % len(skills_pool)],
                    "status": status,
                })

            # Determine daily visit volume
            multiplier = 1.0
            if is_monday:
                multiplier *= 1.25
            if is_month_start:
                multiplier *= 1.22
            if is_saturday:
                multiplier *= 0.65

            n_visits = int(b["base_daily_visits"] * multiplier * np.random.uniform(0.9, 1.1))
            hours_open = [10, 11, 12, 13, 14, 15] if not is_saturday else [10, 11, 12]
            hour_probs = [0.20, 0.24, 0.22, 0.14, 0.12, 0.08] if not is_saturday else [0.35, 0.40, 0.25]

            for _ in range(n_visits):
                token_counter += 1
                hr = int(np.random.choice(hours_open, p=hour_probs))
                minute = int(np.random.randint(0, 60))
                arrival_dt = cur_date.replace(hour=hr, minute=minute, second=0)

                svc = np.random.choice(SERVICES, p=[s["weight"] for s in SERVICES])
                seg = np.random.choice(SEGMENTS, p=SEGMENT_WEIGHTS)
                is_appt = bool(np.random.rand() < 0.18)

                # Simulate realistic queue wait time
                peak_factor = 1.65 if hr in (11, 12) else (1.25 if hr in (10, 13) else 0.85)
                staff_pressure = total_counters / max(2, active_staff)
                base_wait = np.random.gamma(shape=2.2, scale=4.5) * peak_factor * staff_pressure
                if is_monday or is_month_start:
                    base_wait *= 1.22
                if is_appt:
                    base_wait *= 0.55
                if svc["name"] == "KYC & Address Update":
                    base_wait *= 1.35

                wait_min = round(float(np.clip(base_wait, 1.5, 58.0)), 1)
                service_min = round(float(max(2.0, np.random.normal(svc["avg_service_min"], 2.5))), 1)

                start_dt = arrival_dt + timedelta(minutes=wait_min)
                end_dt = start_dt + timedelta(minutes=service_min)
                counter_num = (hash(svc["name"]) % active_staff) + 1

                visits.append({
                    "token_id": f"TKN-{token_counter}",
                    "branch_id": bid,
                    "customer_id_hash": anonymize_id(f"CUST-{np.random.randint(10000, 99999)}"),
                    "customer_segment": seg,
                    "service_category": svc["name"],
                    "is_digitally_resolvable": svc["digital"],
                    "arrival_time": arrival_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "service_start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "service_end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "hour": hr,
                    "counter_id": f"C{counter_num}",
                    "wait_minutes": wait_min,
                    "service_minutes": service_min,
                    "is_appointment": is_appt,
                })

                if is_appt:
                    appt_counter += 1
                    appointments.append({
                        "appointment_id": f"APT-{appt_counter}",
                        "branch_id": bid,
                        "scheduled_time": arrival_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "service_category": svc["name"],
                        "customer_segment": seg,
                        "show_up_status": "Attended",
                    })

                # Generate feedback for ~18% of visits
                if np.random.rand() < 0.18:
                    fb_counter += 1
                    if wait_min > b["sla_target_minutes"] + 5:
                        rating = int(np.random.choice([1, 2], p=[0.55, 0.45]))
                        comment = str(np.random.choice(NEGATIVE_COMMENTS[svc["name"]]))
                    elif wait_min > b["sla_target_minutes"]:
                        rating = 3
                        comment = "Service was okay, but waiting time could be shorter."
                    else:
                        rating = int(np.random.choice([4, 5], p=[0.35, 0.65]))
                        comment = str(np.random.choice(POSITIVE_COMMENTS))

                    feedbacks.append({
                        "feedback_id": f"FB-{fb_counter}",
                        "branch_id": bid,
                        "token_id": f"TKN-{token_counter}",
                        "timestamp": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "rating": rating,
                        "comment_text": comment,
                    })

    pd.DataFrame(visits).to_csv(os.path.join(DATA_DIR, "branch_visits_tokens.csv"), index=False)
    pd.DataFrame(rosters).to_csv(os.path.join(DATA_DIR, "staff_rosters.csv"), index=False)
    pd.DataFrame(appointments).to_csv(os.path.join(DATA_DIR, "appointments.csv"), index=False)
    pd.DataFrame(feedbacks).to_csv(os.path.join(DATA_DIR, "customer_feedback.csv"), index=False)

    print(f"Generated synthetic data in {DATA_DIR}:")
    print(f"  - Visits/Tokens: {len(visits)}")
    print(f"  - Staff Rosters: {len(rosters)}")
    print(f"  - Appointments:  {len(appointments)}")
    print(f"  - Feedback:      {len(feedbacks)}")


if __name__ == "__main__":
    generate_all(days=30)
