# BranchPulse AI — Intelligent Branch Service Load & Customer Experience Optimizer

An end-to-end banking branch intelligence platform that predicts footfall and wait-time bottlenecks, explains root causes, recommends prescriptive staff reallocations, deflects simple requests to digital channels, and enables branch managers to simulate "What-If" scenarios and execute actions with one click.

## Project Structure

```
branchpulse_ai/
├── README.md
├── requirements.txt
├── data/                       # Pre-generated 30-day multi-branch synthetic datasets
│   ├── branch_metadata.csv
│   ├── branch_visits_tokens.csv
│   ├── staff_rosters.csv
│   ├── appointments.csv
│   └── customer_feedback.csv
├── ml/
│   ├── generate_data.py        # Synthetic banking data generator (5 branches, 30 days)
│   ├── train_forecaster.py     # ML wait-time & load forecaster (XGBoost / GradientBoosting)
│   ├── optimizer.py            # Prescriptive staff & counter reallocation engine
│   ├── triage_engine.py        # Digital deflection & VIP/Senior fast-track triage
│   └── nlp_feedback.py         # Customer feedback sentiment & bottleneck root-cause NLP
├── backend/
│   └── main.py                 # FastAPI server (REST APIs + What-If simulator + serves UI)
└── frontend/
    └── index.html              # Interactive Command Center UI (Tailwind CSS + Chart.js)
```

## Quick Start (Run in 2 Minutes)

1. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

2. **(Optional) Regenerate synthetic data or train the ML model:**
   ```bash
   python ml/generate_data.py
   python ml/train_forecaster.py
   ```
   *(Note: Pre-generated CSVs are already included in `data/`, and the backend works immediately out of the box.)*

3. **Start the application:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

4. **Open in browser:**
   - **Dashboard UI:** `http://localhost:8000`
   - **Interactive API Docs (Swagger):** `http://localhost:8000/docs`

## Key Features for Hackathon Demo

1. **Network Command Center:** Live health status across 5 branches with SLA breach alerts.
2. **Prescriptive Action Desk:** Plain-English root-cause explanations + 1-click **"Apply Staff Move"** that updates projected wait times live.
3. **Smart Queue & Digital Deflection:** Identifies digitally resolvable visits (Passbook Print, Mini Statement, Address Update) and simulates sending a QR/Mobile deep-link, while fast-tracking HNI/VIP and Senior Citizens.
4. **Voice-of-Customer NLP:** Links negative customer comments directly to specific service bottlenecks and hours.
5. **"What-If" Scenario Simulator:** Interactive sliders for staff availability, digital deflection rate, and appointment surge.
