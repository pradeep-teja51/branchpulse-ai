"""
Voice-of-Customer (NLP) Feedback Analyzer
Extracts sentiment and bottleneck root-cause themes from textual customer comments.
Uses fast, deterministic keyword + rating fusion so it runs reliably without heavy downloads.
"""

from typing import Dict, List
import pandas as pd

TOPIC_KEYWORDS = {
    "Long Queue / Wait Time": ["waited", "wait", "queue", "line", "rush", "crowded", "minutes"],
    "KYC Bottleneck": ["kyc", "verification", "address", "phone number"],
    "Staff Shortage": ["only one", "only two", "no dedicated", "overloaded", "shortage", "staff"],
    "Kiosk / Digital Friction": ["kiosk", "out of paper", "app", "guided"],
    "Positive Service": ["quick", "smoothly", "polite", "2 minutes", "short wait"],
}


def analyze_feedback(feedback_df: pd.DataFrame) -> Dict:
    if feedback_df.empty:
        return {"avg_rating": 0.0, "sentiment_split": {}, "top_pain_points": [], "recent_comments": []}

    avg_rating = round(float(feedback_df["rating"].mean()), 2)

    def classify_sentiment(r: int) -> str:
        if r >= 4:
            return "Positive"
        if r == 3:
            return "Neutral"
        return "Negative"

    df = feedback_df.copy()
    df["sentiment"] = df["rating"].apply(classify_sentiment)
    sentiment_counts = df["sentiment"].value_counts().to_dict()

    # Extract pain point topics from negative/neutral feedback
    neg_df = df[df["rating"] <= 3]
    topic_counts: Dict[str, int] = {k: 0 for k in TOPIC_KEYWORDS if k != "Positive Service"}

    for text in neg_df["comment_text"].astype(str):
        lower = text.lower()
        for topic, kws in TOPIC_KEYWORDS.items():
            if topic == "Positive Service":
                continue
            if any(kw in lower for kw in kws):
                topic_counts[topic] += 1

    top_pain_points = [
        {"topic": k, "mentions": v}
        for k, v in sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)
        if v > 0
    ]

    recent_comments = (
        df.sort_values("timestamp", ascending=False)
        .head(6)[["timestamp", "rating", "sentiment", "comment_text"]]
        .to_dict(orient="records")
    )

    return {
        "avg_rating": avg_rating,
        "total_reviews": int(len(df)),
        "sentiment_split": sentiment_counts,
        "top_pain_points": top_pain_points,
        "recent_comments": recent_comments,
    }
