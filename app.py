import streamlit as st
import pandas as pd
import numpy as np
import re
from io import StringIO
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="KB Gap Analysis AI", layout="wide")

# -------------------------
# Utility functions
# -------------------------
def normalize_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

def preprocess_dataframe(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def require_columns(df, required_cols, label):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"{label} is missing required columns: {missing}")
        return False
    return True

def cluster_intent_simple(text):
    """
    Rule-based lightweight intent classifier from common IT support wording.
    """
    text = normalize_text(text)

    rules = {
        "Password / Authentication": [
            "password", "reset", "login", "signin", "sign in", "mfa", "2fa", "auth", "authentication", "locked out"
        ],
        "Email / Collaboration": [
            "outlook", "email", "mailbox", "teams", "slack", "calendar", "meeting", "invite"
        ],
        "VPN / Network Access": [
            "vpn", "network", "wifi", "wi-fi", "dns", "proxy", "latency", "internet", "connection"
        ],
        "Device / Hardware": [
            "laptop", "desktop", "screen", "monitor", "keyboard", "mouse", "battery", "hardware", "printer"
        ],
        "Software Installation / Update": [
            "install", "installation", "update", "upgrade", "version", "patch", "application", "app crash"
        ],
        "Access / Permissions": [
            "access", "permission", "forbidden", "denied", "role", "privilege", "sharepoint access"
        ],
        "Data / File Issues": [
            "file", "folder", "onedrive", "share", "corrupt", "sync", "missing file", "restore"
        ],
        "Performance / Stability": [
            "slow", "freeze", "hang", "crash", "performance", "lag"
        ]
    }

    for intent, keywords in rules.items():
        if any(k in text for k in keywords):
            return intent
    return "Other / Unclassified"

def build_sample_data():
    tickets_csv = """ticket_id,created_at,summary,description,status,resolution_time_hours,reopen_count
T1,2026-06-01,User cannot login to VPN,VPN client shows authentication failed,resolved,3,0
T2,2026-06-02,Password reset not working,User reset password but still locked out,resolved,2,1
T3,2026-06-02,Outlook not syncing,Email stuck in outbox and inbox not updating,resolved,4,0
T4,2026-06-03,Need access to finance folder,Access denied to shared folder,resolved,5,0
T5,2026-06-03,Laptop very slow,System takes 15 minutes to boot,open,0,0
T6,2026-06-04,VPN disconnects frequently,Connection drops every 10 minutes,resolved,6,2
T7,2026-06-04,Cannot install software,Installer fails with admin rights error,resolved,3,0
T8,2026-06-05,Printer offline,Office printer not reachable,open,0,0
T9,2026-06-05,Teams meeting audio issue,No microphone detected in Teams,resolved,2,1
T10,2026-06-06,Need role update in ERP,Insufficient privileges for invoice approval,resolved,7,1
"""
    kb_csv = """kb_id,title,content,last_updated,status
KB1,How to reset your password,Steps to reset password and unlock account in SSO portal,2026-05-01,published
KB2,Set up Outlook sync,Fix Outlook sync issues by rebuilding profile and checking cache mode,2026-01-15,published
KB3,How to request shared folder access,Use IAM request form and manager approval workflow,2025-12-20,published
KB4,Install approved software,Install software from company portal with admin workflow,2024-09-10,published
KB5,Legacy VPN setup guide,Old VPN client setup for deprecated gateway,2023-06-01,published
"""
    tickets_df = pd.read_csv(StringIO(tickets_csv))
    kb_df = pd.read_csv(StringIO(kb_csv))
    return tickets_df, kb_df

def compute_kb_match(tickets_df, kb_df):
    """
    Uses TF-IDF cosine similarity across ticket text and KB text.
    Returns per-ticket best KB and score.
    """
    ticket_texts = (tickets_df["summary"].fillna("") + " " + tickets_df["description"].fillna("")).apply(normalize_text).tolist()
    kb_texts = (kb_df["title"].fillna("") + " " + kb_df["content"].fillna("")).apply(normalize_text).tolist()

    if len(ticket_texts) == 0 or len(kb_texts) == 0:
        return pd.DataFrame(columns=["ticket_id", "best_kb_id", "best_kb_title", "kb_score"])

    corpus = ticket_texts + kb_texts
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(corpus)

    ticket_vecs = X[:len(ticket_texts)]
    kb_vecs = X[len(ticket_texts):]

    sim = cosine_similarity(ticket_vecs, kb_vecs)
    best_idx = np.argmax(sim, axis=1)
    best_score = np.max(sim, axis=1)

    match_df = pd.DataFrame({
        "ticket_id": tickets_df["ticket_id"].values,
        "best_kb_idx": best_idx,
        "kb_score": best_score
    })
    match_df["best_kb_id"] = match_df["best_kb_idx"].apply(lambda i: kb_df.iloc[i]["kb_id"])
    match_df["best_kb_title"] = match_df["best_kb_idx"].apply(lambda i: kb_df.iloc[i]["title"])
    return match_df[["ticket_id", "best_kb_id", "best_kb_title", "kb_score"]]

def classify_gap_type(score, status):
    if score >= 0.45:
        if status == "published":
            return "No major gap (good coverage)"
        return "Coverage exists but KB not published/active"
    elif 0.25 <= score < 0.45:
        return "Partial coverage (needs update/expansion)"
    else:
        return "Missing article (create new)"

def deflection_bucket(score, resolved_ratio):
    # crude ROI estimate from match confidence + resolution pattern
    if score < 0.25 and resolved_ratio > 0.6:
        return "High"
    if score < 0.45 and resolved_ratio > 0.4:
        return "Medium"
    return "Low"

def build_kb_outline(intent, sample_tickets):
    symptoms = "; ".join(sample_tickets["summary"].head(3).tolist())
    common_steps = [
        "Confirm user impact scope and error message",
        "Verify prerequisites (account status, network, permissions, client version)",
        "Apply standard remediation workflow",
        "Document changes and user confirmation"
    ]
    validation = [
        "User confirms service restored",
        "No recurring error after 24 hours",
        "Monitoring/logs show healthy state"
    ]
    escalation = [
        "Escalate if unresolved after standard steps",
        "Escalate immediately for widespread outage or security risk",
        "Attach logs, timestamps, and screenshots to escalation ticket"
    ]

    return {
        "Title": f"{intent}: Troubleshooting and Resolution Guide",
        "Symptoms": symptoms if symptoms else f"Common issues related to {intent.lower()}",
        "Steps": common_steps,
        "Validation": validation,
        "Escalation": escalation
    }

# -------------------------
# App UI
# -------------------------
st.title("📘 Knowledge-Base Gap Analysis AI for IT Support")
st.caption("Identify repeat-ticket documentation gaps and prioritize high-ROI KB improvements.")

with st.sidebar:
    st.header("Data Input")
    use_sample = st.checkbox("Use sample data", value=True)

    tickets_file = st.file_uploader("Upload Tickets CSV", type=["csv"])
    kb_file = st.file_uploader("Upload KB CSV", type=["csv"])

    st.markdown("**Expected ticket columns**: `ticket_id, summary, description, status, resolution_time_hours, reopen_count`")
    st.markdown("**Expected KB columns**: `kb_id, title, content, last_updated, status`")

if use_sample:
    tickets_df, kb_df = build_sample_data()
else:
    if tickets_file is None or kb_file is None:
        st.warning("Please upload both Tickets and KB CSV files, or enable sample data.")
        st.stop()
    tickets_df = pd.read_csv(tickets_file)
    kb_df = pd.read_csv(kb_file)

tickets_df = preprocess_dataframe(tickets_df)
kb_df = preprocess_dataframe(kb_df)

if not require_columns(
    tickets_df,
    ["ticket_id", "summary", "description", "status", "resolution_time_hours", "reopen_count"],
    "Tickets CSV"
):
    st.stop()

if not require_columns(
    kb_df,
    ["kb_id", "title", "content", "last_updated", "status"],
    "KB CSV"
):
    st.stop()

# Normalize some values
tickets_df["status"] = tickets_df["status"].fillna("").str.lower().str.strip()
kb_df["status"] = kb_df["status"].fillna("").str.lower().str.strip()

# Intent clustering
tickets_df["intent"] = (tickets_df["summary"].fillna("") + " " + tickets_df["description"].fillna("")).apply(cluster_intent_simple)

# KB matching
match_df = compute_kb_match(tickets_df, kb_df)
analysis_df = tickets_df.merge(match_df, on="ticket_id", how="left")
analysis_df = analysis_df.merge(kb_df[["kb_id", "status"]].rename(columns={"status": "kb_status"}), left_on="best_kb_id", right_on="kb_id", how="left")

analysis_df["kb_score"] = analysis_df["kb_score"].fillna(0.0)
analysis_df["kb_status"] = analysis_df["kb_status"].fillna("unknown")
analysis_df["gap_type"] = analysis_df.apply(lambda r: classify_gap_type(r["kb_score"], r["kb_status"]), axis=1)

# Aggregate by intent
grouped = analysis_df.groupby("intent").agg(
    ticket_volume=("ticket_id", "count"),
    avg_kb_match=("kb_score", "mean"),
    avg_resolution_time=("resolution_time_hours", "mean"),
    avg_reopen=("reopen_count", "mean"),
    resolved_count=("status", lambda s: (s == "resolved").sum())
).reset_index()

grouped["resolved_ratio"] = grouped["resolved_count"] / grouped["ticket_volume"]
grouped["existing_kb_match"] = grouped["avg_kb_match"].apply(lambda x: "Strong" if x >= 0.45 else ("Partial" if x >= 0.25 else "Weak"))
grouped["gap_type"] = grouped["avg_kb_match"].apply(lambda x: "Create" if x < 0.25 else ("Update" if x < 0.45 else "Maintain"))
grouped["deflection_potential"] = grouped.apply(lambda r: deflection_bucket(r["avg_kb_match"], r["resolved_ratio"]), axis=1)

# Impact score for ranking gaps
# Higher volume + high reopen + high resolution time + weak KB match = higher priority
grouped["impact_score"] = (
    grouped["ticket_volume"] * 0.45 +
    grouped["avg_reopen"] * 15 +
    grouped["avg_resolution_time"] * 0.25 +
    (1 - grouped["avg_kb_match"]) * 20
)

ranked = grouped.sort_values("impact_score", ascending=False).reset_index(drop=True)

# -------------------------
# Output 1: Top Documentation Gaps
# -------------------------
st.header("1) TOP DOCUMENTATION GAPS (ranked)")
top_n = st.slider("Number of top gaps", 3, min(10, len(ranked)) if len(ranked) > 0 else 3, 5 if len(ranked) >= 5 else max(3, len(ranked)))
top_gaps = ranked.head(top_n)

for i, row in top_gaps.iterrows():
    st.subheader(f"{i+1}. {row['intent']}")
    st.write(
        f"**Why this is a gap:** {row['existing_kb_match']} KB coverage, "
        f"{int(row['ticket_volume'])} tickets, avg TTR {row['avg_resolution_time']:.1f}h, "
        f"avg reopen {row['avg_reopen']:.2f}."
    )
    st.write(f"**Recommended action:** {row['gap_type']} KB article(s)")
    st.write(f"**Deflection potential:** {row['deflection_potential']}")

# -------------------------
# Output 2: Gap Analysis Table
# -------------------------
st.header("2) GAP ANALYSIS TABLE")
gap_table = ranked[["intent", "ticket_volume", "existing_kb_match", "gap_type", "deflection_potential"]].rename(
    columns={
        "intent": "Intent",
        "ticket_volume": "Ticket volume",
        "existing_kb_match": "Existing KB match",
        "gap_type": "Gap type",
        "deflection_potential": "Deflection potential"
    }
)
st.dataframe(gap_table, use_container_width=True)

# -------------------------
# Output 3: Recommended KB Roadmap
# -------------------------
st.header("3) RECOMMENDED KB ROADMAP (Create / Update / Retire)")

create_list = ranked[ranked["gap_type"] == "Create"]["intent"].tolist()
update_list = ranked[ranked["gap_type"] == "Update"]["intent"].tolist()

# Retire candidates: published KBs with very low usage/match occurrence
kb_hit_counts = analysis_df.groupby("best_kb_id").size().reset_index(name="matched_tickets")
retire_df = kb_df.merge(kb_hit_counts, left_on="kb_id", right_on="best_kb_id", how="left")
retire_df["matched_tickets"] = retire_df["matched_tickets"].fillna(0)
retire_candidates = retire_df[(retire_df["matched_tickets"] <= 1) & (retire_df["status"] == "published")]["title"].tolist()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Create")
    if create_list:
        for item in create_list:
            st.write(f"- {item}")
    else:
        st.write("- No immediate create candidates")

with col2:
    st.markdown("### Update")
    if update_list:
        for item in update_list:
            st.write(f"- {item}")
    else:
        st.write("- No immediate update candidates")

with col3:
    st.markdown("### Retire")
    if retire_candidates:
        for item in retire_candidates:
            st.write(f"- {item}")
    else:
        st.write("- No immediate retire candidates")

# -------------------------
# Output 4: Auto-Draft KB Outlines
# -------------------------
st.header("4) AUTO-DRAFT KB OUTLINES")
resolved_df = analysis_df[analysis_df["status"] == "resolved"].copy()

for intent in top_gaps["intent"].tolist():
    intent_tickets = resolved_df[resolved_df["intent"] == intent]
    outline = build_kb_outline(intent, intent_tickets)

    with st.expander(f"Draft: {outline['Title']}"):
        st.markdown(f"**Title:** {outline['Title']}")
        st.markdown(f"**Symptoms:** {outline['Symptoms']}")
        st.markdown("**Steps:**")
        for s in outline["Steps"]:
            st.write(f"1. {s}")
        st.markdown("**Validation:**")
        for v in outline["Validation"]:
            st.write(f"- {v}")
        st.markdown("**Escalation:**")
        for e in outline["Escalation"]:
            st.write(f"- {e}")

# -------------------------
# Output 5: Success Metrics
# -------------------------
st.header("5) SUCCESS METRICS")
total_tickets = len(analysis_df)
resolved_tickets = (analysis_df["status"] == "resolved").sum()
overall_reopen_rate = analysis_df["reopen_count"].gt(0).mean() if total_tickets > 0 else 0
avg_ttr = analysis_df["resolution_time_hours"].replace(0, np.nan).mean()

# Simple projected deflection model
high = (ranked["deflection_potential"] == "High").sum()
medium = (ranked["deflection_potential"] == "Medium").sum()
projected_deflection_rate = min(0.6, high * 0.12 + medium * 0.06)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Projected Deflection Rate", f"{projected_deflection_rate*100:.1f}%")
m2.metric("Current Reopen Rate", f"{overall_reopen_rate*100:.1f}%")
m3.metric("Avg Time-to-Resolution", f"{0 if pd.isna(avg_ttr) else avg_ttr:.1f} hrs")
m4.metric("Resolved Tickets", f"{resolved_tickets}/{total_tickets}")

st.markdown("---")
st.caption("Tip: Upload fresh monthly ticket/KB exports to track trend improvements over time.")