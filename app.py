"""
CreditSage Loan Advisory Agent — Streamlit UI
================================================
Clean, professional chat interface with:
  - Branded sidebar with applicant selector + snapshot
  - Chat window with conversation history + intent badges
  - Quick-action buttons for common queries
  - Custom CSS for a polished, demo-ready look
"""

import streamlit as st
import pandas as pd
from agent import CreditSageRouter
from tools import df

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CreditSage — AI Loan Advisor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for a polished look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 {
        color: white !important;
        font-size: 1.8rem !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    .main-header p {
        color: #cbd5e1;
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
    }

    /* Intent badge styling */
    .intent-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }
    .intent-eligibility { background: #fef3c7; color: #92400e; }
    .intent-product { background: #dbeafe; color: #1e40af; }
    .intent-emi { background: #d1fae5; color: #065f46; }
    .intent-general { background: #e5e7eb; color: #374151; }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "router" not in st.session_state:
    st.session_state.router = CreditSageRouter()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_applicant" not in st.session_state:
    st.session_state.selected_applicant = None

router: CreditSageRouter = st.session_state.router

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏦 CreditSage")
    st.caption("AI-Powered Loan Advisory Agent")
    st.divider()

    # Applicant selector
    st.markdown("#### 👤 Select Applicant")
    applicant_ids = sorted(df["applicant_id"].tolist())
    applicant_names = {
        row["applicant_id"]: f"{row['applicant_id']} — {row['name']}"
        for _, row in df.iterrows()
    }

    selected_id = st.selectbox(
        "Applicant ID",
        options=applicant_ids,
        format_func=lambda x: applicant_names.get(x, str(x)),
        key="applicant_selector",
        label_visibility="collapsed",
    )

    if selected_id != st.session_state.selected_applicant:
        st.session_state.selected_applicant = selected_id
        router.set_applicant(selected_id)

    # Applicant Snapshot
    if selected_id:
        row = df[df["applicant_id"] == selected_id].iloc[0]
        with st.expander("📋 Applicant Snapshot", expanded=True):
            down = row['down_payment'] if pd.notna(row['down_payment']) else 0
            collateral = row['collateral'] if pd.notna(row['collateral']) else "None"
            st.markdown(f"""
**{row['name']}** · {row['age']} yrs · {row['gender']}  
📍 {row['city']} · {row['employment_type']}  
🏢 {row['employer_name']}

| | |
|---|---|
| 💰 **Income** | ₹{row['monthly_income']:,}/mo |
| 📊 **Credit Score** | {row['credit_score']} |
| 📉 **Existing EMI** | ₹{row['existing_emi']:,}/mo |
| 🎯 **Loan Type** | {row['loan_purpose']} |
| 💵 **Amount** | ₹{row['requested_amount']:,} |
| 📅 **Tenure** | {row['preferred_tenure_months']} months |
| 🏠 **Down Payment** | ₹{down:,.0f} |
| 🔒 **Collateral** | {collateral} |
""")

    st.divider()

    # Clear conversation
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        router.clear_memory()
        if selected_id:
            router.set_applicant(selected_id)
        st.rerun()

    st.divider()
    st.caption("Built with LangChain + LangGraph + Gemini 2.5 Pro")

# ---------------------------------------------------------------------------
# Main Area — Header
# ---------------------------------------------------------------------------
if selected_id:
    row = df[df["applicant_id"] == selected_id].iloc[0]
    st.markdown(f"""
    <div class="main-header">
        <h1>💬 CreditSage Loan Advisor</h1>
        <p>Advising <strong>{row['name']}</strong> (ID: {selected_id}) — ₹{row['requested_amount']:,} {row['loan_purpose']} Loan | Credit Score: {row['credit_score']} | Income: ₹{row['monthly_income']:,}/month</p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="main-header">
        <h1>💬 CreditSage Loan Advisor</h1>
        <p>Select an applicant from the sidebar to begin your advisory session.</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Quick Action Buttons (shown when no messages yet)
# ---------------------------------------------------------------------------
def get_intent_badge(intent: str) -> str:
    """Returns HTML badge for the classified intent."""
    badge_map = {
        "ELIGIBILITY": ("🟡 ELIGIBILITY", "intent-eligibility"),
        "PRODUCT_MATCH": ("🔵 PRODUCT MATCH", "intent-product"),
        "EMI_CALC": ("🟢 EMI CALC", "intent-emi"),
        "GENERAL": ("⚪ GENERAL", "intent-general"),
    }
    label, cls = badge_map.get(intent, ("⚪ GENERAL", "intent-general"))
    return f'<span class="intent-badge {cls}">{label}</span>'


if selected_id and not st.session_state.messages:
    st.markdown("#### 🚀 Quick Actions")
    qc1, qc2, qc3, qc4 = st.columns(4)
    quick_query = None
    with qc1:
        if st.button("✅ Check Eligibility", use_container_width=True):
            quick_query = f"Is applicant {selected_id} eligible for a loan?"
    with qc2:
        if st.button("📦 Find Products", use_container_width=True):
            quick_query = f"What loan products are available for applicant {selected_id}?"
    with qc3:
        if st.button("🧮 Calculate EMI", use_container_width=True):
            quick_query = f"Calculate the EMI for applicant {selected_id}'s loan request."
    with qc4:
        if st.button("📊 Risk Profile", use_container_width=True):
            quick_query = f"Assess the risk profile of applicant {selected_id}."

    if quick_query:
        st.session_state.messages.append({"role": "user", "content": quick_query})
        with st.spinner("Analyzing..."):
            result = router.route_and_respond(quick_query)
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "intent": result["intent"],
        })
        st.rerun()

# ---------------------------------------------------------------------------
# Chat History
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("intent"):
            st.markdown(get_intent_badge(msg["intent"]), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Chat Input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask about eligibility, loan products, EMI calculations, or general queries..."):
    if not selected_id:
        st.warning("⚠️ Please select an applicant from the sidebar first.")
    else:
        # User message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Agent response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Routing query & calling tools..."):
                result = router.route_and_respond(prompt)
            st.markdown(result["response"])
            st.markdown(get_intent_badge(result["intent"]), unsafe_allow_html=True)

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "intent": result["intent"],
        })
