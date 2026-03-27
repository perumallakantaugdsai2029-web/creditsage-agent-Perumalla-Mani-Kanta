# CreditSage — AI Loan Advisory Agent
> **Set A | Roll No: Perumalla-Mani-Kanta**

An AI-powered Loan Advisory Agent built with LangChain, LangGraph, and Gemini 2.5 Pro using the **Router Pattern** for intelligent intent classification and tool-calling.

---

## 🚀 Quick Start (Evaluator Setup)

### 1. Clone the repository
```bash
git clone https://github.com/perumallakantaugdsai2029-web/creditsage-agent-Perumalla-Mani-Kanta.git
cd creditsage-agent-Perumalla-Mani-Kanta
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your API key
Open `.env` and add your Gemini API key:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run the application
```bash
python run.py
```
The app opens at **http://localhost:8501** automatically.

> **That's it — just `python run.py` after filling the API key.**

---

## 🏗️ Architecture — Router Pattern

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│  Router LLM (Gemini 2.5 Pro)   │
│  Classifies intent into:        │
│  ELIGIBILITY | PRODUCT_MATCH   │
│  EMI_CALC    | GENERAL          │
└────────────┬────────────────────┘
             │
    ┌────────┴────────┐
    │                 │
    ▼                 ▼
ReAct Agent    ReAct Agent
+ Tools        + Tools
    │
    ▼
Tool Results → LLM Response → User
```

The Router LLM **classifies intent**, then routes to a specialized ReAct agent with the relevant tools. This is **not keyword matching** — it is LLM-based classification.

---

## 🔧 The 5 Mandatory Tools

| Tool | Description |
|---|---|
| `check_eligibility` | Validates age (21-60), credit score, income, DTI < 50% |
| `get_loan_products` | Returns up to 3 matching products (Personal/Home/Vehicle/Business) |
| `calculate_emi` | Standard reducing-balance formula: EMI = P × r × (1+r)^n / ((1+r)^n – 1) |
| `assess_risk_profile` | Composite 4-factor scoring → Low / Medium / High risk tier |
| `get_applicant_summary` | Full applicant profile from CSV dataset |

---

## 📁 Project Structure

```
creditsage-agent/
├── run.py                              # Entry point — python run.py
├── start.py                            # Alternate entry point
├── app.py                              # Streamlit UI
├── agent.py                            # Router + ReAct agent logic
├── tools.py                            # All 5 tool definitions
├── creditsage_loan_applications.csv    # Dataset (25 applicants)
├── requirements.txt                    # Dependencies
├── .env                                # API key (fill before running)
├── .env.example                        # Template
└── README.md
```

---

## 📊 Dataset

- **25 applicants** — Personal, Home, Vehicle, and Business loan requests
- Fields: name, age, gender, city, employment, income, credit score, existing EMI, loan purpose, requested amount, preferred tenure, down payment, collateral

---

## 💡 Features

- **Router Pattern**: LLM classifies intent → routes to correct tools
- **Guardrails**: Refuses off-topic queries, stays loan-domain only
- **Strict data grounding**: All responses sourced from tool outputs — no hallucination
- **Session memory**: Remembers conversation context across messages
- **Quick Actions**: One-click eligibility, products, EMI, risk checks
- **Applicant Snapshot**: Real-time sidebar showing CSV data for selected applicant

---

## 🛠️ Tech Stack

- **LLM**: Gemini 2.5 Pro (via OpenAI-compatible endpoint)
- **Agent Framework**: LangChain + LangGraph (`create_react_agent`)
- **UI**: Streamlit
- **Data**: Pandas + CSV
