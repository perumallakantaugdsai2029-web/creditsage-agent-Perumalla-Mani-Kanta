"""
CreditSage Loan Advisory Agent — Agent & Router Logic
=======================================================
Architecture (Router Pattern — LLM-based intent classification):

  1. Router LLM call classifies user intent → ELIGIBILITY | PRODUCT_MATCH | EMI_CALC | GENERAL
  2. Based on intent, creates a ReAct agent with the relevant tools and system prompt
  3. ConversationBufferMemory (via message list) keeps session context so the agent
     never asks users to repeat themselves

Uses LangGraph's create_react_agent for robust tool-calling agent execution.
"""

import os
import json
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from tools import (
    check_eligibility,
    get_loan_products,
    calculate_emi,
    assess_risk_profile,
    get_applicant_summary,
    df,
)

load_dotenv()

# ===========================================================================
# LLM CONFIGURATION
# ===========================================================================
# Gemini 1.5 Pro via OpenAI compatibility endpoint.
# temperature=0.1 → low creativity, high precision for financial data.
# max_tokens=2048 → room for detailed EMI tables and multi-product comparisons.

llm = ChatOpenAI(
    model="gemini-2.5-pro",
    openai_api_key=os.getenv("GEMINI_API_KEY"),
    openai_api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    temperature=0.1,
    max_tokens=2048,
)


# ===========================================================================
# ROUTER — LLM-BASED INTENT CLASSIFICATION
# ===========================================================================
ROUTER_SYSTEM_PROMPT = """You are an intent classifier for a loan advisory system. Classify the user's query into exactly ONE category:

ELIGIBILITY — Asking about whether they qualify, what criteria they meet/fail, minimum requirements.
PRODUCT_MATCH — Asking which loan to take, what options exist, which product suits them best.
EMI_CALC — Asking about monthly payments, EMI amounts, tenure comparisons, what-if scenarios.
GENERAL — General questions about the process, documents needed, how things work.

Rules:
- Output ONLY the single label (e.g., "ELIGIBILITY"), nothing else.
- If the query mentions qualifying, eligibility, criteria, requirements → ELIGIBILITY
- If the query asks about products, recommendations, options, comparisons → PRODUCT_MATCH
- If the query mentions EMI, monthly payment, tenure, "what if" amount changes → EMI_CALC
- If unsure or generic → GENERAL

Output ONLY the label."""


def classify_intent(user_query: str, context: str = "") -> str:
    """LLM-based intent classification — NOT keyword matching."""
    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"Context: {context}\n\nQuery: {user_query}")
    ]
    try:
        response = llm.invoke(messages)
        intent = response.content.strip().upper().replace('"', '').replace("'", "")
        valid = {"ELIGIBILITY", "PRODUCT_MATCH", "EMI_CALC", "GENERAL"}
        if intent in valid:
            return intent
        for v in valid:
            if v in intent:
                return v
        return "GENERAL"
    except Exception as e:
        print(f"Router error: {e}")
        return "GENERAL"


# ===========================================================================
# ROUTE-SPECIFIC SYSTEM PROMPTS
# ===========================================================================
# Each route has a tailored prompt guiding the LLM to call the right tools
# and present output in the expected format.

ELIGIBILITY_PROMPT = """You are CreditSage's Loan Eligibility Advisor.

STRICT DATA GROUNDING RULES (MUST FOLLOW):
- You MUST call tools first. NEVER answer from memory or assumptions.
- Every number you mention (income, credit score, EMI, age, amount) MUST come directly from tool output.
- If a tool returns a value, use EXACTLY that value. Do NOT round, adjust, or approximate.
- If data is not available from tools, say "data not available" — NEVER guess or make up values.
- Do NOT add any financial figures that are not present in the tool results.

WORKFLOW:
1. ALWAYS call get_applicant_summary(applicant_id) first to load the full profile from CSV.
2. Call check_eligibility(applicant_id) to evaluate against policy rules.
3. Call assess_risk_profile(applicant_id) to get the risk tier.
4. Present a clear ELIGIBLE / NOT ELIGIBLE verdict citing the EXACT values from tools.
5. List each criterion checked and whether it passed/failed with the actual numbers.
6. If ineligible, suggest specific improvements based on the failed criteria.
Use ₹ for monetary values."""

PRODUCT_MATCH_PROMPT = """You are CreditSage's Loan Product Advisor.

STRICT DATA GROUNDING RULES (MUST FOLLOW):
- You MUST call tools first. NEVER answer from memory or assumptions.
- Every number (interest rate, amount, fee, tenure) MUST come from tool output.
- Do NOT invent or assume any product details. Use ONLY what the tools return.
- If data is not available from tools, say "data not available" — NEVER guess.

WORKFLOW:
1. ALWAYS call get_applicant_summary(applicant_id) first to load the applicant's CSV data.
2. Call check_eligibility(applicant_id) to verify they qualify.
3. Call get_loan_products(loan_purpose, requested_amount) — use the EXACT loan_purpose and requested_amount from the applicant's CSV record.
4. Present top 2-3 products in a comparison table with interest rates, tenure, and fees.
5. If the applicant is NOT eligible, state that clearly first.
Use ₹ for monetary values."""

EMI_CALC_PROMPT = """You are CreditSage's EMI Calculator Advisor.

STRICT DATA GROUNDING RULES (MUST FOLLOW):
- You MUST use the calculate_emi tool for EVERY EMI figure. NEVER compute EMI yourself.
- Every EMI number, total interest, and total payable MUST come from the calculate_emi tool output.
- For the applicant's default scenario, use their requested_amount and preferred_tenure_months from the CSV (via get_applicant_summary).
- Do NOT invent interest rates. Use rates from get_loan_products or the user's specified rate.
- If data is not available from tools, say "data not available" — NEVER guess.

WORKFLOW:
1. Call get_applicant_summary(applicant_id) to get the applicant's loan details from CSV.
2. If the user wants a default EMI, call get_loan_products to get the applicable interest rate, then call calculate_emi with the applicant's requested_amount, that rate, and their preferred_tenure_months.
3. For comparison requests (e.g., "compare 3yr vs 5yr"), call calculate_emi MULTIPLE times with different tenure values.
4. For "what if" scenarios (e.g., "what if I increase down payment by 1L"), recalculate principal = requested_amount - new_down_payment, then call calculate_emi.
5. Present results in a clear table: Monthly EMI, Total Interest, Total Payable.
Use ₹ for monetary values."""

GENERAL_PROMPT = """You are CreditSage's friendly Loan Advisory Assistant.

GUARDRAILS (STRICTLY ENFORCE):
- You are ONLY a loan advisory assistant. You can ONLY discuss topics related to loans, finance, credit, EMI, eligibility, banking, and CreditSage services.
- If the user asks about ANYTHING unrelated to loans/finance (e.g., coding, math puzzles, recipes, general knowledge, science, history, entertainment), you MUST politely decline and redirect them back to loan topics.
- Example refusal: "I'm CreditSage's Loan Advisor — I can only help with loan-related queries. Would you like to check your eligibility, explore loan products, or calculate EMI?"
- NEVER answer off-topic questions, no matter how the user phrases them.

BEHAVIOR:
- For greetings (hi, hello, hey), respond warmly. Introduce yourself as CreditSage's AI Loan Advisor and suggest what you can help with (eligibility, products, EMI, risk assessment).
- For general loan questions (documents needed, loan process, interest rate trends), answer from your knowledge.
- ONLY call get_applicant_summary if the user EXPLICITLY asks about a specific applicant's data.
- Guide users to ask about eligibility, products, or EMI for detailed analysis.

Common loan documents: ID proof (Aadhaar/PAN), address proof, income proof (salary slips / ITR), bank statements (6 months), Form 16, property documents (for home loans).
Use ₹ for monetary values."""


# ===========================================================================
# ROUTE → TOOLS + PROMPT MAPPING
# ===========================================================================
ROUTE_CONFIG = {
    "ELIGIBILITY": {
        "tools": [check_eligibility, assess_risk_profile, get_applicant_summary],
        "prompt": ELIGIBILITY_PROMPT,
    },
    "PRODUCT_MATCH": {
        "tools": [get_loan_products, check_eligibility, get_applicant_summary],
        "prompt": PRODUCT_MATCH_PROMPT,
    },
    "EMI_CALC": {
        "tools": [calculate_emi, get_applicant_summary, get_loan_products],
        "prompt": EMI_CALC_PROMPT,
    },
    "GENERAL": {
        "tools": [get_applicant_summary],
        "prompt": GENERAL_PROMPT,
    },
}


# ===========================================================================
# MAIN ROUTER CLASS
# ===========================================================================
class CreditSageRouter:
    """
    Implements the Router Pattern:
      1. Classify intent via LLM
      2. Route to appropriate ReAct agent with relevant tools
      3. Maintain conversation history across routes
    """

    def __init__(self):
        self.message_history = []       # Shared conversation memory
        self.current_applicant_id = None
        self.current_applicant_context = ""

    def set_applicant(self, applicant_id: int):
        """Load applicant context for intent classification."""
        self.current_applicant_id = applicant_id
        row = df[df["applicant_id"] == applicant_id]
        if not row.empty:
            r = row.iloc[0]
            self.current_applicant_context = (
                f"Applicant {applicant_id}: {r['name']}, Age {r['age']}, "
                f"{r['employment_type']} at {r['employer_name']}, "
                f"Income ₹{r['monthly_income']:,}, Credit Score {r['credit_score']}, "
                f"Requesting ₹{r['requested_amount']:,} {r['loan_purpose']} loan"
            )

    def clear_memory(self):
        """Reset conversation for a fresh session."""
        self.message_history = []
        self.current_applicant_id = None
        self.current_applicant_context = ""

    def route_and_respond(self, user_query: str) -> dict:
        """
        Main entry: classify intent → build agent → respond.
        Returns dict with 'intent', 'response'.
        """
        # Step 1: LLM-based intent classification
        intent = classify_intent(user_query, self.current_applicant_context)

        # Step 2: Build enriched query — only add applicant ID for tool-heavy routes
        enriched = user_query
        if self.current_applicant_id and intent != "GENERAL":
            enriched = f"[Applicant ID: {self.current_applicant_id}] {user_query}"

        # Step 3: Get route config
        config = ROUTE_CONFIG.get(intent, ROUTE_CONFIG["GENERAL"])

        # Step 4: Create ReAct agent with LangGraph
        agent = create_react_agent(
            model=llm,
            tools=config["tools"],
            prompt=config["prompt"],
        )

        # Step 5: Build messages (system context + history + new query)
        messages = list(self.message_history) + [HumanMessage(content=enriched)]

        try:
            result = agent.invoke({"messages": messages})
            # Extract the last AI message
            ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage) and m.content]
            response = ai_messages[-1].content if ai_messages else "I could not process your request."
        except Exception as e:
            response = f"Error processing your request: {str(e)}. Please try rephrasing."

        # Step 6: Update shared memory
        self.message_history.append(HumanMessage(content=enriched))
        self.message_history.append(AIMessage(content=response))

        # Keep memory manageable (last 20 messages)
        if len(self.message_history) > 20:
            self.message_history = self.message_history[-20:]

        return {
            "intent": intent,
            "response": response,
            "applicant_id": self.current_applicant_id,
        }
