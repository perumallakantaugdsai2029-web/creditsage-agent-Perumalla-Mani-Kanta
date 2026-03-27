"""
CreditSage Loan Advisory Agent — Tool Definitions
===================================================
This module implements the 5 mandatory tools that the LLM agent can call:
  1. check_eligibility    — Validates applicant against policy rules
  2. get_loan_products    — Returns matching loan products
  3. calculate_emi        — Standard reducing-balance EMI formula
  4. assess_risk_profile  — Risk tier scoring (Low/Medium/High)
  5. get_applicant_summary — Retrieves full applicant profile from CSV

All tools are decorated with @tool for LangChain integration and include
detailed descriptions so the LLM knows when and how to invoke them.
"""

import json
import math
import pandas as pd
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# Load dataset once at module level for performance
# ---------------------------------------------------------------------------
DATA_PATH = "creditsage_loan_applications.csv"
try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    raise SystemExit(f"FATAL: Dataset not found at '{DATA_PATH}'. Place the CSV in the project root.")


# ===========================================================================
# HARDCODED LOAN PRODUCTS CATALOG
# ===========================================================================
# 3-5 products per category with realistic Indian market rates.
# This avoids any external API dependency as required by the exam.

LOAN_PRODUCTS = {
    "Personal": [
        {
            "product_name": "QuickCash Personal Loan",
            "provider": "CreditSage Partner – HDFC Bank",
            "interest_rate": 10.5,
            "max_tenure_months": 60,
            "min_amount": 50000,
            "max_amount": 2500000,
            "processing_fee_pct": 2.0,
            "features": "No collateral required, instant approval for salaried"
        },
        {
            "product_name": "FlexiPay Personal Loan",
            "provider": "CreditSage Partner – ICICI Bank",
            "interest_rate": 11.0,
            "max_tenure_months": 60,
            "min_amount": 100000,
            "max_amount": 3000000,
            "processing_fee_pct": 1.5,
            "features": "Flexible repayment, balance transfer available"
        },
        {
            "product_name": "EasyCredit Personal Loan",
            "provider": "CreditSage Partner – SBI",
            "interest_rate": 11.5,
            "max_tenure_months": 72,
            "min_amount": 25000,
            "max_amount": 2000000,
            "processing_fee_pct": 1.0,
            "features": "Low minimum amount, government bank security"
        },
    ],
    "Home": [
        {
            "product_name": "DreamHome Loan",
            "provider": "CreditSage Partner – SBI",
            "interest_rate": 8.5,
            "max_tenure_months": 360,
            "min_amount": 500000,
            "max_amount": 50000000,
            "processing_fee_pct": 0.5,
            "features": "Lowest interest rate, tax benefits under Sec 80C & 24"
        },
        {
            "product_name": "SmartHome Loan",
            "provider": "CreditSage Partner – HDFC Ltd",
            "interest_rate": 8.75,
            "max_tenure_months": 360,
            "min_amount": 300000,
            "max_amount": 75000000,
            "processing_fee_pct": 0.5,
            "features": "Fast processing, doorstep service, top-up facility"
        },
        {
            "product_name": "HomePlus Loan",
            "provider": "CreditSage Partner – ICICI Bank",
            "interest_rate": 9.0,
            "max_tenure_months": 300,
            "min_amount": 500000,
            "max_amount": 50000000,
            "processing_fee_pct": 0.75,
            "features": "Balance transfer option, online account management"
        },
    ],
    "Vehicle": [
        {
            "product_name": "AutoDrive Car Loan",
            "provider": "CreditSage Partner – HDFC Bank",
            "interest_rate": 9.0,
            "max_tenure_months": 84,
            "min_amount": 100000,
            "max_amount": 10000000,
            "processing_fee_pct": 1.0,
            "features": "Up to 100% on-road funding, quick disbursal"
        },
        {
            "product_name": "EasyRide Vehicle Loan",
            "provider": "CreditSage Partner – Axis Bank",
            "interest_rate": 9.5,
            "max_tenure_months": 84,
            "min_amount": 100000,
            "max_amount": 5000000,
            "processing_fee_pct": 1.25,
            "features": "Used vehicle financing available, doorstep pickup"
        },
        {
            "product_name": "TwoWheeler Express Loan",
            "provider": "CreditSage Partner – Bajaj Finance",
            "interest_rate": 12.0,
            "max_tenure_months": 48,
            "min_amount": 20000,
            "max_amount": 500000,
            "processing_fee_pct": 1.5,
            "features": "Zero down payment options, 15-min approval"
        },
    ],
    "Business": [
        {
            "product_name": "BizGrowth Term Loan",
            "provider": "CreditSage Partner – ICICI Bank",
            "interest_rate": 14.0,
            "max_tenure_months": 60,
            "min_amount": 500000,
            "max_amount": 20000000,
            "processing_fee_pct": 2.0,
            "features": "Collateral-free up to ₹50L, GST-based assessment"
        },
        {
            "product_name": "MSME Power Loan",
            "provider": "CreditSage Partner – SBI",
            "interest_rate": 12.5,
            "max_tenure_months": 84,
            "min_amount": 100000,
            "max_amount": 50000000,
            "processing_fee_pct": 1.0,
            "features": "Government subsidy eligible, Mudra scheme compatible"
        },
        {
            "product_name": "QuickBiz Working Capital",
            "provider": "CreditSage Partner – HDFC Bank",
            "interest_rate": 15.0,
            "max_tenure_months": 48,
            "min_amount": 200000,
            "max_amount": 10000000,
            "processing_fee_pct": 2.5,
            "features": "Revolving credit line, overdraft facility"
        },
    ],
}


# ===========================================================================
# ELIGIBILITY THRESHOLDS
# ===========================================================================
# These thresholds are derived from the exam document requirements:
#   - Age: 21–60 (universal)
#   - Credit score floors vary by loan type
#   - Minimum monthly income varies by loan type
#   - Debt-to-income ratio (existing EMI / income) must be < 50%

ELIGIBILITY_RULES = {
    "Personal": {"min_credit_score": 650, "min_monthly_income": 25000},
    "Home":     {"min_credit_score": 700, "min_monthly_income": 40000},
    "Vehicle":  {"min_credit_score": 650, "min_monthly_income": 30000},
    "Business": {"min_credit_score": 700, "min_monthly_income": 50000},
}

MIN_AGE = 21
MAX_AGE = 60
MAX_DTI_RATIO = 0.50  # Existing EMI should be < 50% of monthly income


# ===========================================================================
# TOOL 1: check_eligibility
# ===========================================================================
@tool
def check_eligibility(applicant_id: int) -> str:
    """
    Check whether a loan applicant meets the minimum eligibility criteria
    based on CreditSage's policy rules. Evaluates: age (21-60), credit score
    floor (varies by loan type), minimum income threshold, and debt-to-income
    ratio (existing EMI < 50% of income).

    Args:
        applicant_id: The unique applicant ID (integer, 1-25) from the dataset.

    Returns:
        JSON string with keys: eligible (bool), reason (str), failed_criteria (list),
        and the applicant's key details used in evaluation.
    """
    # Lookup applicant
    row = df[df["applicant_id"] == applicant_id]
    if row.empty:
        return json.dumps({"error": f"Applicant ID {applicant_id} not found in dataset."})

    r = row.iloc[0]
    loan_type = r["loan_purpose"]
    rules = ELIGIBILITY_RULES.get(loan_type)
    if not rules:
        return json.dumps({"error": f"Unknown loan purpose: {loan_type}"})

    failed = []

    # Age check
    if r["age"] < MIN_AGE:
        failed.append(f"Age {r['age']} is below minimum {MIN_AGE}")
    if r["age"] > MAX_AGE:
        failed.append(f"Age {r['age']} exceeds maximum {MAX_AGE}")

    # Credit score check
    if r["credit_score"] < rules["min_credit_score"]:
        failed.append(
            f"Credit score {r['credit_score']} is below the {loan_type} loan minimum of {rules['min_credit_score']}"
        )

    # Income check
    if r["monthly_income"] < rules["min_monthly_income"]:
        failed.append(
            f"Monthly income ₹{r['monthly_income']:,} is below minimum ₹{rules['min_monthly_income']:,} for {loan_type} loans"
        )

    # Debt-to-income ratio check
    dti = r["existing_emi"] / r["monthly_income"] if r["monthly_income"] > 0 else 1.0
    if dti >= MAX_DTI_RATIO:
        failed.append(
            f"Debt-to-income ratio {dti:.1%} exceeds maximum {MAX_DTI_RATIO:.0%} "
            f"(existing EMI ₹{r['existing_emi']:,} vs income ₹{r['monthly_income']:,})"
        )

    eligible = len(failed) == 0
    reason = "Applicant meets all eligibility criteria." if eligible else "Applicant does NOT meet eligibility criteria."

    return json.dumps({
        "applicant_id": int(r["applicant_id"]),
        "name": r["name"],
        "loan_purpose": loan_type,
        "eligible": eligible,
        "reason": reason,
        "failed_criteria": failed,
        "evaluation_details": {
            "age": int(r["age"]),
            "credit_score": int(r["credit_score"]),
            "monthly_income": int(r["monthly_income"]),
            "existing_emi": int(r["existing_emi"]),
            "dti_ratio": round(dti, 3),
            "rules_applied": {
                "age_range": f"{MIN_AGE}-{MAX_AGE}",
                "min_credit_score": rules["min_credit_score"],
                "min_monthly_income": rules["min_monthly_income"],
                "max_dti_ratio": MAX_DTI_RATIO,
            }
        }
    }, indent=2)


# ===========================================================================
# TOOL 2: get_loan_products
# ===========================================================================
@tool
def get_loan_products(loan_purpose: str, requested_amount: float) -> str:
    """
    Retrieve a list of up to 3 matching loan products based on the applicant's
    loan purpose (Personal/Home/Vehicle/Business) and requested amount.
    Returns product details including interest rates, max tenure, and processing fees.

    Args:
        loan_purpose: The type of loan — one of 'Personal', 'Home', 'Vehicle', 'Business'.
        requested_amount: The loan amount requested in INR.

    Returns:
        JSON string with a list of up to 3 matched products and their details.
    """
    # Normalize purpose to title case for matching
    purpose = loan_purpose.strip().title()
    products = LOAN_PRODUCTS.get(purpose)

    if not products:
        return json.dumps({
            "error": f"No products found for loan purpose '{loan_purpose}'. "
                     f"Valid types: Personal, Home, Vehicle, Business."
        })

    matched = []
    for p in products:
        if p["min_amount"] <= requested_amount <= p["max_amount"]:
            processing_fee = round(requested_amount * p["processing_fee_pct"] / 100, 2)
            matched.append({
                "product_name": p["product_name"],
                "provider": p["provider"],
                "interest_rate_annual": p["interest_rate"],
                "max_tenure_months": p["max_tenure_months"],
                "processing_fee": f"₹{processing_fee:,.0f} ({p['processing_fee_pct']}%)",
                "amount_range": f"₹{p['min_amount']:,} – ₹{p['max_amount']:,}",
                "features": p["features"],
            })

    if not matched:
        return json.dumps({
            "loan_purpose": purpose,
            "requested_amount": requested_amount,
            "matched_products": [],
            "message": f"No products match ₹{requested_amount:,.0f} for {purpose} loans. "
                       f"Amount may be outside available product ranges."
        })

    return json.dumps({
        "loan_purpose": purpose,
        "requested_amount": requested_amount,
        "matched_products": matched[:3],
    }, indent=2)


# ===========================================================================
# TOOL 3: calculate_emi
# ===========================================================================
@tool
def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> str:
    """
    Calculate the monthly EMI (Equated Monthly Installment) using the standard
    reducing-balance formula: EMI = P × r × (1+r)^n / ((1+r)^n – 1).
    Also returns total interest payable and total amount payable.

    Args:
        principal: The loan principal amount in INR.
        annual_rate: Annual interest rate as a percentage (e.g., 10.5 for 10.5%).
        tenure_months: Loan repayment tenure in months.

    Returns:
        JSON string with monthly_emi, total_interest, total_amount_payable,
        and the input parameters for reference.
    """
    if principal <= 0:
        return json.dumps({"error": "Principal must be a positive number."})
    if annual_rate <= 0:
        return json.dumps({"error": "Annual interest rate must be a positive number."})
    if tenure_months <= 0:
        return json.dumps({"error": "Tenure must be a positive integer (months)."})

    # Monthly interest rate: annual rate / 12 / 100
    r = annual_rate / 12 / 100
    n = tenure_months

    # Standard reducing-balance EMI formula
    # EMI = P × r × (1+r)^n / ((1+r)^n – 1)
    numerator = principal * r * math.pow(1 + r, n)
    denominator = math.pow(1 + r, n) - 1
    emi = numerator / denominator

    total_payable = emi * n
    total_interest = total_payable - principal

    return json.dumps({
        "monthly_emi": round(emi, 2),
        "total_interest_payable": round(total_interest, 2),
        "total_amount_payable": round(total_payable, 2),
        "input_parameters": {
            "principal": principal,
            "annual_interest_rate_pct": annual_rate,
            "tenure_months": tenure_months,
        },
        "formula_used": "EMI = P × r × (1+r)^n / ((1+r)^n – 1) [Reducing Balance]"
    }, indent=2)


# ===========================================================================
# TOOL 4: assess_risk_profile
# ===========================================================================
@tool
def assess_risk_profile(applicant_id: int) -> str:
    """
    Assess the risk profile of a loan applicant and assign a risk tier — Low,
    Medium, or High — based on a composite scoring of:
      - Credit score (higher is better)
      - Debt-to-income ratio (lower is better)
      - Employment stability / years at current job (longer is better)
      - Loan-to-income ratio (lower is better)

    Scoring logic:
      - Score 0–40  → HIGH risk
      - Score 41–70 → MEDIUM risk
      - Score 71–100 → LOW risk

    Args:
        applicant_id: The unique applicant ID (integer, 1-25) from the dataset.

    Returns:
        JSON string with risk_tier, composite_score, and breakdown of each factor.
    """
    row = df[df["applicant_id"] == applicant_id]
    if row.empty:
        return json.dumps({"error": f"Applicant ID {applicant_id} not found in dataset."})

    r = row.iloc[0]
    score = 0
    breakdown = {}

    # ---- Factor 1: Credit Score (max 30 points) ----
    # 800+ → 30, 750-799 → 25, 700-749 → 20, 650-699 → 12, <650 → 5
    cs = r["credit_score"]
    if cs >= 800:
        cs_points = 30
    elif cs >= 750:
        cs_points = 25
    elif cs >= 700:
        cs_points = 20
    elif cs >= 650:
        cs_points = 12
    else:
        cs_points = 5
    score += cs_points
    breakdown["credit_score"] = {
        "value": int(cs),
        "points": cs_points,
        "max_points": 30,
        "comment": "800+=30, 750-799=25, 700-749=20, 650-699=12, <650=5"
    }

    # ---- Factor 2: Debt-to-Income Ratio (max 25 points) ----
    # DTI = existing_emi / monthly_income
    # <10% → 25, 10-20% → 20, 20-35% → 15, 35-50% → 8, >50% → 2
    dti = r["existing_emi"] / r["monthly_income"] if r["monthly_income"] > 0 else 1.0
    if dti < 0.10:
        dti_points = 25
    elif dti < 0.20:
        dti_points = 20
    elif dti < 0.35:
        dti_points = 15
    elif dti < 0.50:
        dti_points = 8
    else:
        dti_points = 2
    score += dti_points
    breakdown["debt_to_income_ratio"] = {
        "value": round(dti, 3),
        "percentage": f"{dti:.1%}",
        "points": dti_points,
        "max_points": 25,
        "comment": "<10%=25, 10-20%=20, 20-35%=15, 35-50%=8, >50%=2"
    }

    # ---- Factor 3: Employment Stability (max 25 points) ----
    # years_at_current_job: 10+ → 25, 5-10 → 20, 3-5 → 15, 1-3 → 8, <1 → 3
    yrs = r["years_at_current_job"] if pd.notna(r["years_at_current_job"]) else 0
    if yrs >= 10:
        emp_points = 25
    elif yrs >= 5:
        emp_points = 20
    elif yrs >= 3:
        emp_points = 15
    elif yrs >= 1:
        emp_points = 8
    else:
        emp_points = 3
    score += emp_points
    breakdown["employment_stability"] = {
        "years_at_current_job": float(yrs),
        "employment_type": r["employment_type"],
        "points": emp_points,
        "max_points": 25,
        "comment": "10+=25, 5-10=20, 3-5=15, 1-3=8, <1=3"
    }

    # ---- Factor 4: Loan-to-Income Ratio (max 20 points) ----
    # LTI = requested_amount / (monthly_income × 12)
    # <2 → 20, 2-4 → 15, 4-6 → 10, 6-8 → 5, >8 → 2
    annual_income = r["monthly_income"] * 12
    lti = r["requested_amount"] / annual_income if annual_income > 0 else 999
    if lti < 2:
        lti_points = 20
    elif lti < 4:
        lti_points = 15
    elif lti < 6:
        lti_points = 10
    elif lti < 8:
        lti_points = 5
    else:
        lti_points = 2
    score += lti_points
    breakdown["loan_to_income_ratio"] = {
        "value": round(lti, 2),
        "points": lti_points,
        "max_points": 20,
        "comment": "<2x=20, 2-4x=15, 4-6x=10, 6-8x=5, >8x=2"
    }

    # ---- Final risk tier ----
    if score >= 71:
        tier = "Low"
    elif score >= 41:
        tier = "Medium"
    else:
        tier = "High"

    return json.dumps({
        "applicant_id": int(r["applicant_id"]),
        "name": r["name"],
        "risk_tier": tier,
        "composite_score": score,
        "max_possible_score": 100,
        "score_breakdown": breakdown,
        "tier_thresholds": {"Low": "71-100", "Medium": "41-70", "High": "0-40"}
    }, indent=2)


# ===========================================================================
# TOOL 5: get_applicant_summary
# ===========================================================================
@tool
def get_applicant_summary(applicant_id: int) -> str:
    """
    Retrieve and format all available data for a given applicant from the CSV
    dataset. Returns demographics, financial profile, loan request details, and
    existing obligations in a structured format suitable for the LLM's context.

    Args:
        applicant_id: The unique applicant ID (integer, 1-25) from the dataset.

    Returns:
        JSON string with the complete applicant profile organized into sections.
    """
    row = df[df["applicant_id"] == applicant_id]
    if row.empty:
        return json.dumps({"error": f"Applicant ID {applicant_id} not found in dataset."})

    r = row.iloc[0]

    # Handle NaN values for clean output
    collateral = r["collateral"] if pd.notna(r["collateral"]) else "None"
    down_payment = float(r["down_payment"]) if pd.notna(r["down_payment"]) else 0.0
    years_job = float(r["years_at_current_job"]) if pd.notna(r["years_at_current_job"]) else 0.0

    summary = {
        "applicant_id": int(r["applicant_id"]),
        "demographics": {
            "name": r["name"],
            "age": int(r["age"]),
            "gender": r["gender"],
            "city": r["city"],
        },
        "employment": {
            "type": r["employment_type"],
            "employer": r["employer_name"],
            "years_at_current_job": years_job,
        },
        "financial_profile": {
            "monthly_income": f"₹{int(r['monthly_income']):,}",
            "monthly_income_raw": int(r["monthly_income"]),
            "credit_score": int(r["credit_score"]),
            "existing_emi": f"₹{int(r['existing_emi']):,}",
            "existing_emi_raw": int(r["existing_emi"]),
            "dti_ratio": f"{(r['existing_emi'] / r['monthly_income'] * 100):.1f}%" if r["monthly_income"] > 0 else "N/A",
        },
        "loan_request": {
            "purpose": r["loan_purpose"],
            "requested_amount": f"₹{int(r['requested_amount']):,}",
            "requested_amount_raw": int(r["requested_amount"]),
            "preferred_tenure_months": int(r["preferred_tenure_months"]),
            "down_payment": f"₹{down_payment:,.0f}",
            "collateral": collateral,
        },
    }

    return json.dumps(summary, indent=2)
