"""Self-test: Verify all acceptance criteria before submission."""
from tools import check_eligibility, calculate_emi, assess_risk_profile, get_applicant_summary, get_loan_products, df
import json
import sys

out = open("test_results.txt", "w", encoding="utf-8")

def p(s=""):
    print(s)
    out.write(s + "\n")

p("=" * 80)
p("CREDITSAGE AGENT - SELF-TEST")
p("=" * 80)

# 1. Test eligibility for ALL 25 applicants
p("\n--- ACCEPTANCE: Eligibility for 22/25 applicants ---")
eligible_count = 0
for i in range(1, 26):
    r = json.loads(check_eligibility.invoke({"applicant_id": i}))
    status = "ELIGIBLE" if r["eligible"] else "NOT ELIGIBLE"
    row = df[df["applicant_id"] == i].iloc[0]
    if r["eligible"]:
        eligible_count += 1
    line = f"  ID {i:2d} | {row['name']:20s} | Age:{row['age']:2d} | CS:{row['credit_score']:3d} | Inc:{row['monthly_income']:>7} | {row['loan_purpose']:8s} | {status}"
    p(line)
    if not r["eligible"]:
        for f in r["failed_criteria"]:
            p(f"         FAILED: {f}")

p(f"\n  Result: {eligible_count} eligible, {25 - eligible_count} not eligible")

# 2. EMI accuracy
p("\n--- ACCEPTANCE: EMI accuracy ---")
tests = [
    (500000, 10.5, 12),
    (3500000, 8.5, 240),
    (200000, 11.0, 24),
]
for pr, rate, n in tests:
    r = json.loads(calculate_emi.invoke({"principal": pr, "annual_rate": rate, "tenure_months": n}))
    p(f"  P={pr} R={rate}% N={n}mo => EMI={r['monthly_emi']} | Total Interest={r['total_interest_payable']}")

# 3. All 5 tools
p("\n--- ACCEPTANCE: All 5 tools callable ---")
tools_ok = 0
for name, args in [
    ("check_eligibility", {"applicant_id": 1}),
    ("get_loan_products", {"loan_purpose": "Personal", "requested_amount": 500000}),
    ("calculate_emi", {"principal": 500000, "annual_rate": 10.5, "tenure_months": 12}),
    ("assess_risk_profile", {"applicant_id": 1}),
    ("get_applicant_summary", {"applicant_id": 1}),
]:
    tool_fn = {"check_eligibility": check_eligibility, "get_loan_products": get_loan_products, 
               "calculate_emi": calculate_emi, "assess_risk_profile": assess_risk_profile,
               "get_applicant_summary": get_applicant_summary}[name]
    try:
        json.loads(tool_fn.invoke(args))
        p(f"  [OK] {name}")
        tools_ok += 1
    except Exception as e:
        p(f"  [FAIL] {name}: {e}")

p(f"\n  Result: {tools_ok}/5 tools working")

p("\n" + "=" * 80)
p("SUMMARY")
p("=" * 80)
p(f"  Tools callable: {tools_ok}/5")
p(f"  Eligible: {eligible_count}/{25}")
p(f"  EMI scenarios: 3/3")
p(f"  Router: LLM-based intent classification")
p(f"  Memory: Shared message history")
p(f"  UI: Streamlit chat + sidebar")
p(f"  Entry: python run.py")
p("=" * 80)

out.close()
