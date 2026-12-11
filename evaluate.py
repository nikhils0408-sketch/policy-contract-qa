import time
from ingest import ingest_pdf
from rag import answer_question

PDF_PATH = "docs/apache_license.pdf"

# 10 answerable + 5 unanswerable questions on Apache License 2.0
TEST_SET = [
    # --- 10 Answerable Questions ---
    ("What version of the Apache License is this document?", True),
    ("Does the license grant a copyright license?", True),
    ("Does the license grant a patent license?", True),
    ("What happens if you institute patent litigation alleging the Work infringes a patent?", True),
    ("Can you redistribute copies of the Work in Source or Object form?", True),
    ("What must you give to any other recipients of the Work when redistributing?", True),
    ("Does the license grant permission to use the trade names or trademarks of the Licensor?", True),
    ("Is the Work provided on an AS IS basis without warranties?", True),
    ("Can you add your own copyright statement to your modifications?", True),
    ("How does the license define Derivative Works?", True),
    # --- 5 Unanswerable Questions (Out-of-Scope) ---
    ("What is the CEO's annual salary?", False),
    ("How many days of paid maternity leave do employees receive?", False),
    ("What is the Wi-Fi password for the office?", False),
    ("Which cloud provider hosts the company database?", False),
    ("What is the monthly subscription fee for the enterprise plan?", False),
]


def run_eval():
    print(f"Indexing {PDF_PATH}...")
    with open(PDF_PATH, "rb") as f:
        index, chunks = ingest_pdf(f, "apache_license.pdf")
    print(f"Indexed {len(chunks)} chunks.\n")

    ans_correct = 0
    unans_correct = 0
    hallucinations = 0

    print("| # | Type | Question | Expected | Got | Pass |")
    print("|---|---|---|---|---|---|")

    for i, (question, should_answer) in enumerate(TEST_SET, start=1):
        result = answer_question(question, index, chunks)
        got_found = result["found"]
        q_type = "Answerable" if should_answer else "Unanswerable"

        if should_answer:
            passed = got_found
            if passed:
                ans_correct += 1
        else:
            passed = not got_found
            if passed:
                unans_correct += 1
            else:
                hallucinations += 1

        status = "PASS" if passed else "FAIL"
        got_label = "Answered (Cited)" if got_found else "Not found"
        exp_label = "Answer" if should_answer else "Not found"
        print(f"| {i} | {q_type} | {question} | {exp_label} | {got_label} | {status} |")

        # Small delay to stay comfortably within free-tier rate limits
        time.sleep(1.5)

    total_passed = ans_correct + unans_correct
    print("\n--- EVALUATION SUMMARY ---")
    print(f"Answerable Accuracy:   {ans_correct}/10 ({ans_correct * 10}%)")
    print(f"Unanswerable Refusal:  {unans_correct}/5 ({unans_correct * 20}%)")
    print(f"Hallucination Rate:    {hallucinations}/5 ({hallucinations * 20}%)")
    print(f"Overall Pass Rate:     {total_passed}/15 ({round(total_passed / 15 * 100, 1)}%)")


if __name__ == "__main__":
    run_eval()
