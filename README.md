# Automated Requirement-Based Test Case Generation with Large Language Models

> **Course Project:** YMH403 — Software Quality Assurance and Testing (2026–2027 Fall)  
> **Author:** Tolga Acar  
> **Tech Stack:** Python · OpenAI API (`gpt-4o-mini`, Structured Outputs) · Pydantic v2 · Pandas · Matplotlib

An empirical Software Quality Assurance (SQA) and **LLM Evaluation (LLM Evals)** pipeline that automatically generates **IEEE 829 / ISO 29119-compliant** functional test cases from a Software Requirements Specification (SRS) document, compares three prompt engineering strategies across multiple runs, and quantifies output quality across **requirement coverage, boundary value analysis (BVA) recall, technical accuracy, repeatability, and hallucination rate**.

---

## System Architecture

The system is designed as a modular, domain-agnostic pipeline where the SRS document and prompt templates are decoupled from core Python code:

```text
SRS Document (data/srs.md)  ──┐
                              ├──► generator.py ──► OpenAI API (Structured Outputs)
Prompt Template (prompts/)  ──┘    (llm_client.py)        │
                                                          ▼
                                             Pydantic Validation (schemas.py)
                                                          │
                                                          ▼
                                             JSON & CSV Outputs (outputs/)
                                                          │
                                                          ▼
                                     Automated + Expert Evals (evaluator.py, finalize_eval.py)
                                                          │
                                                          ▼
                                         300-DPI Analytical Charts (visualize.py)
```

### Repository Structure

```text
├── data/
│   ├── srs.md                     # CineTicket IEEE 830 SRS (8 functional requirements + Out of Scope)
│   └── reference_tests.json       # Gold-standard answer key (37 checkpoints, 20 BVA, 23 OOS keywords)
├── prompts/
│   ├── zero_shot.txt              # Strategy 1: Baseline naive prompt
│   ├── few_shot.txt               # Strategy 2: Cross-domain in-context examples (no data leakage)
│   └── structured_istqb.txt       # Strategy 3: Senior ISTQB QA persona + BVA rules + strict grounding
├── src/
│   ├── schemas.py                 # Pydantic v2 TestCase & TestSuite models (8 IEEE 829 fields)
│   ├── llm_client.py              # OpenAI Structured Outputs client + token/latency metadata logger
│   ├── generator.py               # Multi-run generation pipeline -> JSON + Excel-safe CSV
│   ├── evaluator.py               # Automated RTM, repeatability (CV/Jaccard), OOS keyword pre-screener
│   ├── finalize_eval.py           # Audited technical accuracy, hallucinations & 37-checkpoint recall
│   └── visualize.py               # Publication-grade 300-DPI comparison charts
├── outputs/
│   ├── raw/                       # 9 raw JSON runs with full token & latency metadata
│   ├── tables/                    # 9 human-readable CSV test suites (145 test cases total)
│   └── reports/                   # Metric tables, audited review sheet & 4 PNG charts
├── main.py                        # CLI entry point (--strategy, --runs, --temperature, --dry-run)
├── requirements.txt
└── .env.example
```

---

## Case Study: CineTicket SRS (`data/srs.md`)

**CineTicket** is an online cinema ticket booking and seat selection module consisting of **8 atomic functional requirements** (`REQ-01`–`REQ-08`) designed to stress-test black-box QA techniques:

| Req ID | Requirement | Core Rules & Boundaries |
| :--- | :--- | :--- |
| **REQ-01** | Ticket Quantity Limit | `1–6` seats per transaction (`0` and `7` blocked) |
| **REQ-02** | Seat Availability Status | Only `Available` selectable; `Booked`, `Reserved`, `Out of Order` disabled |
| **REQ-03** | Single Isolated Empty Seat | Cannot leave 1 isolated empty seat next to a Booked/Reserved seat or row edge |
| **REQ-04** | Seat Reservation Timeout | Temporary reservation expires after `10:00` minutes; seats revert to `Available` |
| **REQ-05** | Movie Age Restriction | `General Audience` (no age input), `7+`, `13+`, `18+` integer age checks |
| **REQ-06** | Standard Pricing & Student Discount | Standard `200 TRY`; valid 8-digit Student ID with active enrollment prefix `18–26` gives `25%` off (`150 TRY`) |
| **REQ-07** | VIP Pricing & Discount Exclusion | VIP `300 TRY`; student discount explicitly excluded even with a valid Student ID |
| **REQ-08** | Contact Info & Confirmation Code | Valid email + 10-digit phone starting with `5` (no leading `0`) → 6-char alphanumeric code |

**Explicitly Out of Scope (for objective hallucination measurement):** User authentication/login, online payments/credit cards, ticket cancellations/refunds/rescheduling, and concessions/loyalty points.

---

## Experimental Setup & Results

- **Model:** `gpt-4o-mini-2024-07-18` with OpenAI **Structured Outputs** (`response_format=TestSuite`)
- **Sampling Temperature:** `0.3`
- **Runs:** `3 strategies × 3 independent runs = 9 runs` (**145** generated test cases, **100%** valid JSON schema)
- **Total Tokens / Cost:** `33,492` tokens (~`$0.0122` total across all 9 runs, ~3 minutes runtime)

### Summary of Quality Metrics

| Quality Metric | Zero-Shot | Few-Shot | Structured ISTQB |
| :--- | :---: | :---: | :---: |
| **Total / Avg Test Cases per Run** | 49 (`16.33`) | 38 (`12.67`) | **58 (`19.33`)** |
| **Repeatability — Volume CV% *(lower = better)*** | **7.1%** | 12.1% | 10.8% |
| **Coarse Requirement Coverage (`8 REQs`)** | 100.0% | 100.0% | 100.0% |
| **37-Checkpoint Recall *(Avg per Run)*** | 45.0% | 31.5% | **45.9%** |
| **37-Checkpoint Recall *(3-Run Union)*** | 59.5% *(22/37)* | 37.8% *(14/37)* | **67.6% *(25/37)*** |
| **20-BVA Checkpoint Recall *(Avg per Run)*** | 40.0% | 26.7% | **41.7%** |
| **Explicit `"boundary"` Label Usage** | 0.0% | **8.0%** *(3/3 runs)* | 0.0% |
| **`preconditions` Field Filled Rate** | 30.6% | **100.0%** | 0.0% |
| **Technical Accuracy** | **98.0%** *(48/49)* | 92.1% *(35/38)* | 87.9% *(51/58)* |
| **Hallucination Rate *(Out of Scope)*** | **0.0%** *(0/49)* | 15.8% *(6/38)* | **0.0%** *(0/58)* |
| **Fully Clean Rate *(Accurate & Grounded)*** | **98.0%** | 76.3% | 87.9% |
| **Avg Tokens / Latency / 3-Run Cost** | `3,060` / `16.5s` / `$0.0033` | `3,916` / `18.8s` / `$0.0041` | `4,188` / `24.2s` / `$0.0048` |

### Visual Comparisons

![Core Software Quality Metrics](outputs/reports/charts/01_quality_metrics_comparison.png)

![Requirement Traceability Depth](outputs/reports/charts/02_rtm_depth_vs_reference.png)

![Strategy Trade-Offs](outputs/reports/charts/03_structural_tradeoffs.png)

![Repeatability and Efficiency](outputs/reports/charts/04_repeatability_and_efficiency.png)

---

## Key Empirical Findings & Literature Alignment

1. **The "Shallow 100% Coverage" Illusion (*Santos et al., 2024*):** All 3 strategies achieved **100% coarse requirement coverage** (`8/8 REQs`), yet single-run BVA recall peaked at **41.7%**. Ten of 37 expert checkpoints—including upper enrollment year boundaries (`26******`, `27******`), exact `10:00` timeout, non-numeric/9-digit student IDs, and 9/11-digit phone boundaries—were missed in **0/9 runs**.
2. **In-Context Examples Drive Structural Completeness (*Schäfer et al., 2024*):** `Few-Shot` was the **only** strategy to populate `preconditions` in **100%** of test cases (vs. `30.6%` Zero-Shot and `0.0%` Structured ISTQB) and the **only** strategy to emit explicit `"boundary"` labels (`3/3` runs). Without JSON examples, `Structured ISTQB` tested boundary values while mislabeling them as `positive`/`negative` and omitting preconditions.
3. **Explicit Grounding Prevents Out-of-Scope Hallucinations (*Wang et al., 2024*):** `Few-Shot` (lacking an explicit out-of-scope prohibition) invented `"Proceed to payment."` steps in **15.8% (6/38)** of cases despite payment being explicitly Out of Scope. Adding strict grounding rules in `Structured ISTQB` eliminated hallucinations (**0.0%**).
4. **Spatial Logic Remains a Weakness:** Both `Few-Shot` (`3/3` runs) and `Structured ISTQB` (`6/6` `REQ-03` tests) produced logical or executability errors on the isolated empty seat rule (`REQ-03`), such as instructing the tester to select an already-Booked seat.
5. **Engineering Recommendation:** Because no single strategy dominates every metric, production LLM test generators should combine **Hybrid Prompting** (*Structured ISTQB rules + strict grounding + Few-Shot JSON examples*) with **Human-in-the-Loop QA review** focused on upper boundaries and spatial/multi-rule logic.

---

## Quick Start

### 1. Setup Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
copy .env.example .env
# Add your OPENAI_API_KEY inside .env
```

### 2. Run Pipeline & Evaluation
```bash
# Validate SRS & prompt templates without calling the API
python main.py --strategy all --runs 3 --dry-run

# Run full experiment (3 strategies x 3 runs = 9 calls)
python main.py --strategy all --runs 3 --temperature 0.3

# Compute automated metrics & generate review sheet
python -m src.evaluator

# Compute finalized audited metrics & 37-checkpoint recall
python -m src.finalize_eval

# Regenerate 300-DPI PNG charts
python -m src.visualize
```

---

## References
1. J. Wang, Y. Huang, C. Chen, Z. Liu, S. Wang, and Q. Wang, *"Software Testing With Large Language Models: Survey, Landscape, and Vision,"* IEEE Transactions on Software Engineering, vol. 50, no. 4, pp. 911–936, Apr. 2024.
2. M. Schäfer, S. Nadi, A. Eghbali, and F. Tip, *"An Empirical Evaluation of Using Large Language Models for Automated Unit Test Generation,"* IEEE Transactions on Software Engineering, vol. 50, no. 1, pp. 85–105, Jan. 2024.
3. R. Santos, I. Santos, C. Magalhães, and R. de Souza Santos, *"Are We Testing or Being Tested? Exploring the Practical Applications of Large Language Models in Software Testing,"* Proc. IEEE ICSTW, 2024, pp. 353–360.
