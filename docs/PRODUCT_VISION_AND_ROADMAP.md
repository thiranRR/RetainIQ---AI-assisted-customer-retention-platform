# RetainIQ: Product Vision and Roadmap (revised)

**Positioning:** AI-assisted telecom customer-retention workspace. **Tagline:** Predict. Understand. Retain.
**Users:** retention executives, relationship managers, team leaders, marketing managers.

## 1. Business problem
Telecom carriers lose customers they could have kept because they cannot (1) rank who is likely to leave,
(2) understand why, (3) find the right policy or offer quickly, or (4) tell whether a retention spend pays
for itself. The assignment dataset supports (1) and (2) and an honest test of (4). It cannot prove that an
offer prevents churn.

## 2. Principles
- The model ranks; deterministic rules enforce eligibility, budget and approval; the LLM explains and
  drafts for human review. The LLM must not invent scores, eligibility or financial approvals.
- Predictive performance is not intervention effectiveness. Impact is claimed only after a randomized pilot.
- Sensitive and proxy columns are excluded from targeting (ethnic, area, social group are already excluded).

## 3. Verified baseline (from the submitted assignment)
- 100,000 customers, 49.6% churners. Churn = leaving 31-60 days after the observation date.
- LightGBM, test AUC **0.694**, CV 0.694 ± 0.003 (logistic 0.652, XGBoost 0.693), built without sensitive columns.
- Scenario economics at 0.9% monthly churn: message + $10 credit to the riskiest 5%
  (5,110 per 100,000): net -$4,910 / -$3,544 / +$709 (low/base/high). Blanket handset offer: about -$181,000.
- Recommended next step in the assignment: randomized pilot with a no-offer control group.

## 4. Scoped MVP (portfolio scope, about 4 to 6 weeks)
| Stage | Deliverable | Skills |
|---|---|---|
| A | Model service: LightGBM + SHAP + learning curves + calibration; rules module; FastAPI | ML fundamentals, pandas/NumPy/scikit-learn |
| B | Streamlit workspace: risk queue, customer page with top drivers | End-to-end delivery |
| C | RAG assistant over ~10 documents with citations; 20-question evaluation; tool-calling agent | LLMs, RAG, agents |
| D | Docker + one cloud deployment | Cloud (AWS or Azure) |
| E | (Optional) PyTorch MLP vs LightGBM on the same folds | Deep learning |

Out of scope for the prototype: authentication, multi-tenant, drift monitoring, real CRM integration,
uplift modelling (no treatment data exists; if shown, use clearly labelled simulated data).

## 5. Company-product roadmap (later, only if the prototype succeeds)
1. **Release 1, Predictive workspace:** auth and roles, work queue, customer profile, prediction API, SHAP.
2. **Release 2, Knowledge assistant:** document ingestion and versioning, hybrid retrieval, cited answers, drafts.
3. **Release 3, Campaign operations:** offer catalogue, eligibility rules, budgets, approvals,
   treatment/control assignment, outcome logging.
4. **Release 4, Decision support:** next-best-offer and uplift modelling once randomized campaign data exists.
5. **Release 5, Production readiness:** drift and quality monitoring, model registry, audit logs, cloud
   operations, security review.

## 6. Data needed for a real product
Current CRM and billing history with timestamps; offer catalogue and eligibility rules; consent and contact
preferences; interaction history; campaign assignment, delivery, acceptance and redemption logs; churn
outcomes; representative current population data. Confirm every feature is available at prediction time.

## 7. KPIs (keep separate)
- **ML:** AUC, PR-AUC, lift and capture in top bands, calibration, segment performance.
- **Product:** time per case, recommendations accepted/edited/rejected, retrieval hit rate, citation quality.
- **Business (pilot only):** incremental retention vs control, cost per incremental save, contribution after costs,
  complaints and opt-outs.

## 8. Pilot design (from the assignment)
Randomize eligible risk-band customers to message+credit, call+credit, handset offer, or no offer.
Rough size about 48,000 per arm for one comparison, about 64,000 with a three-comparison correction;
an initial estimate to finalize with statisticians using baseline rate, minimum detectable effect, power and
significance.

## 9. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Training data not representative | Validate on current data before any deployment |
| Features unavailable at prediction time | Confirm timestamps and availability with the data owner |
| Sensitive/proxy attributes | Exclusion, ablation, fairness review, compliance review of remaining household columns |
| LLM unsupported claims | Tool-only numbers, citations, evaluation set, human review |
| Outdated policies retrieved | Owners, versions, effective dates, expiry |
| Over-reliance on AI | Human approval; show evidence and uncertainty |
| Offers do not create incremental retention | Randomized control group |
| Incentive cost exceeds value | Budget rules; contribution after all costs |
| Data exposure | Least privilege, encryption, minimization, no PII in general vector stores |

## 10. Future module ideas (not commitments)
A dedicated retention copilot, next-best-offer optimization, behaviour/anomaly analysis on longitudinal data,
natural-language BI over governed data.
