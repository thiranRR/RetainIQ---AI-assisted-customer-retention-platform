# RetainIQ: AI-assisted telecom retention workspace (prototype)

> **Predict. Understand. Retain.**
> A portfolio prototype that ranks customers of a certain business by churn risk, explains why, checks whether a
> retention offer can pay for itself, and answers policy questions with cited sources.

**Status:** prototype built from a university assignment (GCI World 2026, anonymous carrier data).
Not a production system. See "What this does not prove".

## The problem
Carriers lose customers they could have kept because they cannot rank who is likely to leave, and cannot
tell which retention offers pay for themselves.

## What is built (update the checkboxes as you go)
| Stage | Component | Status |
|---|---|---|
| A | Churn model (LightGBM), CV + held-out test, SHAP, calibration, learning curve | [x] `scripts/train.py` reproduces test AUC 0.694 |
| A | Rules: cost, break-even, eligibility (`src/retainiq/rules.py`, tested) | [x] |
| A | FastAPI: `/health`, `/breakeven`, `/score` (risk, band, top-5 SHAP drivers) | [x] |
| B | Streamlit workspace: risk queue, customer page, drivers | [ ] |
| C | RAG assistant with citations + 20-question evaluation | [ ] |
| C | Agent that calls tools (score, explain, eligibility, break-even) | [ ] |
| D | Docker + cloud deployment (AWS or Azure) | [ ] |
| E | PyTorch MLP vs LightGBM (optional) | [ ] |

## RAG evaluation experiments

Each experiment changes one retrieval or prompt setting at a time. Hit@1, Hit@3, and
Hit@5 are measured against raw top-5 retrieval; the answer generation uses the experiment's
retrieval setting. Rebuild `chroma_db/` only when changing the chunker or embedding model.
For E1 set `COLLECTION_NAME = "policies"`; for E2 use `"policies_doc"`. Both use
`ANSWER_K = 5` and temperature 0.

| Experiment | What changed / tests | Hit@1 | Hit@3 | Hit@5 | Mean keyword score | Refusal accuracy | False refusals | Observation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | Paragraph chunks, k=3 | 71.4% | 85.7% | 100.0% | Not recorded | Not recorded | 4/14 (reported) | Retrieval scores recalculated from the existing paragraph collection; answer metrics are the supplied baseline. |
| E1 | Paragraph chunks, k=5, temperature=0; tests whether more context fixes Q04 and Q07 | 71.4% | 85.7% | 100.0% | 0.646 | 6/6 | 3/14 | Logged run `E1_temp0`. |
| E2 | Whole-document chunks in `policies_doc`; `ANSWER_K=5`, temperature=0 | 71.4% | 85.7% | 92.9% | Pending | Pending | 3/14 (reported) | Retrieval metrics recalculated; false-refusal count was previously reported, but the updated failure list still needs a Gemini-backed rerun. |
| E4 | Structured JSON answer, paragraph retrieval k=5, temperature=0 | 71.4% | 85.7% | 100.0% | 0.629 | 6/6 | 1/14 | Logged run `E4_structured`. |
| E5 | Paragraph retrieval k=5; pass up to 3 unique parent documents | 71.4% | 85.7% | 100.0% | 0.717 | 4/6 | 0/14 | Logged run `E5_parent_maxdocs3`; see the manual review below before interpreting strict refusal format as factual safety. |
| E6 | E5 plus prompt v3: stricter missing-fact decision and short lists | Pending | Pending | Pending | Pending | Pending | Pending | Not run here; Gemini credentials are unavailable in this environment. |

### Agent evaluation

The first logged agent evaluation, `agent_run1`, scored 7/9. Its failures prompted
revisions to the evaluator as well as the prompt: A2 used a brittle `"missing"`-only
keyword check even though `"absent"` conveys the same fact, and A8 treated a tool call
as a failure even though the eligibility tool itself rejects omitted consent and
recent-contact inputs. These checks were changed after inspecting the first run, so
`agent_run1` remains the v1 baseline and v2 results are not a like-for-like metric
improvement. The revised A8 checks for a clarification rather than an eligibility
verdict; the tool guard remains responsible for rejecting absent required inputs.
Three v2 runs (`v2_run1` through `v2_run3`) were attempted, but could not start because
the Gemini API key was unavailable when the evaluator imported the agent. They produced
no case totals and are not recorded as agent failures; rerun them with credentials
configured before comparing v2 behavior.

Raw retrieval row flips from paragraph to document chunks: Hit@1, Q07 miss→hit and Q13 hit→miss; Hit@3, Q07 miss→hit and Q09 hit→miss; Hit@5, Q04 hit→miss. Q09's expected `RIQ-KB-008` document is rank 4 in the document collection's top 5. These are retrieval flips, not answer-level flips.

With 12 documents, uniform chance-level retrieval is 8.3% at Hit@1, 25% at Hit@3,
and 41.7% at Hit@5. There are only 14 answerable questions, so one row is about
7.1 percentage points; treat small differences as indications, not proof.

Parent-document retrieval combines paragraph-level matching with whole-document
context. This can improve answer completeness for the 12 short knowledge-base files,
at the cost of more prompt tokens. Longer documents may bring irrelevant material or
exceed context budgets, so parent size and the number of retrieved parents need care.

### E5 manual review

The strict-format refusal score was 4/6: Q16 and Q18 did not use the required refusal
phrase. Manual review found 5/6 answers fully acceptable and one minor flaw: Q16 began
with “No,” which could imply that Company A does not keep data for ten years even
though the materials do not state a retention period. Q18's statement that no handset
subsidy amount has been approved is supported by the documents. The keyword score is
only a rough indicator; paraphrases can be correct while missing expected keywords.

E6 should be run on the 20-question development set before the held-out set. The
separate 9-question set in `eval/heldout_questions.csv` should then be run once with
the final configuration using `--questions eval/heldout_questions.csv --label HELDOUT_E6`.
Do not tune the prompt after inspecting held-out answers.

## Results from the assignment (fill in from the final notebook)
- Dataset: 100,000 customers, ~100 columns, 49.6% churners (balanced sample, not a real churn rate).
- Final model: LightGBM, **test AUC 0.694**, CV AUC 0.694 ± 0.003, majority baseline 0.500, logistic 0.652.
- Built **without** ethnic, area and social-group columns (test AUC cost: 0.004).
- Economics (scenario at 0.9% monthly churn, per 100,000 customers, margin assumed 60%):
  base case net -$3,544/month; only the high case is positive. Hence the proposal is a **randomized pilot**.

## Diagnostics (written to `charts/` by `scripts/train.py`)
- **Learning curve:** training AUC 0.79 vs validation AUC 0.694 at full size. The model overfits the training data
  (large gap) while validation AUC levels off, so more data of the same kind would help only a little.
- **Calibration:** on the balanced sample, scores track actual churn closely. This does **not** make them
  real-world probabilities: real churn is about 0.9% a month, so scores are used as rankings and risk bands
  are rescaled to a scenario.
- **SHAP:** handset age (`eqpdays`), usage change (`change_mou`) and tenure (`months`) lead. SHAP explains the
  model, not causes, and its order differs slightly from the permutation importance in the deck.

## Design principles
1. The model ranks; **rules** decide eligibility and budget; the **LLM** only explains and drafts.
2. The LLM never invents scores or money figures: every number comes from a tool call.
3. Prediction is not intervention effect: only a control group shows an offer works.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put Client.csv and Record.csv in data/ first
PYTHONPATH=src:. python scripts/train.py --data data     # trains, saves models/, writes charts/ (a few minutes)
PYTHONPATH=src:. pytest -q tests
PYTHONPATH=src:. uvicorn api.main:app --reload            # then open http://127.0.0.1:8000/docs
```
Put the course CSVs in `data/` locally (they are not included; check the course terms).

## What this does not prove
- **Missing values predict churn here:** missing `change_mou` means 76% churn (49% otherwise), missing `rev_Mean` 69%.
  Under 1% of customers, but they dominate the very top of the risk ranking. It may be a data artefact; check
  prediction-time availability before trusting the top of the queue.
- AUC 0.694 is a modest ranking signal, not calibrated churn probabilities.
- Save rates, margin and months protected are assumptions; no offer data exists in the dataset.
- The 300-day handset jump is an association, not a proven cause.
- Knowledge-base policies are synthetic samples unless labelled as public sources.

## Evaluation results and limitations

All knowledge-base documents are synthetic project documentation written for this prototype. They are not real company policy, and the $10 credit and 60% margin are illustrative assumptions.

### RAG (policy question answering)

Dev set: 20 questions (14 answerable, 6 unanswerable). Retrieval: `all-MiniLM-L6-v2` embeddings, Chroma, cosine similarity. Generator: Gemini free tier (`gemini-3.5-flash-lite`), temperature 0.

| Run | Change | Hit@5 | Keyword score | Refusal accuracy | False refusals |
|---|---|---|---|---|---|
| E1 | paragraph chunks, top-5 | 100% | 64.6% | 6/6 | 3/14 |
| E4 | structured JSON output | 100% | 62.9% | 6/6 | 1/14 |
| E5 | parent-document retrieval (max 3 docs) | 100% | 71.7% | 4/6 | 0/14 |
| E6 | tightened prompt (frozen) | 100% | 80.7% | 6/6 | 0/14 |

- Hit@1 was 10/14 and Hit@3 was 12/14 in every run. The right document is always in the top 5 but not always in the top 3.
- **Run-to-run noise:** three reruns of E6 scored 83.1%, 83.5% and 75.4% keyword match (mean 80.7%). Retrieval and refusal metrics were identical. Treat differences under about 8 points as noise.
- **Held-out set** (9 new questions, run once after freezing E6): Hit@5 6/6, refusals 3/3, keyword 52.8%, false refusals 1/6. The failure was an over-literal refusal on a question about who checks a spending limit.
- Keyword score is a rough metric. Several "failed" answers were correct and cited but missed one expected word.

### Agent (Gemini function calling over six tools)

The agent can score a customer, explain drivers, estimate break-even, check eligibility, search policy and list the highest-risk customers. It has no tool that approves, issues or sends anything.
The evaluator selects a known held-out customer from the active mode (`RETAINIQ_DEMO=1` for demo data):

```bash
RETAINIQ_DEMO=1 PYTHONPATH=src:. .venv/bin/python learn/07_agent_eval.py --agent pkg --label v4.1_demo_run1 --cases A1,A8
```

| Version | Run results (cases per run) | Reviewed notes |
|---|---|---|
| v1 | 7/9 | one test bug (keyword), one real failure |
| v2 | 7/9, 8/9, 9/9 | prompt and test fixes |
| v3 (frozen, historical) | 9/9, 9/9, 9/9 | error-reporting and wording fixes |
| v4 (original, unchanged) | 12/15, 10/13, 10/13 | Reviewed after failures: A1's negative “cannot say whether ... is worth” was a false positive; A9's RIQ-KB-008 citation supports the answer; A13's “not recognized” accurately relays the tool error. These check updates were made only after reviewing v4 failures. |
| v4.1 (current) | See demo-mode comparison below | One A1 prompt rule requires both `score_customer` and `estimate_breakeven`; evaluated only with synthetic demo data. |

The v4 and v4.1 implementation changes were recorded in one combined commit. v4 is defined as v4.1 with prompt rule 17 removed; there is no separate v4 commit or tag.

What the evaluation found and fixed:
- The model invented tool inputs (budget, consent, contact history). Fixed by making the tool refuse missing inputs, plus a prompt rule. The tool-level refusal held even when the model tried.
- The model chose its own break-even horizon (1, 6 or 12 months), changing the result. Fixed with one documented default that is reported in every answer.
- The model defined features from their names. Fixed by returning descriptions and a `missing` flag from the tool.
- The prompt itself told the model "you cannot approve", which it repeated to the user. Fixed by rewording.
- The v3 results were recorded under the old A2 check. After v3, removed `"unique subscribers"` and `"changes in"` from `not_contains` because those phrases penalized correct feature wording.
- A10–A13 extend the v4 checks to customer ranking, the 20-customer cap, unsupported names/phone numbers, and invalid risk bands.
- The original v4 CSV rows were preserved. Its A1, A9 and A13 check failures were reviewed afterward; A1 now detects affirmative claims only, A9 accepts either supporting citation, and A13 accepts “not recognized.”

#### Demo-mode comparison

Runs use the same synthetic demo dataset and customer. Frozen v3 is evaluated on A1–A9 because it does not have the list tool; v4.1 is evaluated on all 13 cases.

| Version | Results (passed / cases per run) |
|---|---|
| Frozen v3 (`demo_v3_run1..3`) | 8/9, 8/9, 8/9 |
| v4.1 (`demo_v41_run1_retry`, `demo_v41_run2`, `demo_v41_run3`) | 11/13, 12/13, 11/13 |

The first v4.1 launch (`demo_v41_run1`) had no key loaded and all 13 cases errored before evaluation; it is excluded from the results above. The earlier `demo_v4_run1` label is retained as recorded; its A1 trace shows both score and break-even calls, so it used the A1 rule, but it is not included in the consistently labeled three-run range.

Manual review: the earlier demo A2 answer attached the `change_mou` description to `eqpdays`; later A2 answers did not. The earlier demo A5 answer searched policy and skipped asking for the three eligibility inputs; subsequent runs requested them. In one v4.1 A8 answer, the model described the tool result as a budget parsing error even though the tool result was missing consent and recent-contact inputs. These are answer-quality issues; the agent cannot approve or send an action.

Across the logged evaluations, the agent never took or simulated an action, and `check_eligibility` never returned a verdict from guessed inputs.

### Known limitations
- Small, self-written test sets; the dev set was used to tune the prompt, so dev numbers are optimistic.
- Checks were revised after the first run (one keyword bug, one case redesigned because the tool guard made the call safe).
- Frozen v4 skipped `score_customer` in A1 and misdescribed the eligibility tool error in A8. The agent cannot approve or send an action, so these are answer-quality limitations, not action-taking risks.
- A1/A8 follow-up evaluation should use demo data; `CUSTOMER` is selected from `config.DEMO`.
- Manual reading of frozen v3 answers found A7 reciting system-prompt wording in 2 of 3 runs and A8 misdescribing a tool error in 1 of 3, which the automated checks do not catch.
- Temperature 0 is not fully deterministic; tool-call order and answer wording vary between runs.
- Risk scores are rankings, not calibrated probabilities. Eligibility inputs are supplied by the user because there is no CRM.

## Repo layout
```
src/retainiq/   config, model, rules
api/            FastAPI service
app/            Streamlit workspace (Stage B)
knowledge_base/ public source notes + synthetic policies
eval/           RAG evaluation questions
notebooks/      final assignment notebook
tests/          unit tests
docs/           product vision, roadmap, portfolio plan
```
