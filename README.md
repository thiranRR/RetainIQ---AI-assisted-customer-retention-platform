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
