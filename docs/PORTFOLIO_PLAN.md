# Portfolio plan: closing the CV gaps

| CV gap | Where RetainIQ closes it | Proof to show |
|---|---|---|
| ML fundamentals | Stage A: split discipline, CV, baseline, learning curves, calibration, overfitting check | Metrics table + learning-curve plot in README |
| pandas/NumPy/scikit-learn | Stage A: fold-safe pipeline, feature engineering | Clean `src/` code + unit tests |
| LLMs, RAG, agents | Stage C: cited RAG answers, 20-question eval, tool-calling agent | Retrieval hit rate and faithfulness numbers |
| Cloud | Stage D: Docker image on AWS or Azure | Live URL or screenshots + short deploy notes |
| Deep learning | Stage E (optional): PyTorch MLP vs LightGBM | Honest comparison table and 1 paragraph on why |

## Weekly plan
1. **Week 1, Stage A:** port notebook to `src/`, add learning curves, calibration, SHAP; save the model; finish `/score`.
2. **Week 2, Stage B:** Streamlit risk queue and customer page with top-5 drivers.
3. **Week 3, Stage C1:** knowledge base (about 10 docs), embeddings + Chroma/FAISS, cited answers.
4. **Week 4, Stage C2:** evaluation script on `eval/rag_questions.csv` (grow to 20); agent with 4 tools.
5. **Week 5, Stage D:** Docker, deploy, billing alert FIRST, short deploy notes.
6. **Week 6:** README polish, architecture diagram, LinkedIn post. Stage E only if time remains.

## Rules of the road
- Every number the assistant states must come from a tool call or a cited document.
- Do not publish the course CSVs without checking the terms.
- Label synthetic content as synthetic. Say "prototype", not "platform in production".
- Report results as measured; do not invent metrics for the CV. Fill the template only with real numbers.

## CV bullet templates (fill with YOUR measured numbers)
- Built a telecom churn model on 100k customers (LightGBM, test AUC 0.694 vs 0.500 baseline) with fold-safe
  cross-validation; excluded sensitive columns at a cost of 0.004 AUC.
- Designed a randomized-pilot plan after showing the retention economics were break-even sensitive.
- Built a RAG assistant with source citations, evaluated on [N] questions ([X]% retrieval hit rate).
- Packaged the model as a FastAPI service in Docker and deployed it on [AWS/Azure service].

## Interview talking points
- Why AUC 0.694 is modest but still useful for ranking the riskiest 5%.
- Why the balanced sample needs rescaling and why scores are not probabilities.
- Prediction vs causal effect: why you recommended a control group.
- Why the LLM gets numbers only through tools.
