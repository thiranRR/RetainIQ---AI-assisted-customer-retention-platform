"""RetainIQ prototype workspace (Stage B).

Run:  PYTHONPATH=src:. streamlit run app/streamlit_app.py
Needs: data/Client.csv, data/Record.csv and a trained model (scripts/train.py).
Customers shown are the 30% held-out TEST part, which the model never trained on.
"""
import os
from datetime import datetime

from retainiq import config
import pandas as pd
import streamlit as st

from retainiq import model as M
from retainiq.explain import top_drivers
from retainiq.features import load_data, model_frame
from retainiq.rules import MessagePlan, breakeven_save_rate, campaign_cost, is_eligible
import requests

# Scenario chance that a contacted customer really leaves, per band (assignment results at 0.9% churn).
BAND_REAL_CHANCE = {M.BAND_NAMES[0]: 0.081, M.BAND_NAMES[1]: 0.040, M.BAND_NAMES[2]: 0.025}
PROFILE_COLS = ["months", "eqpdays", "hnd_price", "rev_Mean", "mou_Mean", "usage_ratio",
                "totmrc_Mean", "custcare_Mean", "uniqsubs", "old_handset_300"]
LABELS = {"months": "Months as customer", "eqpdays": "Handset age (days)", "hnd_price": "Handset price ($)",
          "rev_Mean": "Avg monthly revenue ($)", "mou_Mean": "Avg minutes of use", "usage_ratio": "Usage ratio (3m / 6m)",
          "totmrc_Mean": "Monthly charge ($)", "custcare_Mean": "Avg care calls", "uniqsubs": "Subscriptions",
          "old_handset_300": "Handset older than 300 days"}

def fmt(v):
    """Readable value; missing data is shown explicitly because the model uses it."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "missing"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}"
    return str(v)

API_URL = os.environ.get("RETAINIQ_API_URL", "http://127.0.0.1:8000")


def page_ask():
    st.header("Ask RetainIQ")
    st.caption(
        "Prototype. Numbers come from tools; policy answers come from synthetic project documents. "
        "The assistant cannot approve, issue or send anything."
    )
    question = st.text_area(
        "Question",
        max_chars=500,
        placeholder="e.g. Can the AI send a retention offer by itself?",
    )

    if st.button("Ask") and question.strip():
        with st.spinner("Working... this can take up to a minute"):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question.strip()},
                    timeout=120,
                )
            except requests.exceptions.RequestException:
                st.error("API not reachable. Check that the RetainIQ API is running.")
                st.stop()

            if response.status_code != 200:
                if response.status_code == 503:
                    st.error(
                        "The AI assistant is unavailable right now. Try again in a minute."
                    )
                    st.stop()
                try:
                    detail = response.json().get("detail", response.text)
                except ValueError:
                    detail = response.text or "Unknown API error"
                st.error(f"API error ({response.status_code}): {detail}")
                st.stop()

            try:
                result = response.json()
            except ValueError:
                st.error("The API returned an invalid response.")
                st.stop()

        st.markdown(result.get("answer", ""))

        with st.expander("Evidence: tools used"):
            tool_calls = result.get("tool_calls", [])
            if tool_calls:
                for call in tool_calls:
                    st.json({"name": call.get("name"), "args": call.get("args", {})})
            else:
                st.write("No tools were needed.")
            

st.set_page_config(page_title="RetainIQ prototype", page_icon="📉", layout="wide")
if config.DEMO:
    st.warning(
        "DEMO DATA. Customers and model are synthetic and invented. "
        "Real results are in the README. Do not read the numbers here as findings."
    )


@st.cache_resource(show_spinner="Loading model and scoring held-out customers...")
def load_everything():
    model, meta = M.load(config.MODEL_DIR)
    df = load_data(config.DATA_DIR)
    X, y = model_frame(df)
    _, idx_te = M.split_indices(y)
    Xte = X.loc[idx_te]
    scores = model.predict_proba(Xte)[:, 1]
    q = pd.DataFrame({"Customer_ID": df.loc[idx_te, "Customer_ID"].values, "risk_score": scores}, index=idx_te)
    q["band"] = [M.risk_band(s, meta["band_thresholds"]) for s in scores]
    q = pd.concat([q, Xte[[c for c in PROFILE_COLS if c in Xte.columns]]], axis=1)
    return model, meta, X, q.sort_values("risk_score", ascending=False)


try:
    model, meta, X_all, queue = load_everything()
except FileNotFoundError as e:
    data_hint = "demo_data" if config.DEMO else "data"
    model_hint = "demo_models" if config.DEMO else "models"
    st.error(
        f"Missing file: {e}. Ensure `{data_hint}/` has Client.csv and Record.csv "
        f"and `{model_hint}/` has a trained model."
    )
    st.stop()

st.session_state.setdefault("log", [])

with st.sidebar:
    st.title("RetainIQ")
    st.caption("Predict. Understand. Retain.")
    st.metric("Model test AUC (synthetic demo)" if config.DEMO else "Model test AUC", f"{meta['test_auc']:.3f}")
    st.caption(f"LightGBM, CV AUC {meta['cv_auc_mean']:.3f} ± {meta['cv_auc_std']:.3f}. "
               "Built without ethnic, area and social-group columns.")
    page = st.radio(
    "Page",
    ["Risk queue", "Customer", "Action log", "Ask RetainIQ", "About and limits"],)
    st.info(
        "Prototype on invented synthetic data. Not a production system."
        if config.DEMO else "Prototype on an anonymous course dataset. Not a production system."
    )

# ---------------------------------------------------------------- Risk queue
if page == "Risk queue":
    st.header("Risk queue")
    st.caption("Held-out test customers ranked by model risk score. Scores are rankings, not real-world probabilities.")
    bands = [M.BAND_NAMES[0], M.BAND_NAMES[1], M.BAND_NAMES[2], "Below top 5%"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers in queue", f"{len(queue):,}")
    c2.metric("In a priority band", f"{int((queue['band'] != 'Below top 5%').sum()):,}")
    c3.metric("Sample churn rate", "49.6%")
    c3.caption("Balanced sample, not a real churn rate")
    pick = st.multiselect("Risk band", bands, default=bands[:3])
    n = st.slider("Rows to show", 10, 200, 50, 10)
    view = queue[queue["band"].isin(pick)].head(n)
    view = view.astype(object).where(view.notna(), "missing")
    show = view.rename(columns=LABELS).rename(columns={"risk_score": "Risk score", "band": "Band", "Customer_ID": "Customer ID"})
    st.dataframe(show, width='stretch', hide_index=True,
                 column_config={"Risk score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=1, format="%.3f")})
    st.caption("Bands are cut so that the top 0.25%, 1% and 5% of customers in a real population at 0.9% monthly churn "
               "are flagged. In this 50%-churner sample far more customers fall into the bands than in real life.")

# ------------------------------------------------------------------ Customer
elif page == "Customer":
    st.header("Customer")
    ids = queue["Customer_ID"].head(200).tolist()
    left, right = st.columns([1, 2])
    with left:
        cid = st.selectbox("Customer ID (top 200 by risk)", ids)
        manual = st.number_input("...or type another ID from the queue", value=0, step=1)
        if manual and manual in set(queue["Customer_ID"]):
            cid = int(manual)
    row = queue[queue["Customer_ID"] == cid].iloc[0]
    idx = queue.index[queue["Customer_ID"] == cid][0]
    band = row["band"]
    with left:
        st.metric("Risk score", f"{row['risk_score']:.3f}")
        st.metric("Band", band)
        st.subheader("Profile")
        prof = pd.DataFrame({"Value": [fmt(row.get(c)) for c in PROFILE_COLS]},
                            index=[LABELS[c] for c in PROFILE_COLS])
        st.table(prof)
    with right:
        st.subheader("Why this customer is flagged")
        drv = pd.DataFrame(top_drivers(model, X_all.loc[[idx]], k=8))
        drv["effect"] = drv["shap"]
        chart = drv.set_index("column")[["effect"]]
        st.bar_chart(chart, horizontal=True)
        if any(row.get(c) is None or pd.isna(row.get(c)) for c in ("change_mou", "rev_Mean")):
            if config.DEMO:
                st.warning(
                    "This customer has missing usage or revenue fields. Missingness was designed to increase "
                    "risk in this synthetic model; this is invented behavior, not a real-world finding."
                )
            else:
                st.warning("This customer has missing usage or revenue fields. In this dataset missing values themselves "
                           "predict churn (see About and limits), so check whether the data is really missing.")
        st.caption("Positive = pushes risk up, negative = pushes it down (SHAP). This describes the model, not causes.")
        drv["value"] = drv["value"].map(fmt)
        st.dataframe(drv[["column", "value", "direction"]], hide_index=True, width='stretch')

        st.subheader("Is a retention action worth it?")
        plan = MessagePlan()
        if band in BAND_REAL_CHANCE:
            months = st.select_slider("Months a saved customer stays (assumed)", [3, 6, 12], value=6)
            rev = float(row.get("rev_Mean") or 0)
            chance = BAND_REAL_CHANCE[band]
            be = breakeven_save_rate(chance, max(rev, 1.0), months, plan)
            st.write(f"Message + $10 credit costs about **${plan.cost_per_contact:.2f}** per customer. "
                     f"For this customer's band the scenario chance of really leaving is **{chance:.1%}**.")
            if be <= 1:
                st.success(f"Break-even: the message must keep about **{be:.0%}** of would-be leavers "
                           f"(assumes 60% margin, revenue ${rev:.0f}/month, {months} months). The save rate is unknown until a pilot.")
            else:
                st.warning(f"Break-even needs more than 100% of would-be leavers kept ({be:.0%}): not worth it at these assumptions.")
        else:
            st.info("Below the top 5%: no priority action in this plan.")
        c1, c2 = st.columns(2)
        consent = c1.checkbox("Customer has contact consent", value=True)
        recent = c2.checkbox("Contacted in the last 30 days", value=False)
        budget = st.number_input("Budget left this month ($)", value=5000.0, step=100.0)
        ok, why = is_eligible({}, budget, plan, contact_consent=consent, contacted_recently=recent)
        (st.success if ok else st.error)(f"Eligibility rules: {why}")
        note = st.text_input("Employee note (optional)")
        b1, b2, _ = st.columns([1, 1, 3])
        for label, btn in (("Approve message", b1), ("Reject", b2)):
            if btn.button(label, disabled=(label.startswith("Approve") and not ok), key=label):
                st.session_state["log"].append({"time": datetime.now().strftime("%H:%M:%S"), "customer": int(cid),
                                                "decision": label, "band": band, "note": note})
                st.toast("Recorded in the action log (prototype: nothing is sent).")

# ----------------------------------------------------------------- Action log
elif page == "Action log":
    st.header("Action log")
    st.caption("Prototype: decisions are kept only for this browser session. No messages or credits are sent.")
    if st.session_state["log"]:
        log = pd.DataFrame(st.session_state["log"])
        st.dataframe(log, hide_index=True, width='stretch')
        st.write(f"Estimated cost if all approved messages were sent: "
                 f"**${campaign_cost(int((log['decision'] == 'Approve message').sum())):,.2f}**")
    else:
        st.write("No decisions yet. Open a customer and approve or reject.")

# ---------------------------------------------------------------------- About
elif page == "Ask RetainIQ":
    page_ask()

else:
    st.header("About and limits")
    if config.DEMO:
        st.markdown("""
**Synthetic demo mode:** the customers, features, churn labels, and model are invented for demonstration.
The generated relationships are not empirical findings and must not be used to make real customer decisions.

This page intentionally omits the course-data findings. See the README for results from the separate
assignment dataset and for the limitations of those results.
""")
    else:
        st.markdown("""
**What this is:** a prototype workspace on top of the assignment's churn model. The model ranks, the rules check
eligibility and cost, and a person decides.

**What it does not prove**
- AUC 0.694 is a modest ranking signal, not calibrated churn probabilities.
- Save rates, margin (60%) and months protected are assumptions. Only a randomized pilot with a no-offer
  control group can show an offer works.
- Customers come from an anonymous, 50%-churner course dataset; risk bands are a 0.9%-churn scenario.
- **Missing data is a strong signal in this dataset.** Customers with a missing `change_mou` churn 76% of the time
  (49% otherwise); a missing `rev_Mean` means 69%. They are under 1% of customers but dominate the top of the queue.
  This may be a data artefact (for example, accounts closing stop generating records). Confirm with the data owner
  that these columns would be available, and populated the same way, at prediction time.
- The assistant (RAG + agent) comes in Stage C.
""")

