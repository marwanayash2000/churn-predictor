"""Churn prediction web app (Streamlit).  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st
from model import train, predict, advice

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")


@st.cache_resource            # train once, reuse on every click
def get_bundle():
    return train()


bundle = get_bundle()
meta = bundle["meta"]
KEY_FIELDS = ["Days_Since_Last_Order", "Customer_Rating", "Membership",
              "Campaign_Response", "Cart_Abandonment_Rate", "Return_Orders"]


def make_input(col, key_prefix):
    info = meta[col]
    label = col.replace("_", " ")
    key = f"{key_prefix}_{col}"
    if info["type"] == "choice":
        options = info["options"]
        return st.selectbox(label, options, index=options.index(info["default"]), key=key)
    if info["type"] == "int":
        return st.number_input(label, info["min"], info["max"], info["default"], step=1, key=key)
    return st.number_input(label, info["min"], info["max"], info["default"], key=key)


st.title("📉 Customer Churn Predictor")
st.write("Enter a customer's details to see whether the model expects them to leave.")

tab1, tab2 = st.tabs(["Predict", "Model information"])

with tab1:
    with st.form("customer_form"):
        inputs = {}
        c1, c2 = st.columns(2)
        for i, col in enumerate(KEY_FIELDS):
            with (c1 if i % 2 == 0 else c2):
                inputs[col] = make_input(col, "k")
        with st.expander("More details (optional, defaults = typical customer)"):
            for col in meta:
                if col not in KEY_FIELDS:
                    inputs[col] = make_input(col, "o")
        submitted = st.form_submit_button("Predict")

    if submitted:
        label, prob = predict(bundle, inputs)
        if label == 1:
            st.error(f"⚠️ Likely to LEAVE  (model score: {prob:.0%})")
        else:
            st.success(f"✅ Likely to STAY  (model score: {prob:.0%} chance of leaving)")
        st.subheader("Suggested actions")
        for tip in advice(inputs):
            st.write("• " + tip)

with tab2:
    st.write("Model: **Random Forest (400 trees)** trained on 80% of the data.")
    st.write(f"A customer is flagged as leaving when their score is at least "
             f"**{bundle['threshold']:.0%}**.")
    st.write(f"Overall churn rate in the data: **{bundle['churn_rate']:.1%}**")
    st.subheader("Test-set performance")
    st.table(pd.DataFrame(bundle["metrics"], index=["Random Forest"]).round(3))
    st.subheader("Most important features")
    st.bar_chart(bundle["importance"].head(8))
    m = bundle["metrics"]
    st.caption(f"The cut-off is tuned for accuracy. Flagged customers leave {m['Precision']:.0%} "
               f"of the time (vs {bundle['churn_rate']:.0%} on average), but only "
               f"{m['Recall']:.0%} of leavers get flagged. Predicting 'stay' for everyone "
               f"would score about {1 - bundle['churn_rate']:.0%} accuracy.")
