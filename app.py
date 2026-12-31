
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Personality Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("customer_segmentation_model.joblib")

artifacts = load_model()

kmeans = artifacts["kmeans"]
scaler = artifacts["scaler"]
feature_columns = artifacts["feature_columns"]

# Customer segment names
segment_names = {
    0: "Budget-Conscious Customers",
    1: "Moderate-Value Customers",
    2: "High-Value Customers",
    3: "Premium Loyal Customers"
}

# Main heading
st.title("📊 Customer Personality Prediction")
st.write(
    "An AI-powered customer segmentation dashboard "
    "using K-Means clustering."
)

st.divider()

# Cluster overview
st.subheader("Customer Segment Overview")

profile = pd.DataFrame({
    "Customer Segment": [
        "Budget-Conscious",
        "Moderate-Value",
        "High-Value",
        "Premium Loyal"
    ],
    "Average Income": [
        20306.26, 39186.07, 50439.25, 72849.96
    ],
    "Average Spending": [
        81.80, 201.10, 536.80, 1243.15
    ],
    "Average Transactions": [
        5.22, 7.97, 12.49, 19.60
    ],
    "Campaign Acceptance": [
        0.15, 0.21, 0.36, 0.84
    ]
})

st.dataframe(profile, use_container_width=True)

st.subheader("Average Customer Spending")
st.bar_chart(
    profile.set_index("Customer Segment")["Average Spending"]
)

st.divider()

# Customer prediction form
st.header("🔍 Predict Customer Personality")

st.write("Enter customer information to identify the customer segment.")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Annual Income",
            min_value=0.0,
            value=50000.0
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35
        )

        children = st.number_input(
            "Total Children",
            min_value=0,
            max_value=10,
            value=1
        )

        recency = st.number_input(
            "Days Since Last Purchase",
            min_value=0,
            value=30
        )

        transactions = st.number_input(
            "Total Transactions",
            min_value=0,
            value=12
        )

        spending = st.number_input(
            "Total Spending",
            min_value=0,
            value=500
        )

    with col2:
        campaign = st.number_input(
            "Campaign Acceptance (0-6)",
            min_value=0,
            max_value=6,
            value=1
        )

        conversion = st.number_input(
            "Conversion Rate",
            min_value=0.0,
            value=1.0
        )

        membership = st.number_input(
            "Membership Days",
            min_value=0,
            value=500
        )

        visits = st.number_input(
            "Monthly Website Visits",
            min_value=0,
            value=5
        )

        education = st.selectbox(
            "Education",
            ["2n Cycle", "Basic", "Graduation", "Master", "PhD"]
        )

        marital = st.selectbox(
            "Marital Status",
            ["Alone", "Divorced", "Married",
             "Single", "Together", "Widow"]
        )

    submitted = st.form_submit_button(
        "Predict Customer Segment",
        use_container_width=True
    )

if submitted:

    customer = pd.DataFrame([{
        "Income": income,
        "Age": age,
        "Total_Children": children,
        "Recency": recency,
        "Total_Transactions": transactions,
        "Total_Spending": spending,
        "Campaign_Acceptance": campaign,
        "Conversion_Rate": conversion,
        "Membership_Days": membership,
        "NumWebVisitsMonth": visits,
        "Education": education,
        "Marital_Status": marital
    }])

    # One-hot encoding matching training
    encoded = pd.get_dummies(
        customer,
        columns=["Education", "Marital_Status"],
        drop_first=True,
        dtype=int
    )

    encoded = encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale using the original training scaler
    scaled = scaler.transform(encoded)

    # Predict customer cluster
    prediction = int(kmeans.predict(scaled)[0])

    st.success("Customer prediction completed!")

    st.subheader("Predicted Customer Personality")

    st.metric("Customer Cluster", prediction)

    st.markdown(
        f"### {segment_names[prediction]}"
    )

    if prediction == 0:
        st.info("Recommended strategy: Affordable offers and discounts.")
    elif prediction == 1:
        st.info("Recommended strategy: Loyalty rewards and product bundles.")
    elif prediction == 2:
        st.info("Recommended strategy: Premium offers and complementary products.")
    else:
        st.info("Recommended strategy: VIP benefits and exclusive experiences.")

st.divider()

st.caption(
    "Developed using Python, Streamlit and K-Means Clustering."
)
