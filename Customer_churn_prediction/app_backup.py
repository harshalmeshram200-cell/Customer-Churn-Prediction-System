import streamlit as st
import pandas as pd
import joblib

# 1. Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# 2. Load Tuned Model
@st.cache_resource
def load_model():

    saved_data = joblib.load("churn_model_tuned.joblib")

    model = saved_data["model"]
    threshold = saved_data["threshold"]

    return model, threshold


model, threshold = load_model()

# 3. Application Title
st.title("📊 Customer Churn Prediction")

st.write(
    "Enter customer details to estimate "
    "the likelihood of customer churn."
)

st.info(f"Model Decision Threshold: {threshold:.2f}")

# 4. Customer Information Form
with st.form("customer_form"):

    st.subheader("Customer Information")

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen", [0, 1]
    )

    partner = st.selectbox(
        "Has Partner?", ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Has Dependents?", ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure (months)", 0, 72, 12
    )

    phone = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=1000.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=100000.0,
        value=float(tenure * monthly)
    )

    submitted = st.form_submit_button(
        "Predict Churn"
    )

# 5. Prediction
if submitted:

    customer = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total

    }])

    # 6. Calculate Churn Probability
    probability = model.predict_proba(customer)[0][1]

    # 7. Apply Tuned Threshold
    prediction = int(probability >= threshold)

    # 8. Display Results
    st.divider()

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Churn Probability",
        f"{probability:.1%}"
    )

    st.progress(float(probability))

    st.caption(
        f"Decision threshold: {threshold:.2f} "
        f"({threshold:.0%})"
    )

    # 9. Display Churn Risk
    if prediction == 1:

        st.warning(
            "Higher Churn Risk: This model predicts "
            "that the customer may leave."
        )

    else:

        st.success(
            "Lower Churn Risk: This model predicts "
            "that the customer may stay."
        )

    # 10. Explanation
    st.caption(
        "This is a machine-learning estimate, not a "
        "guarantee of customer behavior. Predictions "
        "depend on model quality and entered data."
    )

    st.caption(
        "This application uses a tuned Logistic "
        "Regression model with a validation-selected "
        "decision threshold."
    )



# # Command to run the streamlit app
#  python -m streamlit run app.py