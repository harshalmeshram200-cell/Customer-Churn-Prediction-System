import streamlit as st
import pandas as pd
import joblib

# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# 2. LOAD TUNED MODEL


@st.cache_resource
def load_model():

    saved_data = joblib.load("churn_model_tuned.joblib")

    model = saved_data["model"]
    threshold = saved_data["threshold"]

    return model, threshold


model, threshold = load_model()


# 3. APPLICATION HEADER
# ---------------------------------

st.title("📊 Customer Churn Prediction")

st.write(
    "An End-to-End Machine Learning Application "
    "for Predicting Customer Churn."
)

st.info(f"Active Model: Tuned Logistic Regression | Threshold: {threshold:.2f}")


# 4. CREATE TWO TABS
# ---------------------------------

tab1, tab2 = st.tabs([
    "👤 Single Customer Prediction",
    "📂 Multiple Customer Prediction"
])


# TAB 1: SINGLE CUSTOMER PREDICTION
# =================================

with tab1:

    st.subheader("Customer Information")

    with st.form("customer_form"):

        gender = st.selectbox("Gender", ["Male", "Female"])

        senior = st.selectbox("Senior Citizen", [0, 1])

        partner = st.selectbox("Has Partner?", ["Yes", "No"])

        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

        tenure = st.slider("Tenure (months)", 0, 72, 12)

        phone = st.selectbox("Phone Service", ["Yes", "No"])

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
            "Paperless Billing", ["Yes", "No"]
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
            "Predict Churn",
            use_container_width=True
        )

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

        probability = model.predict_proba(customer)[0][1]

        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Churn Probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        if prediction == 1:

            st.warning(
                "Higher Churn Risk: Customer may leave."
            )

        else:

            st.success(
                "Lower Churn Risk: Customer may stay."
            )

        st.caption(
            "Prediction is an estimate, not a guarantee "
            "of customer behavior."
        )


# TAB 2: MULTIPLE CUSTOMER PREDICTION
# =================================

with tab2:

    st.subheader("Bulk Customer Churn Prediction")

    st.write(
        "Upload a customer CSV file to predict "
        "churn for multiple customers."
    )

    st.info(
        "Your CSV must contain the 19 input features "
        "used during model training. customerID is optional."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"],
        key="bulk_upload"
    )

    required_columns = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges"
    ]

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            batch_df.columns = batch_df.columns.str.strip()

            st.write("Uploaded Dataset Preview:")
            st.dataframe(batch_df.head())

            # Check required columns
            missing_columns = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif batch_df.empty:

                st.error("The uploaded CSV contains no customer records.")

            else:

                # Remove optional target and ID columns
                customer_ids = (
                    batch_df["customerID"].copy()
                    if "customerID" in batch_df.columns
                    else pd.Series(
                        range(1, len(batch_df) + 1)
                    )
                )

                prediction_data = batch_df[
                    required_columns
                ].copy()

                # Convert TotalCharges to numeric
                prediction_data["TotalCharges"] = pd.to_numeric(
                    prediction_data["TotalCharges"],
                    errors="coerce"
                )

                # Make predictions
                if st.button(
                    "Predict All Customers",
                    use_container_width=True
                ):

                    with st.spinner("Analyzing customer records..."):

                        probabilities = model.predict_proba(
                            prediction_data
                        )[:, 1]

                        predictions = (
                            probabilities >= threshold
                        ).astype(int)

                        results = pd.DataFrame({

                            "CustomerID": customer_ids,

                            "Churn Probability": (
                                probabilities * 100
                            ).round(2),

                            "Prediction": [
                                "Churn" if p == 1
                                else "No Churn"
                                for p in predictions
                            ],

                            "Risk Level": [
                                "Higher Risk" if p == 1
                                else "Lower Risk"
                                for p in predictions
                            ]

                        })

                    st.success(
                        "All customer predictions completed!"
                    )

                    # Summary
                    total_customers = len(results)

                    high_risk = int(
                        (predictions == 1).sum()
                    )

                    low_risk = int(
                        (predictions == 0).sum()
                    )

                    churn_percentage = (
                        high_risk / total_customers
                    ) * 100

                    st.divider()

                    st.subheader("Prediction Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Customers",
                        total_customers
                    )

                    col2.metric(
                        "Higher Risk",
                        high_risk
                    )

                    col3.metric(
                        "Lower Risk",
                        low_risk
                    )

                    st.metric(
                        "Predicted Churn Percentage",
                        f"{churn_percentage:.2f}%"
                    )

                    # Display results
                    st.subheader("Customer Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    # Download results
                    csv_data = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Report",
                        data=csv_data,
                        file_name="customer_churn_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as e:

            st.error(
                f"An error occurred: {e}"
            )


# 5. FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction | "
    "Machine Learning Project"
)




# # Command to run the streamlit app
#  python -m streamlit run app.py

