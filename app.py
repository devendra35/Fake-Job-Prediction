import streamlit as st
import joblib
import re




st.set_page_config(
    page_title="Fake Job Detector",
    page_icon="🛡️",
    layout="wide"
)


# LOAD MODEL


@st.cache_resource
def load_models():

    model = joblib.load(
        "models/fake_job_xgboost.pkl"
    )

    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_models()


# TEXT CLEANING


def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()



# HEADER


st.title(" Fake Job Detector")

st.write(
    "Analyze a job posting and estimate whether "
    "it is legitimate or potentially fraudulent."
)

st.divider()



# INPUT


job_text = st.text_area(
    "Paste Job Description",
    height=300,
    placeholder=(
        "Paste the complete job description here..."
    )
)



# PREDICTION

if st.button(
    " Analyze Job",
    use_container_width=True
):

    if not job_text.strip():

        st.warning(
            "Please enter a job description."
        )

    else:

        cleaned = clean_text(job_text)

        features = vectorizer.transform(
            [cleaned]
        )

        probability = model.predict_proba(
            features
        )[0][1]

        prediction = (
            1 if probability >= 0.5 else 0
        )

        st.divider()

        if prediction == 1:

            st.error(
                " Potentially Fraudulent Job"
            )

            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )

            st.warning(
                "This posting shows patterns associated "
                "with fraudulent job advertisements. "
                "Verify the company and recruiter before "
                "sharing personal information."
            )

        else:

            st.success(
                " Likely Legitimate Job"
            )

            st.metric(
                "Legitimate Probability",
                f"{(1 - probability) * 100:.2f}%"
            )

            st.info(
                "The model did not detect strong "
                "fraudulent patterns in this posting."
            )




st.divider()

st.caption(
    "Fake Job Prediction • NLP + TF-IDF + XGBoost"
)