
from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)


# --------------------------------------------------
# 2. APP TITLE AND INTRODUCTION
# --------------------------------------------------

st.title("🎫 HelpDesk AI")

st.write(
    """
    Welcome to HelpDesk AI! This beginner-friendly application
    uses machine learning to automatically categorize support
    requests.

    Enter a support request below, and the AI will predict
    whether it belongs to Technology, Billing, or Account Access.
    """
)

st.divider()


# --------------------------------------------------
# 3. LOAD AND VALIDATE DATASET
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file could not be found. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()

try:
    df = pd.read_csv(DATA_PATH)
except (OSError, UnicodeError, pd.errors.ParserError):
    st.error(
        "Unable to read tickets.csv. "
        "Please check that the CSV file is formatted correctly."
    )
    st.stop()

# Check required columns
required_columns = {"request", "category"}

if not required_columns.issubset(df.columns):
    st.error(
        "Invalid dataset. The CSV file must contain "
        "the columns 'request' and 'category'."
    )
    st.stop()

# Keep only the required columns
df = df[["request", "category"]].copy()

# Check for missing or blank values
if df.isna().any().any():
    st.error(
        "Invalid dataset. Missing values were found. "
        "Please check your CSV file."
    )
    st.stop()

df["request"] = df["request"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()

if (df == "").any().any():
    st.error(
        "Invalid dataset. Blank requests or categories were found."
    )
    st.stop()

# Check total number of requests
if len(df) != 90:
    st.error(
        f"Invalid dataset. Expected exactly 90 requests, "
        f"but found {len(df)}."
    )
    st.stop()

# Check category counts
expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = df["category"].value_counts().to_dict()

if actual_counts != expected_counts:
    st.error(
        "Invalid dataset. Expected exactly 30 requests in each "
        "category: Technology, Billing, and Account Access."
    )
    st.stop()


# --------------------------------------------------
# 4. TRAIN AND EVALUATE MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_data
def train_and_evaluate(csv_contents):

    # Load the original CSV contents
    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(random_state=42))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# Use CSV contents as the cache input
csv_contents = DATA_PATH.read_text(encoding="utf-8")

model, accuracy, test_size = train_and_evaluate(csv_contents)


# --------------------------------------------------
# 5. DATASET INFORMATION AND MODEL PERFORMANCE
# --------------------------------------------------

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Requests", len(df))

with col2:
    st.metric("Training Requests", len(df) - test_size)

with col3:
    st.metric("Testing Requests", test_size)

st.subheader("Category Distribution")

category_counts = df["category"].value_counts().reindex(
    ["Technology", "Billing", "Account Access"]
)

st.bar_chart(category_counts)

st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Test Accuracy",
        f"{accuracy:.1%}"
    )

with col2:
    st.metric(
        "Test Examples",
        test_size
    )

st.caption(
    "Accuracy measures performance on fictional test data "
    "that was not used for training. It does not measure "
    "confidence in an individual prediction."
)

st.divider()


# --------------------------------------------------
# 6. CLASSIFY SUPPORT REQUESTS
# --------------------------------------------------

st.header("🔍 Classify a Support Request")

st.write(
    "Enter a support request in the text box below. "
    "Click the button to let the AI predict its category."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: My computer keeps freezing "
        "whenever I open multiple applications."
    )
)

if st.button("🚀 Classify Request", use_container_width=True):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:

        # Predict the category
        prediction = model.predict([user_request.strip()])[0]

        st.success("Classification Complete!")

        st.subheader("Predicted Category")

        if prediction == "Technology":
            st.info("💻 Technology")

        elif prediction == "Billing":
            st.info("💳 Billing")

        elif prediction == "Account Access":
            st.info("🔐 Account Access")

        st.write(
            f"The AI classified this request as **{prediction}**."
        )


# --------------------------------------------------
# 7. EXAMPLE SUPPORT REQUESTS
# --------------------------------------------------

st.divider()

st.header("💡 Example Support Requests")

st.write("Try entering one of these example requests:")

examples = [
    (
        "💻 Technology",
        "My laptop keeps crashing whenever I open multiple applications."
    ),
    (
        "💳 Billing",
        "I was charged twice for the same monthly subscription."
    ),
    (
        "🔐 Account Access",
        "I cannot log in because I forgot my password."
    )
]

for title, example in examples:

    with st.expander(title):
        st.write(example)


# --------------------------------------------------
# 8. HOW IT WORKS
# --------------------------------------------------

st.divider()

st.header("⚙️ How It Works")

st.markdown(
    """
    **1. Dataset Loading**

    The application loads 90 fictional support requests
    from the existing `tickets.csv` file.

    **2. Data Splitting**

    The dataset is divided into:
    - 80% training data (72 requests)
    - 20% testing data (18 requests)

    Stratified splitting keeps the category proportions
    balanced in both datasets.

    **3. Text Processing**

    TF-IDF (Term Frequency-Inverse Document Frequency)
    converts text requests into numerical features that
    a machine learning model can understand.

    **4. Model Training**

    Logistic Regression learns patterns from the training
    examples and their assigned categories.

    **5. Prediction**

    When a user submits a new support request, the trained
    model predicts one of three categories:
    - Technology
    - Billing
    - Account Access

    **6. Model Evaluation**

    The application evaluates its performance using
    the separate testing dataset.
    """
)


# --------------------------------------------------
# 9. IMPORTANT NOTICE
# --------------------------------------------------

st.divider()

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)

st.caption(
    "User requests are processed in memory only. "
    "This application does not save submitted requests "
    "or send them to external services."
)

st.caption("HelpDesk AI | Beginner Machine Learning Project")
