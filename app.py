import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Prediction System")
st.write("Enter patient details below to predict diabetes.")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data.csv")

df = load_data()

# -----------------------------
# Prepare Data
# -----------------------------
X = df.drop("diabetes", axis=1)
y = df["diabetes"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object", "string"]).columns

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Patient Information")

gender = st.sidebar.selectbox(
    "Gender",
    sorted(df["gender"].unique())
)

age = st.sidebar.slider(
    "Age",
    1,
    100,
    30
)

hypertension = st.sidebar.selectbox(
    "Hypertension",
    [0, 1]
)

heart_disease = st.sidebar.selectbox(
    "Heart Disease",
    [0, 1]
)

smoking_history = st.sidebar.selectbox(
    "Smoking History",
    sorted(df["smoking_history"].unique())
)

bmi = st.sidebar.number_input(
    "BMI",
    min_value=10.0,
    max_value=60.0,
    value=25.0
)

hba1c = st.sidebar.number_input(
    "HbA1c Level",
    min_value=3.0,
    max_value=15.0,
    value=5.5
)

blood_glucose = st.sidebar.number_input(
    "Blood Glucose Level",
    min_value=50,
    max_value=400,
    value=120
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Diabetes"):

    input_data = pd.DataFrame({
        "gender": [gender],
        "age": [age],
        "hypertension": [hypertension],
        "heart_disease": [heart_disease],
        "smoking_history": [smoking_history],
        "bmi": [bmi],
        "HbA1c_level": [hba1c],
        "blood_glucose_level": [blood_glucose]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Diabetic")
    else:
        st.success("✅ Non-Diabetic")

    st.write(f"**Probability of Non-Diabetic:** {probability[0]*100:.2f}%")
    st.write(f"**Probability of Diabetic:** {probability[1]*100:.2f}%")

# -----------------------------
# Dataset Preview
# -----------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# Model Accuracy
# -----------------------------
accuracy = model.score(X_test, y_test)

st.subheader("Model Accuracy")
st.success(f"{accuracy*100:.2f}%")