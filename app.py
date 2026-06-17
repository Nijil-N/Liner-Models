import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parent / "best_model.pkl"
SCALER_PATH = Path(__file__).resolve().parent / "scalar.pkl"
DATA_PATH = Path(__file__).resolve().parent / "insurance.csv"

NUMERIC_COLUMNS = ["age", "bmi", "children"]
FEATURE_COLUMNS = [
    "age",
    "bmi",
    "children",
    "sex_male",
    "smoker_yes",
    "region_northwest",
    "region_southeast",
    "region_southwest",
]

SEX_OPTIONS = ["female", "male"]
SMOKER_OPTIONS = ["no", "yes"]
REGION_OPTIONS = ["northeast", "northwest", "southeast", "southwest"]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sex_male"] = (df["sex"] == "male").astype(float)
    df["smoker_yes"] = (df["smoker"] == "yes").astype(float)
    region_dummies = pd.get_dummies(df["region"], prefix="region")
    df = pd.concat([df, region_dummies], axis=1)
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0.0)
    return df


def load_model_and_scaler():
    model = None
    scaler = None

    if MODEL_PATH.exists() and SCALER_PATH.exists():
        with MODEL_PATH.open("rb") as f:
            candidate_model = pickle.load(f)
        with SCALER_PATH.open("rb") as f:
            candidate_scaler = pickle.load(f)
        if not isinstance(candidate_model, str):
            model = candidate_model
            scaler = candidate_scaler

    if model is None:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                "No valid model pickle file found and insurance.csv is missing. "
                "Place insurance.csv in the project folder or create a valid model pickle."
            )
        df = pd.read_csv(DATA_PATH)
        X = prepare_features(df)
        y = df["charges"]
        scaler = StandardScaler()
        X_scaled = X.copy()
        X_scaled[NUMERIC_COLUMNS] = scaler.fit_transform(X[NUMERIC_COLUMNS])
        model = LinearRegression()
        model.fit(X_scaled, y)

    return model, scaler


model, scaler = load_model_and_scaler()


def build_features(age, bmi, children, sex, smoker, region):
    data = {
        "age": [float(age)],
        "bmi": [float(bmi)],
        "children": [float(children)],
        "sex_male": [1.0 if sex == "male" else 0.0],
        "smoker_yes": [1.0 if smoker == "yes" else 0.0],
        "region_northwest": [1.0 if region == "northwest" else 0.0],
        "region_southeast": [1.0 if region == "southeast" else 0.0],
        "region_southwest": [1.0 if region == "southwest" else 0.0],
    }
    features = pd.DataFrame(data)
    features = features.reindex(columns=FEATURE_COLUMNS, fill_value=0.0)
    return features


def predict_charges(features: pd.DataFrame) -> float:
    features_scaled = features.copy()
    features_scaled[NUMERIC_COLUMNS] = scaler.transform(features[NUMERIC_COLUMNS])
    prediction = model.predict(features_scaled)[0]
    return float(round(prediction, 2))


def main():
    st.set_page_config(page_title="Insurance Charge Predictor", layout="wide")
    st.title("Insurance Charge Prediction")
    st.markdown(
        "Use the sidebar to enter customer details and get an estimated insurance charge."
    )

    with st.sidebar:
        st.header("Input details")
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=26.5)
        children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
        sex = st.radio("Sex", SEX_OPTIONS)
        smoker = st.radio("Smoker", SMOKER_OPTIONS)
        region = st.selectbox("Region", REGION_OPTIONS)
        submit = st.button("Predict Charges")

        st.markdown("---")
        st.write("Need a valid model? The app uses saved pickles or trains a fallback LinearRegression model from insurance.csv.")

    st.subheader("Prediction Result")
    if submit:
        try:
            features = build_features(age, bmi, children, sex, smoker, region)
            prediction = predict_charges(features)
            st.metric(label="Estimated Insurance Charge", value=f"${prediction}")
            st.write("### Inputs used")
            st.write(
                {
                    "Age": age,
                    "BMI": bmi,
                    "Children": children,
                    "Sex": sex,
                    "Smoker": smoker,
                    "Region": region,
                }
            )
            with st.expander("Show encoded feature vector"):
                st.write(features)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("Enter input values in the sidebar and click Predict Charges.")


if __name__ == "__main__":
    main()
