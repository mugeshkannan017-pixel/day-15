from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

DATA_FILE = Path(__file__).parent / "Mobile_Price_Range_100_Records.csv"
CLASSES = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}

st.set_page_config(page_title="Mobile Price Range Predictor", page_icon="📱")
st.title("📱 Mobile Price Range Predictor")


@st.cache_resource
def train_model():
    df = pd.read_csv(DATA_FILE)
    X = df.drop(columns=["Price_Range"])
    y = df["Price_Range"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred, labels=list(CLASSES))
    return model, X, accuracy, matrix


if not DATA_FILE.exists():
    st.error(f"{DATA_FILE.name} not found. Add it to the same folder as app.py.")
    st.stop()

model, X, accuracy, matrix = train_model()

st.subheader("Enter phone specifications")
left, right = st.columns(2)
values = {}
for i, name in enumerate(X.columns):
    box = left if i % 2 == 0 else right
    label = name.replace("_", " ")
    if name in ("4G", "5G"):
        values[name] = int(box.checkbox(label, value=True))
    else:
        cast = float if X[name].dtype.kind == "f" else int
        values[name] = box.number_input(
            label, min_value=cast(0), value=cast(X[name].median())
        )

if st.button("Predict price range", type="primary"):
    result = model.predict(pd.DataFrame([values], columns=X.columns))[0]
    st.success(f"Predicted price range: {CLASSES[result]} (class {result})")

st.subheader("Model performance")
st.metric("Test accuracy", f"{accuracy:.0%}")
st.write("Confusion matrix (rows: actual, columns: predicted)")
st.dataframe(pd.DataFrame(matrix, index=CLASSES.values(), columns=CLASSES.values()))

st.subheader("Feature importance")
st.bar_chart(pd.Series(model.feature_importances_, index=X.columns))
