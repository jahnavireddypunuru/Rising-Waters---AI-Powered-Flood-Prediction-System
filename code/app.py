from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("models/floods.save")
scaler = joblib.load("models/transform.save")

# Feature names (must match the dataset)
feature_names = [
    "Temp",
    "Humidity",
    "Cloud Cover",
    "ANNUAL",
    "Jan-Feb",
    "Mar-May",
    "Jun-Sep",
    "Oct-Dec",
    "avgjune",
    "sub"
]


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/Predict")
def predict_page():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    values = []

    for feature in feature_names:
        values.append(float(request.form[feature]))

    df = pd.DataFrame([values], columns=feature_names)
    print(df)

    # Decision Tree was trained on the original values, so do not scale.
    prediction = model.predict(df)[0]

    print("Prediction =", prediction)

    if prediction == 1:
        return render_template("chance.html")

    return render_template("no_chance.html")


if __name__ == "__main__":
    app.run(debug=True)
    