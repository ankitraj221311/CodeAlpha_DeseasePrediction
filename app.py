from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/disease_model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    values = [float(x) for x in request.form.values()]

    data = np.array([values])

    data = scaler.transform(data)

    prediction = model.predict(data)

    result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"

    return render_template(
        "index.html",
        prediction_text=result,
        values=request.form
    )


if __name__ == "__main__":
    app.run(debug=True)