import joblib
import numpy as np

model = joblib.load("models/disease_model.pkl")
scaler = joblib.load("models/scaler.pkl")

data = np.array([
    [2,120,70,25,100,28.5,0.55,35]
])

data = scaler.transform(data)

prediction = model.predict(data)

if prediction[0] == 1:
    print("Diabetic")
else:
    print("Not Diabetic")