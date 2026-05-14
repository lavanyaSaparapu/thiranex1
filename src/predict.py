import joblib
import pandas as pd

def predict(data):

    model = joblib.load("models/random_forest.pkl")

    prediction = model.predict(data)

    return prediction