import joblib
import pandas as pd


def predict_price(sample_data):
    model = joblib.load('models/house_price_model.pkl')
    sample_df = pd.DataFrame([sample_data])
    prediction = model.predict(sample_df)[0]
    return prediction