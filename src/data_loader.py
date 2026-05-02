import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_data(save_path='data/housing.csv'):
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.rename(columns={'MedHouseVal': 'Price'}, inplace=True)
    df.to_csv(save_path, index=False)
    return df