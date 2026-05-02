from src.utils import create_directories
from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train import train_models
from src.evaluate import (
    plot_correlation_heatmap,
    plot_actual_vs_predicted,
    plot_feature_importance
)
from src.predict import predict_price


def main():
    print('=' * 60)
    print('HOUSE PRICE PREDICTION SYSTEM')
    print('=' * 60)

    create_directories()

    print('\nLoading dataset...')
    df = load_data()
    print(df.head())

    print('\nGenerating heatmap...')
    plot_correlation_heatmap(df)

    print('\nPreprocessing data...')
    X_train, X_test, y_train, y_test = preprocess_data(df)

    print('\nTraining models...')
    best_model, results = train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print('\nModel Performance:')
    print(results)

    results.to_csv('outputs/model_results.csv', index=False)

    predictions = best_model.predict(X_test)

    print('\nGenerating visualizations...')
    plot_actual_vs_predicted(y_test, predictions)
    plot_feature_importance(best_model, X_train.columns)

    print('\nSample Prediction:')
    sample = X_test.iloc[0].to_dict()
    predicted_price = predict_price(sample)

    print(f'Predicted Price: ${predicted_price * 100000:,.2f}')

    print('\nProject completed successfully!')


if __name__ == '__main__':
    main()