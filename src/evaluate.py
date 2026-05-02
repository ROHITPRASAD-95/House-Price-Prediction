import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_correlation_heatmap(df):
    os.makedirs('outputs', exist_ok=True)

    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('outputs/correlation_heatmap.png')
    plt.show()


def plot_actual_vs_predicted(y_test, predictions):
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, predictions, alpha=0.6)
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        'r--'
    )
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted')
    plt.tight_layout()
    plt.savefig('outputs/actual_vs_predicted.png')
    plt.show()


def plot_feature_importance(model, feature_names):
    if not hasattr(model, 'feature_importances_'):
        return

    importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(12, 6))
    sns.barplot(data=importance, x='Importance', y='Feature')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png')
    plt.show()