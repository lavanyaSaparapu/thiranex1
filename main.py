from src.data_preprocessing import preprocess_data
from src.train_model import train_models
from src.evaluate_model import evaluate_models

def main():
    X_train, X_test, y_train, y_test = preprocess_data()

    models = train_models(X_train, y_train)

    evaluate_models(models, X_test, y_test)

if __name__ == "__main__":
    main()