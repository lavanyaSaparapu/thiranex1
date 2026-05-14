import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def preprocess_data():
    # Load dataset
    df = pd.read_csv("data/raw/dataset.csv")

    # Remove missing values
    df.dropna(inplace=True)

    # Convert categorical columns
    label_encoder = LabelEncoder()

    for column in df.select_dtypes(include=['object']).columns:
        df[column] = label_encoder.fit_transform(df[column])

    # Features and target
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Save processed files
    X_train.to_csv("data/processed/train.csv", index=False)
    X_test.to_csv("data/processed/test.csv", index=False)
    df.to_csv("data/processed/cleaned_data.csv", index=False)

    return X_train, X_test, y_train, y_test