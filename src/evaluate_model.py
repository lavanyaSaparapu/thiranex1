from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import os

def evaluate_models(models, X_test, y_test):

    os.makedirs("visualizations", exist_ok=True)

    for name, model in models.items():

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print(f"{name} Accuracy: {accuracy:.2f}")

        # Confusion Matrix
        cm = confusion_matrix(y_test, predictions)

        plt.figure(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt='d')
        plt.title(f"{name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        file_name = name.lower().replace(" ", "_")

        plt.savefig(f"visualizations/{file_name}_confusion_matrix.png")
        plt.close()