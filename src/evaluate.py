import numpy as np
from tensorflow.keras.models import load_model
from src.config import MODEL_PATH
from src.data import load_data
from src.visualize import plot_predictions


def main():
    _, _, (X_test, y_test), _ = load_data()
    model = load_model(MODEL_PATH)

    loss, acc = model.evaluate(X_test, y_test, verbose=2)
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test loss:     {loss:.4f}")

    preds = np.argmax(model.predict(X_test[:10]), axis=1)
    plot_predictions(X_test, y_test, preds)
    print("Saved outputs/predictions.png")


if __name__ == "__main__":
    main()
