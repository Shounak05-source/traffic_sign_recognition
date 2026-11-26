from src.config import EPOCHS, BATCH_SIZE, MODEL_PATH
from src.data import load_data
from src.model import build_model
from src.visualize import plot_samples, plot_history


def main():
    (X_train, y_train), (X_valid, y_valid), _, num_classes = load_data()
    print("Train:", X_train.shape, "| Valid:", X_valid.shape, "| Classes:", num_classes)

    plot_samples(X_train, y_train)

    model = build_model(num_classes)
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
    )

    plot_history(history)
    model.save(MODEL_PATH)
    print("Model saved to", MODEL_PATH)


if __name__ == "__main__":
    main()
