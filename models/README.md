# Models

`traffic_sign_cnn.keras`: trained CNN for 43-class traffic sign recognition.

- Input: 32x32x3 images, values in [0, 1]
- Output: 43 class probabilities
- Test accuracy: XX.XX%

Load it with:

    from tensorflow.keras.models import load_model
    model = load_model("models/traffic_sign_cnn.keras")