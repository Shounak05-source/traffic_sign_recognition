# Traffic Sign Recognition (Simple CNN)

A small convolutional neural network (TensorFlow/Keras) that classifies traffic signs into 43 classes.
Trained on the [Traffic Signs Preprocessed](https://www.kaggle.com/datasets/valentynsichkar/traffic-signs-preprocessed)
dataset (based on GTSRB, images resized to 32x32).

## Project structure

```
traffic-sign-recognition/
├── data/            # dataset goes here (git-ignored)
├── models/          # saved models (git-ignored)
├── notebooks/       # original Colab export
├── outputs/         # plots: samples, training curves, predictions
├── src/
│   ├── config.py        # paths & hyperparameters
│   ├── download_data.py # fetch dataset from Kaggle
│   ├── data.py          # load pickle files
│   ├── model.py         # CNN architecture
│   ├── train.py         # train + save model
│   ├── evaluate.py      # test accuracy + sample predictions
│   └── visualize.py     # plotting helpers
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Set up your Kaggle API credentials (see https://www.kaggle.com/docs/api). **Never commit your token.**

## Usage

Run from the project root:

```bash
python -m src.download_data   # download dataset into data/
python -m src.train           # train, saves models/traffic_sign_cnn.keras
python -m src.evaluate        # test accuracy + outputs/predictions.png
```

## Model

3 x (Conv2D -> BatchNorm -> MaxPool) blocks (32/64/128 filters), then Dense(256) + Dropout(0.5) + softmax(43).
Adam optimizer, 15 epochs, batch size 64.

## Results

Add your test accuracy and `outputs/predictions.png` here.
