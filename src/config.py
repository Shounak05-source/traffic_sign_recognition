from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
MODEL_PATH = MODELS_DIR / "traffic_sign_cnn.keras"

KAGGLE_DATASET = "valentynsichkar/traffic-signs-preprocessed"

EPOCHS = 15
BATCH_SIZE = 64
INPUT_SHAPE = (32, 32, 3)

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
