"""Download the dataset from Kaggle into ./data (requires Kaggle credentials)."""
import subprocess
from src.config import DATA_DIR, KAGGLE_DATASET


def main():
    DATA_DIR.mkdir(exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
         "-p", str(DATA_DIR), "--unzip"],
        check=True,
    )
    print("Files in", DATA_DIR)
    for f in sorted(DATA_DIR.iterdir()):
        print(" ", f.name)


if __name__ == "__main__":
    main()
