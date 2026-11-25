from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

URL = "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"

DATA_DIR.mkdir(parents=True, exist_ok=True)

zip_path = DATA_DIR / "cats_and_dogs_filtered.zip"

print("Downloading dataset...")
urlretrieve(URL, zip_path)

print("Extracting dataset...")
with ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(DATA_DIR)

zip_path.unlink()

print("Dataset ready!")