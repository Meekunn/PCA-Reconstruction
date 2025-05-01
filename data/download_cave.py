import os
import urllib.request
import zipfile

CAVE_URL = "http://www.cs.columbia.edu/CAVE/databases/multispectral/CAVE.zip"
DATA_DIR = "data"
CAVE_DIR = os.path.join(DATA_DIR, "CAVE")
ZIP_PATH = os.path.join(DATA_DIR, "CAVE.zip")

def download_cave():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CAVE_DIR):
        print("CAVE dataset already exists.")
        return

    print("Downloading CAVE dataset...")
    urllib.request.urlretrieve(CAVE_URL, ZIP_PATH)

    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)

    os.remove(ZIP_PATH)
    print("CAVE dataset ready in data/CAVE")

if __name__ == "__main__":
    download_cave()
