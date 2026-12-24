from pathlib import Path

DATA_DIR = Path("data/biosr")

images = list(DATA_DIR.rglob("*.tif"))
images += list(DATA_DIR.rglob("*.tiff"))

print("Dataset location:", DATA_DIR.resolve())
print("Downloaded TIFF images:", len(images))

for path in images[:10]:
    print(path)