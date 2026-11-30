import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

# Default destination inside HW4 (override with the first CLI argument)
DEFAULT_DEST = "/ix1/jmendoza-arenas/jop204/CMU_Intro_Deep_Learning_HWs/HW4/hw4p1-data"
DEST = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DEST).resolve()

# Shared Kaggle link and the dataset hash taken from its last segment
SHARED_LINK = "https://kaggle.com/datasets/1c76b16eea78fc65068ec05055fa9b2d61e4f2d4f350920cf24b0e457770c4c1"
HASH_LINK = SHARED_LINK.rsplit("/", 1)[-1]
API_URL = "https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset"


def download_file(relative_path, retries=3):
    dest = DEST / relative_path
    dest.parent.mkdir(parents=True, exist_ok=True)  # create the partition folder
    if dest.exists() and dest.stat().st_size > 0:  # skip files already downloaded
        print("  skip (exists):", relative_path)
        return

    # Kaggle API request body for one file in the dataset
    body = json.dumps({
        "ownerSlug": "changpengyu",
        "datasetSlug": "f26-hw4p1-data",
        "datasetVersionNumber": 1,
        "hashLink": HASH_LINK,
        "fileName": f"hw4p1-data/{relative_path}",
    }).encode()

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                API_URL, data=body, headers={"Content-Type": "application/json"})
            tmp = dest.with_suffix(dest.suffix + ".part")  # write to a temp file first
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)  # stream the response to disk
            tmp.rename(dest)  # rename only when complete, so no partial files remain
            print("  ok:", relative_path)
            return
        except Exception as e:
            print(f"  attempt {attempt}/{retries} failed for {relative_path}: {e}")
            time.sleep(5 * attempt)  # back off before retrying
    sys.exit(f"ERROR: could not download {relative_path}")


print("Saving to:", DEST)
for partition in ("mini_train", "mini_val", "train", "val", "test"):
    download_file(f"{partition}/manifest.json")  # manifest lists the shards
    manifest = json.loads((DEST / partition / "manifest.json").read_text())
    for shard in manifest["shards"]:
        download_file(f"{partition}/{shard['file']}")  # one file per shard
    print("Downloaded:", partition)

download_file("README.md")          # dataset readme
download_file("SOURCE_LICENSE.md")  # source license
print("Done. Data root:", DEST)
