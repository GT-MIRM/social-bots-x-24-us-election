import gzip
import shutil

with open("preprocessing/processed data/node.json", "rb") as f_in:
    with gzip.open("preprocessing/processed data/node.json.gz", "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)