import io
from pathlib import Path

import pandas as pd
import requests

BASE = "https://huggingface.co/datasets/BeIR"
FILES = {
    "corpus.jsonl": f"{BASE}/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries.jsonl": f"{BASE}/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "qrels_test.tsv": f"{BASE}/scifact-qrels/resolve/main/test.tsv",
}

DATA_DIR = Path(__file__).parent / "data" / "scifact"
DATA_DIR.mkdir(parents=True, exist_ok=True)

for file_name, url in FILES.items():
    print(f"Downloading {file_name}...")
    response = requests.get(url, headers={"User-Agent": "rag-learning-demo/1.0"}, timeout=300)
    response.raise_for_status()

    if url.endswith(".parquet"):
        table = pd.read_parquet(io.BytesIO(response.content))
        table.to_json(DATA_DIR / file_name, orient="records", lines=True, force_ascii=False)
        print(f"   saved {file_name}  ({len(table)} rows)")
    else:
        (DATA_DIR / file_name).write_bytes(response.content)
        print(f"   saved {file_name}  ({len(response.content.splitlines()) - 1} rows)")
