from pathlib import Path

import requests

ARTICLES = {
    "sun": "Sun",
    "mercury": "Mercury (planet)",
    "venus": "Venus",
    "earth": "Earth",
    "moon": "Moon",
    "mars": "Mars",
    "jupiter": "Jupiter",
    "saturn": "Saturn",
    "uranus": "Uranus",
    "neptune": "Neptune",
}

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

for file_name, title in ARTICLES.items():
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "format": "json",
            "redirects": 1,
            "titles": title,
        },
        headers={"User-Agent": "rag-learning-demo/1.0"},
        timeout=60,
    )
    pages = response.json()["query"]["pages"]
    for page in pages.values():
        text = page["extract"]

    (DATA_DIR / f"{file_name}.txt").write_text(text, encoding="utf-8")
    print(f"{file_name}.txt  {len(text)} characters")
