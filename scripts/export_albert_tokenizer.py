"""Save the ALBERT tokenizer of SummaC and InFusE as transformers 4.x builds it (transformers 5 splits some words
differently). Runs once in its own environment, after scripts/download_assets.py:

  uv run --no-project --python 3.11 --with transformers==4.38.2 --with "numpy<2" --with sentencepiece --with protobuf \
      python scripts/export_albert_tokenizer.py
"""
from pathlib import Path

from transformers import AlbertTokenizerFast

models = Path(__file__).resolve().parents[1] / "models"
source = next((models / "tals__albert-xlarge-vitaminc-mnli").iterdir())
target = models / "albert_vitc_fast_tokenizer_tf4.38.2.json"
AlbertTokenizerFast.from_pretrained(source).backend_tokenizer.save(str(target))
print(target)
