"""Fetch small pinned annotation releases into a separate audit workspace."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "summary-dataset-audit"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read()


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=False)
    records = []

    def save(name, url, revision):
        data = fetch(url)
        target = root / "raw" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        records.append(dict(path=str(target.relative_to(root)), url=url,
                            revision=revision, bytes=len(data),
                            sha256=hashlib.sha256(data).hexdigest()))
        return data

    metadata = json.loads(fetch("https://huggingface.co/api/datasets/Babelscape/story-summeval"))
    revision = metadata["sha"]
    (root / "story_repository_metadata.json").write_text(json.dumps(metadata, indent=2))
    for name in ("README.md", "data/val.jsonl", "data/test.jsonl"):
        save("story/" + name,
             f"https://huggingface.co/datasets/Babelscape/story-summeval/resolve/{revision}/{name}",
             revision)
    metadata = json.loads(fetch("https://api.github.com/repos/amazon-science/tofueval/commits/HEAD"))
    revision = metadata["sha"]
    (root / "tofu_repository_metadata.json").write_text(json.dumps(metadata, indent=2))
    for name in ("README.md", "LICENSE", "document_ids_dev_test_split.json"):
        save("tofu/" + name,
             f"https://raw.githubusercontent.com/amazon-science/tofueval/{revision}/{name}", revision)
    for subset in ("mediasum", "meetingbank"):
        for split in ("dev", "test"):
            name = f"factual_consistency/{subset}_factual_eval_{split}.csv"
            save("tofu/" + name,
                 f"https://raw.githubusercontent.com/amazon-science/tofueval/{revision}/{name}", revision)
    (root / "downloads.json").write_text(json.dumps(records, indent=2))
    print(json.dumps({"root": str(root), "files": len(records),
                      "bytes": sum(r["bytes"] for r in records)}))


if __name__ == "__main__":
    main()
