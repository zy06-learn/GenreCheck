"""Select snapshot rows using HTTP ranges; do not download entire carriers."""
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests

LOCK = threading.Lock()
BYTES = 0
BYTE_LIMIT = 300 * 1024 * 1024


class RangeFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, size=-1):
        global BYTES
        end = self.size if size < 0 else min(self.size, self.pos + size)
        start = self.pos
        if end <= start:
            return b""
        with LOCK:
            if BYTES + end - start > BYTE_LIMIT:
                raise RuntimeError("Audit byte limit reached; no whole-carrier download")
            BYTES += end - start
        url = self.url + f"?audit_range={start}-{end-1}"
        response = self.session.get(url, headers={"Range": f"bytes={start}-{end-1}"}, timeout=(10, 30))
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range", "").split("/")[0] != f"bytes {start}-{end-1}":
            raise RuntimeError("Server did not honor exact byte range")
        data = response.content
        if len(data) != end - start:
            raise RuntimeError("Incomplete range response")
        self.pos = end
        return data


def main():
    root = Path(sys.argv[1])
    records = [json.loads(line) for split in ("val", "test")
               for line in (root / f"raw/story/data/{split}.jsonl").read_text().splitlines() if line.strip()]
    wanted = {source: {str(r["text_id"]) for r in records if r["source"] == source}
              for source in ("gutenberg", "wikisource")}
    result, log = {}, []
    jobs = []
    for source, repo, prefix, field in (("wikisource", "wikimedia/wikisource", "20231201.en/", "title"),
                                        ("gutenberg", "manu/project_gutenberg", "data/en-", "id")):
        meta = json.loads((root / (repo.replace("/", "__") + "_metadata.json")).read_text())
        for item in meta["siblings"]:
            if item["rfilename"].startswith(prefix) and item["rfilename"].endswith(".parquet"):
                jobs.append((source, repo, meta["sha"], item, field))

    def scan(job):
        source, repo, revision, item, field = job
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{item['rfilename']}"
        matches, info = [], dict(repo=repo, revision=revision, path=item["rfilename"])
        try:
            handle = RangeFile(url, item["size"])
            parquet = pq.ParquetFile(handle)
            info.update(rows=parquet.metadata.num_rows, row_groups=parquet.num_row_groups)
            for group in range(parquet.num_row_groups):
                ids = parquet.read_row_group(group, columns=[field]).column(0).to_pylist()
                selected = [(i, value) for i, value in enumerate(ids) if str(value) in wanted[source]]
                aliases = [(i, value) for i, value in enumerate(ids)
                           if source == "gutenberg" and str(value).split("-")[0] in wanted[source]
                           and str(value) not in wanted[source]]
                if selected or aliases:
                    data = parquet.read_row_group(group).to_pylist()
                    for index, value in selected + aliases:
                        row = data[index]
                        key = str(value) if (index, value) in selected else str(value).split("-")[0]
                        matches.append((source + ":" + key, dict(
                            status="complete_snapshot_row" if str(value) == key else "encoding_suffix_alias_needs_review",
                            text=row["text"], raw_row=row, matched_value=value, url=url,
                            revision=revision, row_group=group, index_in_group=index)))
            info["matches"] = len(matches)
        except Exception as error:
            info["error"] = f"{type(error).__name__}: {error}"
        return matches, info

    with ThreadPoolExecutor(max_workers=4) as pool:
        for matches, info in pool.map(scan, jobs):
            log.append(info)
            for key, value in matches:
                if key in result:
                    previous = result[key]
                    if previous["text"] != value["text"]:
                        previous.setdefault("alternative_matches", []).append(value)
                        previous["status"] = "multiple_different_snapshot_rows_needs_review"
                else:
                    result[key] = value
            print(json.dumps({k:v for k,v in info.items() if k != "revision"}), flush=True)
    for source, ids in wanted.items():
        for key in ids:
            result.setdefault(source + ":" + key, dict(status="unresolved_snapshot_row"))
    (root / "story_sources.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (root / "restoration_log.json").write_text(json.dumps(dict(bytes_requested=BYTES, byte_limit=BYTE_LIMIT,
                                                              jobs=log), ensure_ascii=False, indent=2))
    print(json.dumps({"sources":len(result),"statuses":{s:sum(r['status']==s for r in result.values())
                                                       for s in {r['status'] for r in result.values()}},
                      "bytes_requested":BYTES}),flush=True)


if __name__ == "__main__":
    main()
