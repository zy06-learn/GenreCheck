"""Download the released datasets that GenreCheck is built from into data/raw.

  python scripts/download_data.py [--skip-arxiv]

Every source is pinned to the version used in the paper: a commit for GitHub repositories, a sha256 for single files.
The source documents of LongSum (Koh et al., 2022) are not part of its release; they are taken from GovReport and from
the arXiv corpus of Cohan et al. (2018), a 3.6 GB archive that is read once. With --skip-arxiv, the arXiv items of LongSum
are left without a source and do not enter the benchmark.
"""
import argparse
import hashlib
import json
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data/raw"
REPOSITORIES = {
    "ParticleMedia/RAGTruth": "c103204b9ce28d6bbad859304bf30de72b8ed8fe",
    "DISL-Lab/UniSumEval-v1.0": "baed9de4c2bcc6db7cc49cfd9e9c2369c77d7b00",
    "DISL-Lab/MSumBench": "6655fb57fedc182110d84304af42bc10ec6a588a",
    "meetdavidwan/longformfact": "0525fb638db4b212b52250274e043323d172b6cd",
    "chaitanyamalaviya/ExpertQA": "1aa7ba81bd4c083c12ef1aa2fee338f6cb60fa87",
    "melaniesubbiah/storysumm": "73ae3bc103cdfd68806d709f1b1de14918e699f0",
    "huankoh/How-Far-are-We-from-Robust-Long-Abstractive-Summarization": "2ac7b955529a9e88033cea3fa38751100f0a29a5",
    "amazon-science/tofueval": "17555c5bfc27f95371fd82b2de7014d8e14e1024",
}
HF = "https://huggingface.co/datasets"
FINESUMFACT = ("https://media.githubusercontent.com/media/DISL-Lab/FineSumFact/"
               "4feae599c5bc00cb8254ff5035e5d8ea917bda90/dataset")  # stored with Git LFS
FILES = {  # path under data/raw: (address, sha256)
    "DISL-Lab__FineSumFact/dataset/human_label_test.json": (
        f"{FINESUMFACT}/human_label_test.json", "bd444518d40a2e2770bed80d911280f62cac65bd184d9b5fd925a64809779965"),
    "DISL-Lab__FineSumFact/dataset/human_label_train.json": (
        f"{FINESUMFACT}/human_label_train.json", "f52cd7378dffc2ff529a14c06ca9eb24ef69c277f07088d3032b4acdde2cefab"),
    "blattimer__ScreenEval/screen_eval.json": (
        f"{HF}/blattimer/ScreenEval/resolve/main/screen_eval.json",
        "973335e6a14096d5c3dfee7198632603717027e1947774f90c6ed1a64e8dfec8"),
    "circumstantial_inference/annotations.csv": (
        "https://raw.githubusercontent.com/sanjanaramprasad/circumstantial_inference/"
        "06e14ea91761d6397d5fc495060470befd7aea78/data/final_release_dataset.csv",
        "8bca4497746110be65cdaa2bb47b271a434e947caac74e5cfe43e8911982db1d"),
    "nbroad__mediasum/test.json": (
        f"{HF}/nbroad/mediasum/resolve/main/test.json",
        "136c241cdb4fba03395df259d1153d60a61fe274215e78ee1fc96211feff6cde"),
    "lytang__MeetingBank-transcript/test.csv": (
        f"{HF}/lytang/MeetingBank-transcript/resolve/main/test.csv",
        "9248c5d7e5036acc3fbe18ffde4b8c8a75b1e66a039b91c725f5b4bb9e062d14"),
    "731935354__Dia-Sum-Fact/annotations.json": (
        "https://raw.githubusercontent.com/731935354/Dia-Sum-Fact/HEAD/annotations.json",
        "e4b63635483d9e9c6c9474940ad16d09a1f8d0b478ab165dc4380846414eb6b0"),
}
ARXIV = "https://archive.org/download/armancohan-long-summarization-paper-code/arxiv-dataset.zip"


def clone(name, commit):
    path = RAW / name.replace("/", "__")
    if not path.exists():
        subprocess.run(["git", "clone", "--quiet", f"https://github.com/{name}", path], check=True)
    subprocess.run(["git", "-C", path, "checkout", "--quiet", commit], check=True)


def fetch(url, path, sha256=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"{path}: not the version used in the paper")


def longsum_documents(use_arxiv):
    """{"<corpus>:<id>": text} for the documents that LongSum annotates"""
    import pandas as pd
    from huggingface_hub import snapshot_download
    release = RAW / "huankoh__How-Far-are-We-from-Robust-Long-Abstractive-Summarization"
    text = (release / "robust_long_abstractive_human_annotation_dataset.jsonl").read_text()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    rows = [r for part in rows for r in part] if isinstance(rows[0], list) else rows
    wanted = {(r["dataset"], r["dataset_id"]) for r in rows}
    out, reports = {}, {}
    corpus = snapshot_download("launch/gov_report", repo_type="dataset", revision="refs/convert/parquet",
                               allow_patterns="plain_text/*", local_dir=RAW / "launch__gov_report")
    for path in sorted(Path(corpus).rglob("*.parquet")):
        table = pd.read_parquet(path, columns=["id", "document"])
        reports.update(zip(table.id, table.document))
    for corpus, i in sorted(wanted):  # "ID_GAO-19-329" is GAO_GAO-19-329 or CRS_GAO-19-329 in the corpus
        for key in (f"GAO_{i[3:]}", f"CRS_{i[3:]}"):
            if corpus == "GovReport" and key in reports:
                out[f"GovReport:{i}"] = reports[key]
    if use_arxiv:
        archive = RAW / "arxiv-dataset.zip"
        fetch(ARXIV, archive)
        papers = {i[3:]: i for corpus, i in wanted if corpus == "arXiv"}
        with zipfile.ZipFile(archive) as z:
            for split in ("test", "val", "train"):
                for line in z.open(f"arxiv-dataset/{split}.txt"):
                    m = re.search(r'"article_id":\s*"([^"]+)"', line[:200].decode("utf-8", "replace"))
                    if m and m.group(1) in papers:
                        out[f"arXiv:{papers[m.group(1)]}"] = " ".join(json.loads(line)["article_text"])
                if all(f"arXiv:{i}" in out for i in papers.values()):
                    break
    return out, len(wanted)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-arxiv", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for name, commit in REPOSITORIES.items():
        print(name, flush=True)
        clone(name, commit)
    for path, (url, sha256) in FILES.items():
        print(path, flush=True)
        fetch(url, RAW / path, sha256)
    documents, wanted = longsum_documents(not args.skip_arxiv)
    (RAW / "koh22_documents.json").write_text(json.dumps(documents, ensure_ascii=False), encoding="utf-8")
    print(f"LongSum: {len(documents)} of {wanted} documents")


if __name__ == "__main__":
    main()
