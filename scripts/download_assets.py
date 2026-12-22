"""Download the verifiers: model weights into models/ and the official code into third_party/.

  python scripts/download_assets.py                        # everything
  python scripts/download_assets.py --only AlignScore roberta   # names that contain one of the words

Every model and repository is pinned to the revision used in the paper.
"""
import argparse
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ("tals/albert-xlarge-vitaminc-mnli", "3082ba54344bd9ddada2be1c5e9b4131721d2a5d"),
    ("manueldeprada/FactCC", "c7b3148015d4ddc263f6e2acb2689e90ac061669"),
    ("lytang/MiniCheck-RoBERTa-Large", "74c8919647e61ed0f71bc177d94f10930f090068"),
    ("lytang/MiniCheck-DeBERTa-v3-Large", "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb"),
    ("lytang/MiniCheck-Flan-T5-Large", "96eafd01cee2d16cf81aaa2fb226b14f422a37b3"),
    ("bespokelabs/Bespoke-MiniCheck-7B", "1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8"),
    ("yaxili96/FactCG-DeBERTa-v3-Large", "0430e3509dbd28d2dff7a117c0eae25359ff3e80"),
    ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"),
    ("FacebookAI/roberta-large", "722cf37b1afa9454edce342e7895e588b6ff1d59"),
    ("yzha/AlignScore", "8509e78d25bb914939fc585c626500c9b2944249"),
    ("vectara/hallucination_evaluation_model", "8e4a2e6e96c708cc76c2344f7e4757df2515292c"),  # HHEM-2.1-Open
    ("vectara/hallucination_evaluation_model", "58383384656cbaec2949a75a41f20e891e90a73b"),  # HHEM-1.0-Open
    ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"),
    ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
]
CODE = [
    ("tingofurro/summac", "c1f3da93cd074c24d8033eb27a88b5a7cc5c08fa"),
    ("Liyan06/MiniCheck", "b58b9fa69acbd1015ec970fa65dd752413a053d2"),
    ("derenlei/FactCG", "41f185413312ed9b3904ec03963fe899693498e0"),
    ("yuh-zha/AlignScore", "a0936d5afee642a46b22f6c02a163478447aa493"),
    ("HJZnlp/Infuse", "fa176ba801fca785a9c1ae1b157cbd7a19696fba"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=[""])
    args = ap.parse_args()
    chosen = lambda name: any(word.lower() in name.lower() for word in args.only)
    for name, commit in CODE:
        if chosen(name):
            path = ROOT / "third_party" / name.replace("/", "__")
            if not path.exists():
                subprocess.run(["git", "clone", "--quiet", f"https://github.com/{name}", path], check=True)
            subprocess.run(["git", "-C", path, "checkout", "--quiet", commit], check=True)
            print(path)
    for name, revision in MODELS:
        if chosen(name):
            print(snapshot_download(name, revision=revision,
                                    local_dir=ROOT / "models" / name.replace("/", "__") / revision))


if __name__ == "__main__":
    main()
