"""Download Qwen/Qwen3.8-27B (pinned revision) into models/prepared/<org>__<name>/<rev>/ (2026-11-22, round-2 user decision)."""
from huggingface_hub import snapshot_download
REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
p = snapshot_download("Qwen/Qwen3.8-27B", revision=REV,
                      local_dir=f"models/prepared/Qwen__Qwen3.8-27B/{REV}", max_workers=8)
print("DONE", p, flush=True)
