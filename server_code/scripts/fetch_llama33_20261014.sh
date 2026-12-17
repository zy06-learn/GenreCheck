#!/bin/bash
# Wait until HF account <your-hf-account> is granted meta-llama/Llama-3.3-70B-Instruct (polls every 10 min),
# then download the pinned revision with hash verification into methods_reproduction_20261013_v1/models.
cd ~/projects/summary-verification-benchmark
M=methods_reproduction_20261013_v1
REV=6f6073b423013f6a7d4d9f39144961bfbfbc386b
until envs/main/bin/python -c "from huggingface_hub import hf_hub_download; hf_hub_download('meta-llama/Llama-3.3-70B-Instruct', 'config.json', revision='$REV', local_dir='/tmp/l33_access_check')" >/dev/null 2>&1; do
  echo "$(date -u +%FT%TZ) no access yet"; sleep 600; done
echo "$(date -u +%FT%TZ) access granted, downloading"
python3 - <<'PY'
import json
m = json.load(open('methods_reproduction_20261013_v1/reports/model_manifest.json'))
one = {k: v for k, v in m.items() if v['repo'] == 'meta-llama/Llama-3.3-70B-Instruct'}
assert len(one) == 1, one.keys()
for v in one.values():
    v['uses'].append({'method': 'ecsp', 'repo': v['repo'], 'role': 'decontextualisation_llm',
                      'evidence': 'official ECSP code default (EDU_for_decontextualisation.py); user authorised 2026-10-14'})
json.dump(one, open('methods_reproduction_20261013_v1/reports/model_manifest_llama33_20261014.json', 'w'), indent=2)
PY
envs/main/bin/python -u $M/scripts/prepare_assets.py --phase weights --manifest $M/reports/model_manifest_llama33_20261014.json --status-file $M/reports/model_status_llama33_20261014.json --workers 1
echo "$(date -u +%FT%TZ) LLAMA33 DOWNLOAD DONE"
