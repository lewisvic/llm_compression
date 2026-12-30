import os, sys, time
os.environ.setdefault("HF_HOME", "/workspace/qwen_compression/models/.hf_home")
from huggingface_hub import snapshot_download
repo = sys.argv[1]
local = sys.argv[2]
t0 = time.time()
p = snapshot_download(repo_id=repo, local_dir=local, max_workers=8)
print("downloaded", repo, "to", p, "in", round(time.time()-t0,1), "s")
