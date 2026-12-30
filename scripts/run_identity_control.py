"""Save a no-op compressed checkpoint of the original model and evaluate via eval_compressed."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness.pipeline import load_model_for_compression, save_compressed_checkpoint

out_ckpt = sys.argv[1]
model_path = sys.argv[2] if len(sys.argv) > 2 else "models/Qwen3.5-4B"
device = sys.argv[3] if len(sys.argv) > 3 else "cuda:0"
m = load_model_for_compression(model_path, dtype="bfloat16", device_map=device)
save_compressed_checkpoint(m, out_ckpt, extra={"identity_control": True})
print("saved identity checkpoint to", out_ckpt, flush=True)
