"""Print a compact comparison table of candidate result JSONs."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def main(argv):
    paths = []
    for a in argv:
        if any(ch in a for ch in "*?["):
            paths.extend(sorted(glob.glob(a)))
        else:
            paths.append(a)
    for p in paths:
        d = json.loads(Path(p).read_text())
        md = d.get("metadata", {})
        sc = d.get("scores_flat", {})
        acct = md.get("final_accounting_summary") or md.get("accounting") or {}
        g = d.get("guardrail", {})
        name = Path(p).stem
        mmlu = sc.get("mmlu_pro")
        n_q = ((d.get("results") or {}).get("mmlu_pro") or {}).get("count") or md.get("limit") or 2000
        mmlu_s = f"{mmlu:.4f} ({int(round(mmlu*n_q))}/{n_q})" if mmlu is not None else "-"
        lb = sc.get("livebench")
        lb_s = f"{lb:.4f}" if lb is not None else "-"
        cats = " ".join(f"{k.split('/')[-1][:4]}={sc[k]:.3f}" for k in sorted(sc) if k.startswith("livebench/"))
        stage_s = sum(sr.get("elapsed_s", 0.0) for sr in md.get("stage_reports", []))
        cp_red = 1.0 / acct["param_ratio"] if acct.get("param_ratio") else 0.0
        cb_red = 1.0 / acct["byte_ratio"] if acct.get("byte_ratio") else 0.0
        cb_gb = (acct.get("current_bytes") or 0) / 1e9
        cp_b = (acct.get("current_params") or 0) / 1e9
        bits = acct.get("bits_per_original_param", 0.0)
        vram = md.get("peak_vram_gb")
        print(f"{name}: pass={g.get('pass')} tier={g.get('tier')} MMLU={mmlu_s} LB={lb_s} | {cats}")
        print(f"   stored={cb_gb:.3f}GB ({cb_red:.2f}x smaller) params={cp_b:.3f}B ({cp_red:.2f}x fewer) bits/orig_param={bits:.2f} | stage_s={stage_s:.0f} peak_vram_GB={vram:.2f} total_s={md.get('elapsed_s', 0):.0f}")
        if g and not g.get("pass"):
            failed = {k: (round(v["baseline"], 4), round(v["new"], 4), round(v["limit"], 4)) for k, v in g.get("metrics", {}).items() if not v.get("pass")}
            print(f"   FAILED (base, new, limit): {failed}")
        ck = md.get("checkpoint_info") or d.get("checkpoint_info")
        if ck:
            print(f"   checkpoint: {ck['dir']} state_dict_file={ck.get('state_dict_file_bytes', 0)/1e9:.3f}GB accounting_bytes={ck.get('accounting_stored_bytes', 0)/1e9:.3f}GB")


if __name__ == "__main__":
    main(sys.argv[1:])
