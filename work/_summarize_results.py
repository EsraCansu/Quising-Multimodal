import json, sys
from pathlib import Path
import pandas as pd

out, seed = Path(sys.argv[1]), sys.argv[2]
M = out / "metrics"
cols = ["accuracy", "precision", "recall", "f1", "pr_auc", "fpr", "macro_f1"]
rows = []
def add(name, block):
    t = (block or {}).get("test", {})
    for tau in ("tau_0.5", "tau_star"):
        if tau in t and isinstance(t[tau], dict):
            rows.append({"model": name, "threshold": tau, **{c: t[tau].get(c) for c in cols}})
for f in sorted(M.glob(f"*_s{seed}.json")):
    if f.stem.startswith(("bootstrap_", "pretrain_checks", "controls_")):
        continue
    try:
        j = json.loads(f.read_text(encoding="utf-8"))
    except Exception as e:
        print("okunamadi:", f, e); continue
    if "test" in j: add(f.stem, j)
    for k in ("soft_voting", "mlp", "lr_stacker"):
        if isinstance(j.get(k), dict): add(f"{f.stem}:{k}", j[k])

pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
if rows:
    df = pd.DataFrame(rows)
    df.to_csv(out / "results_summary.csv", index=False)
    print("\n=== TEST METRIKLERI (results_summary.csv) ===")
    print(df.round(4).to_string(index=False))
else:
    print("Henuz metrik dosyasi yok:", M)

for f in sorted(M.glob(f"bootstrap_*_s{seed}.json")):
    print(f"\n=== {f.name} ===\n" + f.read_text(encoding="utf-8")[:4000])
for name in ("random_split_domain_leak.json", "dedup_log.json"):
    f = out / name
    if f.exists(): print(f"\n=== {name} ===\n" + f.read_text(encoding="utf-8")[:2000])
for f in sorted(M.glob("e5_*.csv")):
    print(f"\n=== {f.name} ===\n" + pd.read_csv(f).round(4).to_string(index=False))
