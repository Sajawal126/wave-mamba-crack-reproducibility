#!/usr/bin/env python3
"""Standard-library-only consistency audit of the released Wave-Mamba evidence.
Usage: python scripts/verify_results.py [--data-root /path/to/CRACK500]
       [--checkpoints-root /path/to/WaveMamba_Structure_Runs]
No model inference is performed; checks independent arithmetic and SHA-256.
"""
import argparse, csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path

R=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()
def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def must(ok,msg):
    if not ok: raise AssertionError(msg)
def close(a,b,err=1e-11):
    return math.isclose(float(a),float(b),abs_tol=err,rel_tol=0)

def check_partition(stage,expected):
    directory=R/"results"/stage
    summary=rows(directory/"summary.csv")
    per=rows(directory/"per_image.csv")
    manifest=json.loads((directory/"manifest.json").read_text())
    must(len(summary)==6 and len(per)==6*expected,f"{stage} row counts")
    expected_keys={(v,seed) for v in ("B1","B2") for seed in (42,43,44)}
    actual={(x["variant"],int(x["seed"])) for x in summary}
    must(actual==expected_keys,f"{stage} model/seed roster")
    groups=defaultdict(list)
    for x in per:
        k=(x["variant"],int(x["seed"]))
        groups[k].append(x)
        n=[int(x[v]) for v in ("tp","fp","fn","tn")]
        must(sum(n)==65536,f"{stage}: non-256x256 record")
        d=n[0]+n[1]+n[2]
        if d: must(close(x["micro_iou"],n[0]/d),f"{stage}: image IoU inconsistent")
    foreground=[]
    for x in summary:
        k=(x["variant"],int(x["seed"]))
        group=groups[k]
        must(len(group)==expected,f"{stage} {k} image count")
        must(len({a["stem"] for a in group})==expected,f"{stage} {k} duplicate image")
        sums={v:sum(int(a[v]) for a in group) for v in ("tp","fp","fn","tn")}
        must(all(int(x[v])==sums[v] for v in sums),f"{stage} {k} confusion")
        must(int(x["empty_predictions"])==sum(int(a["empty_prediction"]) for a in group),
             f"{stage} {k} empty masks")
        a,b,c=(sums[v] for v in ("tp","fp","fn"))
        for metric,expected_value in (("micro_iou",a/(a+b+c)),
            ("micro_dice",2*a/(2*a+b+c)),("micro_precision",a/(a+b)),("micro_recall",a/(a+c))):
            must(close(x[metric],expected_value),f"{stage} {k} {metric}")
        must(close(x["threshold"],0.5),f"{stage} {k} threshold")
        foreground.append(a+c)
    must(len(set(foreground))==1,f"{stage}: GT differs across checkpoints")
    must(manifest["partition"] in stage,f"{stage}: stage mismatch")
    means={v:100*sum(float(x["micro_iou"]) for x in summary if x["variant"]==v)/3 for v in ("B1","B2")}
    return means,manifest

def verify_histories():
    root=R/"results"/"training_histories"
    files=sorted(root.rglob("history.jsonl"))
    must(len(files)==17,"Expected 17 training histories")
    total=0
    for f in files:
        data=[json.loads(s) for s in f.read_text(encoding='utf-8').splitlines() if s.strip()]
        expected=8 if "Frequency_Recovery" in str(f) else 16
        must(len(data)==expected,f"{f}: wrong epoch count")
        must([x["epoch"] for x in data]==list(range(1,expected+1)),f"{f}: epoch sequence")
        for x in data:
            v=x.get("validation",x)
            tp=v.get("TP",v.get("tp"));fp=v.get("FP",v.get("fp"));fn=v.get("FN",v.get("fn"))
            tn=v.get("TN",v.get("tn"))
            must(tp+fp+fn+tn==348*256*256,"History pixel denominator")
            must(close(v["crack_iou"],tp/(tp+fp+fn)),"History IoU")
            total+=1
    must(total==200,f"Expected 200 history records, found {total}")
    return len(files),total

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root",type=Path,help="Optional CRACK500 directory with actual crop ZIPs")
    ap.add_argument("--checkpoints-root",type=Path,help="Optional directory with six original run folders")
    args=ap.parse_args()
    src=R/"src"/"Structure_WaveMamba_B0_B3"/"main.py"
    expected=(R/"checksums"/"expected_model_source_sha256.txt").read_text().strip()
    must(sha(src)==expected,"Source model SHA-256 mismatch")
    val,vmanifest=check_partition("crack500_validation",348)
    test,tmanifest=check_partition("crack500_test",1124)
    n,e=verify_histories()
    must(vmanifest["architecture_sha256"]==tmanifest["architecture_sha256"]==expected,
         "Validation/test architecture fingerprint mismatch")
    if args.data_root:
        for stage,m in (("val",vmanifest),("test",tmanifest)):
            filepath=args.data_root/(stage+"crop.zip")
            must(filepath.is_file() and sha(filepath)==m["dataset_sha256"],
                 f"{stage}: dataset missing or fingerprint mismatch")
    if args.checkpoints_root:
        cp=json.loads((R/"checksums"/"expected_local_checkpoint_sha256.json").read_text())
        for stem,h in cp.items():
            p=args.checkpoints_root/stem/"best_val.pth"
            must(p.is_file() and sha(p)==h,f"Missing/mismatched checkpoint: {stem}")
    print("PASS: model-source fingerprint; six validation and six test runs")
    print(f"PASS: {n} histories / {e} epoch records")
    print("Three-seed foreground micro-IoU (%)")
    for v in ("B1","B2"):
        print(f"{v}: validation {val[v]:.4f}; test {test[v]:.4f}")
    print("Note: This audit is arithmetic/hash verification, NOT a retraining demonstration.")
if __name__=="__main__":
    main()
