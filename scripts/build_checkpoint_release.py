#!/usr/bin/env python3
"""Create a separate checkpoint ZIP from the user's local weights after hash checks.
This utility does NOT upload anything, modify checkpoints, or grant publishing rights.
"""
import argparse,hashlib,json,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs-root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists(): raise SystemExit("REFUSING to overwrite: "+str(args.output))
    expected=json.loads((R/"checksums"/"expected_local_checkpoint_sha256.json").read_text())
    weights=[]
    for name,sha in sorted(expected.items()):
        p=args.runs_root/name/"best_val.pth"
        if not p.is_file():raise SystemExit("Missing "+str(p))
        seen=digest(p)
        if seen!=sha:raise SystemExit(f"SHA256 mismatch for {name}: {seen} != {sha}")
        weights.append((name,p,seen))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for name,p,hashvalue in weights:
            z.write(p,f"checkpoints/{name}/best_val.pth")
        z.writestr("CHECKPOINT_SHA256.json",json.dumps(expected,indent=2))
        z.writestr("PLEASE_READ.txt",
                   "These weights were created locally after SHA-256 checks. "
                   "Confirm you have the rights and approvals to publish them. "
                   "Keep checkpoint licensing separate from the source code.\\n")
    print("Built LOCAL checkpoint package only:",args.output)
    print("No upload has occurred. Verify distribution rights before publishing.")
if __name__=="__main__":main()
