"""Run the local Windows benchmark, recording each completed trial immediately."""
import json, subprocess, sys
from pathlib import Path
models={"bonsai":"Ternary-Bonsai-2.5-27B-Q2_0.gguf","qwen":"Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"}
tag,model,*args=sys.argv[1:]
cmd=['.\\bench.exe',str(Path('model')/models[model]),*args]
Path(tag+'.cmdline.txt').write_text(subprocess.list2cmdline(cmd)+'\n')
with open(tag+'.err','wb') as log,open(tag+'.jsonl','wb') as out:
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log) as proc:
        for line in proc.stdout:
            out.write(line)
            out.flush()
            row=json.loads(line)
            print(row["variant"],row["rep"],row["tps"],row["peak_ws"],flush=True)
        if proc.wait():
            raise SystemExit(f'Error {proc.returncode} in {tag}, see {tag}.err')
rows=[json.loads(line) for line in Path(tag+'.jsonl').read_text().splitlines()]
if len(rows)!=1+int(args[3])*(len(args)-4):raise SystemExit("Incomplete panel")
if any(row["ids"]!=rows[0]["ids"] for row in rows):raise SystemExit('Token mismatch')
print('All token IDs match')
