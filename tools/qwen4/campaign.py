"""One disposable CPU task. Restore a pinned release and run paired local cases."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import layers
import profile_report
import replay
import s3_artifacts as store
import s3_graph
import suite_report


def restore(s3, bucket, release, directory):
    directory.mkdir()
    bank = release["bank"]
    root = directory/"experts"
    root.mkdir()
    prefix = f"q4/{bank}/"
    raw = s3.get_object(Bucket=bucket, Key=prefix+"manifest.json")["Body"].read(1048577)
    doc = store.validate(raw, bank, release["workers"])
    (root/"manifest.json").write_bytes(raw)
    (directory/"plan.json").write_text(json.dumps(dict(format="BMLXQ4G1", manifest=bank, workers=release["workers"])))

    def shard(item):
        start = time.monotonic()
        key = item["file"]
        h = hashlib.sha256()
        with s3.get_object(Bucket=bucket, Key=prefix+key)["Body"] as src, (root/key).open("xb") as dst:
            while block := src.read(store.CHUNK):
                h.update(block)
                dst.write(block)
                store.require(dst.tell() <= item["bytes"], "oversized bundle")
            store.require(dst.tell() == item["bytes"] and h.hexdigest() == item["sha256"], "bundle")
        return time.monotonic()-start

    begin = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        graph = pool.submit(s3_graph.restore, s3, bucket, release["graph"], bank, 3, directory, 4)
        reads = list(pool.map(shard, (p for group in doc["shards"] for p in group)))
        core = graph.result()
    store.require(store.sha((directory/"graph.dag").read_bytes()) == release["dag"], "program")
    core.rename(directory/"core.bmlx")
    return dict(wall_s=time.monotonic()-begin, bundles=len(reads), bank_get_sum_s=sum(reads))


def run(s3, bucket, tag, release):
    root = Path.cwd()
    summary = dict(cpu=next(line.split(":")[1].strip() for line in
                            Path("/proc/cpuinfo").read_text().splitlines() if "model name" in line),
                   release=release, cases={}, comparisons={})

    def upload(name, data):
        s3.put_object(Bucket=bucket, Key=f"results/{tag}/{name}", Body=data)

    def save():
        payload = json.dumps(summary, allow_nan=False, indent=2).encode()
        upload("summary.json", payload)
        Path("summary.json").write_bytes(payload)

    summary["restore"] = restore(s3, bucket, release, root/"model")
    save()
    command = [sys.executable, "resident.py", "stage-opt", "model", "--budget", str(19 << 30),
               "--core", release["core"], "--dag", release["dag"], "--bank", release["bank"]]
    def execute(name, cases, **options):
        begin = time.monotonic()
        log, err = Path(name+".log"), Path(name+".err")
        with log.open("xb") as stdout, err.open("xb") as stderr:
            p = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=700,
                               env=dict(os.environ, BMLX_CASES=cases, **options))
        upload(log.name, log.read_bytes())
        if p.returncode:
            upload(err.name, err.read_bytes()[-12000:])
            print(err.read_text(errors="replace")[-1800:], flush=True)
            p.check_returncode()
        summary["cases"][name] = dict(seconds=time.monotonic()-begin, cases=cases)
        if "BMLX_SERVICE" in options:
            import service_report
            report = service_report.parse(log.read_text())
            upload(name+".json", json.dumps(report, allow_nan=False).encode())
        elif "BMLX_REPLAY" not in options:
            summary["cases"][name]["timings"] = suite_report.summarize_suite(log.read_text())
        save()

    if tag=="isolation":
        import matmul_report
        store.require("BMLX_REFERENCE_MATMUL" not in os.environ,"conflicting kernel")
        targets=[root/str(t) for t in (2,4)]
        for target in targets:
            target.mkdir()
        for mode in ("on","off"):
            plan=root/f"{mode}.plan"
            plan.write_text("".join(
                f"{first} {width} 8 {folder.name} -1 {folder}/{mode}-{first}-{width}\n"
                for folder in targets for first,width in ((1,1),(2,1),(1,2),(1,4))))
            options=dict(BMLX_REPLAY_SERIES=str(plan), BMLX_REPLAY=str(root/"input.h1"),
                         BMLX_FIXED="1", BMLX_CONTEXT_LANES="4")
            if mode=="off":
                options["BMLX_REFERENCE_MATMUL"]="1"
            execute(mode,"",**options)
            calls = [line for line in (root/(mode+".err")).read_text().splitlines()
                     if line.startswith("SGEMM ")]
            store.require(calls and all(line.endswith("fallback="+str(int(mode=="off")))
                                        for line in calls),"missing kernel audit")
            summary["cases"][mode]["sgemm"]=calls
            save()
        for folder in targets:
            report=matmul_report.analyze(folder)
            upload(folder.name+".json",json.dumps(report,allow_nan=False).encode())
        return

    if tag.startswith("matrix"):
        import fork_matrix
        env, jobs, arrivals = fork_matrix.prepare(root, tag.endswith('-long'))
        summary["arrivals"] = arrivals
        cases = ";".join(f"1 {lanes} 8 8 1 {threads} 1"
                         for threads in (2,4) for lanes in (1,2,4))
        if (root/"loopback.py").exists():
            with open("loopback.log","xb") as out, open("loopback.err","xb") as err:
                proc = subprocess.Popen([sys.executable,"loopback.py",cases],stdout=out,
                                        stderr=err,start_new_session=True)
                try:
                    proc.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
            upload("loopback.log",Path("loopback.log").read_bytes())
            upload("loopback.err",Path("loopback.err").read_bytes()[-12000:])
            summary["loopback_status"] = proc.returncode
            save()
        with open("matrix.log","xb") as out, open("matrix.err","xb") as err:
            with subprocess.Popen(command,stdout=out,stderr=err,start_new_session=True,
                                  env=dict(os.environ,BMLX_CASES=cases,**env)) as job:
                delivered = 0
                start = time.monotonic()
                try:
                    while job.poll() is None:
                        if time.monotonic()-start>4250:
                            raise TimeoutError("matrix deadline")
                        completed = Path("matrix.log").read_text().count("REPLICAS ")
                        if completed>delivered:
                            upload("progress",Path("matrix.log").read_bytes())
                            for j in range(delivered,completed):
                                for path in root.glob(f"fork-{j}-*.log"):
                                    upload(path.name,path.read_bytes())
                                if jobs[j][0] in ("fixed","natural"):
                                    for path in root.glob(jobs[j][0]+"-text-*.txt"):
                                        upload(path.name,path.read_bytes())
                            delivered = completed
                        time.sleep(2)
                finally:
                    if job.poll() is None:
                        import signal
                        os.killpg(job.pid, signal.SIGKILL)
            proc = subprocess.CompletedProcess(command,job.returncode)
        for name in ("matrix.log","matrix.err"):
            upload(name,Path(name).read_bytes())
        proc.check_returncode()
        for path in root.glob("*-text-*.txt"):
            upload(path.name,path.read_bytes())
        result = fork_matrix.finish(root,Path("matrix.log").read_text(),jobs,upload)
        for i,item in result.items():
            upload(f"group-{i}.json",json.dumps(item,allow_nan=False).encode())
            summary["cases"][str(i)] = {k:v for k,v in item.items() if k not in ("service","cuts","cohorts")}
        save()
        return
    if Path("service_matrix.py").exists() and tag.startswith("service"):
        import service_matrix
        index, cases = service_matrix.prepare(root)
        summary["arrivals"] = cases
        save()
        execute("continuous", "", BMLX_FIXED="1", BMLX_SERVICE=index)
        execute("cohorts", ";".join(f"1 {lanes} 8 8 1 {threads} 1"
                                   for threads in (2,4) for lanes in (1,2,4)), BMLX_FIXED="1")
        return

    probes = []
    def probe(prompt, lanes, capture=True, threads=2):
        first = prompt if lanes == 1 else 1
        name = f"p{prompt}-b{lanes}-t{threads}" + ("" if capture else "-plain")
        probes.append(f"{first} {lanes} 8 {threads} {prompt if capture else -1} {root/name}")
        return name

    def diff(a, b, prompt, capture=True):
        key = f"{a}_vs_{b}"
        with open(a+".rp", "rb") as x, open(b+".rp", "rb") as y:
            result = replay.compare_streams(x, y, prompt)
        if capture:
            with open(a+".layers", "rb") as x, open(b+".layers", "rb") as y:
                result["layers"] = layers.compare(x, y, prompt, 8)
        upload(key+".json", json.dumps(result, allow_nan=False).encode())
        summary["comparisons"][key] = dict(first=result["first_difference"],
            choices=[[r[k]["selected"] for r in result["rows"]] for k in ("control","candidate")],
            layers=[[r["step"], r["first_residual"] and r["first_residual"]["layer"],
                     r["first_route"] and r["first_route"]["layer"]] for r in result.get("layers",[])])
        save()

    checks = []
    for target in (1, 2):
        own = probe(target, 1)
        for width in (2, 4):
            paired = probe(target, width)
            checks.append((own, paired, target))
            if width == 2:
                checks.append((paired, probe(target, width, False), target, False))
    Path("probes.txt").write_text("\n".join(probes)+"\n")
    try:
        execute("forced", "1 1 8 8 1 2 1", BMLX_REPLAY=str(root/"input.h1"),
                BMLX_REPLAY_SERIES=str(root/"probes.txt"))
        for check in checks:
            diff(*check)
    except (subprocess.CalledProcessError, ValueError) as exc:
        summary["probe_error"] = str(exc)
        save()
    # Verify each prefill policy separately before the longer measurements.
    for output in ("full","auxiliary","selective"):
        name = "output-"+output
        try:
            execute(name, "1 2 8 8 1 2 1", BMLX_FIXED="1", BMLX_OUTPUT=output)
        except subprocess.CalledProcessError as e:
            summary["cases"][name] = dict(error=e.returncode)
            save()
    for threads in (2, 4):
        cases = ";".join(f"1 2 {n} 8 1 {threads} 1" for n in (8,64,64,64))
        execute(f"timed-{threads}", cases, BMLX_FIXED="1")
        execute(f"prof-{threads}", cases, BMLX_FIXED="1", BMLX_PROFILE=str(root/"ops"))
        with open("ops") as f:
            stats = profile_report.summarize(f)
        upload(f"profile-{threads}.json", json.dumps(stats, allow_nan=False).encode())
        Path("ops").unlink()
        stats.pop("batches")
        summary[f"profile-{threads}"] = stats
        save()


if __name__ == "__main__":
    run(store.client("us-east-2"), os.environ["BUCKET"], os.environ["RUN"],
        json.loads(Path("release.json").read_text()))
