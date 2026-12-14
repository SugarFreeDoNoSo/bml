"""Ephemeral worker entry point, one CPU thread and no graph access required."""
import gzip
import os
from pathlib import Path
import s3_artifacts as artifacts


def main():
    s3 = artifacts.client("us-east-2")
    bucket, run = os.environ["BUCKET"], os.environ["RUN"]
    os.environ["BMLX_WORKER_PROFILE"] = "worker-events"
    os.environ["BMLX_WORKER_PROFILE_LIMIT"] = "23040"  # (56+2*8) * 320
    artifacts.run(s3,bucket,"./worker",os.environ["PLANNER"])
    report, = Path.cwd().glob("worker-events.*")
    payload = report.read_bytes()
    artifacts.require(payload.endswith(b"COMPLETE\n"), "short profile")
    s3.put_object(Bucket=bucket, Key=f"results/{run}/{report.name}.gz",
                  Body=gzip.compress(payload, mtime=0))


if __name__=="__main__":
    main()
