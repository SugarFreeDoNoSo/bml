"""Launch one graph worker or a pair. Weight download happens in each child."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

if __package__:
    from .s3_artifacts import client
    from .s3_graph import restore
else:
    from s3_artifacts import client
    from s3_graph import restore


def worker(args):
    env = os.environ
    stage = int(env["BMLX_STAGE"])
    folder = Path(env["BMLX_WORKDIR"])
    path = restore(client(args.region), args.bucket, args.release,
                   env["BMLX_S3_MANIFEST_SHA256"], stage, folder,
                   int(env["BMLX_GRAPH_READERS"]) if "BMLX_GRAPH_READERS" in env else None,
                   env.get("BMLX_GRAPH_CACHE"))
    env["BMLX_PROGRAM"] = str(folder/"graph.dag")
    binary = Path(args.binary).resolve()
    if stage == 2:
        os.chdir(folder)
    os.execv(binary, [str(binary), str(path), *map(str, args.fds)])


def launch(args):
    pair = args.mode == "pair"
    with ExitStack() as stack:
        channel = [stack.enter_context(s) for s in socket.socketpair()] if pair else []
        children = []
        try:
            for i, stage in enumerate((1, 2) if pair else (3,)):
                work = stack.enter_context(tempfile.TemporaryDirectory(dir=str(Path.cwd())))
                env = dict(os.environ, BMLX_STAGE=str(stage), BMLX_WORKDIR=work)
                fds = list(args.fds)
                if pair:
                    peer = channel[i].fileno()
                    fds.append(peer)
                    env["BMLX_PEER"] = str(peer)
                log = stack.enter_context(open("second.log", "w")) if stage == 2 else None
                children.append(subprocess.Popen([sys.executable, __file__, "--child", *sys.argv[1:]],
                                                  pass_fds=fds, env=env, stdout=log))
            for sock in channel:
                sock.close()
            for fd in args.fds:
                os.close(fd)
            return max(int(p.wait() != 0) for p in children)
        finally:
            for p in children:
                if p.poll() is None:
                    p.kill()
                    p.wait()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--region", default="us-east-2")
    cli.add_argument("bucket")
    cli.add_argument("release")
    cli.add_argument("mode", choices=["single", "pair"])
    cli.add_argument("binary")
    cli.add_argument("fds", type=int, nargs="+")
    args = cli.parse_args()
    if args.child:
        worker(args)
    sys.exit(launch(args))
