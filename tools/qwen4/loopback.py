"""Single-task B control. Use the exact same files as resident mode C."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

if __package__:
    from . import s3_artifacts as store, planner
else:
    import s3_artifacts as store, planner


class Local:
    def __init__(self, root, bank):
        self.root = root
        self.prefix = f"q4/{bank}/"

    def get_object(self,Bucket,Key):
        name = Key.removeprefix(self.prefix)
        store.require(Bucket=="local" and Key.startswith(self.prefix) and Path(name).name==name
                      and name not in ("",".",".."),"unexpected key")
        path = self.root/name
        return dict(ContentLength=path.stat().st_size, Body=path.open("rb"))


def run(root, cases):
    data = root/"model"
    plan = json.loads((data/"plan.json").read_bytes())
    local = Local(data/"experts",plan["manifest"])
    address = "127.0.0.1"
    os.environ.update(BMLX_STAGE="3",BMLX_PROGRAM=str(data/"graph.dag"),BMLX_FIXED="1")
    with ThreadPoolExecutor(plan["workers"]) as pool:
        tasks = [pool.submit(store.run,local,"local",str(root/"worker"),address)
                 for _ in range(plan["workers"])]
        result = planner.launch(plan,cases,[root/"stage-opt",data/"core.bmlx"], (address,19482))
        for task in tasks:
            task.result()
        return result


if __name__=="__main__":
    sys.exit(run(Path.cwd(),sys.argv[1]))
