"""Fixed arrivals in scheduler rounds. All prompts come from the public pilot."""
from pathlib import Path

TRACES = {
    "simultaneous": [(0,1,20,-1,"a"), (0,2,6,-1,"a"), (0,3,4,-1,"b"), (0,1,4,-1,"a")],
    "staggered": [(0,1,20,-1,"a"), (4,2,6,-1,"a"), (8,3,4,-1,"b"), (9,1,4,-1,"a")],
    "burst": [(0,1,20,-1,"a"), (3,2,8,5,"a"), (3,3,6,-1,"b"), (3,1,4,-1,"a"),
              (3,4,4,-1,"a"), (3,2,3,-1,"a"), (3,1,3,-1,"b")],
    "prefix": [(0,1,4,-1,"a"), (0,1,4,-1,"b"), (0,1,4,-1,"a"), (0,1,4,-1,"b")],
}


def prepare(root):
    cases = [(pattern, chunk, 0) for chunk in (4,8,16,32)
             for pattern in ("simultaneous","staggered","burst")]
    cases += [("prefix",8,mib) for mib in (0,128,512)]
    paths = []
    for i, (name, chunk, mib) in enumerate(cases):
        path = root/f"service-{i}.txt"
        path.write_text(f"2 3 64 {chunk} 4 {mib}\n" +
                        "".join(" ".join(map(str,row))+"\n" for row in TRACES[name]))
        paths.append(str(path.resolve()))
    index = root/"service-list"
    index.write_text("\n".join(paths)+"\n")
    return "@"+str(index.resolve()), cases


if __name__ == "__main__":
    print(prepare(Path.cwd())[0])
