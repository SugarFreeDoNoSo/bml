from download import download,qwen
from pathlib import Path
for line,size in zip((Path(__file__).resolve().parents[1] / 'qwen4' / 'weights.sha256').read_text().splitlines(),[10948032,27989660224,4897230240],strict=True):
    sha,name=line.split()
    download(qwen,name,size,sha,6)
