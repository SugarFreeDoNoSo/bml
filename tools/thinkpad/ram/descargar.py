"""Fetch two pinned Qwen3.5 text GGUFs with range checks and SHA-256."""
from pathlib import Path
import sys,os
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
from download import download
sources=[
    ('4B','e87f176479d0855a907a41277aca2f8ee7a09523',2590430368,'27caeb0e4b999d92ce0a9fdbdd1a7ba5112908d9de125645883732274be2ea77'),
    ('9B','3885219b6810b007914f3a7950a8d1b469d598a5',5394097376,'023713a5240bf58a84d2890a30deb2e0485abb5b9b9c33ba67596e9248b35f80')]
if __name__=='__main__':
    for label,rev,length,sha in sources:
        model='Qwen3.5-'+label
        download(f'unsloth/{model}-GGUF/resolve/{rev}/',f'{model}-Q4_K_S.gguf',length,sha,5)
