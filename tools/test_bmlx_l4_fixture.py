"""Offline acceptance of complete CUDA input packages using a separate NumPy decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from bmlx_l4 import FIELDS, SPEC, sha


def verify(root):
    cases = json.loads((SPEC/"layer-results.json").read_text())["examples"]
    manifest = (SPEC/"l4-fixtures.sha256").read_text().splitlines()
    assert len(cases) == len(manifest) == 2
    for i, line in enumerate(manifest):
        digest, name = line.split()
        path = root/name
        assert sha(path) == digest
        with np.load(path,allow_pickle=False) as data:
            x = data["x"]
            expected = data["expected"]
            assert hashlib.sha256(expected.tobytes()).hexdigest() == cases[i]["reference_sha256"]
            v = x*data["norm"]/np.sqrt(np.mean(x*x)+np.float32(1e-5))
            logits = data["router"]@v+data["bias"]
            rank = np.argsort(-logits,kind="stable")[:4]
            np.testing.assert_array_equal(rank,cases[i]["route"])
            mix = np.exp(logits[rank]-max(logits[rank]))
            mix /= mix.sum()
            out = x.copy()
            table = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype="f4")
            matrix_bytes = 0
            packed_planes = 0
            bias_bytes = 0
            for e,c in zip(rank,mix):
                a = v
                for p in FIELDS:
                    key = f"{e}_{p}_"
                    b = data[key+"blocks"].reshape(-1,16)
                    codes = np.stack((b&15,b>>4),axis=-1)
                    exp = data[key+"scales"].astype(int).reshape(-1,1,1)-127
                    w = np.ldexp(table[codes],exp).reshape(-1,2880)
                    matrix_bytes += w.nbytes
                    packed_planes += b.nbytes+data[key+"scales"].nbytes
                    bias_bytes += data[key+"bias"].nbytes
                    z = w@a+data[key+"bias"]
                    if p == FIELDS[0]:
                        g = np.minimum(z[::2],7)
                        a = g*np.exp(-np.logaddexp(0.,-1.702*g))*(1+np.clip(z[1::2],-7,7))
                    else:
                        out += c*z
            assert (matrix_bytes,packed_planes,bias_bytes)==(398131200,52876800,138240)
            for offset in (0,x):
                np.testing.assert_allclose(out-offset,expected-offset,atol=.001,rtol=.01)
            print("verified packed input",i,"max error",abs(out-expected).max())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    verify(parser.parse_args().root)
