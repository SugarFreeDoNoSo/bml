import os
import socket
import sys
import threading
import unittest
from unittest.mock import patch

from qwen4 import planner, s3_artifacts as store


class Scheduler(unittest.TestCase):
    plan = dict(workers=4, manifest="a"*64, format="BMLXQ4G1")
    cases = "1 2 8 8 1 2 1;1 2 64 8 1 2 1"

    def test_reject_before_listening(self):
        with patch.object(socket, "create_server") as listen:
            for bad in ("", "4 2 64 8 1 2 1", "1 1 2049 1 1 1 1",
                        "1 2 8 8 0 2 1", "1 2 8 8 1 2 1;", ";".join([self.cases]*17)):
                with self.assertRaises(ValueError):
                    planner.launch(self.plan, bad, [])
            for bad in (dict(workers=3), dict(manifest="a"*63), dict(format="GGUF")):
                with self.assertRaises(ValueError):
                    planner.launch({**self.plan, **bad}, self.cases, [])
            with patch.dict(os.environ, BMLX_S3_MANIFEST_SHA256="b"*64):
                with self.assertRaises(ValueError):
                    planner.launch(self.plan, self.cases, [])
            listen.assert_not_called()

    def test_overlap_and_partial_failure(self):
        # The child represents the graph loader and cannot enter inference
        # until the graph and all four worker receipts are present.
        script = """
import os,socket,sys,time
assert float(os.environ['BMLX_PRELOAD_START']) <= time.monotonic()
clients=[socket.socket(fileno=int(i)) for i in sys.argv[2:]]
if sys.argv[1]=='graph-failure': sys.exit(2)
if sys.argv[1]=='bank-first': time.sleep(.1)
for c in clients:
    if c.recv(1)!=b'R': sys.exit(3)
for c in clients: c.sendall(b'G')
"""
        for mode, expected in (("bank-first",0),("graph-first",0),("bank-failure",3),("graph-failure",2)):
            with self.subTest(mode=mode), socket.create_server(("127.0.0.1",0)) as server:
                clients = [socket.create_connection(server.getsockname(),timeout=4) for _ in range(4)]
                for client in clients:
                    self.addCleanup(client.close)
                status = []
                with patch.object(socket,"create_server",return_value=server), \
                        patch.dict(os.environ, BMLX_PRELOAD="1"):
                    t = threading.Thread(target=lambda: status.append(planner.launch(
                        self.plan,self.cases,[sys.executable,"-c",script,mode])))
                    t.start()
                    for c in clients:
                        store.read_exact(c,32)
                        self.assertEqual(store.read_exact(c,64),b"a"*64)
                    if mode == "graph-first":
                        self.assertTrue(t.is_alive())
                    if mode == "bank-failure":
                        clients[0].shutdown(socket.SHUT_WR)
                    elif mode != "graph-failure":
                        for c in clients:
                            c.sendall(b"R")
                        for c in clients:
                            self.assertEqual(c.recv(1),b"G")
                    t.join(5)
                    self.assertEqual(status,[expected])
                    for c in clients:
                        self.assertEqual(c.recv(1),b"")
                        c.close()

    def test_socket_handoff(self):
        script = """
import os, socket, sys
assert os.environ["BMLX_CASES"] == sys.argv[1]
assert len(sys.argv) == 6
for fd in sys.argv[2:]:
    with socket.socket(fileno=int(fd)) as conn:
        conn.sendall(os.environ["BMLX_S3_MANIFEST_SHA256"].encode())
        assert conn.recv(2) == b"ok"
"""
        with socket.create_server(("127.0.0.1", 0), backlog=4) as server:
            server.settimeout(5)
            address = server.getsockname()
            clients = [socket.create_connection(address, timeout=5) for _ in range(4)]
            for client in clients:
                self.addCleanup(client.close)
            status = []
            with patch.object(socket, "create_server", return_value=server), \
                    patch.dict(os.environ, BMLX_S3_MANIFEST_SHA256="a"*64):
                thread = threading.Thread(target=lambda: status.append(
                    planner.launch(self.plan, self.cases, [sys.executable, "-c", script, self.cases])))
                thread.start()
                for slot, conn in enumerate(clients):
                    header = store.read_exact(conn, store.HEADER.size)
                    self.assertEqual(store.HEADER.unpack(header),
                                     (store.MAGIC, store.VERSION, store.READY, slot, 1, 0, 4, 0))
                    self.assertEqual(store.read_exact(conn, 64), b"a"*64)
                    conn.sendall(b"ok")
                    self.assertEqual(conn.recv(1), b"")
                thread.join(5)
                self.assertEqual(status, [0])


class PairedTraces(unittest.TestCase):
    def test_same_outputs_and_denominator(self):
        from pathlib import Path
        from qwen4.compare_full import compare

        root = Path(__file__).resolve().parents[1]/"openspec/changes/qwen4-bmlx-16/full"
        control = (root/"control.txt").read_text()
        graph = (root/"graph.txt").read_text()
        summary = compare(control, graph)
        for key in ("control", "graph"):
            self.assertEqual(summary[key]["decode_tokens"], 384)
            self.assertEqual(summary[key]["output_ids"], 390)
            self.assertEqual(len(summary[key]["trial_tps"]), 3)
            self.assertAlmostEqual(summary[key]["decode_s"]*summary[key]["decode_tps"], 384)
        with self.assertRaises(ValueError):
            compare(control, graph.replace(" ids=", " ids=0,", 1))
        with self.assertRaises(ValueError):
            compare(control, graph.replace(" masked=0", " masked=1", 1))
