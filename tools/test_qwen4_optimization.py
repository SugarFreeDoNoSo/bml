import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qwen4 import decision, layers, profile_report, resident, s3_artifacts, suite_report
from qwen4.evidence import ARCHIVE, PLAN


class Decisions(unittest.TestCase):
    def test_budget_and_verified_close(self):
        plan = json.loads((PLAN.parent/"ceiling.json").read_text())
        self.assertLess(float(decision.budget(plan)["hourly"]), 5)
        for changes in ({"remaining": ".01"}, {"deadline_s": 0}, {"quota_verified": False},
                        {"hourly":dict(plan["hourly"],compute=5)}, {"hourly":{}}):
            with self.assertRaises(ValueError):
                decision.budget(dict(plan, **changes))
        receipts = [dict(id=r, state="removed", verified=True) for r in plan["inventory"]]
        self.assertTrue(decision.closed(plan, receipts))
        self.assertFalse(decision.closed(plan, receipts[:-1]))
        self.assertFalse(decision.closed(plan, receipts+[receipts[0]]))
        receipts[0]["verified"] = False
        self.assertFalse(decision.closed(plan, receipts))

    def test_independent_pairs(self):
        def arm(name, speed):
            return dict(deployment=name, p95=.25, parity=True,
                        warm=[dict(decode=100, decode_s=s/speed, prefill_s=3, first=2)
                              for s in (10,15,5)])
        pairs = [dict(A=arm(f"a{i}",1), B=arm(f"b{i}",1.2), matched=True, complete=True,
                      order="BA" if i%2 else "AB") for i in range(5)]
        rates = decision.rates(pairs[0]["A"]["warm"])
        self.assertEqual(rates["tps"], 10)
        self.assertAlmostEqual(rates["all_tps"], 306/39)
        self.assertEqual(decision.pairs(pairs)["decision"], "eligible")
        self.assertEqual(decision.pairs(pairs[:4])["decision"], "inconclusive")
        for k, v, status in (("complete", False, "inconclusive"), ("matched", False, "inconclusive"),
                             ("order", "BA", "inconclusive")):
            broken = copy.deepcopy(pairs)
            broken[0][k] = v
            self.assertEqual(decision.pairs(broken)["decision"], status)
        pairs[0]["B"]["parity"] = False
        self.assertEqual(decision.pairs(pairs)["decision"], "reject")


class LayerProbe(unittest.TestCase):
    def test_logical_layers_cross_physical_rows(self):
        def fake(slot, changed):
            raw = io.BytesIO()
            for step in range(2):
                for layer in range(2):
                    raw.write(f"X 2 {step} {layer} {slot}\n".encode())
                    raw.write((np.arange(8,dtype="<i4")+int(changed and layer==1)).tobytes())
                    raw.write(f"T 2 {step} {layer} {slot}\n".encode())
                    raw.write(np.full(8192, float(changed and step==1), dtype="<f4").tobytes())
            return raw.getvalue()+b"COMPLETE\n"
        a,b = fake(0,False),fake(1,True)
        rows = layers.compare(io.BytesIO(a),io.BytesIO(b),2,1,stop=2)
        self.assertIsNone(rows[0]["first_residual"])
        self.assertEqual(rows[0]["first_route"]["layer"], 1)
        self.assertEqual(rows[1]["first_residual"]["layer"], 0)
        self.assertEqual(rows[1]["outside_tolerance"], 0)
        for broken in (b[:-1], b.replace(b"T 2 1 1 ", b"T 2 1 0 "), b+b"extra"):
            with self.assertRaises(ValueError):
                layers.compare(io.BytesIO(a),io.BytesIO(broken),2,1,stop=2)

    def test_exclusive_intervals(self):
        events = ["OP 1 0 1 1 2 MUL_MAT x", "OP 1 0 1 3 4 MUL_MAT y",
                  "BATCH 1 0 1 1 5 0 1 320 2 3 4 5", "COMPLETE"]
        result = profile_report.summarize(events)
        self.assertEqual(result["uncovered_s"], 2)
        self.assertEqual(result["by_op_s"], {"MUL_MAT":2})
        for bad in (events[:-1], [events[0],events[0],*events[2:]]):
            with self.assertRaises(ValueError):
                profile_report.summarize(bad)

    def test_cropped_coverage(self):
        log = (ARCHIVE/"ids.txt").read_text()
        for mode, f in (("selective",2),("auxiliary",8)):
            sections = log.splitlines()
            for i, row in enumerate(sections):
                if row.startswith("MEASURE "):
                    head, tail = row.split("calls=")
                    first, rest = tail.split(",",1)
                    n = 16 if "id=0 " in head else 128
                    calls = int(first)-8*(56-f)
                    cid = row.split()[1]
                    rows = [56+n]*39+[f+n]
                    cover = f"COVER {cid} output={mode} projected={f} rows="+",".join(map(str,rows))
                    sections[i] = f"{cover}\n{head}calls={calls},{rest}"
            altered = "\n".join(sections)
            self.assertEqual(suite_report.summarize_suite(altered)[0]["projected"], f)
            with self.assertRaisesRegex(ValueError, "layer coverage"):
                suite_report.summarize_suite(altered.replace("rows=72,72,", "rows=71,73,",1))


class Resident(unittest.TestCase):
    def test_seal_only_after_every_verified_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            for i in range(4):
                data = s3_artifacts.HEADER.pack(s3_artifacts.MAGIC,2,8,i,0,0,1,96)+bytes(96)
                (path/f"w{i}-0.bmlx").write_bytes(data)
            digest = s3_artifacts.seal(path,4)
            doc = s3_artifacts.validate((path/"manifest.json").read_bytes(),digest,4)
            sink = io.BytesIO()
            resident.stream_bank(path,doc,digest,512,sink)
            self.assertTrue(sink.getvalue().endswith(digest.encode()))
            with self.assertRaises(ValueError):
                resident.stream_bank(path,doc,digest,511,io.BytesIO())
            for damaged in (data[:-1],data[:-1]+b"1",(path/"w0-0.bmlx").read_bytes()):
                (path/"w3-0.bmlx").write_bytes(damaged)
                failed = io.BytesIO()
                with self.assertRaises(ValueError):
                    resident.stream_bank(path,doc,digest,512,failed)
                self.assertFalse(failed.getvalue().endswith(digest.encode()))


class ServiceAndLayout(unittest.TestCase):
    def test_queue_delay_is_in_first_token_and_rejections_are_counted(self):
        from qwen4 import service_report
        log = """SERVICE trial=0 slots=1 chunk=4 threads=2 budget=0 requests=3 seconds=10 hits=0 cache_bytes=0 evictions=0
RESPONSE id=0 prompt=1 slot=0 generation=1 result=limit limit=3 arrival=0 admit=1 ids=1,2,3, times=2,3,5,
RESPONSE id=1 prompt=0 slot=0 generation=2 result=cancelled limit=3 arrival=1 admit=5 ids=1, times=8,
RESPONSE id=2 prompt=1 slot=-1 generation=0 result=rejected limit=3 arrival=2 admit=-1 ids= times=
COMPLETE"""
        result, = service_report.parse(log)
        self.assertEqual(result["rows"][0]["ttft_s"], 2)
        self.assertEqual(result["rows"][0]["p95_s"], 2)
        self.assertEqual(result["rows"][1]["queue_s"], 4)
        self.assertEqual(result["completed_tokens_per_s"], .3)
        for a, b in [("generation=2","generation=1"),("3,5,","3,2,"),("requests=3","requests=4"),
                     ("times=8,","times=nan,"),("ids=1,2","ids=-1,2"),("COMPLETE","")]:
            with self.assertRaises(ValueError):
                service_report.parse(log.replace(a,b))

    def test_geometry_roundtrip_and_invalid_release(self):
        from qwen4 import geometry
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"q"
            data = bytes(range(217))
            src.write_bytes(data)
            key = s3_artifacts.sha(data)
            spans = [(3,0,20),(1,20,101),(2,101,190),(1,190,217)]
            for cap in (64,128,256):
                for mode in (True,False):
                    result = geometry.evaluate(src,key,spans,cap,mode)
                    self.assertEqual(result["restored"], key)
                    if mode:
                        self.assertEqual(sum(result["stage_bytes"]), len(data)+20)
            for bad in ([(3,0,220)],[(1,1,217)],[(0,0,217)]):
                with self.assertRaises(ValueError):
                    geometry.layout(bad,len(data),64,True)
            with self.assertRaises(ValueError):
                geometry.evaluate(src,"0"*64,spans,64,True)
            self.assertEqual(src.read_bytes(),data)
            with self.assertRaises(ValueError):
                geometry.rebuild(b"{}",s3_artifacts.sha(b"-"),Path(tmp),key,len(data))


class WorkerCorrelation(unittest.TestCase):
    def test_correlation_uses_identity_and_local_clocks(self):
        from qwen4 import dispatch_report
        logs = [[f"EVAL {w} {i+1} {i} {10*w+i} {10*w+i+.01} {10*w+i+.02} 1 0 42 1"
                 for i in (w,w+4)]+["COMPLETE"] for w in range(4)]
        graph = dict(batches=[dict(sequence=8)],batch_s=.03,uncovered_s=.01,by_op_s={"CUSTOM":.02})
        trace = ["GROUP 1 0 1 4 2 32960 65792 1 1.01 1.02","COMPLETE"]
        report = dispatch_report.combine(graph,trace,logs)
        self.assertEqual(report["evaluations"],8)
        self.assertEqual(report["largest_owner"]["maximum"],2)
        for bad in ("GROUP 1 0 1 4 3 32960 65792 1 1.01 1.02",
                    "GROUP 1 0 1 4 2 32961 65792 1 1.01 1.02"):
            with self.assertRaises(ValueError):
                dispatch_report.combine(graph,[bad,"COMPLETE"],logs)
        logs[2][1] = logs[2][0]
        with self.assertRaises(ValueError):
            dispatch_report.combine(graph,trace,logs)


class PilotRegression(unittest.TestCase):
    def test_layer_and_winner_are_different_events(self):
        import hashlib
        data = json.loads((PLAN.parent/"parity-ohio.json").read_text())
        self.assertEqual(hashlib.sha256(data["history"].encode()).hexdigest(), data["history_sha256"])
        for target, step, layer, position, a, b in ((1,1,0,7,885,34704),(2,0,16,3,188208,198848)):
            for width in (2,4):
                report = data["comparisons"][f"p{target}-b1-t2_vs_p{target}-b{width}-t2"]
                self.assertEqual(report["first_layer"]["step"],step)
                self.assertEqual(report["first_layer"]["first_residual"]["layer"],layer)
                self.assertEqual(report["first"]["selected"],position)
                self.assertEqual([s[position] for s in report["choices"]],[a,b])
                self.assertGreater(report["first_winner_change"]["outside_tolerance"],0)
            same = data["comparisons"][f"p{target}-b2-t2_vs_p{target}-b2-t2-plain"]
            self.assertTrue(all(value is None for value in same["first"].values()))


class QualityGate(unittest.TestCase):
    def test_holdout_requires_explicit_review_and_penalizes_repetition(self):
        from qwen4 import quality_gate, fork_matrix
        self.assertIsNone(quality_gate.repeated([42]*15))
        self.assertAlmostEqual(quality_gate.repeated([42]*20),.8)
        src = (PLAN.parent/"timed-2.txt").read_text()
        raw = quality_gate.assess(src,1,{})
        self.assertEqual(raw["accepted"],0)
        self.assertIsNone(raw["usd_per_accepted"])
        self.assertEqual(raw["answers"][-1]["remaining_batch_tokens"],128)
        with tempfile.TemporaryDirectory() as work:
            opts, jobs, arrivals = fork_matrix.prepare(Path(work),True)
            self.assertEqual(jobs[-2:], [["fixed"],["natural"]])
            self.assertEqual(len(Path(opts["BMLX_FORK_TEST"]).read_text().splitlines()),len(jobs))
            self.assertEqual(len(arrivals),15)


class LocalTCP(unittest.TestCase):
    def test_read_only_source_binds_prefix(self):
        from qwen4.loopback import Local
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"piece").write_bytes(b"data")
            gate = Local(root,"test")
            item = gate.get_object("local","q4/test/piece")
            with item["Body"] as f:
                self.assertEqual(f.read(),b"data")
            for key in ("q4/test/../file","q4/old/piece","q4/test/..","q4/test//etc"):
                with self.assertRaises(ValueError):
                    gate.get_object("local",key)


class OhioPair(unittest.TestCase):
    def test_output_parity_and_overhead_are_separate(self):
        from qwen4 import ohio_report
        path = PLAN.parent
        normal = (path/"timed-2.txt").read_text()
        instrumented = (path/"prof-2.txt").read_text()
        ref = ohio_report.HISTORICAL.read_text()
        report = ohio_report.pair(normal,instrumented,2,ref)
        self.assertTrue(report["uninstrumented"]["same_ids_as_historical"])
        self.assertFalse(report["comparative_profile"])
        self.assertAlmostEqual(report["uninstrumented"]["decode_tps"],4.963270,places=5)
        with self.assertRaises(ValueError):
            ohio_report.pair(normal,instrumented.replace("ids=637,","ids=636,",1),2,ref)
        with self.assertRaises(ValueError):
            ohio_report.pair(normal,instrumented,4,ref)

    def test_physical_shards_have_common_logical_roots(self):
        a,b = json.loads((PLAN.parent/"logical.json").read_text())
        self.assertEqual((a["workers"],b["workers"]),(4,16))
        self.assertNotEqual(a["manifest"],b["manifest"])
        for key in ("matrix_root","core_root","dag_root"):
            self.assertEqual(a[key],b[key])


class Scaling(unittest.TestCase):
    def test_use_time_not_the_number_of_layers(self):
        from qwen4.scaling import cuts
        rows=[dict(rows=2,step=step,total=10,stage1={"16":2,"20":4,"24":5}) for step in (0,1)]
        report=cuts({"groups":rows})
        self.assertEqual(report["decode"]["24"]["ideal_ceiling"],2)
        self.assertAlmostEqual(report["prefill"]["20"]["first_fraction"],.4)
        rows[0]["stage1"]["16"]=7
        with self.assertRaises(ValueError):
            cuts({"groups":rows})

    def test_short_controls_have_full_coverage(self):
        from qwen4.placement import cases
        log=(PLAN.parent/"source.txt").read_text()
        self.assertEqual(len(cases(log)),6)
        with self.assertRaises(ValueError):
            cases(log.replace("BEGIN id=5","BEGIN id=6"))

    def test_paired_process_intervals(self):
        a=profile_report.summarize(["OP 1 0 1 1 2 A x","BATCH 1 0 1 1 4 0 1 320 1 2 3 4",
                                    "SELECT 1 0 1 4 6 0 0","COMPLETE"])
        b=profile_report.summarize(["OP 2 0 1 3 4 B y","BATCH 2 0 1 2 5 0 1 320 1 2 3 4",
                                    "SELECT 2 0 1 5 5.5 0 0","COMPLETE"])
        report=profile_report.pair(a,b)
        self.assertEqual(report["union_s"],4)
        self.assertEqual(report["overlap_s"],2)
        self.assertEqual(report["id_bytes"],4)
        b["selections"][0]["lane"]=1
        with self.assertRaises(ValueError):
            profile_report.pair(a,b)


class MatmulRegression(unittest.TestCase):
    def test_kernel_switch_is_not_an_exact_solution_by_itself(self):
        rows=json.loads((PLAN.parent/"matmul.json").read_text())["results"]
        for width in (2,4):
            self.assertEqual(rows[f"on-p1-b{width}"]["first"]["selected"],7)
            self.assertEqual(rows[f"on-p2-b{width}"]["first"]["selected"],3)
            self.assertFalse(rows[f"off-p1-b{width}"]["within_contract"])
            r=rows[f"off-p2-b{width}"]
            self.assertEqual(r["max_error"],0)
            self.assertEqual(r["logits"][0],r["logits"][1])


class ServingEvidence(unittest.TestCase):
    def test_checked_slots_and_cropped_rows(self):
        from qwen4.scaling import analyze
        diffs=json.loads((PLAN.parent/"policies.json").read_text())
        for index,prompts in ((1,(1,2)),(2,(1,2)),(4,(1,))):
            for p in prompts:
                data=diffs[f"parity-{index}-{p}.json"]
                self.assertTrue(data["output_parity"])
                self.assertIsNone(data["first_difference"]["logits"])
                self.assertEqual(len(data["rows"]),9)
        self.assertFalse(diffs["parity-3-1.json"]["output_parity"])
        result=analyze(PLAN.parent)
        self.assertTrue(result["replicas"][1]["same_ids"])
        self.assertTrue(all(trial["same_responses"] for trial in result["cache"]))
        self.assertEqual([t["hits"] for t in result["cache"]],[0,2,2,0,0,0,1])
        self.assertEqual(result["cache"][5]["evicted"],2)
        self.assertTrue(all(len(series)==4 for series in result["arrivals"].values()))

    def test_repetition_excludes_all_held_out_answers(self):
        from qwen4.quality_gate import assess
        reviews=json.loads((PLAN.parent/"reviews.json").read_text())
        for natural in (True,False):
            key="natural" if natural else "fixed"
            result=assess((PLAN.parent/(key+".txt")).read_text(),1,reviews)
            self.assertEqual(result["accepted"],0)
            self.assertIsNone(result["usd_per_accepted"])
            self.assertEqual([a["tokens"] for a in result["answers"]],
                             [541 if natural else 1025,1025,541 if natural else 2049,2049])
            for answer in result["answers"]:
                self.assertIn(answer["sha256"],reviews)
                self.assertIn("repetition",answer["failed_or_unreviewed"])
                self.assertEqual(answer["natural"],natural)
                self.assertEqual(answer["remaining_batch_tokens"],0)


class ContextRegression(unittest.TestCase):
    def test_pinned_capacity_and_kernel_match_source_vectors(self):
        ref=json.loads((PLAN.parent/"context.json").read_text())["results"]
        self.assertEqual(len(ref),14)
        for threads in (2,4):
            actual=json.loads((PLAN.parent/f"isolation-{threads}.json").read_text())
            self.assertEqual(actual,ref)
            for p in (1,2):
                for w in (2,4):
                    row=actual[f"off-p{p}-b{w}"]
                    self.assertTrue(row["within_contract"])
                    self.assertEqual(row["max_error"],0)
                    self.assertEqual(len(row["logits"][0]),9)
                    self.assertEqual(row["logits"][0],row["logits"][1])
                    self.assertFalse(actual[f"on-p{p}-b{w}"]["within_contract"])
        self.assertIsNotNone(ref["switch-p1-b2"]["first"]["selected"])
        self.assertIsNotNone(ref["switch-p2-b1"]["first"]["selected"])


class PlacementEvidence(unittest.TestCase):
    def test_matched_ids_and_dispatch_coverage(self):
        from qwen4 import placement, ohio_report
        root=PLAN.parent
        source=placement.cases((root/"source.txt").read_text())
        for name in ("tcp","resident","distributed-4","distributed-16"):
            log=(root/(name+".txt")).read_text()
            trial=placement.cases(log)
            self.assertEqual({k:v["ids"] for k,v in source.items()},
                             {k:v["ids"] for k,v in trial.items()})
            if name.startswith("distributed"):
                n=int(name.split("-")[1])
                timing=ohio_report.measure(log,2,ohio_report.HISTORICAL.read_text())
                self.assertTrue(timing["same_ids_as_historical"])
                self.assertAlmostEqual(timing["decode_tps"],4.443829 if n==4 else 4.607004,places=5)
                trace=json.loads((root/f"dispatch-{n}.json").read_text())
                self.assertEqual(len(trace["workers"]),n)
                self.assertEqual(sum(w["rows"] for w in trace["workers"]),23040)
                self.assertEqual(trace["graph_batches"][-1]["sequence"],23040)
                self.assertEqual(trace["received"],23040*8224)
                self.assertAlmostEqual(trace["graph_s"],trace["uncovered_s"]+sum(trace["ops_s"].values()))
