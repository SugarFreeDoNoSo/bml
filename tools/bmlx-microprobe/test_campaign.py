from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from campaign import admit, campaign, schedule, summary
from budget import bind_stack, claim, initialize, reconcile, reserve, verify_cleanup
from offline import BLOCK, fixture
from teardown import verify as verify_teardown


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(reservation_id="test", ceiling_cents=17, required_hold_cents=3, billed_cents=12, other_reserved_cents=2,
                           probe_reserved_cents=3,
                           function_arn="arn:aws:lambda:us-east-2:000000000000:function:bmlx-probe-test",
                           valid_until=(datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat())

    def test_limit_and_identical_work(self):
        self.assertEqual(len(schedule()),36)
        self.assertEqual(sum(e["count"] for e in schedule()),64)
        expected=fixture()[1]
        def fake(arn,event,ledger,i):
            self.assertTrue((ledger/f"{i:02d}.json").is_file())
            start,count=event["first"],event["count"]
            return dict(**event, bytes=count*BLOCK,partials=expected[start:start+count],
                        first_in_process=i==1,sequence=i-1,get_us=1,compute_us=1)
        with tempfile.TemporaryDirectory() as tmp:
            ledger=Path(tmp)/"attempts-test"
            campaign(self.record,ledger,fake)
            self.assertEqual(len(summary(ledger)["equal_work"]),4)
            with self.assertRaises(FileExistsError):
                campaign(self.record,ledger,fake)

    def test_no_retry_after_uncertain_result(self):
        def timeout(*args):
            raise TimeoutError()
        with tempfile.TemporaryDirectory() as tmp:
            ledger=Path(tmp)/"attempts-test"
            with self.assertRaises(TimeoutError):
                campaign(self.record,ledger,timeout)
            self.assertEqual([p.name for p in ledger.iterdir()],["01.json"])

    def test_budget_time_and_scope(self):
        for patch in (dict(billed_cents=13),dict(ceiling_cents=None),dict(required_hold_cents=None),dict(probe_reserved_cents=0),
                      dict(valid_until="2000-01-01T00:00:00+00:00"),
                      dict(function_arn=self.record["function_arn"].replace("us-east-2","us-east-1"))):
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                admit(dict(self.record,**patch))

    def test_competing_reservations_and_single_use_claim(self):
        estimate = dict(compute=1, invocations=1, requests=0, storage=0, network=0, logs=0, cleanup_margin=1)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "budget.sqlite"
            initialize(ledger, 17, 12, 2)
            def attempt(i):
                record = dict(self.record, reservation_id=str(i), upper_bound_cents=estimate)
                try:
                    reserve(ledger, record)
                except ValueError:
                    return None
                return record
            with ThreadPoolExecutor(4) as pool:
                winners = list(filter(None, pool.map(attempt, range(4))))
            self.assertEqual(len(winners), 1)
            with self.assertRaises(ValueError):
                claim(ledger, dict(winners[0], function_arn="different"))
            claim(ledger, winners[0])
            with self.assertRaises(ValueError):
                claim(ledger, winners[0])
            with self.assertRaises(ValueError):
                reserve(ledger, dict(self.record, upper_bound_cents={"compute": 3}))

    def test_template_privacy_and_permissions(self):
        t=json.loads(Path(__file__).with_name("template.json").read_text())
        resources=t["Resources"]
        self.assertEqual(set(resources),{"Function","Bucket","TransportPolicy","Role","Logs"})
        props=resources["Function"]["Properties"]
        self.assertEqual((props["ReservedConcurrentExecutions"],props["MemorySize"],props["Timeout"]),(1,256,5))
        bucket=resources["Bucket"]["Properties"]
        self.assertTrue(all(bucket["PublicAccessBlockConfiguration"].values()))
        self.assertNotIn("NotificationConfiguration",bucket)
        self.assertNotIn("VpcConfig",props)
        statements=resources["Role"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
        self.assertEqual(statements[0]["Action"],"s3:GetObject")
        self.assertEqual(statements[0]["Resource"]["Fn::Sub"],"${Bucket.Arn}/probe/v1/fixture.bmlx")
        self.assertEqual(statements[1]["Action"],["logs:CreateLogStream","logs:PutLogEvents"])

    def stack_inventory(self):
        name = "bmlx-probe-test"
        stack = "arn:aws:cloudformation:us-east-2:000000000000:stack/" + name + "/" + "a"*36
        ids = dict(Function=name, Logs="/aws/lambda/"+name, Role="probe-role", Bucket="probe-bucket",
                   TransportPolicy="policy")
        inventory = {
            "get-caller-identity": {"Account": "000000000000"},
            "describe-stacks": {"Stacks": [{"StackId": stack, "StackStatus": "DELETE_COMPLETE"}]},
            "list-stack-resources": {"StackResourceSummaries": [
                dict(LogicalResourceId=k, PhysicalResourceId=v, ResourceStatus="DELETE_COMPLETE")
                for k,v in ids.items()]},
            "list-functions": {"Functions": []}, "list-buckets": {"Buckets": []},
            "list-roles": {"Roles": []}, "describe-log-groups": {"logGroups": []},
        }
        def read(service, operation, *args):
            return inventory[operation]
        return stack, ids, inventory, read

    def test_teardown_requires_stack_and_physical_inventory(self):
        stack, ids, inventory, read = self.stack_inventory()
        self.assertEqual(verify_teardown(stack, read)["verified_absent"], ids)
        inventory["list-buckets"]["Buckets"].append({"Name": ids["Bucket"]})
        with self.assertRaisesRegex(ValueError, "residual Bucket"):
            verify_teardown(stack, read)
        del inventory["list-buckets"]
        with self.assertRaises(KeyError):
            verify_teardown(stack, read)

    def test_final_charges_replace_holds_only_after_verified_cleanup(self):
        estimate = dict(compute=1, invocations=1, requests=0, storage=0, network=0, logs=0, cleanup_margin=1)
        record = dict(self.record, upper_bound_cents=estimate)
        for actual in (0, 1, 3, 5):
            with self.subTest(actual=actual), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "budget"
                initialize(path, 17, 12, 2)
                reserve(path, record)
                stack, ids, inventory, read = self.stack_inventory()
                status = inventory["describe-stacks"]["Stacks"][0]
                status["StackStatus"] = "CREATE_COMPLETE"
                bind_stack(path, "test", stack, read)
                if actual:
                    claim(path, record)
                bill = dict(stack_id=stack, reservation_id="test", currency="USD", final=True,
                            actual_cents=actual, billing_reference="operator:final-invoice#line")
                with self.assertRaisesRegex(ValueError, "cleanup"):
                    reconcile(path, bill)
                status["StackStatus"] = "DELETE_COMPLETE"
                inventory["list-roles"]["Roles"].append({"RoleName": ids["Role"]})
                with self.assertRaisesRegex(ValueError, "residual Role"):
                    verify_cleanup(path, "test", read)
                with self.assertRaisesRegex(ValueError, "cleanup"):
                    reconcile(path, bill)
                inventory["list-roles"]["Roles"].clear()
                verify_cleanup(path, "test", read)
                with self.assertRaises(ValueError):
                    claim(path, record)
                next_record = dict(record, reservation_id="next", required_hold_cents=2,
                                   upper_bound_cents=dict(estimate, compute=0))
                with self.assertRaisesRegex(ValueError, "insufficient"):
                    reserve(path, next_record)
                for patch in (dict(stack_id=stack[:-1]+"b"), dict(final=False), dict(actual_cents=-1)):
                    with self.assertRaises(ValueError):
                        reconcile(path, dict(bill, **patch))
                with ThreadPoolExecutor(3) as pool:
                    reports = list(pool.map(lambda _: reconcile(path, bill), range(3)))
                self.assertEqual([r["difference_cents"] for r in reports], [3-actual]*3)
                statement = Path(tmp) / "final.json"
                statement.write_text(json.dumps(bill))
                output = subprocess.check_output([sys.executable, str(Path(__file__).with_name("campaign.py")),
                                                  "--budget-ledger", str(path), "--reconcile", str(statement)])
                self.assertEqual(json.loads(output), reports[0])
                with self.assertRaisesRegex(ValueError, "conflicting"):
                    reconcile(path, dict(bill, actual_cents=actual+1))
                with self.assertRaises(ValueError):
                    claim(path, record)
                if actual <= 1:
                    reserve(path, next_record)
                else:
                    with self.assertRaisesRegex(ValueError, "insufficient"):
                        reserve(path, next_record)

    def test_cli_cannot_dispatch_without_a_real_reservation(self):
        script = Path(__file__).with_name("campaign.py")
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "budget"
            record = Path(tmp) / "request.json"
            record.write_text(json.dumps(self.record))
            initialize(ledger, 17, 12, 2)
            command = [sys.executable, str(script), "--authorized-record", str(record)]
            missing = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("--budget-ledger is required", missing.stderr)
            unreserved = subprocess.run([*command, "--budget-ledger", str(ledger)], capture_output=True, text=True)
            self.assertNotEqual(unreserved.returncode, 0)
            self.assertIn("missing, mismatched or previously claimed reservation", unreserved.stderr)
            self.assertFalse((Path(tmp) / "attempts-test").exists())
