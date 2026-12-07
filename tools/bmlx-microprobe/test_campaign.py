from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from campaign import admit, campaign, schedule, summary
from offline import BLOCK, fixture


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
