import unittest
from bmlx_cache_control import measure


class CacheControlTest(unittest.TestCase):
    def test_warmups_and_samples_use_identical_schedule(self):
        seen = []
        report = measure([lambda: seen.append(0), lambda: seen.append(1)])
        self.assertEqual(seen, [0]*12+[1]*12+[0,1]*6)
        self.assertEqual({key:len(samples) for key,samples in report.items()},
                         {"A":10,"B":10,"AB":10})
        self.assertTrue(all(t>=0 for samples in report.values() for t in samples))
