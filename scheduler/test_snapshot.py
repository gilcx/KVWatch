import unittest
from types import SimpleNamespace as Obj
from kvwatch_v2.snapshot import allocation


class AllocationTest(unittest.TestCase):
    def test_shared_prefix_and_hybrid_null_padding(self):
        shared = Obj(block_id=1, ref_cnt=2, is_null=False)
        private = Obj(block_id=2, ref_cnt=1, is_null=False)
        padding = Obj(block_id=0, ref_cnt=1, is_null=True)
        first = allocation([[shared, private], [padding, shared]])
        second = allocation([[shared], [padding]])
        self.assertEqual(first, {"unique_blocks": 2, "shared_blocks": 1,
                                 "group_references": [2, 1]})
        self.assertEqual(second["unique_blocks"], 1)
