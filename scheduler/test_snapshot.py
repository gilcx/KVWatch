import unittest
from types import SimpleNamespace as Obj
from kvwatch_v2.snapshot import allocation, cache_layout


class LayoutTest(unittest.TestCase):
    def test_pipeline_stages_supply_per_gpu_sizes_without_tensor_descriptors(self):
        for block_sizes in [(32,), (32, 64), (64, 32)]:
            with self.subTest(block_sizes=block_sizes):
                layout = cache_layout(Obj(kv_cache_config=Obj(
                    kv_cache_groups=[], kv_cache_tensors=[], num_blocks=10,
                    pipeline_stages=tuple(Obj(bytes_per_block=size) for size in block_sizes),
                )))
                self.assertEqual(layout["bytes_per_block"], max(block_sizes))
                self.assertEqual(layout["reserved_bytes_per_gpu"], 10 * max(block_sizes))
                self.assertEqual(layout["pipeline_stages"], [
                    {"pp_rank": rank, "bytes_per_block": size,
                     "reserved_bytes_per_gpu": 10 * size}
                    for rank, size in enumerate(block_sizes)
                ])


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
