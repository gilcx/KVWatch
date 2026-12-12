import unittest
from types import SimpleNamespace as Obj

from kvwatch_v2.snapshot import cache_layout
from kvwatch_v2.storage import inventory
from test_storage import Tensor, Module, PLEDiskOffloadEmbedding


class AttentionSpec:
    block_size = 1088


class RecurrentSpec:
    block_size = 8


class CompatibilityTests(unittest.TestCase):
    def test_legacy_cache_group(self):
        group = Obj(
            kv_cache_spec=AttentionSpec(),
            layer_names=["a", "b"],
        )
        cache = Obj(kv_cache_config=Obj(
            kv_cache_groups=[group],
            kv_cache_tensors=[],
            num_blocks=100,
        ))
        layout = cache_layout(cache)
        self.assertEqual(layout["groups"][0], {
            "index": 0,
            "kind": "AttentionSpec",
            "layers": 2,
            "block_tokens": 1088,
        })

    def test_new_cache_groups(self):
        groups = [
            Obj(
                kv_cache_specs={
                    "a": AttentionSpec(),
                    "b": AttentionSpec(),
                },
                block_size=1088,
            ),
            Obj(
                kv_cache_specs={"c": RecurrentSpec()},
                block_size=8,
            ),
        ]
        cache = Obj(kv_cache_config=Obj(
            kv_cache_groups=groups,
            kv_cache_tensors=[],
            num_blocks=100,
        ))
        layout = cache_layout(cache)
        self.assertEqual(layout["groups"][0]["layers"], 2)
        self.assertEqual(layout["groups"][0]["block_tokens"], 1088)
        self.assertEqual(layout["groups"][1]["block_tokens"], 8)

    def test_both_ple_plane_formats(self):
        for length in (2, 3):
            with self.subTest(length=length):
                target = Module(Tensor(1000, 128))
                embedding = PLEDiskOffloadEmbedding()

                device = Tensor(2000, 16)
                host = Tensor(3000, 8192, cuda=False)

                embedding._planes = {
                    "weight": (device,) + (host,) * (length - 1)
                }

                target.children.append(
                    ("layer.ngram_embedding", embedding)
                )

                result = inventory(Obj(model=target))

                self.assertEqual(result["bytes"], {
                    "weights": 128,
                    "ngram_staging": 16,
                })
                self.assertEqual(result["ngram_backing"], ["disk"])


if __name__ == "__main__":
    unittest.main()
