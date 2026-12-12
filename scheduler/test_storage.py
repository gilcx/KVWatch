import unittest
from types import SimpleNamespace

from kvwatch_v2.storage import inventory


class Tensor:
    def __init__(self, address, size, cuda=True):
        self.device = SimpleNamespace(index=0)
        self.is_cuda = cuda
        self.storage = SimpleNamespace(data_ptr=lambda: address, nbytes=lambda: size)

    def untyped_storage(self):
        return self.storage


class Module:
    def __init__(self, *parameters):
        self.tensors = parameters
        self.children = []

    def named_modules(self):
        return [("", self), *self.children]

    def parameters(self, recurse):
        return self.tensors

    def buffers(self, recurse):
        return []


class PLEDiskOffloadEmbedding(Module):
    pass


class StorageTests(unittest.TestCase):
    def test_draft_sharing_and_disk_staging(self):
        shared = Tensor(1000, 128)
        host = Tensor(2000, 8192, cuda=False)
        target = Module(shared)
        embedding = PLEDiskOffloadEmbedding()
        embedding._planes = {"weight": (Tensor(3000, 16), host, host)}
        target.children.append(("layer.ngram_embedding", embedding))
        runner = SimpleNamespace(
            model=target,
            speculator=SimpleNamespace(model=Module(shared, Tensor(4000, 32), host)),
            speculative_config=SimpleNamespace(method="dflash2"),
        )
        result = inventory(runner)
        self.assertEqual(result["bytes"], {"weights": 128, "draft": 32, "ngram_staging": 16})
        self.assertEqual(result["draft_method"], "dflash2")
        self.assertEqual(result["ngram_backing"], ["disk"])

    def test_device_table_and_ngram_workspace(self):
        target = Module()
        target.children.append(("layer.ngram_embedding", Module(Tensor(1000, 4096))))
        runner = SimpleNamespace(model=target,
                                 speculator=SimpleNamespace(scratch=Tensor(2000, 32)),
                                 speculative_config=SimpleNamespace(method="ngram"))
        result = inventory(runner)
        self.assertEqual(result["bytes"], {"ngram_table": 4096, "ngram_workspace": 32})
        self.assertEqual(result["ngram_backing"], ["device"])
