"""Inventory model-owned device storage once after loading, before KV allocation."""

from collections import Counter
from itertools import chain


def inventory(runner):
    seen = set()
    sizes = Counter()
    backing = set()

    def charge(tensor, category):
        if tensor is None or not tensor.is_cuda:
            return
        storage = tensor.untyped_storage()
        key = (tensor.device.index, storage.data_ptr())
        if key not in seen:
            sizes[category] += storage.nbytes()
            seen.add(key)

    def visit(model, category):
        if model is None:
            return
        for path, module in model.named_modules():
            kind = type(module).__name__
            group = category
            if "PLEDiskOffloadEmbedding" in kind:
                backing.add("disk")
                for device_plane, _, _ in module._planes.values():
                    charge(device_plane, "ngram_staging")
                for name in ("_output", "_row_ids"):
                    charge(getattr(module, name, None), "ngram_staging")
                group = "ngram_staging"
            elif "PLEPinnedHostEmbedding" in kind:
                backing.add("host")
                continue
            elif path.split(".")[-1] == "ngram_embedding":
                group = "ngram_table"
                backing.add("device")
            for tensor in chain(module.parameters(recurse=False),
                                module.buffers(recurse=False)):
                charge(tensor, group)

    visit(runner.model, "weights")
    proposer = getattr(runner, "speculator", None) or getattr(runner, "drafter", None)
    visit(getattr(proposer, "model", None), "draft")
    config = getattr(runner, "speculative_config", None)
    method = getattr(config, "method", "") or ""
    if "ngram" in method:
        for name in ("scratch", "drafts", "table"):
            charge(getattr(proposer, name, None), "ngram_workspace")
    return {"bytes": dict(sizes), "draft_method": method,
            "ngram_backing": sorted(backing)}
