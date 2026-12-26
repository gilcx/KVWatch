"""Read scheduler-owned objects on the scheduler thread only."""

import time


def cache_layout(cache):
    config = cache.kv_cache_config
    groups = []
    for index, group in enumerate(config.kv_cache_groups):
        if hasattr(group, "kv_cache_specs"):
            specs = group.kv_cache_specs
            kinds = sorted({type(spec).__name__ for spec in specs.values()})
            kind = "+".join(kinds) or "Unknown"
            layers = len(specs)
            block_tokens = group.block_size
        else:
            spec = group.kv_cache_spec
            kind = type(spec).__name__
            layers = len(group.layer_names)
            block_tokens = spec.block_size

        groups.append({
            "index": index, "kind": kind,
            "layers": layers, "block_tokens": block_tokens,
        })
    # All stages share a block count. Each stage's size is already per TP worker.
    stages = [
        {"pp_rank": rank, "bytes_per_block": stage.bytes_per_block,
         "reserved_bytes_per_gpu": config.num_blocks * stage.bytes_per_block}
        for rank, stage in enumerate(getattr(config, "pipeline_stages", ()))
    ]
    if stages:
        block_bytes = max(stage["bytes_per_block"] for stage in stages)
        reserved = config.num_blocks * block_bytes
    else:
        # Older vLLM tensor descriptors can alias one backing allocation.
        # Delegate their accounting to vLLM.
        try:
            from vllm.v1.simple_kv_offload.sizing import gpu_total_bytes
        except ImportError:
            reserved = None
        else:
            reserved = gpu_total_bytes(config) if config.kv_cache_tensors else None
        block_bytes = None
        if reserved and config.num_blocks and reserved % config.num_blocks == 0:
            block_bytes = reserved // config.num_blocks
    return {"groups": groups, "reserved_bytes_per_gpu": reserved,
            "bytes_per_block": block_bytes, "pipeline_stages": stages}


def allocation(groups):
    unique, shared, counts = set(), set(), []
    for group in groups:
        count = 0
        for block in group:
            if block.is_null:
                continue
            unique.add(block.block_id)
            if block.ref_cnt > 1:
                shared.add(block.block_id)
            count += 1
        counts.append(count)
    return {"unique_blocks": len(unique), "shared_blocks": len(shared),
            "group_references": counts}


def sample(engine, layout):
    rows = []
    for request in engine.requests.values():
        state = request.status.name
        row = {
            "id": request.request_id, "state": state,
            "arrival": request.arrival_time, "prompt": request.num_prompt_tokens,
            "output": request.num_output_tokens, "context": request.num_tokens,
            "computed": request.num_computed_tokens,
            "preemptions": getattr(request, "num_preemptions", None),
            "limit": getattr(request, "max_tokens", None),
        }
        if state == "RUNNING":
            groups = engine.kv_cache_manager.get_blocks(request.request_id).blocks
            row.update(allocation(groups))
        rows.append(row)
    return {"schema": 2, "time": time.time(), "rank": engine.watch_rank,
            "tp": engine.parallel_config.tensor_parallel_size,
            "pp": engine.parallel_config.pipeline_parallel_size,
            "dp": engine.parallel_config.data_parallel_size,
            "layout": layout, "requests": rows}
