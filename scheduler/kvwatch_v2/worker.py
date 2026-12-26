"""Take startup measurements in the process that owns the GPU allocations."""

import json
import logging
import os
from pathlib import Path
import re

from vllm.distributed import get_pipeline_model_parallel_rank
from vllm.platforms import current_platform
from vllm.v1.worker import gpu_worker

from .storage import inventory

log = logging.getLogger(__name__)


class GraphMeasurement(logging.Handler):
    """Read the actual pool size from vLLM's own post-capture measurement."""

    pattern = re.compile(r"CUDA graph pool memory: ([\d.]+) GiB \(actual\)|"
                         r"([\d.]+) GiB for CUDAGraph memory")

    def __init__(self):
        super().__init__()
        self.size = None

    def emit(self, record):
        match = self.pattern.search(record.getMessage())
        if match:
            self.size = round(float(match.group(1) or match.group(2)) * 2**30)


class KVWatchWorker(gpu_worker.Worker):
    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        self.vram_profile = {"bytes": {}}
        try:
            self.vram_profile = inventory(self.model_runner)
        except Exception:
            log.exception("KVWatch model inventory unavailable")
        return result

    def compile_or_warm_up_model(self, *args, **kwargs):
        measurement = GraphMeasurement()
        logger = logging.getLogger(gpu_worker.__name__)
        logger.addHandler(measurement)
        try:
            result = super().compile_or_warm_up_model(*args, **kwargs)
        finally:
            logger.removeHandler(measurement)
        try:
            if measurement.size is not None:
                self.vram_profile["bytes"]["graphs"] = measurement.size
            self.vram_profile["pp_rank"] = get_pipeline_model_parallel_rank()
            uuid = current_platform.get_device_uuid(self.device.index)
            path = Path(os.environ["KVWATCH_RUN_DIR"]) / f"{self.parallel_config.data_parallel_index}-{uuid}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(self.vram_profile))
            temp.replace(path)
        except Exception:
            log.exception("KVWatch worker memory profile unavailable")
        return result
