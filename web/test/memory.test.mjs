import test from "node:test";
import assert from "node:assert/strict";
import { memorySegments } from "../src/memory.ts";

const MiB = 2 ** 20;
const gpu = { uuid: "GPU-b", total_mib: 16, used_mib: 12 };
const engine = {
  values: { kv_cache_usage_perc: 0.25 },
  snapshot: {
    tp: 1,
    pp: 1,
    dp: 2,
    layout: {
      reserved_bytes_per_gpu: 4 * MiB,
      workers: {
        "GPU-b": {
          bytes: { weights: 4 * MiB, draft: MiB, graphs: MiB },
          draft_method: "dflash2",
        },
      },
    },
  },
};

test("a DFlash2 worker accounts for every byte exactly once", () => {
  const { parts } = memorySegments(gpu, engine, 2);
  const amounts = Object.fromEntries(
    parts.map((p) => [p.label, p.bytes / MiB]),
  );
  assert.deepEqual(amounts, {
    "Model weights & buffers": 4,
    "DFlash2 drafter": 1,
    "CUDA graphs": 1,
    "KV occupied": 1,
    "KV available": 3,
    "Other GPU usage": 2,
    Free: 4,
  });
});

test("unmatched and sleeping GPUs retain their measured total and free space", () => {
  for (const device of [
    { ...gpu, uuid: "GPU-other" },
    { ...gpu, used_mib: 1 },
  ]) {
    const { parts } = memorySegments(device, engine, 2);
    assert.deepEqual(
      parts.map((p) => p.label),
      ["GPU used", "Free"],
    );
    assert.equal(parts[0].bytes, device.used_mib * MiB);
  }
});
