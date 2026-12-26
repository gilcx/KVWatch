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

const ppEngine = {
  ...engine,
  snapshot: {
    ...engine.snapshot,
    tp: 2,
    pp: 2,
    dp: 1,
    layout: {
      ...engine.snapshot.layout,
      reserved_bytes_per_gpu: 5 * MiB,
      pipeline_stages: [
        { pp_rank: 0, reserved_bytes_per_gpu: 5 * MiB },
        { pp_rank: 1, reserved_bytes_per_gpu: 4 * MiB },
      ],
    },
  },
};

test("PP GPUs account for the KV allocation of their own stage", () => {
  const layout = ppEngine.snapshot.layout;
  const ranked = {
    ...ppEngine,
    snapshot: {
      ...ppEngine.snapshot,
      layout: {
        ...layout,
        workers: { "GPU-b": { ...layout.workers["GPU-b"], pp_rank: 1 } },
      },
    },
  };
  const { parts } = memorySegments(gpu, ranked, 4);
  assert.equal(parts.find((part) => part.label === "KV occupied").bytes, MiB);
  assert.equal(parts.find((part) => part.label === "KV available").bytes, 3 * MiB);
  assert.equal(parts.find((part) => part.label === "Other GPU usage").bytes, 2 * MiB);
});

test("unranked PP workers can use a complete set of equal stage allocations", () => {
  const layout = ppEngine.snapshot.layout;
  const equalStages = {
    ...ppEngine,
    snapshot: {
      ...ppEngine.snapshot,
      layout: {
        ...layout,
        pipeline_stages: layout.pipeline_stages.map((stage) => ({
          ...stage,
          reserved_bytes_per_gpu: 4 * MiB,
        })),
      },
    },
  };
  const kv = (device, source) =>
    memorySegments(device, source, 4).parts.find((part) => part.label === "KV available");
  assert.equal(kv(gpu, equalStages).bytes, 3 * MiB);
  assert.equal(kv(gpu, ppEngine), undefined);
  assert.equal(kv({ ...gpu, uuid: "GPU-other" }, equalStages), undefined);
});
