import type { Engine, GPU } from "./model";
export interface Segment {
  label: string;
  bytes: number;
  color: string;
}
export function memorySegments(gpu: GPU, engine: Engine, devices: number) {
  const used = gpu.used_mib * 2 ** 20;
  const total = gpu.total_mib * 2 ** 20;
  const snap = engine.snapshot;
  const profile = snap?.layout.workers?.[gpu.uuid];
  const parts: Segment[] = [];
  function add(label: string, bytes: number | undefined, color: string) {
    if (bytes !== undefined && Number.isFinite(bytes) && bytes > 0)
      parts.push({ label, bytes, color });
  }
  if (profile) {
    const b = profile.bytes;
    add("Model weights & buffers", b.weights, "#a98bef");
    const draftNames: Record<string, string> = {
      dflash: "DFlash",
      dflash2: "DFlash2",
    };
    const method = profile.draft_method;
    const draftName =
      method && (draftNames[method.toLowerCase()] ?? method.toUpperCase());
    add(draftName ? draftName + " drafter" : "Draft model", b.draft, "#efaa65");
    add("N-gram table", b.ngram_table, "#e0bf67");
    add("N-gram staging", b.ngram_staging, "#e0bf67");
    add("N-gram workspace", b.ngram_workspace, "#d99840");
    add("CUDA graphs", b.graphs, "#5ec6ad");
  }
  let kv: number | null | undefined;
  if (snap?.pp === 1 && (profile || (snap.dp === 1 && snap.tp === devices))) {
    kv = snap.layout.reserved_bytes_per_gpu;
  } else if (snap && profile) {
    const stages = snap.layout.pipeline_stages ?? [];
    if (profile.pp_rank != null) {
      kv = stages.find((stage) => stage.pp_rank === profile.pp_rank)
        ?.reserved_bytes_per_gpu;
    } else if (stages.length === snap.pp && stages.length > 0) {
      // Older worker profiles can use the common size when all stages agree.
      const reserved = stages[0].reserved_bytes_per_gpu;
      if (stages.every((stage) => stage.reserved_bytes_per_gpu === reserved))
        kv = reserved;
    }
  }
  const fraction = engine.values.kv_cache_usage_perc;
  if (kv != null) {
    if (fraction != null && fraction >= 0 && fraction <= 1) {
      add("KV occupied", kv * fraction, "#67b7ff");
      add("KV available", kv * (1 - fraction), "#4586ad");
    } else add("KV reserved", kv, "#4586ad");
  }
  let known = parts.reduce((sum, p) => sum + p.bytes, 0);
  let note = profile?.ngram_backing
    ?.filter((x) => x === "disk" || x === "host")
    .map((x) => "N-gram table on " + x)
    .join(" · ");
  if (known > used) {
    // A sleeping engine or an allocation change can invalidate the startup inventory.
    parts.length = 0;
    known = 0;
    note = "Startup allocations exceed current device usage.";
  }
  add(known ? "Other GPU usage" : "GPU used", used - known, "#667690");
  add("Free", total - used, "#384052");
  return { parts, total, note };
}
