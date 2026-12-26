export type Values = Partial<Record<string, number>>;
export interface Row {
  id: string;
  state: string;
  arrival: number;
  prompt: number;
  output: number;
  context: number;
  computed: number;
  preemptions: number | null;
  limit: number | null;
  unique_blocks: number | null;
  shared_blocks: number | null;
  group_references: number[] | null;
}
export interface Group {
  index: number;
  kind: string;
  layers: number;
  block_tokens: number;
}
export interface WorkerProfile {
  pp_rank?: number;
  bytes: Partial<
    Record<
      | "weights"
      | "draft"
      | "ngram_table"
      | "ngram_staging"
      | "ngram_workspace"
      | "graphs",
      number
    >
  >;
  draft_method?: string;
  ngram_backing?: string[];
}
export interface Layout {
  workers?: Record<string, WorkerProfile>;
  pipeline_stages?: { pp_rank: number; reserved_bytes_per_gpu: number }[];
  groups: Group[];
  reserved_bytes_per_gpu: number | null;
  bytes_per_block: number | null;
}
export interface CompletedRequest {
  id: string;
  finished: number;
  seconds: number;
  reason: string;
  prompt: number;
  output: number;
  peak_bytes: number | null;
  peak_percent: number | null;
  ttft: number | null;
  output_rate: number | null;
  computed: number | null;
  computed_rate: number | null;
}
export interface Snapshot {
  completed?: CompletedRequest[] | null;
  time: number;
  rank: number;
  tp: number;
  dp: number;
  pp: number;
  layout: Layout;
  requests: Row[];
}
export interface Engine {
  model: string;
  config: Record<string, string> | null;
  values: Values;
  rates: Values;
  snapshot: Snapshot | null;
  detail_status: string;
}
export interface GPU {
  temperature_c: number | null;
  power_w: number | null;
  sm_clock_mhz: number | null;
  uuid: string;
  index: number;
  name: string;
  used_mib: number;
  total_mib: number;
  util: number;
}
export interface Status {
  time: number;
  version: string;
  engines: Record<string, Engine>;
  gpus: GPU[] | null;
  errors: Record<string, string>;
}
export interface Point {
  time: number;
  values: Values;
}
export function fmt(n: number | null | undefined, digits = 1) {
  return n == null || !Number.isFinite(n)
    ? "—"
    : n.toLocaleString(undefined, { maximumFractionDigits: digits });
}
export function gib(bytes: number | null | undefined) {
  return bytes == null ? "—" : fmt(bytes / 2 ** 30, 2) + " GiB";
}
