import { fmt, gib, type Engine } from "./model";
import { Panel, Stat } from "./UI";

export function DeepDive({ e }: { e: Engine }) {
  const layout = e.snapshot?.layout;
  return (
    <>
      <div className="two">
        <Panel title="Physical KV allocation">
          <Stat
            label="Reserved per GPU"
            value={gib(layout?.reserved_bytes_per_gpu)}
          />
          <Stat label="Pool blocks" value={e.config?.num_gpu_blocks ?? "—"} />
          <Stat
            label="Physical block size"
            value={
              layout?.bytes_per_block
                ? fmt(layout.bytes_per_block / 2 ** 20) + " MiB"
                : "—"
            }
          />
          <p className="hint">
            Requests can reference the same physical block through shared
            prefixes. Their individual footprints can overlap.
          </p>
        </Panel>
        <Panel title="Cache groups">
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Group</th>
                  <th>Cache type</th>
                  <th>Layers</th>
                  <th>Block tokens</th>
                </tr>
              </thead>
              <tbody>
                {layout?.groups.map((g) => (
                  <tr key={g.index}>
                    <td>{g.index}</td>
                    <td>{g.kind}</td>
                    <td>{g.layers}</td>
                    <td>{g.block_tokens}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
      <Panel title="vLLM cache configuration">
        <dl>
          {Object.entries(e.config ?? {})
            .filter(([k]) => !k.startsWith("_"))
            .sort(([a], [b]) => a.localeCompare(b))
            .map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
        </dl>
      </Panel>
    </>
  );
}
