import test from "node:test";
import assert from "node:assert/strict";
import { draftPositions } from "../src/positions.ts";
test("weights acceptance by drafts and skips resets and missing samples", () => {
  const point = (drafts, accepted) => ({
    values: {
      spec_decode_num_drafts_total: drafts,
      accepted_position_0: accepted,
    },
  });
  const samples = [
    point(0, 0),
    point(1, 1),
    point(10, 1),
    { values: {} },
    point(20, 15),
    point(0, 0),
    point(10, 5),
  ];
  assert.deepEqual(draftPositions(samples), [
    { position: 1, accepted: 6, drafts: 20, percent: 30 },
  ]);
  assert.equal(draftPositions([point(0, 0), point(0, 0)])[0].percent, null);
});
