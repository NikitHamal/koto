// Test the shipped worklet with a minimal AudioWorkletGlobalScope.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";
const source = await readFile(
  new URL("../web/runtime/koto-audio.js", import.meta.url),
);
const { WORKLET_SRC, wavBlob } = await import(
  `data:text/javascript;base64,${source.toString("base64")}`
);
let player;
const events = [];
runInNewContext(WORKLET_SRC, {
  AudioWorkletProcessor: class {
    port = { postMessage: (event) => events.push(event) };
  },
  registerProcessor(name, Player) {
    assert.equal(name, "koto-player");
    player = new Player();
  },
});
const send = (data) => player.port.onmessage({ data });
const block = () => {
  const channels = [new Float32Array(4), new Float32Array(4)];
  assert.equal(player.process([], [channels]), true);
  return channels.map((samples) => [...samples]);
};
const left = Float32Array.of(1, 0.5, -1);
const right = Float32Array.of(0, -1, 1);
send({ type: "load", left, right });
send({ type: "play", from: 1.4 });
assert.deepEqual(block(), [
  [0.5, -1, 0, 0],
  [-1, 1, 0, 0],
]);
assert.deepEqual(
  events.map((e) => e.type),
  ["ended"],
);
send({ type: "play", loop: true });
assert.deepEqual(block(), [
  [1, 0.5, -1, 1],
  [0, -1, 1, 0],
]);
send({ type: "stop" });
assert.deepEqual(block(), [
  [0, 0, 0, 0],
  [0, 0, 0, 0],
]);
const wav = new DataView(await wavBlob(left, right).arrayBuffer());
assert.equal(wav.byteLength, 56);
assert.equal(wav.getUint32(24, true), 48000);
assert.equal(wav.getUint16(22, true), 2);
assert.equal(wav.getUint32(40, true), 12);
assert.deepEqual(
  Array.from({ length: 6 }, (_, i) => wav.getInt16(44 + i * 2, true)),
  [32767, 0, 16384, -32767, -32767, 32767],
);
