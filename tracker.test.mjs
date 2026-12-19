import test from "node:test";
import assert from "node:assert/strict";
import { follow, Tracker, overlap } from "./tracker.mjs";

test("a later detection can be listed first", () => {
  assert.equal(follow([.25, .75, .27, .73, 300, 1]), 0);
  assert.equal(follow([.75, .25, .27, .73, 300, 0]), 1);
});
test("a 700 ms gap ends the track", () => {
  assert.equal(follow([.25, .75, .25, .75, 699, 0]), 0);
  assert.equal(follow([.25, .75, .25, .75, 700, 0]), 2);
});
test("an exact threshold tie is too weak to link", () => {
  const a = {x:0, y:0, w:5, h:1}, b = {...a, x:3};
  assert.equal(overlap(a,b),.25);
  const t = new Tracker();
  t.update({objects:[{label:"cup",box:a}],timestamp:1});
  assert.equal(t.update({objects:[{label:"cup",box:b}],timestamp:2}).tracks[0].id,2);
});
test("only one match per track and none across a missed view", () => {
  const t = new Tracker();
  const cup = {label:"cup", box:{x:.1,y:.1,w:.2,h:.2}};
  t.update({objects:[cup],timestamp:1});
  const next=t.update({objects:[cup,cup],timestamp:2});
  assert.deepEqual(next.tracks.map(t=>t.id),[1,2]);
  assert.equal(t.update({timestamp:2}),null);
  t.update({timestamp:3});
  assert.equal(t.update({objects:[cup],timestamp:4}).tracks[0].id,3);
});
