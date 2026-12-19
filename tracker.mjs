// Tracking-only extract of Swan's SceneState.update, with the same strict
// thresholds, greedy ordering, one-to-one matches and single-frame memory.
// The hand events and UI are unrelated to object association.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

export function overlap(a, b) {
  const left = Math.max(a.x, b.x), top = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.w, b.x + b.w);
  const bottom = Math.min(a.y + a.h, b.y + b.h);
  const area = Math.max(0, right - left) * Math.max(0, bottom - top);
  return area / (a.w * a.h + b.w * b.h - area || 1);
}

export class Tracker {
  constructor() {
    this.tracks = [];
    this.lastTime = -1;
    this.nextId = 1;
  }

  update({ objects = [], timestamp }) {
    if (timestamp <= this.lastTime) return null;
    this.lastTime = timestamp;
    const available = this.tracks.filter(t => timestamp - t.lastSeen < 700);
    const used = new Set();
    this.tracks = objects.map(object => {
      let match = null, best = 0.25;
      for (const track of available) {
        const score = overlap(track.box, object.box);
        if (track.label === object.label && !used.has(track.id) && score > best) {
          match = track;
          best = score;
        }
      }
      if (match) used.add(match.id);
      return { ...object, id: match?.id ?? this.nextId++, lastSeen: timestamp };
    });
    return { tracks: this.tracks };
  }
}

// Two genuine detector samples, not a series of redraws of a cached sample.
// Coordinates are horizontal box centers. The target comes first at t=0.
// Return 0 for left, 1 for right, or 2 if the original ID has disappeared.
export function follow([start, other, left, right, elapsed, reverse], Model = Tracker) {
  const makeCup = x => ({
    label: "cup", score: 0.9, box: { x: x - 0.09, y: 0.4, w: 0.18, h: 0.2 }
  });
  const model = new Model();
  const initial = model.update({objects: [start, other].map(makeCup), timestamp: 0});
  const cups = reverse ? [right, left] : [left, right];
  const next = model.update({objects: cups.map(makeCup), timestamp: elapsed});
  const index = next.tracks.findIndex(t => t.id === initial.tracks[0].id);
  return index === -1 ? 2 : reverse ? 1 - index : index;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const rows = JSON.parse(readFileSync(0, "utf8"));
  process.stdout.write(JSON.stringify(rows.map(row => follow(row))));
}
