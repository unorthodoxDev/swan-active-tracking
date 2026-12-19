"""Compare the tracking extract with the scene module in a Swan checkout."""
import argparse
import json
from pathlib import Path
import subprocess

from run import SEEDS, TEST, generate


def check(scene_file):
    rows = [row for seed in SEEDS for offset in (100, 101)
            for row in generate(seed * 1000 + offset, TEST, shift=offset == 101).raw.tolist()]
    script = """
    import { readFileSync } from "node:fs";
    import { follow } from "./tracker.mjs";
    const { SceneState } = await import(process.argv[1]);
    const rows = JSON.parse(readFileSync(0, "utf8"));
    const mismatches = rows.filter(row => follow(row) !== follow(row, SceneState));
    console.log(rows.length, 'pairs tested,', mismatches.length, 'mismatches');
    if (mismatches.length) process.exitCode = 1;
    """
    subprocess.run(["node", "--input-type=module", "-e", script, scene_file.resolve().as_uri()],
                   cwd=Path(__file__).parent, input=json.dumps(rows), text=True, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_file", type=Path)
    check(parser.parse_args().scene_file)
