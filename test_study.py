from dataclasses import replace
import json
from pathlib import Path
import unittest
import numpy as np
import torch

from policy import Policy
from run import SEEDS, TEST, accepted, feedback, fingerprint, metrics, generate
from scenes import BASE, ASK, PRICE, STOP, outcomes


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.root = Path(__file__).with_name("results")
        cls.policy = Policy.load(cls.root / "adaptive-11.pt")

    def test_view_price_is_paid_even_if_we_stop(self):
        b = replace(generate(11, 4), truth=np.zeros(4))
        m = outcomes(b, np.array([0, 1, ASK, ASK]), np.array([1, 0, STOP, 0]))
        np.testing.assert_allclose(m[:, 0], [1, -4, -PRICE, 1-PRICE])
        self.assertEqual(metrics(m)["errors"], 1)
        self.assertEqual(metrics(m)["answers"], 3)

    def test_no_query_disables_all_cue_access(self):
        b = generate(1201, 1000)
        other = replace(b, cue=np.ones(len(b)))
        a = self.policy.act(b, False)
        np.testing.assert_array_equal(a, self.policy.act(other, False))
        self.assertEqual(metrics(a)["requests"], 0)

    def test_first_choice_has_no_oracle(self):
        b = generate(1202, 1000)
        other = replace(b, cue=1-b.cue, truth=1-b.truth, group=2-b.group)
        np.testing.assert_array_equal(self.policy.act(b)[:, 3],self.policy.act(other)[:, 3])

    def test_more_simulation_for_errors_without_starving_other_groups(self):
        class ProbePolicy:
            def act(self, b):
                m = np.zeros((len(b), 4))
                m[:, 2] = b.group == 2
                return m
        mix = feedback(ProbePolicy(), generate(1203, 1000))
        self.assertTrue(np.all(mix >= .5*np.array(BASE)))
        self.assertGreater(mix[2], BASE[2])
        self.assertAlmostEqual(mix.sum(), 1)

    def test_reject_if_return_or_coverage_falls_short(self):
        old = dict(mean_return=.5, coverage=.8)
        self.assertFalse(accepted(dict(mean_return=.504, coverage=.81), old))
        self.assertFalse(accepted(dict(mean_return=.55, coverage=.77), old))
        self.assertTrue(accepted(dict(mean_return=.51, coverage=.79), old))

    def test_replay_all_saved_weights_and_check_split_ids(self):
        summary = json.loads((self.root/"summary.json").read_text())
        log = json.loads((self.root/"runs.json").read_text())
        recorded = {(r["seed"], r["split"]):r["digest"] for r in log["splits"]}
        self.assertEqual(len(set(recorded.values())), 6)
        excluded = {r["train_hash"] for r in log["rounds"]}
        excluded.update(r["dev_digest"] for r in log["splits"])
        for split in ("test","shift"):
            batches = []
            for seed in SEEDS:
                b = generate(seed*1000+100+int(split=="shift"), TEST, shift=split=="shift")
                self.assertEqual(recorded[seed,split], fingerprint(b))
                self.assertNotIn(fingerprint(b), excluded)
                batches.append(b)
            for name, key in (("adaptive","adaptive"), ("fixed","fixed_mix")):
                m = np.vstack([Policy.load(self.root/f"{name}-{s}.pt").act(b)
                               for s,b in zip(SEEDS,batches)])
                for k, value in metrics(m).items():
                    self.assertAlmostEqual(value, summary[split]["pooled"][key][k], places=6)


if __name__ == "__main__":
    unittest.main()
