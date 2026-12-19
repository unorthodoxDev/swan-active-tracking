Swan - When should a tracker ask for another look?

Try four saved decisions at https://unorthodoxdev.github.io/swan/study.html

Swan is a browser vision project I started. When two cups cross, the tracker can keep the right number on the wrong cup. This study asks whether a policy can learn when to pay for another observation and whether practicing its own mistakes helps.

The main result

Across 12,000 held-out simulations, the adaptive policy made 253 wrong calls out of 9,421 answers. The fixed mix made 335 out of 9,658. That is 82 fewer mistakes, with 237 fewer answers. The error rate among answers fell from 3.47% to 2.69%.

The strongest evidence was for the extra observation. Disabling that option on the same trained policy cut the answer rate from 78.51% to 56.70%. The error rate among answers barely changed, from 2.69% to 2.79%. The extra clue let the policy answer more often.

The evidence for adapting the training mix was weaker. The adaptive policy used extra labeled cases to find its mistakes. When the fixed policy could train on those cases too, the score advantage on fresh standard examples was small enough to be inconclusive.

What the experiment measures

1. scenes.py simulates detections for two cups. They can stay apart, cross or move behind an obstruction. In hidden cases, a fair coin decides which side the target ends up on. Geometry alone cannot settle those cases.

2. The policy sees the previous cup positions relative to the new midpoint, projected motion, current separation, elapsed time and a measure of view quality. It can choose left, right, skip or request one observation of a mark. That mark can be missing or wrong. Only the second decision gets to see it.

3. A correct answer earns 1, an error costs 4 and skipping earns 0. A second look costs 0.18 even if the policy then skips. Without another look, a calibrated guess needs better than 80% odds to beat skipping. The score is the mean reward per episode. These costs are design choices.

4. policy.py fits two small PyTorch action-value networks. The simulator provides rewards for all terminal actions. To value a request, a second-stage model trained on one half of the data makes decisions on the other half. Swapping the halves gives a realized return for every request. This avoids estimating the benefit of a second look with a model trained on that same example.

How the feedback loop works

Each of three runs starts with a mix of 45% separated, 35% crossing and 20% hidden cases. Both approaches add 1,800 examples per round and refit from scratch on all accumulated training data for three rounds.

Before each update, the adaptive loop measures errors per episode in each group on 1,200 fresh labeled examples. Half of the next mix follows the original proportions. The other half follows the error rates after adding 0.01 to each. The fixed policy always uses the original mix.

A candidate must improve validation reward by at least 0.005 and lose no more than two percentage points of coverage against the current policy. The same 2,400 validation examples are used for selection within each seed. Four of six adaptive updates passed. For seed 29, round three dropped the validation score from 0.61755 to 0.59958, so the loop kept round two.

This is a limited form of feedback-driven improvement. The current policy influences its successor's training data. The simulator supplies the labels. The model architecture, reward, update rule and acceptance criteria stay fixed. This work does not establish autonomous recursive self-improvement.

Controls and limits

The main comparison uses identical model architectures, training set sizes and selection rules. With 4,000 test episodes per seed, the fixed mix scored 0.57975 and the adaptive mix scored 0.59465. The paired gain was 0.01490 with a 95% interval from 0.00598 to 0.02431.

In budget.py the fixed policy trains on the two probe batches too. Both approaches now use 7,800 labeled examples per seed before validation. They spend them differently and compute costs can differ. On 12,000 new standard episodes, the adaptive gain was 0.00595. The 95% interval ran from -0.00205 to 0.01376. It includes zero.

Under larger position errors, more turns and less reliable marks, the original adaptive error rate rose to 6.08%. In the separate equal-budget stress test the gain was 0.02152 with an interval from 0.01115 to 0.03219. Intervals use 2,000 paired bootstrap samples within the three trained pairs. They do not measure uncertainty across new training runs.

Other controls include always skipping, extrapolating motion, a threshold rule selected on validation data and Swan's overlap tracker. The tracker only receives boxes and timestamps. It has less information than the learned policy. The replay treats a lost target ID as a skipped answer and uses fresh detector samples. The browser can also redraw cached boxes between detections.

These are simulations of detector outputs. The policy has no pixels, and the camera app has no mark reader. A practical next test would label identities through real crossings, split by recording session and compare methods at the same answer rate. The current study cannot claim an improvement on camera footage.

Reproduce it

Use Python 3.12, Node.js 24 and a fresh Python environment. Run these commands from the repository root.

1. python -m pip install -r requirements.txt
2. node --test tracker.test.mjs
3. python -m unittest -v
4. python run.py
5. python budget.py
6. python export_demo.py study.json --from-dir reproduction

Training runs on CPU. The scripts write to reproduction by default and leave the saved results in place. The last command exports the cases for the viewer. They illustrate a successful query, an unreadable mark, a direct answer and a wrong answer. Aggregate results include all cases.

Where to check the evidence

- results/runs.json records package versions, seeds, training batch hashes, validation decisions and split hashes.
- results/by_seed.csv breaks down every method by seed and case type.
- results/summary.json contains the primary comparisons. results/budget.json contains the follow-up control on fresh episodes.
- The six .pt files contain the small fitted policies. The unit tests reload the weights and check the reported scores. Numerical results can vary across hardware or library versions.

With both projects checked out side by side, run python parity.py ../swan/docs/scene-state.js to compare the tracking extract against the app. All 24,000 pairs of detector samples from the main tests matched.

The original camera tracker is at https://github.com/unorthodoxDev/swan/blob/main/docs/scene-state.js

This is a new research extension to Swan. I used AI coding assistance to implement and test the simulation, training loop and evaluation. The pretrained vision models in the camera app are separate from these fitted policies.
