# Does showing recoveries make a model more robust?

**Varied starting poses explain most of the gain.** Training on recoveries made
the model far better at coping when something goes wrong. But ordinary picks
that merely start from different arm poses did almost as well, and the gap
between the two is within the uncertainty. So we don't claim the model learned
to correct mistakes. The practical advice is simpler: don't start every example
from the same pose.

## The question

A model fine-tuned on tidy examples can fail as soon as something unexpected
happens. One idea is to add *recoveries*: episodes that start just after a
mistake, such as a missed grasp, and finish the job. If that helps, there are
two possible reasons. The model may learn to correct mistakes, or it may only
benefit from seeing the arm in more places.

## Setup

We fine-tuned SmolVLA on three training sets of 50 simulated episodes, all made
from one EgoDex clip of someone picking up a cup. The first 25 episodes are the
same in all three:

| Training set | The other 25 episodes |
|---|---|
| Clean | start from the demo's own pose, like the first 25 |
| Varied | start from varied arm poses, hand open, cup still: ordinary picks |
| Recovery | start just after the cup slid, the arm was pushed or a grasp missed |

The mistake itself is never in the data, only what follows it.

- **Training:** 20,000 steps with the same settings, three times per training
  set with different random seeds.
- **Normal test:** 100 new cup positions, up to 8 cm from the demo's.
- **Disturbed test:** the same 100 positions, each with one problem. The cup
  slides, the arm is pushed, or the grip opens early in the lift. The last one
  is not in any training set.
- **Robot:** a simulated Franka Panda.

## What we wrote down beforehand

The varied set was added as a control after the clean and recovery scores were
known: 5% and 41% on the disturbed test. Before any model was trained on it, we
wrote down how we would read the result. The limit, half of that 36-point gain,
was therefore chosen knowing those two scores.

- **Varied close to recovery** (the interval of recovery minus varied stays
  below +18 points): varied starts explain most of the gain. Don't credit
  correcting mistakes.
- **Varied close to clean** (the interval of varied minus clean stays below
  +18): the recoveries add something of their own.
- **By problem:** we expected opened grips to separate the two sets best,
  because only recoveries include an empty, closed hand. We expected slides to
  separate them weakly, and pushes hardly at all.

## Result

Average success over three training runs, 100 positions per test:

| Training set | Normal test | Disturbed test | Disturbed, each run |
|---|---|---|---|
| Clean | 77% | 5% | 5, 3, 7 |
| Varied | 84% | 34% | 33, 34, 35 |
| Recovery | 88% | 41% | 44, 40, 39 |
| *Planner told where the cup is* | *100%* | *98%* | |

We ran the planner on a laptop and the models on GPU machines. A few positions
are close calls that depend on the machine, so its scores could shift slightly.

Differences in points, with 95% intervals:

| | Normal test | Disturbed test |
|---|---|---|
| Varied minus clean | +6.7 [-2.0, +15.3] | **+29.0 [+21.3, +37.0]** |
| Recovery minus varied | +4.7 [-2.0, +11.3] | **+7.0 [-1.7, +15.7]** |
| Recovery minus clean | +11.3 [+4.3, +18.3] | +36.0 [+28.3, +44.0] |

Recovery minus varied stays below +18, so by the rule above this is "close to
recovery".

Disturbed successes by problem, all three runs together:

| Training set | Cup slid | Arm pushed | Grip opened |
|---|---|---|---|
| Clean | 0/96 | 0/117 | 15/87 |
| Varied | 16/96 | 39/117 | 47/87 |
| Recovery | 31/96 | 43/117 | 49/87 |

Our guess about the problems was wrong. Opened grips came out level, and slides
are the only problem with a visible gap. We hadn't planned to test slides
separately, so treat that as a pointer for a future experiment, not a finding.

## Limits

- **Not reliable yet.** 41% is far below the 98% of a planner that is told where
  the cup is.
- **One demo and one generated dataset per training set.** The intervals cover
  cup positions only. They don't show whether another demo or dataset would give
  the same result.
- **Arm pose isn't quite the only difference.** The sets also drew different cup
  positions: 13 near, 28 middle and 9 far for clean, 14/21/15 for varied and
  15/24/11 for recovery. Only recovery has starts with a closed hand (8 of 25),
  and its starts reach higher (up to 42 cm, against 33 cm for varied).
- **Not proof of no effect.** Recoveries may still add a little; this test was
  too small to tell.
- **The disturbed test was revised.** Slides and pushes first fired on a clock,
  often too late. They now fire at a fingertip height. We changed this after the
  first normal scores existed, but before any of these models took the disturbed
  test.
- **An incomplete automatic check.** These result folders predate the settings
  file, so `egoalign compare` couldn't confirm the demo or the normal test's
  seeds. It did confirm the same training settings and the same disturbances.
- **An older Panda motion,** kept as `panda-v1`. It affects the recovery and
  varied episodes, but not the clean ones ([details](robots.md)).
- Simulation only, one arm and one task, with a plain box as the cup.

## Try it

This makes all three training sets, trains nine models and tests each twice. It
needs a 24 GB GPU and takes many hours. Finished stages are skipped if you
restart it.

```bash
DEMO=cup.npz ROBOT=panda-v1 ARMS="clean varied recovery" \
  bash cloud/run_recovery.sh
egoalign compare recovery --arms varied recovery
```

To use either kind of episode in your own data, set `VARIED` or `RECOVERIES` for
`cloud/run_all.sh`, or pass `--varied` or `--recoveries` to `egoalign augment`.
`run_all.sh` uses half recoveries by default because they scored highest, though
not clearly higher than varied starts.

EgoDex is CC BY-NC-ND, so its clips and the data made from them are not in this
repository.
