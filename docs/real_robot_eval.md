# Does human video replace teleop? A real SO-101 protocol

`cloud/run_teleop_compare.sh` asks this in simulation, against a scripted
stand-in that knows where the mug is. This is the real version: the same three
training sets, collected by people, scored on one physical SO-101.

## Claim under test

For a fixed amount of human collection time, a policy fine-tuned on EgoAlign
data from POV video picks up the mug about as often as one fine-tuned on
leader-arm teleop data.

Write the decision rule (below) and this file's settings into the lab notebook,
dated, before training any policy.

## Setup

- **Task:** "pick up the mug": grasp it and lift it at least 10 cm. One mug,
  one table, one fixed camera (the same camera for recording and policy input).
- **Placements:** a grid of N = 50 taped marks within the arm's reach, e.g.
  10 x 5 at 2 cm spacing, 0.38–0.46 m from the base (`docs/robots.md`).
  Number them. The mug's handle points the same way at every mark.
- **Held-out marks:** 10 of the 50 marks, chosen at random once, are never used
  for data collection. Only the other 40 are used for collection.
- **Robot start:** the same rest pose for every trial and every recording.

## Collecting data: equal human time

Give each arm the same budget of human time, e.g. 2 hours, including setup and
resets. Time it with a stopwatch, and count what each budget produced.

| Arm | Collector does | Becomes training data via |
|---|---|---|
| Teleop | drives the SO-101 with the leader arm | LeRobot recording, as is |
| Video | picks the mug by hand on camera, ArUco marker in view | `egoalign process` → `augment` → `to_lerobot.py` |
| Mix | half the budget of each | both, merged |

- Same collector skill level in both arms, or the same person in both,
  arms in alternating sessions so neither gets all the practice.
- Cycle the 40 collection marks in the same order in both arms.
- Keep every recording you made; drop only the ones the pipeline rejects, and
  report how many that was.
- Train all three policies with identical settings, steps and seed. If you can
  afford it, train 3 seeds per arm.

## Running the trials

- **Blind:** someone who did not train the policies runs the trials. Policies
  are labelled A, B, C; the key stays sealed until scoring is done.
- **Randomized order:** for every mark, run all policies back to back in a
  random order (a fresh shuffle per mark), so drift in light, battery or mug
  wear hits every policy equally.
- **One trial per policy per mark**, 50 marks, so 150 trials per split. A trial
  ends at success, at 60 s, or if the arm hits anything unsafely.
- **Score each trial** on a fixed sheet: mark, policy letter, outcome, notes.
  Film every trial.

## Success and partial credit

| Level | Definition |
|---|---|
| Reached | gripper ends a grasp within 2 cm of the mug |
| Grasped | mug held between the fingers, off the table or not |
| Lifted (success) | mug 10 cm above the table, held 2 s, upright |

Each level includes the ones above it. Success is "lifted"; report the other
two to show where each policy fails.

## Generalization splits

Run the base split first, then each extra split with the same three policies
on 20 marks, drawn at random once and the same for every policy:

| Split | Change |
|---|---|
| Base | all 50 marks, as recorded (report the 40 seen and 10 held out apart) |
| New positions | the 10 held-out marks, plus 10 in between grid marks |
| Distractors | two other objects within 10 cm of the mug |
| Lighting | room lights off, one side lamp on |
| New mug | a different mug, not seen in any data |

## Reporting

- For each policy and split: successes / trials and the Wilson 95% interval,
  for each of reached, grasped and lifted.
- For each pair (video minus teleop, mix minus teleop): the difference in
  success rate with a 95% interval paired by mark (bootstrap over marks, as
  `egoalign compare` does).
- Hours of human time and kept episodes per arm.
- Every trial's video and score sheet, published with the result.

Wilson interval for k successes in n trials, with z = 1.96:

```
centre = (k + z²/2) / (n + z²)
half   = z / (n + z²) * sqrt(k (n - k) / n + z²/4)
```

## Reading the result

Set the margin before collecting: 10 points.

- **Supports the claim:** the interval of video minus teleop on the base split
  lies above -10 points, and no generalization split falls below it.
- **Refutes the claim:** the interval lies entirely below -10 points: teleop
  is clearly better per hour of human time.
- **Inconclusive:** anything else. Report it as such and say how many more
  marks would be needed; with 50 marks the interval is roughly ±15 points, so
  a 10-point margin may need more trials or seeds.
- **Mix above both:** the interval of mix minus teleop lies above 0. Video then
  adds to teleop rather than replacing it, still a useful result.

## Known biases to report

- The video arm still needs the ArUco marker and a measured camera FOV.
- The video arm trains on rendered robot images, teleop on real ones: that
  sim-to-real gap is part of what is tested, not a flaw to fix here.
- The collector learns the task during collection; alternating sessions only
  partly cancels this.
