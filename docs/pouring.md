# Does human video beat a script at pouring?

**Not in our test.** On the cup both were built for, a well-tuned script did
as well as the human motions with perfect aim, and better when its aim was
off. We stopped there and trained no model on this task.

## The question

EgoAlign turns human video into robot training data. A cheaper rival is to
write the motion by hand and replay it in simulation. Pouring looked like a
good test, because *how* a person tips the container might matter.

## Setup

- **Scene:** a simulated Franka Panda holds a container of 20 beads, fixed to
  its hand. A cup stands somewhere in a 16 x 16 cm area.
- **Human motions:** EgoDex pouring clips, retargeted to the robot. Only the
  upright pickup and set-down are trimmed; the pour is kept as recorded.
- **Script:** tips fast, then slowly, while the spout moves in and down. Its
  settings tied for best among 225 sampled settings, on separate cup positions.
- **Same rules for both:** joint-speed limit, no contact with the table, and
  the cup may not be pushed more than 1 cm. Success is 80% of beads in the cup.
- **Aim error:** each motion is told the cup position, then shifted by a fixed
  distance in a random direction, to imitate an imperfect learned policy.

Of 33 EgoDex clips, four pass the checks: 2, 16, 17 and 31. Of the rest, 20
tip too little to pour beads, 8 miss or bump the cup, and 1 pours too close to
the table. The result below uses clips 2, 17 and 31; clip 16 passed only after
trimming was added, and was not scored. The three clips take turns, so each
covers 13 or 14 of the 40 positions.

## Result

Successful pours out of 40 cup positions, the same positions for both:

| Aim error | Usual cup: script | Usual cup: human | New cup: script | New cup: human |
|---|---|---|---|---|
| 0 cm | 40 | 40 | 40 | 40 |
| 1 cm | 40 | 39 | 40 | 40 |
| 2 cm | 40 | 30 | 33 | 37 |
| 3 cm | 39 | 20 | 12 | 21 |
| 4 cm | 20 | 17 | 1 | 6 |

The new cup is narrower and 2 cm taller. Neither motion was told about the
extra height.

## An earlier result that did not survive

Our first comparison favoured the human motions by a wide margin: 36/40
against 9/40 at 2 cm error. It was wrong for two reasons. The human motions
passed through the table while the person was still picking the bottle up, and
the script was weak: it held the spout still and knocked the cup. With one
contact rule for both and a better script, the advantage disappeared on the
usual cup.

## Limits

- Nothing was trained on this task. These are replays, not a learned policy.
- The script was tuned for aim error and the human motions were not. Tuning
  them might narrow the gap.
- On the new cup the human motions led by 4 to 9 pours of 40 at 2 to 4 cm, but
  neither motion knew the cup was 2 cm taller. In review, one cell was re-run
  with both motions raised 2 cm: at 3 cm error the script got 26 and the human
  motions 20 of 40, against 12 and 21 when not told. So the lead may only
  reflect the missing height. The other cells were not re-run.
- The designer of the script had seen the human paths. Its settings were not
  fitted to them, but the idea may have been influenced.
- One task, one simulator, beads instead of liquid, and no grasping.

## Try it

```
python -m egoalign.pour convert two-stage CLIP.hdf5 --out motions
python -m egoalign.pour baseline motions/two-stage.npy --cup novel
```

The second command scores replays with no aim error and raises the motion for
the taller cup, so it does not reproduce the table.

EgoDex is CC BY-NC-ND, so its clips and the motions made from them are not in
this repository.
