# Week 10: a small vision policy from scratch, H=1 vs H=32

## Question
Does H=32 beat H=1 for a small policy I built myself? The two differ only in how often the robot looks at the camera during an episode.

## What I build
Eyes → knobs → pointer → brain → hands:

1. **ResNet18, frozen** (the eyes): camera image → 512 feature maps. It is already trained on millions of photos. With only 50 demos, training it too would overfit.
2. **1×1 conv, trained** (the knobs): 512 maps → 32 maps.
3. **SpatialSoftmax** (the pointer): each of the 32 maps → one (x, y) point.
4. **MLP** (the brain): the points + the robot's 14 joint positions → H × 14 numbers.
5. **Output** (the hands): shape `[H, 14]`, H steps of 14 joint targets (2 arms × (6 joints + 1 gripper)).

Why the 1×1 conv (decided 2026-12-25):
- **Problem:** ResNet is frozen and SpatialSoftmax has no weights, so nothing in the vision pipeline can learn what to look at on the table.
- **Fix:** I add a 1×1 conv (512 → 32 maps) between them. Training adjusts those 1×1 conv weights (knobs) to combine the 512 maps into 32 focused maps, so the keypoints learn to follow the cube.

## The one variable: chunk size H
Not the H in `[B, C, H, W]`, which is image height.

| | looks at the camera | looks per 400-step episode | danger |
|---|---|---|---|
| H=1 | every step (every 0.02 s) | 400 | compounding error: small errors pile up |
| H=32 | every 32 steps (0.64 s) | 13 | blindness: between looks it keeps executing the old plan |

Everything else stays the same: the 50 human demos (ALOHA transfer cube), the model, the number of training steps, the seeds.

## The exam
3 seeds × 100 episodes per H = 300 episodes each. A seed fixes the randomness of training (starting weights, demo order). I train 3 times and take the average, so one lucky or unlucky run cannot decide the result.

## Pass number (fixed before building)
- **Gap: H=32 must beat H=1 by at least 10 points.** A gap under about 8 points could be luck: over 300 episodes the noise of one rate is about 2.9 points, the noise of a difference is about 4.1, and 2 × 4.1 ≈ 8.2. Week 9 measured ±7.5 in practice.
- **Floor: at least one H must reach 20%.** Below that the model itself is broken, and there are too few successes to see a 10-point difference.

What each result will mean, written before the run:

- H=32 ahead by 10 or more → chunking helps: smooth plans beat compounding error.
- H=1 ahead by 10 or more → blindness hurts this model more than compounding error does.
- Gap under 10 → no proven difference.
- Both under 20% → the model fails first; fix it before comparing H.

## Progress log

**2026-12-24.** SpatialSoftmax `forward()` written and tested (3 tests: bright top-right → (0.9996, −0.9996); dark picture → (0, 0); 2 images × 4 maps → shape [2, 8]).

- **Next action:** decide whether to add a trainable 1×1 conv before SpatialSoftmax (frozen ResNet + a pointer with no weights means the keypoints cannot learn), write that decision under "What I build", then start the MLP brain that takes `[B, C*2]` and returns `[B, H*14]`.
- **What I can now do unaided:** explain the job of each step of `forward()` in plain words (flatten, softmax, multiply by the ruler and sum, stack, reshape), and read a traceback from the bottom to find the broken line. Not yet automatic: saying the shape after each step.

**2026-12-25.** Decided to add a trainable 1×1 conv before SpatialSoftmax (see "What I build"). Tested the idea by hand with my own SpatialSoftmax: mixing 3 maps with the recipe (0, 1, 0) pointed at the gripper (−1, −1); (1, 0, 0) pointed at the cube (+1, −1).

- **Next action:** start the MLP brain: input `[B, 64 + 14]` (32 points + 14 joint angles), output `[B, H*14]`, reshaped to `[B, H, 14]`. First test: random input → shape `[2, 32, 14]` for H = 32.
- **What I can now do unaided:** explain why the policy needs a 1×1 conv (frozen eyes + a pointer with no weights = nothing can learn where to look) and read a ResNet output shape `[1, 512, 15, 20]` as batch, maps, rows, columns. Not yet automatic: the shape table of `forward()` (missed in closed-book recall today).
