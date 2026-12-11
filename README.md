# grasping_twin

Self-study physical AI course, with the bugs left visible. Weeks 1–4: reinforcement learning (PPO) that teaches a simulated Franka arm to grasp and lift a cube in Isaac Lab. Weeks 5–6: tools to see and measure those policies. Weeks 7–9: imitation learning with LeRobot (behaviour cloning, ACT, Diffusion Policy) on ALOHA sim and SO-101 data. Every result has a gate written before the run.

Live viewer: https://grasping-twin.vercel.app/

## Status

- **Week 1 (done)**: PPO on Reacher-v5 (MuJoCo/Gymnasium).
- **Week 2 (done)**: Isaac Lab + Isaac Sim 4.5 via Docker in WSL2 (RTX 5070 Ti, glibc workaround). Franka Lift training at up to 4096 parallel envs.
- **Week 3 (CLOSED 2026-08-06)**: result = `stage16_final` — **100% grasp, 13.5 cm median lift, 99.6% grasped-and-airborne over 512 trials** (`check_airborne.py`, cube-corner geometry, not height). Stages 17–19 tried to reduce the 40° carry tilt via a tighter hold gate and a heavier `cube_upright` weight; both levers independently destroy the lift, so the 2×2 is complete and stage 16 stands.
- **Week 4 (CLOSED 2026-08-11)**: result = `stage22_final` — **99.8% grasped-and-airborne, 14.4 cm median lift, 4 of 6 offsets pass the gate**. Stage 16 lifted 512/512 without ever reading the cube's position (41.8% once it moved 4 cm); stage 20's randomized spawn fixed that (**→ 98.6%**) but destroyed the lift; stage 21 falsified the obvious cause; stage 22 traced it to the **boolean hold gate** and recovered the lift by smoothing it. Cost, measured and unfixed: 65–81° carry tilt, unexplained, and 2× the shake of stage 16. Stage 23 (spawn box ±5 → ±12 cm) peaked at 3M steps then unlearned itself to 0/512 by `_final` — recorded, not hidden.
- **Week 5 (done)**: the policies in the browser. Four week-4 policies recorded to JSON at two fixed cube offsets; the three.js viewer plays two side by side, scrubbing in sync, deployed at https://grasping-twin.vercel.app/. The 5 cm offset is the argument: stage 16 41.0% (closes on air) vs stage 22 93.2% (tracks the cube).
- **Week 6 (done)**: `eval_ladder.py` sweeps every checkpoint of a run. On stage 23 (51 checkpoints) the real peak was **47.7% at step 4,193,280**, not 43.4% at 3M; a peak rule would have fired at 5.19M and saved ~4.8M steps. No new record: the "good" lifts tip the cube ~84°. The probe itself is unseeded (±6 points between runs), recorded with three other instrument bugs.
- **Week 7 (done)**: behaviour cloning by hand on `lerobot/svla_so101_pickplace` (SO-101 data, 6 joints, 30 fps), `bc.py`. Straight line → MLP with ReLU: test loss 23.2 → 11.4, against a copy-cat baseline of 28.5 (offline loss only, no robot). `lag.py`: the gripper follows its command with a best shift of **4 frames (~0.13 s)**, episode 0.
- **Week 8 (CLOSED)**: ACT on ALOHA sim transfer cube (LeRobot 0.6.1, 50 human demos). First gate (≥80% at 100k) failed at 78%. Re-planning every 1 s instead of 2 s: 79.5% → 88.5% (200 episodes). Gate "beat LeRobot's published 83% by ≥5" failed by one episode: **87.7%** (263/300). Same model on scripted demos: **94.7%** (284/300), a 7-point gap, about 3× the noise, so the human demos are the limit. Most failures are in the carry.
- **Week 9 (CLOSED 2026-12-02)**: Diffusion Policy on the same human demos. Default 66.0%; executing 48 of 64 steps 67.3% (noise); batch 24 instead of 8 **81.7%** (carry failures 64 → 19). Verdict: **Diffusion does not beat ACT** (gate ≥93% failed; against tuned ACT the 6-point gap is inside the ±7.5 noise). Seen in the videos: the gripper closes on empty air and carries nothing.
- **Week 10 (next)**: write a small vision + action-chunking policy from scratch (frozen ResNet18 → SpatialSoftmax → MLP → chunk of 14-D actions) and evaluate it closed-loop on ALOHA sim. Gate first. The SO-101 arm is being ordered (shipping via Dubai); no hardware needed for week 10.

## What Week 3 actually taught (the bugs are the learning)

1. **Reward hacking**: the stock lift reward paid for cube height without a grasp — the policy batted and hovered while ep_rew read 88.
2. **Exploration collapse**: the gripper action head drifted to "always open" (mean +2.07, close a 4.1-sigma event) — PPO cannot learn an action it never samples. Found by one instrumented replay after nine stages of reward-guessing.
3. **Per-step gripper dither**: fixed with a sticky gripper (action held 5 frames per decision).
4. **A hidden curriculum**: the stock task multiplies movement penalties 1000× mid-run, silently killing every long training run's second half.

Standing rule: never declare a result from one replay or a height test — 512 trials, corner geometry, and watch the video.

## Layout

- `week1/` … `week4/` — RL: code, per-stage training scripts, replay/eval tooling, and measurement logs.
- `week5/` — recording week-4 policies for the viewer.
- `week6/` — `eval_ladder.py`, the checkpoint sweep.
- `week7/` — `bc.py` (hand-written behaviour cloning), `lag.py` (actuator lag).
- `week8/`, `week9/` — ACT and Diffusion on ALOHA sim: gates, sweeps, eval scripts, failure counts. Each README is the real writeup.
- `viewer/` — browser-based motion replay viewer (three.js).
- `LOG.md` — daily study log.

## Where to resume (2026-12-09)

- **Next action:** create `week10/README.md` with the gate (question, what I build, one variable H=1 vs H=32, exam 3 seeds × 100, pass number with a reason), then write `week10/spatial_softmax.py` with the one-hot test.
- **What I can do unaided now:** compare two policies with a pooled multi-seed exam and say whether the gap is bigger than the noise; describe a failure from the eval videos. Not yet: build a policy's vision and chunking myself.
