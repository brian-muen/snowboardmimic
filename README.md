# SnowboardMimic

Big Air and freestyle snowboarding for the 29-DoF Unitree G1 in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp). The robot is strapped sideways to a board on an analytic snow slope with kickers and a 35° Big Air jump.

- **Project page:** [brian-muen.github.io/snowboard-mimic](https://brian-muen.github.io/snowboard-mimic/)
- **Pretrained weights:** [brownian-m/SnowboardMimic](https://huggingface.co/brownian-m/SnowboardMimic) on Hugging Face (iteration 26,400 on one L40: landed 384/384 held-out attempts, 349/384 clean / 91%, trained with the current snow, hand contact, and motors)
- **Physics, motors & scoring audit:** [PHYSICS.md](PHYSICS.md)

## Tasks

| Task | Goal |
|---|---|
| `Snowboard-Ride-G1` | Ride a plain slope at a commanded speed, following a moving lateral target |
| `Snowboard-Jump-G1` | Straight airs across five kickers (0.2–1.3 m) and the Big Air jump |
| `Snowboard-Spin-G1` | 180°–720° spins, frontside and backside |
| `Snowboard-Backflip-G1` | Backflip |
| `Snowboard-Grab-G1` | Seven grabs on straight airs |
| `Snowboard-Cork-G1` | Off-axis 360s and 720s, with and without grabs |
| `Snowboard-Freestyle-G1` | Full pool of 32 Big Air tricks (grabs, spins, flips, corks) |

All tasks share **614-D onboard-deployable actor observations** (5-frame history of `base_ang_vel`, `projected_gravity`, `joint_pos`, `joint_vel`, `actions`, plus 5 open-loop reference pose frames and 2-D pelvis IMU heading error) and 29 joint-position targets at 50 Hz (500 Hz physics), so a Ride policy fine-tunes directly into Freestyle.

## Quick start

```bash
uv sync
hf download brownian-m/SnowboardMimic freestyle_best_actor.pt --local-dir checkpoints/

# Render a trick rollout to MP4
uv run python scripts/rollout.py \
  --task Snowboard-Freestyle-G1 \
  --checkpoint checkpoints/freestyle_best_actor.pt \
  --trick fs_720 \
  --out fs_720.mp4

# Evaluate all 32 tricks x 4 variants (128 full approaches)
uv run python scripts/evaluate_freestyle.py \
  --checkpoint checkpoints/freestyle_best_actor.pt --sweep

# Interactive viewer
uv run play Snowboard-Freestyle-G1 --checkpoint-file checkpoints/freestyle_best_actor.pt
```

On Apple Silicon, everything runs on CPU (~1,300 env steps/s)—fine for rollouts, tests, and debugging; use an NVIDIA GPU for training.

## Training

### World-model training (recommended)

`scripts/train_wm.py` trains a dynamics model from simulator rollouts and optimizes the policy by backpropagating through imagined rollouts (0.64 s for Ride, 0.96 s for tricks) using exact terrain, rewards, and terminations from `mdp.py` (following SuperMimic / XSoma).

```bash
# 1. Train base riding
uv run python scripts/train_wm.py --task Snowboard-Ride-G1 --out logs/ride

# 2. Fine-tune into Freestyle
uv run python scripts/train_wm.py \
  --task Snowboard-Freestyle-G1 \
  --resume logs/ride/model_final.pt \
  --dr --failure-directed --snow-graph --fused-returns \
  --out logs/freestyle
```

Key flags for `train_wm.py`:
- `--dr` / `--no-dr`: randomize glide friction (±15%), lateral grip (±15%), and aero drag (±10%) per episode; conditioned in the world model and critic, hidden from the actor.
- `--failure-directed`: periodically sweep failed trick variants and oversample them on reset (30% of resets).
- `--snow-graph` / `--fused-returns`: optional CUDA graph capture for snow substeps and a fused Triton kernel for critic returns.
- `--no-compile`: disable `torch.compile` on CUDA.

### PPO (mjlab default)

```bash
uv run train Snowboard-Ride-G1 --env.scene.num-envs 4096
uv run train Snowboard-Jump-G1 --env.scene.num-envs 4096 \
  --agent.resume True --agent.load-run <ride-run-dir>
```

Add `--gpu-ids None` to run PPO on CPU.

## Reference motions

Bundled clips (`src/g1_snowboard/references.npz`) are phase-indexed (approach, flight, landing) with 4 style variants per clip. They are fitted from online videos of real riders using RT-DETR (`PekingU/rtdetr_r50vd_coco_o365`) and ViTPose++ Huge (`usyd-community/vitpose-plus-huge`), keeping both feet in the bindings and removing self-collisions. Clips provide body pose only; whole-body rotation comes from `tricks.py`.

Rebuild and preview clips after editing `src/g1_snowboard/reference.py` or `video_clips.npz`:

```bash
uv run python -m g1_snowboard.reference
uv run python scripts/preview_reference.py --trick indy fs_cork_720
```

To plug in your own retargeted `.npz` clip (`joint_pos`, `joint_names`, `start`, `takeoff`, `landing`, `end`), set `cfg.actions["snow"].reference_files = {"spin_left": "clip.npz"}` in `tasks.py`.

## Codebase layout

- `src/g1_snowboard/park.py` — analytic snow surface and kickers (heightfield is rendering-only)
- `src/g1_snowboard/snow.py` — 27-point board-snow contact, edge engagement, sidecut, and side shear (2 ms substeps)
- `src/g1_snowboard/robot.py` & `motors.py` — G1 with rigid left binding, welded right foot, board hand-collision, and Unitree torque-speed curves
- `src/g1_snowboard/mdp.py`, `tricks.py`, `tasks.py` — observations, rewards, terminations, and 32-trick pool
- `src/g1_snowboard/world_model.py`, `wm_trainer.py`, `focus.py` — learned dynamics, imagination loop, and failure-directed practice
- `scripts/` — training (`train_wm.py`), rollouts (`rollout.py`, `render_sequences.py`), evaluation (`evaluate_freestyle.py`, `evaluate_ride.py`, `audit_touchdown.py`), and benchmarks (`benchmark.py`, `benchmark_training.py`)

Run tests with `uv run pytest`.

## Limits

- Snow is hard-packed (no powder, ruts, or spray) and the board is rigid (no flex or ollie pop).
- Only the board interacts with snow; body contact ends the episode.
- Motor friction, delay, and thermal limits are not modeled; hands have no fingers (grabs are 100 ms proximity touches within 8 cm).
- Not every trick is equally reliable; see the [Hugging Face model card](https://huggingface.co/brownian-m/SnowboardMimic) and [PHYSICS.md](PHYSICS.md) for per-trick rates and physics diagnostics.
- Simulation only—not yet tested on hardware.
