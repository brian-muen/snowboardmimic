# Big Air contact and scoring

## What the previous checks missed

The glide, carving and static load tests imposed modest loads. Pose checks used
kinematic references. Neither measured a bound rider hitting the snow at an
angle. The original clean counter accepted accumulated grab samples and a
ride-away even when the base had passed deep into the terrain.

The C5 iteration 12,400 CPU audit used seed 8642 and two full approaches per
trick. All 64 runs exceeded 10 cm of penetration. Median peak landing depth
was 18.4 cm. The peak right ankle position error reached 7.45 cm. The first
two force samples of a control step reused the same pose because link transforms
still described the previous integration state.

## Model and limits

The simulator refreshes link transforms before each 2 ms snow calculation.
Ten substeps keep the 50 Hz control interval. The right weld has a 4 ms time
constant. The left attachment is rigid. The sampled base shares its rocker,
rounded tips and sidecut with the rendered mesh. The 27 force samples split
the projected 0.285 m² footprint by station and across three rows. The guard
checks all 82 vertices of the bottom outline.

[Mössner and colleagues](https://www.cambridge.org/core/journals/journal-of-glaciology/article/measurement-of-mechanical-properties-of-snow-for-simulation-of-skiing/00DD7880EF30BFB651D61146B3EFC3FA)
measured normal resistance proportional to displaced snow volume. Their slope
measurements span 0.04 to 90 N/mm³. We use the low end (40 MN/m³) as a scale.
It corresponds to fresh snow on a ski slope. The compacted landing at this
venue has no measured force trace.

For positive normal depth d in metres, the pressure in pascals is
`clamp(40e6 × d² / (0.30 + d) − 5000 × normal_speed, 0, 900000)`.
The effective compressed fraction d / (0.30 + d) regularizes the high stiffness
of full-volume compression in an explicit solver. The 0.30 m scale gives
roughly a rider's weight at 3–4 mm of static sink. The damping and pressure
cap are engineering choices. This reversible model omits permanent tracks,
snow fracture and board flex. Field calibration would require force and sink
measurements over multiple impact speeds and edge angles.

## Edge steering and touchdown

Each sample has two friction directions to consider. The flat base glides
along the board axis. An engaged edge glides along the local sidecut. We
compute both friction forces with their own lateral limits, then blend them
by the existing edge engagement factor (linear in sine of tilt from 2° to
20°). Each force opposes slip, so their weighted sum also dissipates energy.
Applying sidecut everywhere and only varying the friction cap used to steer
the board even below the engagement threshold. Uneven loading can still
produce a yaw moment through off-centre drag.

The constrained board test permits translation and rotation about the
surface normal. It holds pitch and roll fixed with joints and refreshes the
pose before every 2 ms force sample. Starting 1 mm above flat snow at 8 m/s
forward and 3 m/s down, a 2° tilt produced 14.4° of yaw in 0.5 s on
`ffce69f` and 3.5° with blended traction at `a52d797` (2.6° now). The corresponding velocity headings
changed by 1.8° and 1.1°. This measures passive steering with an imposed
tilt. The blended model at `a52d797` retained the earlier full-edge law.
During a fast skid, independently saturated samples could provide no
additional resistance to spin.
These tests do not establish a real-world turn radius or edge-catch threshold.

### Sliding and spinning together

The board now uses a pressure-weighted friction limit over the loaded
contact patch, separately along and across each glide direction. Each
sample gets a weight equal to its fraction of total normal load N. For a
direction with coefficient μ, compute the weighted root mean square slip
speed u. Each sample opposes its local slip with its fraction of the total
gain, capped at the smaller of 750 N s/m and μN/u.

For a symmetric flat board sliding sideways at speed v and spinning at
rate ω, u² = v² + r²ω², where r is the load-weighted RMS distance along
the board from its centre. At saturation this gives the force and torque
ellipse F² + (τ/r)² = (μN)². Pure translation keeps its original limit.
Adding spin takes some grip away from translation and produces an opposing
moment even when the nose and tail slide in the same direction. Each
sample dissipates energy, and a lifted part of the board has zero weight.

This is a [limit surface approximation](https://journals.sagepub.com/doi/10.1177/027836499601500603)
for distributed contact. The patch limit allows a fast sample to exceed
its old individual cap. The approximation needs validation on snow.
Off-centre loads and a rider twisting against the board can still cause yaw.

### Skidding, side shear and caught edges

A skidding tilted base pushes snow aside like an inclined wall. With little
base friction, the reaction is normal to the base, so its sideways part is
N tan(tilt). The skid limit is now `min(0.08 + tan(tilt), 1.1)` times the
load. The earlier law ramped to 1.1 at 20°, about 2.5 times the new value.

[Mössner and colleagues](https://www.cambridge.org/core/journals/journal-of-glaciology/article/measurement-of-mechanical-properties-of-snow-for-simulation-of-skiing/00DD7880EF30BFB651D61146B3EFC3FA)
also measured the sideways force at which groomed snow fails. It scales with
engaged length times penetration depth, at 40 to 400 kPa. We use the low end,
40 kPa, which matches the low end used for normal hardness. The outer row
advancing into the snow must shear it over its buried depth, capped at the
board thickness. A lifted leading edge meets no snow and slides free.

The depth in that law comes from the regularized normal model, about 3.3 mm
under a standing rider. Mössner's full-volume stiffness alone would give far
less sink on flat snow, so the force on a flat board is an engineering result
that borrows the measured strength. It dominates near-flat landings. When the
leading edge is buried, the tan(tilt) term is likewise an empirical catch
force. A frictionless tilted base would push the other way.

Sideways on flat snow at 8 m/s, the fixture decelerates as follows.

| Tilt | Leading edge lifted | Leading edge buried |
|---|---:|---:|
| 0° | 0.46 g | 0.46 g |
| 10° | 0.26 g | 0.91 g |
| 20° | 0.44 g | 1.04 g |
| 30° | 0.65 g | 1.17 g |

The previous model gave the same value in both columns, so sliding onto the
wrong edge had no cost. Side shear uses the measured onset of failure as a
sustained force. Sustained cutting may be weaker. Chip flow, side-cut force
speed dependence and snow type remain uncalibrated.

### Rider drag

Drag acts at the exposed links in proportion to the area of their collision
shapes. Applying all of it at the pelvis could add spin during a skid. The
coefficient is 0.20 N s²/m², from 0.31 m² of mean projected area and Cd = 1.
It was 0.27, about an adult human's drag on a 1.3 m robot.

### Rebound

The rigid 36.8 kg fixture rebounds at about two thirds of its impact speed.
That comes from fusing rider and board. With the 3.5 kg board under a sprung
33.3 kg rider, the board stays loaded after 1, 3 and 5 m/s drops, and a test
now covers this. A plastic unloading law was tried and rejected. It stopped
the rigid fixture bouncing but chattered with the light board and raised the
unloaded time of the full rider from 1.4 to 3.1 control steps per landing.

### Matched touchdown replay

The published actor, without retraining, continued from identical states just
before touchdown with seed 8642. Both runs include the tan(tilt) limit and
distributed drag (at the earlier 0.27 total). 97 of 128 starts gave complete windows in both.

| Post-landing 0.5 s | Without side shear | With side shear |
|---|---:|---:|
| Median absolute yaw | 44° | 32° |
| 90th percentile yaw | 90° | 66° |
| Largest yaw | 146° | 119° |
| Median travel change | 2.2° | 3.3° |
| Active at 5 s, of 128 | 73 | 40 |

Riders do pivot a board on snow, and the policy may do so on purpose. No
matched field data exist here for how much a landing should pivot.

## Hands and board

The board is solid to both hands and wrists, using three boxes that follow
the flat centre and upturned tips. The boots are strapped in and excluded.
Previously the board had no collision shape, so a hand could pass through it.

Each arm touches the board with four overlapping spheres along the wrist and hand. A
first version used the G1's hand capsules. A capsule could straddle the 20 mm
deck, where opposite faces pushed against each other and locked the hand in
place. In 84 mid-air Grab resets, 23 hands stayed locked with capsules and
none with spheres. The 90th percentile contact force in the first 20 ms fell
from 3.3 kN to 0.18 kN.

Grab clips now hold the outside of an edge, with the palm against it. Nose and
tail grabs use the toe side of the tip. The old clips pointed the hand down
through the deck. A test keeps every clip out of the board. The G1 hand has no
fingers in this model, so a grab is still judged by 100 ms of proximity and
carries no gripping force. Legs, forearms, torso and head do not collide with
the board.

## Motors and smoothness in flight

Motor torque follows the [torque-speed curves Unitree publishes](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py)
for the G1. Torque holds up to a knee speed, falls linearly to zero at the
no-load speed, and is lower when it drives a motion than when it brakes one.
Knees and hip rolls drop from a flat 139 N m to 111 driving and 131 braking.
Ankles and waist pitch and roll use two motors with an assumed 1:1 linkage.

In flight, the policy changed its joint targets by 0.170 rad RMS per control
step and the joints moved 0.079, against 0.031 in the reference clips. Speeds
passed 60% of no-load in only 0.3% of airborne samples, so the motor curve
alone does not smooth this. Freestyle tasks add a penalty on action changes
in flight, on top of the general one. `evaluate_freestyle.py` reports both
step sizes.

The default weight is 0.75. The policy trained with it (iteration 26,400)
moves the joints 0.060 rad per step in flight, still about twice the clips.
On 384 starts from three seeds not used to select it, it lands all of them
and completes 349 tricks cleanly (91%). The straight mute grab always fails
because the hand stops 10 to 13 cm short. After landing, the board turns a
median of 6° in the audited half second, and 11 of 128 landings still turn
more than 30° while travel turns less than 10°.

A weight of 2.0 gave 0.051 rad, 341 of 384 clean and 2 of 125 such landings,
but the rider stopped reaching for the mute grab. That run started from a
0.75 checkpoint, so the two are not a controlled comparison.

## Other known limits

- The board is rigid. Carve radius therefore grows as the edge angle rises.
  A flexing board tightens its turn instead.
- At 2 ms, very deep flat impacts of the bare 3.5 kg board are near the
  stability limit of explicit contact. Sprung landings stay stable, but peak
  load reads up to about 25% higher than at 1 ms.
- Motors have no friction, delay or heating. Unitree lists friction values
  for them that this model does not use.

## What counts

A counted trick needs a detected landing, less than 0.15 turns of combined
rotation error, a heading within 45° of travel in either direction on the
landing plane, a continuous 100 ms hold within 8 cm for a requested grab,
at least 0.5 s after landing and no fall through episode end. Disqualify the
whole episode for any of the following.

- More than 10 cm normal penetration at any bottom outline vertex
- More than 2 cm right ankle displacement from the binding target
- A penetrating base tilted over 60° relative to the local surface under
  more than 20 N total normal load

Contact above 1 N pauses the airtime and rotation counters immediately.
The landing is confirmed after more than 30 ms of continuous contact, using
alignment from the start of that contact. A brief touch followed by flight
resumes the counters, and the next contact supplies a fresh alignment.
The per-step ride-away reward requires contact. The 0.5 s survival check
uses elapsed time after confirmation.

These are screening thresholds. A clean result still cannot certify the
precise three-dimensional path of a cork. The world model uses control-rate
samples and can miss brief violations. Use simulator verdicts for evaluation.

Run `python scripts/evaluate_freestyle.py --checkpoint PATH` for the balanced
64-start check. Checkpoint selection should call its `evaluate` function, which
reads the terminal verdict before the next episode replaces it.

## Regression checks

Run `python -m pytest -q tests`. The 36.8 kg fixed-attitude impact fixture
starts at 5 m/s normal speed at both 0° and 25°. At 2 ms versus 1 ms, peak
depth must agree within 3 mm and total normal impulse within 5%. The bound
G1 impact test checks that the first two poses differ and that binding drift
stays under 2 cm. This checks numerical sensitivity under controlled impacts.
Long closed-loop trajectories can still diverge.

On the CPU reference run, flat and edged peak depths were 31.3 and 52.8 mm
at 2 ms, versus 31.1 and 52.9 mm at 1 ms. Normal impulses differed by less
than 1%. With the articulated G1 dropped vertically at 5 m/s onto the Ride
slope, peak base depth was 23.2 versus 23.9 mm, and peak binding error was
0.90 versus 0.40 mm. Peak load was more sensitive, 12.0 versus 12.8 kN.
These are simulation diagnostics, unsuitable for hardware load ratings.

## Replay after changing contact

On Linux CPU, an earlier checkpoint (iteration 12,400) with the same seed and
trick schedule gave a median peak landing depth of 5.42 cm and a maximum of
8.17 cm over the landing zone (board center x from 15.5 to 31 m). Peak binding displacement
was 4.83 mm. The old actor scored zero clean episodes in the terminal evaluator.
Hardware and closed-loop trajectories differ from the original Mac audit.

One failed frontside 540 later touched the adjacent, higher runout with its
tail. The resulting 7.74 m overlap was a lane seam artifact. The exit test now
reserves the full base radius in addition to the original 30 cm travel buffer.
Applying this rule at control boundaries to all 64 saved traces ends three
runs earlier, including the 540 at 5.50 s before the seam at 5.548 s. The
maximum in-bounds depth over the entire replay was 8.17 cm. This is a rescore
of recorded states. The buffer assumes at most 30 cm lateral travel in 20 ms.

## Freestyle replay after the steering and scoring changes

The published `freestyle_best_actor.pt` ran without training on CPU with
seed 8642, 32 tricks and all four variants. Use
`scripts/evaluate_freestyle.py --checkpoint PATH --sweep` to repeat the
evaluation at `a52d797`. The intermediate run used the updated scoring with
`snow.py` from `ffce69f`.

| Configuration | Clean / 128 | Survived 0.5 s / 128 | Rotation faults | Terminations |
|---|---:|---:|---:|---:|
| Original main (`ffce69f`) | 109 | 123 | 5 | 11 |
| Updated scoring only | 100 | 123 | 15 | 11 |
| Updated scoring and traction | 66 | 105 | 21 | 33 |

No run recorded a depth or binding fault. Faults can overlap. The first
comparison isolates the verdict change. The second includes the actor's
response to different forces throughout the approach and landing. These
results measure transfer of a fixed policy on one seed. They cannot establish
which model best matches snow in the field.

## Post-landing motion audit

Run the published actor with the same seed and variants for both settings.

```bash
uv run python scripts/audit_touchdown.py --checkpoint checkpoints/freestyle_best_actor.pt
uv run python scripts/audit_touchdown.py --checkpoint checkpoints/freestyle_best_actor.pt --snow-density 400
```

The audit measures net board rotation and change in the direction of the
combined rider and board centre of mass in the local slope frame. It unwraps
angles over 0.5 s starting at the first control sample reporting a confirmed
landing. Centred differences require one more sample of survival. No rewards
or clean labels enter the measurement. The 30° and 10° bins describe motion
only. A deliberate speed check can fall in the same bin as a recovery skid.

CPU replay, seed 8642, 128 starts with the published actor, before retraining.
The same 105 starts supplied complete windows in both runs at `8e58b68`,
before the shared friction budget below.

| Sidewall model | Median absolute yaw | Median absolute travel change | Yaw >30° and travel <10° | Active at 5 s |
|---|---:|---:|---:|---:|
| Disabled | 67.0° | 2.1° | 66/105 | 97/128 |
| Experimental, 400 kg/m³ | 51.5° | 2.6° | 63/105 | 36/128 |

The fourth backside 720 variant still rotated about 185° in both runs with
under 1° of travel change. A pivot can coexist with nearly constant linear
momentum. These data do not establish that the rotational resistance is right.

### Experimental sidewall force

The advancing side displaces a strip of snow. For strip length L, buried
height h limited to the board thickness, and local outward lateral speed u,
the mass swept per second is approximated as ρ L h u. Assuming that mass
takes on speed u gives a resisting force ρ L h u². Each local force opposes
motion and the trailing side contributes zero. This approximation assumes
fresh snow on every pass and ignores compaction history, chip flow, and the
variation in projected sidewall area with tilt.

[UBC's piste overview](https://www.eoas.ubc.ca/courses/atsc113/snow/met_concepts/07-met_concepts/07mn-optimal-ski-pistes/)
provides a density scale. The ski measurements cited above support using
engaged length and depth for initial shear failure. They do not validate
this dynamic force law. The added force may overlap with existing edge grip.
The large change in ride-out behaviour warrants matched field data on slip,
yaw rate, edge angle and snow conditions before enabling it by default.

### Shared friction budget replay

With sidewall displacement disabled, the shared limit gave 108 complete
windows and 92 active runs at 5 s. The earlier pointwise model gave 105
windows and 97 active runs. Of 128 starts, 102 supplied complete windows
under both models. For those matched starts the median absolute yaw changed
from 68.3° to 58.9°, and median absolute travel change from 2.1° to 2.4°.
The fourth backside 720 changed from 184.5° to 139.3° of yaw. Large pivots
still occurred. The count above 30° yaw and below 10° travel changed from
64 to 67 among those 102 starts. These are fixed-policy comparisons on
seed 8642, with no change to landing labels or rewards.

At fixed tilts of 0°, 2°, 5°, 10° and 20° in the 8 m/s forward, 3 m/s down
fixture, reducing the timestep from 2 ms to 1 ms changed yaw at 0.5 s by
at most 0.34°. This measures numerical sensitivity only.
