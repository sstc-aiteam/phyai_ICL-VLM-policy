# UR5 (CB3) setup

The `ur5` backend drives one CB3 UR5 through `ur_rtde`, with a Robotiq 2F gripper on the
tool connector and a RealSense wrist camera. Planning, retiming, settling and the tool
set are shared with the YAM backend; only the hardware layer differs
(`hardware/ur5.py`, `hardware/ur5_ik.py`, `hardware/robotiq_ur.py`).

```bash
python scripts/install_drivers.py ur5 realsense
gpt-policy --config configs/machines/lab-ur5.json --check   # opens no hardware
python -m gpt_policy.hardware.ur5_check --config configs/machines/lab-ur5.json   # read-only robot check
```

Copy `configs/examples/ur5-local.json` to a machine profile and set the values below. If you move it out of `configs/examples/`, change its `extends` paths (`../examples/simulated.json`, `../robots/ur5.json`), which are relative to the file.

## Before the first run

| Item | Where | Notes |
| --- | --- | --- |
| Robot IP | `runtime.interface` | `right_interface` must stay `null` (one arm). |
| Pendant | PolyScope 3.x | Remote control on, External Control program playing, **controller TCP set to zero** (poses are flange poses; the fingertip offset comes from `link6_from_tcp`). |
| Safety | pendant | Set safety planes and speed limits. IK acceptance does not prove collision-free motion. |
| Fingertip TCP | `calibration.link6_from_tcp` | The example ships an approximate 0.15 m z offset. Start from a ruler measurement and confirm it with the hover test below. See [Calibrating the arm](#calibrating-the-arm) for why the pivot tool alone is not enough with flat pads. |
| Wrist camera | `cameras.left`, `vision.camera_intrinsics.left`, `calibration.link6_from_camera.left` | The wrist camera is named `left` so it maps to the only arm. Intrinsics are the D405 factory values; the hand-eye needs the capture below. |
| Arm kinematics | `robot.kinematics_calibration` | This arm's factory DH calibration. Every UR arm differs from the nominal model by millimetres, enough to fail the startup check. Run `python -m gpt_policy.hardware.ur5_kinematics <robot ip>` (read-only) and paste the block into the profile. |
| Fingertip floor | `robot.min_tcp_z_m` | Optional. Targets with a fingertip z below this (base frame, metres) are refused before planning, for `check_path` too. Set it a few millimetres above the working surface, measured with the hover test. It is tied to where the surface is: change it if the setup moves. |
| Robotiq script | `robot.robotiq_preamble` | Path to a Python file defining `ROBOTIQ_PREAMBLE` (the ur_rtde Robotiq preamble). If unset, `ur7e_recorder` is imported when installed. |

At startup the adapter compares its DH model with the controller's own forward
kinematics and refuses to run if they disagree by more than 1 mm, so a wrong robot
model or a non-zero controller TCP offset fails early.

## Bring-up check

Run this before the first agent run, and again after changing calibration or cabling:

```bash
python -m gpt_policy.hardware.ur5_check --config configs/machines/lab-ur5.json --save-frame var/wrist.png
```

It sends no arm motion command. It reads the PolyScope version, robot mode and safety
status from the Dashboard, then opens a **receive-only** RTDE connection (no control
script is uploaded). It reports FAIL, WARN or PASS for:

| Check | Catches |
| --- | --- |
| RTDE feed rate | A stuck or slow receive link (the same fault that froze some recorded episodes). |
| Stops, robot and safety mode | Emergency or protective stop, brakes not released, reduced mode. |
| Joint limits and temperatures | Starting outside `robot.joint_limits_rad`, hot motors. |
| Kinematics vs controller | The DH model not matching the robot, or a rotated controller TCP (FAIL); a non-zero controller TCP offset is a WARN with the measured offset. |
| IK round trip | The solver failing at the arm's current pose. |
| Fingertip TCP pose | Prints the pose the model will see, for you to sanity-check against reality. |
| Camera | A missing or dark frame; prints the device's own intrinsics to paste into `vision.camera_intrinsics` when the profile still has placeholders. |
| Calibration placeholders | Identity TCP, hand-eye or intrinsics, and placeholder serials left in the profile. |

`--no-network` and `--no-camera` limit it to configuration checks. `--test-gripper`
(asks for confirmation unless `--yes`) is the one option that does more: it opens the
control interface and cycles the Robotiq open, half, open. The arm still does not move.

## Calibrating the arm

Each step feeds the next, and the last one checks the whole chain against a ruler. Run them in order.

1. **Arm kinematics.** `python -m gpt_policy.hardware.ur5_kinematics <robot ip>` reads this arm's factory DH calibration (read-only) into `robot.kinematics_calibration`. The nominal UR5 model is 2-3 mm off a real arm. `ur5_check` should then report the flange pose agreeing with the controller to under 1 mm.
2. **Board.** Use a flat, rigid, fixed chessboard and count its *inner* corners (an 8x5 grid has 9x6 squares). **Do not trust the printed square size**: the lab board's file said 10 mm and measured 14.0 mm after printing. Check it two ways that do not use a ruler: the D405 depth to the board against the PnP distance (the ratio is the true size over the assumed size), and the corner residual of the hand-eye fit, which should be sharply lowest at the true size.
3. **Fingertip offset.** Measure flange face to the closed pad tips with a ruler as the starting value. `ur5_tcp_pivot` (hand-guide the tip onto one point from several orientations) is independent of the camera, but **flat pads roll on their edge as the tool tilts**, so it came out 12 mm long on the lab arm (162 mm against a 150 mm ruler). Use a pointed tip if you use it. The value that matters is the one that makes the hover test below agree (153 mm).
4. **Hand-eye.** Fix the board, hand-guide the arm to several different viewing poses (different place, height and direction) and capture around each: `python -m gpt_policy.hardware.ur5_handeye --config <profile> --cols 8 --rows 5 --starts 4 --execute --min-flange-z 0.5`. Poses clustered around one start leave a place-dependent error of about 1 cm; four starts brought the board-position scatter from 2.0 to 1.3 mm. The tool only plans unless `--execute` is given, and it checks the board before moving. Paste the printed `link6_from_camera` block into the profile.
5. **End-to-end check.** Run a short agent task to hover 5 cm above a board corner, hold the pose, and measure the fingertip height and sideways offset with a ruler. The model's own claim and the ruler must agree to a few millimetres. This is the only test that includes the whole chain; the lab arm went from 6 cm (claimed 5) to 5 cm after the offset and four-start fixes.

Things that went wrong on the way:

- **Flange height floor.** `--min-flange-z` is the *flange* height. The fingertips are the fingertip offset below it when the tool points down, so a floor of 0.4 m puts the fingertips on a table at 0.25 m. Use 0.5 m or more over a floor-level board.
- **Counting corners.** Touch the first and last corners of the grid, counted from the first corner, not the board edge. `ur5_handeye_touch` takes `--indices` when the touches were taken on other corners.
- **Stuck control scripts.** Killing a process while it holds the RTDE control connection leaves a control script running on the controller (`running` answers `true` on the dashboard, port 29999). `stop` on the dashboard clears it.
- **`getForwardKinematics` hang.** On CB3 3.13 `ur_rtde` never answers it with an all-zero tool offset, so the adapter uses a 1 micrometre offset.
- **One touch is not a calibration.** A hand touch of a printed corner is only good to several millimetres. Use touches to cross-check, not as the only reference.

## Pick-and-place trials on the lab arm

Twenty-seven runs with the wrist camera only: eight of "pick up the spoon and put it in the bowl", then eight of "pick it up and put it on the blue plate", then four more bowl runs (two of them, 18 and 19, ended without a result), then six more plate runs (22 picked the spoon back off the plate; 23 used a white spoon; 24 and 25 moved a xiangqi piece; 26 used the white spoon with two xiangqi pieces next to its head; 27 moved the 帥 piece with a second piece beside it). The table lists the last fifteen, the settled spoon recipe; the findings below cover all twenty-seven (`robot.min_tcp_z_m` = 0.243 m, 15-decision cap for trials 1-8 and 30 after, pendant safety limits set). A spoon, a bowl and later a plate sat on one flat surface at the board's height. "Confirmed" means the operator looked.

| # | model | grasp | result |
| --- | --- | --- | --- |
| 13 | gpt-6.1-terra | neck, z = 0.255 m, release z = 0.3 m | on the centre of the plate (confirmed) |
| 14 | gpt-6.1-terra | neck, z = 0.255 m, release z = 0.3 m | on the centre of the plate (confirmed) |
| 15 | gpt-6.1-terra | neck, z = 0.255 m, release z = 0.3 m | on the centre of the plate (confirmed) |
| 16 | gpt-6.1-terra | neck, z = 0.255 m, release z = 0.3 m | on the centre of the plate (confirmed); first run with the `codex-terra` profile |
| 17 | gpt-6.1-terra | neck, z = 0.255 m, release z = 0.35 m over the bowl | in the bowl (confirmed) |
| 18 | gpt-6.1-terra | same as 17 | no result: the grasp and lift worked, then the RTDE link to the robot dropped during the carry and the run hung; killed and the arm moved home by hand |
| 19 | gpt-6.1-terra | carry only, spoon said to be already held | gave up: the spoon was on the table and the gripper open at the first frame, so there was nothing to carry |
| 20 | gpt-6.1-terra | same as 17 | in the bowl (confirmed) |
| 21 | gpt-6.1-terra | neck, z = 0.255 m, release z = 0.3 m | on the centre of the plate (confirmed); 16 decisions, no retries |
| 22 | gpt-6.1-terra | pick the spoon off the plate: neck, z = 0.255 m, then lift to z = 0.42 m and hold | held after the 3 cm and the 17 cm lift, by the model's own wrist-camera check (not confirmed by the operator); 11 decisions; not released |
| 23 | gpt-6.1-terra | white spoon on the white table: neck, z = 0.255 m, release z = 0.3 m | on the centre of the plate (confirmed); 24 decisions, because a close-up disagreed with the first neck estimate and the model re-localised it, and again for the plate centre |
| 24 | gpt-6.1-terra | round xiangqi piece (about 3 cm across, 1 cm thick, red 帥), pinched across its edges: z = 0.245 m, release z = 0.28 m | on the centre of the plate (confirmed); 21 decisions, no retries; the model re-localised the piece and the plate centre several times |
| 25 | gpt-6.1-terra | same as 24 | on the centre of the plate (confirmed); 30 decisions, the whole budget: a sideways move was refused for IK residual (2.3 mm at the edge of the arm's reach, nothing moved) and the first grasp did not lift, so the model reopened and grasped again; first run with the seed-first IK, 288 s against 366 s for trial 24 |
| 26 | gpt-6.1-terra | white spoon on the table with two xiangqi pieces beside its head: neck, z = 0.255 m with the gripper narrowed to opening 0.35 to stay clear of the pieces, release z = 0.3 m | on the centre of the plate (confirmed); 30 decisions, the whole budget, and 454 s: the first two grasps did not lift the spoon (it stayed on the table, then slipped back from the fingertips), the third did. The model reported the pieces untouched; the operator did not confirm that |
| 27 | gpt-6.1-terra | the 帥 piece with a second piece beside it, the other piece and the spoon not to be touched: z = 0.245 m with the gripper narrowed to opening 0.6, release z = 0.28 m | the 帥 piece on the centre of the plate (confirmed); 28 decisions and 337 s: the first close shifted the piece and nothing lifted, the second grasp held. The model reported the other piece still on the table and the spoon untouched but not in view at the end; the operator did not confirm either |

The model comes from the agent profile: `configs/agents/codex-astra.json` (`gpt-6-astra`, what plain `codex` resolves to) or `codex-terra.json` (`gpt-6.1-terra`). Pick one with `--agent codex-terra`, or `"agent": "codex-terra"` in the machine profile. Trials 13-27 used Terra with `runtime.max_decisions` = 30.

What the trials showed:

- **Grasping worked every time on the first eight trials**, on the handle, the head and the neck of a flat spoon, to within the few millimetres of the calibration (descents stopped at the fingertip floor, z = 0.243-0.249 m).
- **The failures were in placing**, not grasping. Lowering a held spoon into the bowl hit the rim once and the pendant limit stopped the arm. "Keep it at least 2 cm above the rim" was read as "stay high" (14 and 26 cm drops). "Lower to about 3 cm above the rim" gave 9 cm: with an RGB wrist camera the model cannot measure the rim to a few millimetres, so it keeps a margin. Give it the measured rim height as an absolute z if you want a short drop.
- **Grasp height decides the plate trials, to the millimetre.** With the spoon flat on the surface, closing at z = 0.26 m was unreliable (it held in one run and missed in another after three closes; a run with no height given pushed the spoon), while z = 0.255 m held in every table run that attempted it (13-18 and 20-23, and 26 on its third attempt; 22 by the model's own check only), including a white spoon on a white table (23). The fingertip offset is good to about 3 mm, so the right number was found by trying, not computed. Give the model an absolute z for the grasp and for the release, and re-find the grasp z if the offset or the surface changes.
- **Releasing 3 cm above the plate** (z = 0.3 m on a surface at about 0.24 m) dropped the spoon onto the plate in all seven plate runs that released there (13-16, 21, 23 and 26). For the bowl, releasing at z = 0.35 m dropped the spoon in without touching the rim (trial 17); an absolute z worked where "a few centimetres above the rim" did not.
- **A thin disc needs a lower grasp.** The xiangqi piece was pinched with the fingertips at z = 0.245 m, 2 mm above the floor, and released at z = 0.28 m in trials 24, 25 and 27, and the piece landed in the plate's recess each time. The first close held only in trial 24: in 25 the piece did not lift and in 27 closing shifted it, and the model grasped again. Three runs, so treat both numbers as a starting point, not a settled recipe. The spoon's 0.255 m does not carry over to other objects.
- **Planning time, not arm speed, was most of the tool time.** Replaying trial 24's moves offline, the planner spent about 95 s of the 155 s the move tools took, because `UR5IK.solve` polished all eight closed-form branches plus the seed (about nine Newton solves) at each of about 4,100 samples. Polishing the seed first and falling back to the full search for a large step or an out-of-tolerance result gives the same paths (largest joint difference 9e-5 rad) about 12 times faster. In trial 25 the tool time fell from 163 s to 88 s and `check_path` from 35 s to 2 s; the run itself is not like-for-like with trial 24 (it had a retry and 9 more decisions).
- **Obstacles beside the target cost grasps.** In trial 26 the model narrowed the gripper to keep the fingers off two chess pieces and needed three grasps at the usual z = 0.255 m, where trial 23 (same spoon, nothing beside it) held the first time. Trial 27 (two pieces side by side, gripper narrowed to opening 0.6) also needed a second grasp after the first close shifted the piece. Two runs, so the cause is not shown: the narrowed opening, the object's position or the lighting could each be responsible. The request said where the pieces were and to keep clear; the model did not need to be told how wide to open.
- **Disk.** Each run records about 10 MB of H.264 video (about 40 MB before the recorder switched from Motion JPEG); one run died when the disk filled. Prune `var/runs` or point `runtime.record_dir` at other storage.
- **The fingertip floor works.** A model that tries to go below it gets the error text and retries; nothing moves.
- **Models differ in style, not in outcome.** Terra looked more often, moved higher and used more tokens (14-15 decisions against 10-13 for Astra).
- **Keep hands out of the scene.** The model noticed a hand in the view once, but only the e-stop and the pendant limits are real protection.
- **Costs** were about $0.4-0.6 per run for Astra by the log's estimate; Terra has no entry in `harness/prices.json` and shows as unpriced.

## Mask from a chair seat into a trash can

Ten runs of "pick up the mask from the red mat and put it in the off-white trash can" with Terra and `runtime.max_decisions` = 30, numbered M1-M10 to keep them apart from the table above. The mask lay flat on the red seat of a chair; the can stood on the floor beside the chair with its lid open. Neither is at table height, so the table's `robot.min_tcp_z_m` = 0.243 m blocked every grasp until it was lowered to 0.07 m for this scene (put it back for table work). The request file is `request_json/pick-mask-red-mat-to-trash-can.json`.

Numbers the model was given (measured with the D405 depth, read-only, then the arm hovered about 0.35 m from the seat):

| Item | Value (base frame) |
| --- | --- |
| Seat surface under the mask | z = 0.079 m (plane fit, 3 mm residual, about 6 degree tilt; good to about 5 mm) |
| Grasp | fingertips at z = 0.083 m, closed there |
| Nearest can rim | about x = 0.497, y = 0.253, z = 0.178 m (triangulated by the model in M8) |
| Placement point | 5 cm inside that rim, x = 0.454, y = 0.227; released from z = 0.3-0.4 m |

| # | what happened |
| --- | --- |
| M1 | floor 0.243 m, no heights given: the model estimated the cloth at z = 0.12 m, the step to 0.230 m was refused, and it gave up at decision 20 without touching anything |
| M2 | floor 0.1 m: the model's two estimates of the seat were 0.065 m and 0.053 m, below the floor, and it gave up at decision 13 |
| M3 | floor 0.07 m, grasp z = 0.083 m given: held on the first close, carried to the can and released from (0.4, 0.5, 0.48); the model reported the mask in the can on its last decision (30 of 30); not confirmed by the operator |
| M4 | cancelled by the operator at decision 3 |
| M5 | protective stop at decision 9, before any grasp, while turning the gripper to point down at (0.02, 0.4, 0.5); the pendant reason was not read |
| M6 | held on the first close, but the held mask hid the can from the wrist camera; after about 10 decisions of searching it put the mask back on the seat and gave up at decision 30 |
| M7 | cancelled by the operator at decision 12, still looking for the can with an empty gripper |
| M8 | request changed to look for the can first with an empty gripper: nearest rim and placement point measured, grasp, carry and release worked; the budget ran out at decision 30 while checking the landing; not confirmed |
| M9 | same, with the rim and placement numbers given: 19 decisions, `done` called; mask in the can (confirmed) |
| M10 | the mask had been moved about 9 cm and was re-measured by depth: 27 decisions, released from z = 0.3 m (12 cm over the rim); the model gave up on checking the landing; mask in the can (confirmed) |

What the runs showed:

- **The floor has to sit below the real surface, and the model cannot find the surface.** Its visual estimates of the seat height ran from 0.05 m to 0.12 m. From the home pose, 0.75 m away, depth read the seat 2 cm high with a 17 degree tilt; from 0.35 m it gave 0.079 m and 6 degrees, which is where the D405 is accurate. Measure a new surface from 0.3-0.4 m, then set the floor a few millimetres below it and give the model an absolute grasp z.
- **Look for the can before the grasp.** A held mask blocks the wrist camera (M6). With the request ordered "find the can first, with the gripper empty" and the nearest-rim height and a point 5 cm inside it given, M9 and M10 released correctly. Run M3 also worked, but it spent most of its budget finding the can.
- **Checking the landing is the weak step.** The can rim and the arm hide the inside from most views. M8 and M10 both ran out or gave up while verifying, and only the operator could confirm the result.
- **Objects move between runs.** The mask was about 9 cm from where the request said before M10, and the arm's start pose changed between runs. Re-measure the position by depth before each run; the request holds the position as numbers.
- **Cancelling a run:** send Ctrl-C (SIGINT) to the Python process itself, not to its shell wrapper. The harness stops the motion and homes the arm; a second Ctrl-C skips the homing.

## Behaviour to know

- **Frames.** Poses are in the controller base frame (what RTDE reports). The model sees the calibrated fingertip TCP.
- **Streaming.** `servoJ` at `runtime.trajectory_hz` (125 Hz on CB3) with `robot.servo_lookahead_s` and `robot.servo_gain`. Defaults are slow (`tcp_velocity_m_s` 0.05); raise them only after dry runs with `check_path`.
- **Gripper is open loop.** The Robotiq script cannot report finger position, so `gripper_normalized` is the last command (`1` open, `0` closed; the Robotiq register is inverted internally). Each gripper call stops the arm, sends a custom script (which resets the RTDE session) and resynchronizes the receive link.
- **Faults.** An emergency or protective stop latches a fault for the rest of the process; restart after clearing it.
- **Home.** `return_home` goes back to the joint pose the arm had at startup. Start each run from a safe pose.

## Using `phyai_vla-ur7` recordings as demonstrations

The recorder's LeRobot v3 datasets (7-D joint state/action, `1` = closed gripper, wrist
video) convert to a reviewed `demo.json` bundle that `--demo` loads. The converter reads
the dataset directly, needs `ffmpeg` and `pip install -e '.[lerobot]'`, and calls no model.

```bash
python -m gpt_policy.input.ur_lerobot_demo ~/github/phyai_vla-ur7/open_trashcan \
    --config configs/machines/lab-ur5.json \
    --episodes 0-3 --task "Open the trash can lid" --output var/demos/open_trashcan

gpt-policy "Open the trash can lid" --demo var/demos/open_trashcan/episode-0001
```

- `--config` must be the machine profile you run the robot with. Joint angles are turned into fingertip TCP poses with its `link6_from_tcp`, so demonstrated and live poses share one frame. The frame is only valid while the robot base has not moved relative to the scene.
- **Keyframes** (default 12, at most 24) are the first and last frame, both sides of each gripper change, and frames spread evenly along the joint path. The numeric context keeps every turn, lift and gripper change (5 mm / 5 degree tolerance) and otherwise samples at 1 Hz.
- **Stage labels are mechanical** ("start", "after: gripper closes", "transit, 37% of joint path"). Edit `demo.json` to add descriptions before relying on it; set `--outcome success` only for episodes you have checked.
- **Gripper** values are converted to `0` closed, `1` open and labelled as the recorded open-loop command, not a measured opening or proof of a grasp.
- Episodes whose joints moved less than 0.01 rad are refused (a frozen RTDE feed during recording); `--allow-frozen` overrides. A dataset that kept the recorder's placeholder task text needs `--task`.
- `conversion.json` in each bundle records source file hashes, the chosen frames and the calibration file.
- With several cameras, name them with `--camera observation.images.KEY=NAME`. A single camera is named `left`, matching the wrist camera in the machine profile.
