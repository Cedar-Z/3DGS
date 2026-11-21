Go2 assets for the independent depth-memory experiment

- `go2.xml` and `assets/*` are unmodified from Unitree's official `unitree_mujoco`, pinned at `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`. License: BSD-3-Clause.
- `reference/go2.urdf` is an official `unitree_rl_gym` kinematic reference pinned at `276801e46c5d433564f24658bac64f254b7d2d4b`. It is retained for inspection; its DAE mesh dependencies are not vendored. The running simulator compiles the complete MJCF above.
- `controller/policy.pt` and configuration are the public `fan-ziqi/rl_sar` Go2 robot_lab policy pinned at `376d42c9b128f963ab08579762d5a216a976ce39`. License: Apache-2.0. This pretrained locomotion controller only tracks manually supplied velocities; it does not perform navigation or train the research representation.
- `SOURCE_MANIFEST.json` records SHA256 hashes and sources. Runtime camera, scene and numerical integration changes are applied to an in-memory XML copy by `algorithms/depth_memory/simulation.py`.

The controller produces 12 leg joint targets, converted to bounded joint torques in MuJoCo. All base movement comes from ground contacts. There are no commanded base position edits or external root forces. Zero velocity selects motor-controlled standing; a gyro-only bounded PI adjustment helps yaw-rate tracking. Actual speed can differ from the requested speed, particularly at low speed; scripted velocity commands are not ground-truth trajectories.

The depth camera uses the supplied Go2 deployment's recorded runtime CameraInfo and aligned-depth optical convention. Its mount is an explicit configurable **simulation assumption**, default T_base_optical = (0.26, 0, 0.10, -pi/2, 0, -pi/2). No measured physical camera-to-Go2 transform was available in the reference. Do not treat this as a calibrated hardware mount.

Camera range noise, quantization, isolated and contiguous holes, discontinuity missing pixels, occasional whole-frame loss and latency are simulator-only stress conditions. They are not a measured or calibrated D435i hardware distribution. RGB is not collected or required. Depth rendering includes robot visual geometry and the ceiling. Historical observations delivered after latency keep their original capture time and paired **estimated**, corrupted odometry. No simulator truth, velocity, depth-completion or unknown-space labels are added to the algorithm observation.
