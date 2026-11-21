"""Simulator-only Go2 velocity tracking with the pinned rl_sar policy.

The controller equations come from the workspace Go2 MuJoCo adapter.
The MuJoCo plant owns physics, while this module owns gait and motor state.
"""
from pathlib import Path

import mujoco
import numpy as np

GO2_ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'go2_sim'


class Go2VelocityController:
    def __init__(self, model):
        import torch

        self._torch = torch
        self.policy = torch.jit.load(str(GO2_ASSETS / 'controller/policy.pt'), map_location='cpu').eval()
        names = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
                 for part in ('hip', 'thigh', 'calf')]
        joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names]
        self.qpos_indices = model.jnt_qposadr[joints]
        self.dof_indices = model.jnt_dofadr[joints]
        self._actuator_order = [joints.index(int(joint)) for joint in model.actuator_trnid[:, 0]]
        self._base_id = model.body('base_link').id
        self.default = np.tile([0., .8, -1.5], 4)
        self.action_scale = np.tile([.125, .25, .25], 4)
        self.target = self.default.copy()
        self.action = np.zeros(12)
        self.command = np.zeros(2)
        self.reset()

    def reset(self):
        self.command[:] = 0.
        self.action[:] = 0.
        self.target[:] = self.default
        self._next_policy = 0.
        self._yaw_integral = 0.
        self._filtered_wz = 0.
        self.policy_updates = 0

    def set_command(self, vx, wz):
        values = np.array([vx, wz], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Velocity command must be finite')
        self.command = np.clip(values, [-.5, -1.], [.5, 1.])

    def apply(self, data):
        moving = bool(np.linalg.norm(self.command) > 1e-5)
        if data.time + 1e-9 >= self._next_policy:
            self._next_policy = data.time + .02
            if moving:
                gyro = data.sensor('imu_gyro').data.copy()
                self._filtered_wz = .8 * self._filtered_wz + .2 * float(gyro[2])
                error = self.command[1] - self._filtered_wz
                self._yaw_integral = float(np.clip(self._yaw_integral + error * .02, -.4, .4))
                wz = np.clip(self.command[1] + .5 * error + .8 * self._yaw_integral, -1.35, 1.35)
                rotation = data.xmat[self._base_id].reshape(3, 3)
                observation = np.r_[gyro * .25, rotation.T @ np.array([0., 0., -1.]),
                    [self.command[0], 0., wz], data.qpos[self.qpos_indices] - self.default,
                    data.qvel[self.dof_indices] * .05, self.action].astype(np.float32)
                with self._torch.inference_mode():
                    predicted = self.policy(self._torch.from_numpy(observation[None])).numpy()[0]
                self.action = np.clip(predicted, -100., 100.)
                if not np.isfinite(self.action).all():
                    raise RuntimeError('Go2 velocity controller produced non-finite joint actions')
                self.target = self.default + self.action * self.action_scale
                self.policy_updates += 1
            else:
                self.target = self.default.copy()
                self.action[:] = 0.
                self._yaw_integral = 0.
                self._filtered_wz = 0.
        kp, kd = (20., .5) if moving else (40., 1.)
        torque = kp * (self.target - data.qpos[self.qpos_indices]) - kd * data.qvel[self.dof_indices]
        data.ctrl[:] = np.clip(torque, -23.5, 23.5)[self._actuator_order]
