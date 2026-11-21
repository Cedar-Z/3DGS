# Migrated from frozen V13 algorithms/navigation_v13/velocity_controller.py; numerical laws preserved.
"""Stateful velocity transitions, independent of goal selection and planning.

Preview never advances state: candidate checks cannot move the controller.
Only an issued, certified command is committed. Hard stops bypass the normal
transition and clear its state. Bounds come from the existing robot contract.
"""
from __future__ import annotations

import math
import numpy as np


def transition(previous,target,change,minimum_speed,minimum_turn,*,ops=np):
    """One setpoint law for live NumPy control and batched Torch prediction."""
    shaped=previous+ops.clip(target-previous,-change,change)
    v,w=shaped[...,0],shaped[...,1]
    release=(target[...,1]==0.)|((target[...,1]*previous[...,1]>0.)&
                               (abs(target[...,1])<abs(previous[...,1])))
    w=ops.where(release,target[...,1],w)
    # At the hardware deadband, float32 prediction and float64 live control
    # must not disagree between zero and breakaway speed because of rounding.
    epsilon=4.*ops.finfo(target.dtype).eps
    v=ops.where(target[...,0]>0.,ops.where(v<minimum_speed,minimum_speed,v),
                ops.where(v<minimum_speed-epsilon,0.,ops.where(v<minimum_speed,minimum_speed,v)))
    turn=ops.copysign(ops.where(abs(w)<minimum_turn,minimum_turn,abs(w)),target[...,1])
    stationary=ops.where((target[...,1]!=0.)&(w*target[...,1]>=0.),turn,
                        ops.where(abs(w)<minimum_turn-epsilon,0.,
                            ops.copysign(ops.where(abs(w)<minimum_turn,minimum_turn,abs(w)),w)))
    return ops.stack((v,ops.where(v==0.,stationary,w)),-1)


class VelocityController:
    def __init__(self, *, maximum_speed, maximum_yaw_rate,
                 linear_acceleration, yaw_acceleration, step_s,
                 minimum_speed=0., minimum_stationary_yaw_rate=0.):
        values=(maximum_speed,maximum_yaw_rate,linear_acceleration,yaw_acceleration,step_s)
        if not all(math.isfinite(v) and v>0. for v in values):
            raise ValueError('positive finite velocity/response limits required')
        if (not math.isfinite(minimum_speed) or not 0.<=minimum_speed<=maximum_speed
                or not math.isfinite(minimum_stationary_yaw_rate)
                or not 0.<=minimum_stationary_yaw_rate<=maximum_yaw_rate):
            raise ValueError('deadbands must fit inside velocity limits')
        self.maximum=np.array([maximum_speed,maximum_yaw_rate],float)
        self.minimum_speed=float(minimum_speed)
        self.minimum_stationary_yaw_rate=float(minimum_stationary_yaw_rate)
        self.acceleration=np.array([linear_acceleration,yaw_acceleration],float)
        self.step_s=float(step_s)
        self.reset()

    def reset(self):
        if hasattr(self,'command'):self.command[:]=0.
        else:self.command=np.zeros(2)
        self.stamp=None

    def preview(self, reference, stamp):
        target=np.asarray(reference,float)
        if target.shape!=(2,) or not np.isfinite(target).all() or not math.isfinite(stamp):
            raise ValueError('finite velocity reference and timestamp required')
        target=np.clip(target,[0.,-self.maximum[1]],self.maximum)
        # A stalled input cannot purchase a large jump at the next callback.
        # The cap is the planner's existing control interval, not a new gain.
        dt=self.interval(stamp)
        if dt==0.:return self.command.copy()
        return transition(self.command,target,self.acceleration*dt,
            self.minimum_speed,self.minimum_stationary_yaw_rate)

    def interval(self,stamp):
        return self.step_s if self.stamp is None else min(self.step_s,max(0.,stamp-self.stamp))

    def snapshot(self,stamp):
        return self.command.copy(),self.interval(stamp)

    def commit(self, command, stamp):
        value=np.asarray(command,float)
        if value.shape!=(2,) or not np.isfinite(value).all() or not math.isfinite(stamp):
            raise ValueError('finite certified command and timestamp required')
        if value[0]<0. or (np.abs(value)>self.maximum+1e-7).any():
            raise ValueError('certified command outside velocity limits')
        if (0.<value[0]<self.minimum_speed-1e-7 or
                value[0]==0. and 0.<abs(value[1])<self.minimum_stationary_yaw_rate-1e-7):
            raise ValueError('certified command inside hardware deadband')
        self.command[:]=value
        self.stamp=float(stamp)
