"""Swept-footprint checks for simulated navigation actions."""
import numpy as np
from ..velocity_controller import transition
from ..control import make_controller


class ActionShield:
    def __init__(self,navigation,robot,options):
        self.map,self.robot,self.options=navigation,robot,options
        self.acceleration=make_controller(robot).acceleration.copy()
        size=np.asarray(options['body_half_size_m'])
        x,y=np.meshgrid(np.linspace(-size[0],size[0],21),np.linspace(-size[1],size[1],15))
        self.body_footprint=np.c_[x.ravel(),y.ravel()]
        size=size+options['margin_m']
        x,y=np.meshgrid(np.linspace(-size[0],size[0],21),np.linspace(-size[1],size[1],15))
        self.footprint=np.c_[x.ravel(),y.ravel()]

    def _cells(self,poses,footprint):
        c,s=np.cos(poses[:,2]),np.sin(poses[:,2])
        fx,fy=footprint.T
        xy=np.stack((c[:,None]*fx-s[:,None]*fy,s[:,None]*fx+c[:,None]*fy),-1)+poses[:,None,:2]
        return self.map.cells(xy)

    def pose_clear(self,xyyaw,footprint):
        cells=self._cells(np.asarray(xyyaw,float)[None],footprint)[0]
        if not ((cells>=0)&(cells<self.map.free.shape)).all():return False
        return bool((self.map.floor[tuple(cells.T)]&~self.map.obstacles[tuple(cells.T)]).all())

    def feasible(self,xyyaw,velocities,measured_velocity=None,*,footprint=None,applied_command=None):
        target=np.asarray(velocities,float);n=len(target)
        states=np.broadcast_to(np.asarray(xyyaw,float),(n,3)).copy()
        measured=np.asarray(np.zeros(2) if measured_velocity is None else measured_velocity,dtype=float)
        if measured.shape not in ((2,),(3,)):raise ValueError('measured body velocity must be [vx,w] or [vx,vy,w]')
        planar=self.options.get('dynamics','unicycle')=='planar_twist'
        forward_yaw=measured if len(measured)==2 else measured[[0,2]]
        actual=np.broadcast_to(forward_yaw,(n,2)).copy()
        control=np.broadcast_to(forward_yaw if applied_command is None else applied_command,(n,2)).copy()
        safe=np.ones(n,bool)
        dt=self.options['step_s'];tau=np.asarray(self.options['response_tau_s'])
        footprint=self.footprint if footprint is None else footprint
        hold=self.options['command_hold_s']
        if planar:
            dt=min(dt,1./self.options.get('control_hz',30.))
            lateral=measured[1] if len(measured)==3 else 0.
            c,s=np.cos(states[:,2]),np.sin(states[:,2])
            world_velocity=np.c_[c*forward_yaw[0]-s*lateral,s*forward_yaw[0]+c*lateral]
            yaw_velocity=actual[:,1].copy()
        for step in range(round(self.options['horizon_s']/dt)):
            # Execute until the next policy update, then simulate the braking
            # backup. Holding a command for the whole horizon would reject
            # valid receding-horizon turns in a narrow corridor.
            reference=target if step*dt<hold else np.zeros_like(target)
            control=transition(control,reference,self.acceleration*dt,
                               self.robot['minimum_speed'],self.robot['minimum_turn'])
            if planar:
                # XY inertia is in the world frame. An instantaneous unicycle
                # projection discards sideways drift while turning/braking.
                decay=np.exp(-dt/tau)
                yaw_delta=control[:,1]*dt+(yaw_velocity-control[:,1])*tau[1]*(1.-decay[1])
                heading=states[:,2]+yaw_delta*.5
                desired=np.c_[np.cos(heading),np.sin(heading)]*control[:,:1]
                states[:,:2]+=desired*dt+(world_velocity-desired)*tau[0]*(1.-decay[0])
                world_velocity=desired+(world_velocity-desired)*decay[0]
                states[:,2]+=yaw_delta
                yaw_velocity=control[:,1]+(yaw_velocity-control[:,1])*decay[1]
            else:
                actual+=(control-actual)*np.minimum(1.,dt/tau)
                states[:,2]+=actual[:,1]*dt
                states[:,:2]+=np.c_[np.cos(states[:,2]),np.sin(states[:,2])]*actual[:,:1]*dt
            cells=self._cells(states,footprint);inside=((cells>=0)&(cells<self.map.free.shape)).all(-1)
            valid=np.zeros(inside.shape,bool);ids=cells[inside]
            valid[inside]=self.map.floor[tuple(ids.T)]&~self.map.obstacles[tuple(ids.T)]
            safe&=valid.all(-1)
        return safe

    def select(self,xyyaw,velocities,probabilities,measured_velocity=None,*,quantile=None,applied_command=None,
               forward_blocked=False):
        from .selection import choose
        admissible=(velocities[:,0]<=0.) if forward_blocked else np.ones(len(velocities),bool)
        feasible=admissible&self.feasible(xyyaw,velocities,measured_velocity,applied_command=applied_command)
        margin=self.options['margin_m']
        # Prefer a clearance buffer. When it rejects every candidate, check
        # the physical body so a tight but traversable turn can still proceed.
        if not feasible.any() and margin>0. and self.pose_clear(xyyaw,self.body_footprint):
            feasible=admissible&self.feasible(xyyaw,velocities,measured_velocity,footprint=self.body_footprint,
                                              applied_command=applied_command)
            margin=0.
        info=dict(constraint_margin_m=margin)
        if not feasible.any():return np.zeros(2),dict(intervened=True,feasible_actions=0,selected_token=None,**info)
        selected=choose(np.where(feasible,probabilities,0.),quantile)
        return np.asarray(velocities[selected],float),dict(intervened=selected!=choose(probabilities,quantile),
            feasible_actions=int(feasible.sum()),selected_token=selected,**info)
