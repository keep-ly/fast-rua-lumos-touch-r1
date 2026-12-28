"""Hardware-free command-bound and mock official dispatch tests."""
import numpy as np
from act_motion_guard import ActMotionGuard,GuardedActDispatcher,MAX_VELOCITY_DEG_S

g=ActMotionGuard()
assert np.allclose(np.rad2deg(g.measured_lower[:6]-g.lower[:6]),2)
assert np.allclose(np.rad2deg(g.upper[:6]-g.measured_upper[:6]),2)
assert g.lower[6]==0 and g.upper[6]==1
# Accept the authorized margin, reject beyond it; startup must not jump.
seed=g.measured_upper.copy();seed[:6]+=np.deg2rad(1.9)
assert np.allclose(g.apply(seed,seed,.02)[0],seed)
outside=seed.copy();outside[0]=g.upper[0]+np.deg2rad(.01)
try:g.apply(outside,outside,.02)
except ValueError:pass
else:raise AssertionError('Seed beyond authorized 2-degree margin accepted')
initial=(g.lower+g.upper)/2
target=g.upper.copy()
result,changed=g.apply(target,initial,.02)
assert np.allclose(np.rad2deg(result[:6]-initial[:6]),[6,6,6,20,20,20])
assert result[6]==1
small=initial.copy();small[:6]+=.001
assert np.array_equal(g.apply(small,initial,.02)[0],small)
for dt in [.01,.02,.04]:
    for sign in [-1,1]:
        candidate=initial+sign*100
        result,_=g.apply(candidate,initial,dt)
        assert np.all(result>=g.lower) and np.all(result<=g.upper)
        assert np.all(np.abs(result[:6]-initial[:6])<=g.max_velocity*dt+1e-12)
class Arm:
    def __init__(self):self.calls=[]
    def set_joint_raw(self,q,v):self.calls.append(('joint',q,v));return True
    def setGripperPosition(self,v):self.calls.append(('gripper',v))
arm=Arm();now=[0.0]
d=GuardedActDispatcher(arm,initial,g,clock=lambda:now[0])
d.send(target)
assert len(arm.calls)==2
try:d.send(target)
except ValueError:pass
else:raise AssertionError('Early dispatch allowed')
now[0]=10 # Long inference pause cannot accumulate a 10-second motion jump.
before=d.previous.copy();after,_=d.send(target)
assert np.all(np.abs(after[:6]-before[:6])<=g.max_velocity*.02+1e-12)
for invalid in [0,-1,float('nan')]:
    try:g.apply(target,initial,invalid)
    except ValueError:pass
    else:raise AssertionError('Invalid dt accepted')
print('PASS: positions, six user velocity limits, gripper unchanged, both directions, rate pacing and mock SDK dispatch; no hardware accessed')
