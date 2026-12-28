"""Read-only calibrated return pose; no robot SDK dependencies."""
import hashlib
import json
import math
from pathlib import Path

def load_return_reference(path, lower, upper):
    path=Path(path)
    content=path.read_bytes()
    raw=json.loads(content)
    values=raw.get('lumos_home_rad')
    if not isinstance(values,list) or len(values)!=6:
        raise ValueError('校准文件缺少六轴 lumos_home_rad，请重新校准。')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
        raise ValueError('校准参考姿态包含无效角度。')
    if any(v<lower[i] or v>upper[i] for i,v in enumerate(values)):
        raise ValueError('校准参考姿态超出现有限位；不启动硬件，请核对校准。')
    target=[float(v) for v in values]+[0.0]
    metadata={'source':'calibration.lumos_home_rad','path':str(path),
              'sha256':hashlib.sha256(content).hexdigest(),
              'state_rad_and_gripper':target,
              'joint_degrees':[math.degrees(v) for v in values],
              'loaded_at':'process startup; restart to use later calibration changes'}
    return target,metadata
