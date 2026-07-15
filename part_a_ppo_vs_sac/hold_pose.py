import time
import numpy as np
import mujoco
import mujoco.viewer

PATH = r"C:\Users\shiva\projects\github\mujoco_menagerie\franka_emika_panda\scene.xml"
model = mujoco.MjModel.from_xml_path(PATH)
data  = mujoco.MjData(model)

# A target pose for the 7 arm joints (radians). The gripper actuator is #8.
target = np.array([0.0, -0.6, 0.0, -1.5, 0.0, 1.6, 0.8])

# Simple PD gains per joint — the "hold it up against gravity" controller.
kp = np.array([600, 600, 400, 400, 200, 150, 60.0])
kd = np.array([ 40,  40,  30,  30,  15,  12,  6.0])

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        q  = data.qpos[:7]      # current joint angles
        dq = data.qvel[:7]      # current joint velocities
        # PD control law: torque = kp*(target-q) - kd*velocity
        data.ctrl[:7] = kp * (target - q) - kd * dq
        data.ctrl[7]  = 255     # open the gripper
        mujoco.mj_step(model, data)   # advance physics one tick
        viewer.sync()
        time.sleep(model.opt.timestep)