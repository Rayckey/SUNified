# Wework live camera and Home console

The Wework bench uses an overhead ZED 2i, a wrist-mounted D405, a Franka FR3v2 and a Robotiq 2F-85. The local dashboard shows both RGB feeds and a colorized point cloud from overhead depth. The 3D origin is the Franka base. Camera viewing requires neither a checkpoint nor an arm connection.

## Open the dashboard

Install the viewer from the SUNified checkout. The camera gateway supplies Envora TCP/GDP streams. On the viewing machine, install GStreamer 1.0, its base and GDP plugins, and the PyGObject bindings for the Python interpreter running the dashboard.

```bash
python -m pip install -e '.[wework]'
python -m kuafu.sim2real.dp3 wework-monitor --camera-host "$CAMERA_HOST"
```

Open the console on the viewing machine. Each camera reconnects independently, and stale images and depth expire independently. [Local dashboard](http://127.0.0.1:8765/)

## Workspace crop and simulation spawn zone

All bounds are inclusive, in metres in the Franka base frame.

| Axis | Display crop | Simulation spawn zone |
|---|---|---|
| X | 0.20 to 0.80 | 0.30 to 0.70 |
| Y | −0.50 to +0.20 | −0.30 to +0.10 |
| Z | 0.00 to 0.40 | Overlay at 0.00 |

The viewer registers all valid overhead depth rays to the base using the matching ZED calibration. It crops XYZ, removes the tabletop inside its measured footprint, rejects unsupported stereo returns, and selects up to **4,096 distinct surviving points**. A sparse frame keeps its measured point count. Wrist RGB supplies a second view. [Workspace and table filter](../src/kuafu/sim2real/dp3/wework_cloud.py) · [Depth and color registration](../src/kuafu/sim2real/dp3/wework_view.py)

On this bench, eight fasteners observed in twelve overhead exposures gave the table plane **Z = 0.00900 X − 0.01661 Y − 0.00861**. Inside the tabletop outline the filter discards points at or below the fitted surface plus 9 mm. This tolerance can also remove the lowest part of an object. The calibration is specific to the registered camera and mount. [Registered optics and Home angles](../src/kuafu/sim2real/dp3/wework_rig.json)

**Show spawn zone** outlines the 0.40 m square on the cloud and overhead image. **Fit spawn zone** zooms to the square. Right Can uses the full square. Pen Cup shows the division between the pen and holder at Y = −0.10 m. [Simulation spawn bounds](../src/kuafu/common/wework_workspace.py)

## Manual Home and gripper feedback

To enable **Home** and **Stop**, install the tested Franka Python binding and supply the controller address and its exported URDF. The Robotiq line-protocol service uses TCP port 6002 on the camera gateway. Use `--gripper-host` when it runs on a different host.

```bash
python -m pip install 'pylibfranka==0.21.3'
python -m kuafu.sim2real.dp3 wework-monitor --camera-host "$CAMERA_HOST" \
  --robot-ip "$FRANKA_HOST" --arm-urdf "$FRANKA_URDF" --enable-home
```

Home sends one native joint-position goal at up to **0.3×** each joint’s configured speed limit. After Franka acknowledges the simulation reset pose, Home requests full jaw opening once. The dashboard reports **Home reached** when the gripper reports target reached and its encoder is within one count of fully open (raw 3). Openness is normalized from 0 closed to 1 open. Stop interrupts Home and holds the measured opening if the jaws were moving. [Home implementation](../src/kuafu/sim2real/dp3/wework_home.py)
