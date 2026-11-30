import json
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from kuafu.common.wework_workspace import FRONT_RIGHT_BOUNDS
from kuafu.paths import ROBOT_ASSET_ROOT
from kuafu.sim2real.dp3.wework import BASE_FRAME, DepthFrame, OverheadCalibration, overhead_calibration, rig_calibration
from kuafu.sim2real.dp3.wework_cloud import LIVE_TABLE, NUM_POINTS, TableSurface, depth_points, workspace_mask
from kuafu.sim2real.dp3.wework_envora import _ports, _subscribe, _zed_metric_depth
from kuafu.sim2real.dp3.wework_home import GOAL_TOLERANCE_RAD, GripperFault, Robotiq, WeworkHome
from kuafu.sim2real.dp3.wework_inputs import CameraPreview, RigSample
from kuafu.sim2real.dp3.wework_monitor import Monitor, _handler
from kuafu.sim2real.dp3.wework_view import ColorProjection, workspace_depth


def test_robotiq_reports_measured_raw_position_and_faults():
    client, peer = socket.socketpair()
    hand = Robotiq.__new__(Robotiq)
    hand.socket, hand.reader = client, client.makefile("rb")
    with peer:
        try:
            peer.sendall(b"OK 0.497797 117 3 0\nOK 0.497797 117 3 9\nOK 0.0 117 3 0\n")
            assert hand.measure() == pytest.approx(.497797)
            assert hand.raw_position == 117 and hand.object_status == 3
            with pytest.raises(GripperFault, match="0x09"):
                hand.measure()
            with pytest.raises(ValueError, match="encoder"):
                hand.measure()
            assert peer.recv(128) == b"read\nread\nread\n"
        finally:
            hand.close()


@pytest.mark.parametrize("jaw_outcome", ["open", "blocked", "stop", "fault"])
def test_home_sends_one_arm_goal_then_opens_and_verifies_the_gripper(monkeypatch, jaw_outcome):
    modes = SimpleNamespace(Idle="idle", Move="move", Reflex="reflex", UserStopped="user_stopped")
    pose = np.eye(4).flatten(order="F")
    state = SimpleNamespace(q=np.zeros(7), q_d=np.zeros(7), robot_mode=modes.Idle, current_errors=[], F_T_EE=pose, O_T_EE=pose, joint_contact=False,
                            cartesian_contact=False, joint_collision=False, cartesian_collision=False)
    arm, api, handler = Mock(), Mock(), Mock()
    arm.read_once.return_value = state
    api.configure.return_value = SimpleNamespace(handler=handler, error_message=None)
    handler.set_joint_position_target.return_value = SimpleNamespace(was_successful=True, error_message=None)
    feedback = SimpleNamespace(status=SimpleNamespace(name="kExecuting"), error_message=None)
    handler.get_target_feedback.return_value = feedback
    monkeypatch.setitem(sys.modules, "pylibfranka", SimpleNamespace(AsyncPositionControlHandler=api, RobotMode=modes,
                        Robot=Mock(return_value=arm), RealtimeConfig=SimpleNamespace(kIgnore=1)))
    hand = Mock(object_status=3, raw_position=228)
    hand.request.side_effect = lambda command: "0" if command == "status" else ""
    hand.measure.return_value = .00881
    gripper = Mock(return_value=hand)
    monkeypatch.setattr("kuafu.sim2real.dp3.wework_home.Robotiq", gripper)
    arm_urdf = ROBOT_ASSET_ROOT / "fr3_ft_robotiq_2f_85_finrays_tcp/fr3_ft_2f_85_finrays.urdf"
    hw = WeworkHome("robot", "gripper", arm_urdf)
    home = rig_calibration()["home_joints_rad"]
    hw.open()
    home_limits = [.3 * v for v in (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)]
    hw.start_home()
    api.Configuration.assert_called_once_with(home_limits, GOAL_TOLERANCE_RAD)
    api.configure.assert_called_once_with(arm, api.Configuration.return_value)
    api.JointPositionTarget.assert_called_once_with(home)
    with pytest.raises(RuntimeError, match="idle arm session"):
        hw.start_home()
    assert not hw.goal_reached()
    gripper.assert_not_called()
    state.q = state.q_d = home
    feedback.status.name = "kTargetReached"
    assert hw.goal_reached()
    hw.connect_gripper()
    hw.connect_gripper()
    gripper.assert_called_once_with("gripper")
    assert [call.args[0] for call in hand.request.call_args_list] == ["status", "connect"]
    assert not hw.poll_home_gripper()
    hand.target.assert_called_once_with(1.0)
    # A settled reading for the previous closed target and a moving reading at full width
    # can both arrive after the write. Neither finishes Home.
    assert not hw.poll_home_gripper()
    hand.object_status, hand.raw_position, hand.measure.return_value = 0, 3, 1.0
    assert not hw.poll_home_gripper()
    hand.object_status, hand.raw_position, hand.measure.return_value = 3, 5, .991189
    assert not hw.poll_home_gripper()
    hand.object_status, hand.raw_position, hand.measure.return_value = 1, 94, .6
    assert not hw.poll_home_gripper()
    if jaw_outcome == "open":
        hand.object_status, hand.raw_position, hand.measure.return_value = 3, 4, .995594
        assert hw.poll_home_gripper() and hw.last_jaw == .995594
    elif jaw_outcome == "blocked":
        hw.open_sent_at -= 10
        with pytest.raises(TimeoutError, match="did not reach full open.*60.0%"):
            hw.poll_home_gripper()
    elif jaw_outcome == "fault":
        hand.measure.side_effect = [GripperFault(9), .6]
        with pytest.raises(GripperFault):
            hw.poll_home_gripper()
    hw.stop()
    handler.set_joint_position_target.assert_called_once()
    handler.stop_control.assert_not_called()
    assert [call.args[0] for call in hand.target.call_args_list] == ([1.] if jaw_outcome == "open" else [1., .6])
    hand.request.assert_called_with("disconnect")
    hand.close.assert_called_once()
    assert hw.controller is hw.arm is hw.hand is None


def test_camera_preview_expires_registered_depth_independently_of_wrist_rgb():
    preview = CameraPreview.__new__(CameraPreview)
    preview.lock = threading.Lock()
    preview.messages = {}
    now = time.monotonic()
    preview.depth_arrivals = {"overhead": [now-1.5, now-.1], "wrist": [now-.07, now-.035, now]}
    rgb = np.zeros((3, 4, 3), np.uint8)
    xyz = np.ones((4096, 3), np.float32)
    preview.images = {"wrist": (time.monotonic(), rgb)}
    colors = np.zeros((len(xyz), 3), dtype=np.uint8)
    preview.base_cloud = (time.monotonic(), xyz, colors)
    view, _ = preview.read()
    assert view.cloud_frame == BASE_FRAME
    assert view.depth_source == "Overhead ZED depth"
    assert view.overhead_rgb is None and view.wrist_rgb is rgb and view.point_cloud is xyz
    assert view.point_colors is colors
    assert view.depth_rates_hz == {"overhead": .7, "wrist": 28.6}
    assert view.point_cloud is not None
    preview.base_cloud = (time.monotonic() - 5, xyz, colors)
    view, _ = preview.read()
    assert view.wrist_rgb is rgb and view.point_cloud is None and view.cloud_frame == ""


def test_fixed_camera_uses_the_serial_matched_optical_to_base_calibration():
    assert overhead_calibration("different serial") is None
    mount = overhead_calibration("33223528").base_from_optical
    depth = DepthFrame(1., np.ones((1, 1)), np.eye(3))
    xyz, _ = depth_points(depth, mount)
    # One metre along the archived ZED optical axis, in Franka base metres.
    np.testing.assert_allclose(xyz, [[0.7416493, -0.3198245, 0.1495562]], atol=1e-6)


def test_model_depth_samples_matching_native_rays_and_leaves_unobserved_pixels_empty():
    model = OverheadCalibration((3, 2), np.eye(3), np.eye(4))
    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    native = np.array([[2., 0, 1], [0, 2., 0], [0, 0, 1]])
    frame = model.model_depth(DepthFrame(12., source, native))
    assert frame.time_s == 12.
    np.testing.assert_array_equal(frame.intrinsics, np.eye(3))
    np.testing.assert_array_equal(frame.depth_m, [[1, 3, 0], [9, 11, 0]])


def test_base_workspace_includes_boundaries_and_removes_only_the_local_table():
    points = np.array([[.2, -.5, 0.], [.8, .2, .4], [.1999, 0., .2], [.8001, 0., .2],
                       [.4, -.5001, .2], [.4, .2001, .2], [.4, 0., -.0001], [.4, 0., .4001],
                       [.75, -.18, .009], [.75, -.18, .012], [.2, -.49, .001]])
    np.testing.assert_array_equal(workspace_mask(points, LIVE_TABLE),
                                  [True, True, False, False, False, False, False, False, False, True, True])


def test_point_budget_follows_depth_workspace_and_color_visibility_crops():
    depth = np.ones((70, 180), dtype=np.float32)
    depth[:5] = .25
    depth[:, 130:] = 8.
    k = np.diag([1000., 1000., 1.])
    mount = np.eye(4)
    mount[:3, 3] = [.25, 0., -.75]
    image = np.zeros((55, 120, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(120)
    image[:, :, 1] = np.arange(55)[:, None]
    xyz, colors = workspace_depth(DepthFrame(0., depth, k), mount, projection=ColorProjection(120, 55, k),
                                  rgb=image, table=None)
    assert len(np.unique(xyz, axis=0)) == len(xyz) == NUM_POINTS
    assert (xyz[:, 2] == .25).all()
    np.testing.assert_array_equal(colors[:, :2], np.rint((xyz[:, :2] - mount[:2, 3]) * 1000))
    assert colors[:, 1].min() >= 5 and colors[:, 1].max() < 55 and colors[:, 0].max() < 120
    sparse = DepthFrame(0., np.array([[.25, 1.]]), k)
    xyz, colors = workspace_depth(sparse, mount)
    np.testing.assert_allclose(xyz, [[.251, 0., .25]])
    assert colors is None
    empty, _ = workspace_depth(DepthFrame(0., np.full((2, 2), .25), k), mount)
    assert empty.shape == (0, 3)


def test_gateway_scanline_fill_is_rejected_without_erasing_independent_surfaces():
    raw = np.zeros((192, 320), dtype=np.uint16)
    levels = 700 + 4 * np.arange(len(raw), dtype=np.uint16)[:, None]
    raw[:, 10:140] = levels
    raw[:, 180:188] = levels + 2   # A disconnected fragment of the same streak.
    raw[:, 209:224] = 520          # A separate object in the same rows.
    raw[:, 245:308] = 1600         # A broad flat surface confirmed across rows.
    raw[:, -1] = 65535
    scale = np.float32(.001)
    clean = _zed_metric_depth(raw, scale)
    assert not clean[:, :208].any()
    assert not clean[:, -1].any()
    np.testing.assert_array_equal(clean[:, 209:224], raw[:, 209:224] * scale)
    np.testing.assert_array_equal(clean[:, 245:308], raw[:, 245:308] * scale)


def test_dense_depth_over_blank_table_is_removed_in_one_frame():
    h, w = 80, 160
    k = np.array([[500., 0, 80], [0, 500., 40], [0, 0, 1.]])
    camera = ColorProjection(w, h, k)
    mount = np.diag([1., -1., -1., 1.])
    mount[:3, 3] = [.45, 0., .6]
    bench = TableSurface((0., 0., 0.), .009, ((.33, -.12), (.49, -.12), (.49, .12), (.33, .12)))
    depth = np.zeros((h, w), dtype=np.float32)
    rgb = np.full((h, w, 3), 150, dtype=np.uint8)
    depth[36:66, 45:78] = .43
    rgb[36:66, 45:78] = ((np.arange(33) // 2 % 2) * 255)[None, :, None]
    depth[12:28, 130:150] = .4  # Untextured real surface outside the bench sightline.
    expected, _ = depth_points(DepthFrame(0., depth, k), mount)
    depth[5:30, 60:90] = .492   # Dense false sheet in front of the featureless tabletop.
    rgb[5:17, 60:90] = 155
    depth[8:13, 27:34] = .5     # Short, dense streak at the edge of a flat mat.
    rgb[8:13, 27:30] = 5
    xyz, _ = workspace_depth(DepthFrame(0., depth, k), mount, projection=camera, rgb=rgb,
                             table=bench, filter_speckles=True)
    np.testing.assert_array_equal(xyz, expected)


def test_light_speckle_filter_keeps_current_surface_before_sampling():
    k = np.diag([1000., 1000., 1.])
    camera = ColorProjection(96, 96, k)
    mount = np.eye(4)
    mount[:3, 3] = [.25, -.1, -.75]
    depth = np.zeros((96, 96), dtype=np.float32)
    depth[:64, :64] = 1.
    depth[80, 70:73] = .9          # A speck with only two neighbors per point.
    depth[90, 70:86:4] = .9        # Returns 3.6 mm apart.
    rgb = np.full((96, 96, 3), 150, dtype=np.uint8)
    rgb[depth == .9] = [255, 0, 0]

    for stamp, surface_depth in enumerate((1., .965)):
        depth[:64, :64] = surface_depth
        xyz, colors = workspace_depth(DepthFrame(stamp, depth, k), mount, projection=camera, rgb=rgb,
                                      table=None, filter_speckles=True)
        assert len(xyz) == len(np.unique(xyz, axis=0)) == NUM_POINTS
        np.testing.assert_allclose(xyz[:, 2], surface_depth - .75, atol=1e-7)
        assert (colors == 150).all()


def test_true_color_and_spawn_use_the_same_camera_projection():
    k = np.array([[100., 0, 100], [0, 100., 100], [0, 0, 1.]])
    camera = ColorProjection(201, 201, k, np.eye(3), np.array([.01, 0, 0]), np.zeros(8))
    base_from_optical = np.eye(4)
    base_from_optical[2, 3] = -1
    (x0, x1), (y0, y1) = FRONT_RIGHT_BOUNDS
    xyz = np.array([[x0, y0, 0], [x1, y1, 0], [10, 0, 0], [0, 0, -2]])
    optical = xyz - base_from_optical[:3, 3]
    image = np.zeros((201, 201, 3), np.uint8)
    image[70, 131], image[110, 171] = [10, 20, 30], [40, 50, 60]
    kept, rgb = camera.colorize(xyz, optical, image)
    np.testing.assert_array_equal(kept, xyz[:2])
    np.testing.assert_array_equal(rgb, [[10, 20, 30], [40, 50, 60]])
    outline = np.array(camera.spawn_outline(base_from_optical)) * [201, 201] - .5
    np.testing.assert_allclose(outline[[0, 2, 4, 5]], [[131, 70], [171, 110], [131, 90], [171, 90]], atol=1e-5)


def test_envora_subscription_selects_rgb_and_depth_ports_by_name():
    description = ("OK tcpclientsrc host=envora port=5006 ! gdpdepay ! appsink name=depth "
                   "tcpclientsrc host=envora port=5000 ! gdpdepay ! appsink name=rgb")
    meta = {"serial": "33223528", "depth_scale": .001}
    client, gateway = socket.socketpair()
    with client, gateway:
        gateway.sendall(f"{description}\nMETADATA {json.dumps(meta)}\n".encode())
        reply, metadata = _subscribe(client, "zed2i-rgbd/2208x1242@15", threading.Event())
        assert gateway.recv(120) == b"zed2i-rgbd/2208x1242@15 tcp"
    assert metadata == meta
    assert _ports(reply, depth=True) == {"depth": 5006, "rgb": 5000}
    with pytest.raises(ValueError, match="requested streams"):
        _ports(reply, depth=False)


def sample_feed():
    feed = Mock()
    rgb = np.full((3, 4, 3), 128, np.uint8)
    xyz = np.array([[.5, -.1, .2]], np.float32)
    feed.read.return_value = (RigSample(10., rgb, rgb, xyz, cloud_time_s=10.), "Live camera feed.")
    return feed


def test_loopback_status_cameras_crop_and_home_only_routes():
    feed = sample_feed()
    hw = Mock(robot_ip="test", last_jaw=np.nan)
    monitor = Monitor("right-can", feed, hardware=hw)
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(monitor)) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/api/status") as reply:
                status = json.load(reply)
            assert status["gripper_openness"] is None and status["can_home"]
            assert status["workspace"] == {"x": [.2, .8], "y": [-.5, .2], "min_z": 0., "max_z": .4}
            assert status["spawn_area"]["bounds_xy"] == [[.3, .7], [-.3, .1]]
            with urlopen(base + "/api/cloud.bin") as reply:
                raw = reply.read()
            assert int.from_bytes(raw[:4], "little") == 1
            np.testing.assert_allclose(np.frombuffer(raw[4:], dtype="<f4"), [.5, -.1, .2])
            for camera in ("overhead", "wrist"):
                with urlopen(base + f"/camera/{camera}.jpg") as reply:
                    assert reply.headers.get_content_type() == "image/jpeg"
            req = Request(base + "/api/config", data=b'{"task":"pen-cup"}', headers={"Content-Type":"application/json"})
            with urlopen(req) as reply:
                assert json.load(reply)["spawn_area"]["split_y"] == pytest.approx(-.1)
            for route in ("play", "resume"):
                req = Request(base + "/api/" + route, data=b"{}", headers={"Content-Type":"application/json"})
                with pytest.raises(HTTPError) as error:
                    urlopen(req)
                assert error.value.code == 404
            hw.open.assert_not_called()
        finally:
            server.shutdown()
            worker.join()
            monitor.close()


@pytest.mark.parametrize("interrupt", [False, True])
def test_home_and_stop_keep_the_camera_dashboard_available(interrupt):
    feed = sample_feed()
    connected, release = threading.Event(), threading.Event()
    hw = Mock(robot_ip="test", last_jaw=.5)
    hw.goal_reached.return_value = hw.poll_home_gripper.return_value = True
    def connect():
        connected.set()
        assert release.wait(3)
    hw.connect_gripper.side_effect = connect
    monitor = Monitor("right-can", feed, hardware=hw)
    try:
        monitor.home()
        assert connected.wait(2)
        status = monitor.status()
        assert status["can_stop"] and status["point_count"] == 1 and status["wrist_available"]
        if interrupt:
            monitor.stop()
        release.set()
        monitor.worker.join(2)
        assert monitor.status()["state"] == ("stopped" if interrupt else "homed")
        hw.start_home.assert_called_once()
        assert hw.poll_home_gripper.call_count == (0 if interrupt else 1)
    finally:
        release.set()
        monitor.close()
