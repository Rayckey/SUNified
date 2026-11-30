"""Manual return to the Wework simulation reset pose and verified Robotiq opening."""

import socket
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

from .wework import rig_calibration


HOME_SPEED_FACTOR = 0.3
HOME_GRIPPER_TIMEOUT_S = 5.0
ROBOTIQ_OPEN_RAW = 3
ROBOTIQ_CLOSED_RAW = 230
GOAL_TOLERANCE_RAD = .003


def prepare_franka_runtime():
    """Bind the FCI controller to GCC's unwinder before loading GStreamer plugins."""
    import ctypes
    from importlib import import_module

    # GStreamer exports libunwind's unversioned _Unwind_Resume globally. Loading
    # libfranka after that can segfault while propagating a motion exception.
    ctypes.CDLL("libgcc_s.so.1", mode=ctypes.RTLD_GLOBAL)
    native = import_module("pylibfranka._pylibfranka")
    if not hasattr(native, "TargetStatus"):
        raise RuntimeError("Install pylibfranka 0.21.3 or newer for Franka position-goal feedback")


class GripperFault(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(f"Robotiq fault 0x{code:02X}")


class Robotiq:
    """One line per request and reply on NucBox TCP 6002. No automatic fault recovery."""

    def __init__(self, host):
        self.socket = socket.create_connection((host, 6002), timeout=2)
        self.socket.settimeout(.5)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.reader = self.socket.makefile("rb")
        self.raw_position = self.object_status = None

    def request(self, line):
        self.socket.sendall((line + "\n").encode("ascii"))
        reply = self.reader.readline(512)
        if not reply.endswith(b"\n"):
            raise ConnectionError("Robotiq connection ended during a reply")
        status, _, payload = reply.decode("ascii").strip().partition(" ")
        if status != "OK":
            raise RuntimeError(f"Robotiq {line.split()[0]} failed: {payload or status}")
        return payload

    def measure(self):
        openness, position, obj, fault = self.request("read").split()
        openness, position, obj, fault = float(openness), int(position), int(obj), int(fault)
        if not 0 <= openness <= 1 or not 0 <= position <= 255 or obj not in range(4):
            raise ValueError("Invalid Robotiq feedback")
        if fault:
            raise GripperFault(fault)
        stroke = ROBOTIQ_CLOSED_RAW - ROBOTIQ_OPEN_RAW
        if abs(openness - np.clip((ROBOTIQ_CLOSED_RAW - position) / stroke, 0, 1)) > 1 / stroke:
            raise ValueError("Robotiq openness disagrees with its measured encoder position")
        self.raw_position, self.object_status = position, obj
        return openness

    def target(self, value):
        self.request(f"write openness {value:.6f} 0.25 0.1")

    def close(self):
        try:
            self.reader.close()
        finally:
            self.socket.close()


class WeworkHome:
    """Own the arm and gripper only while executing the single registered Home pose."""

    def __init__(self, robot_ip, gripper_host, arm_urdf):
        self.robot_ip, self.host = robot_ip, gripper_host
        self.goal = np.asarray(rig_calibration()["home_joints_rad"], dtype=float)
        joints = {j.get("name").rsplit("_", 1)[-1]: j for j in ET.parse(arm_urdf).findall("joint")
                  if j.get("type") == "revolute"}
        limits = [joints[f"joint{i}"].find("limit") for i in range(1, 8)]
        lower, upper, velocity = (np.asarray([float(limit.get(k)) for limit in limits])
                                  for k in ("lower", "upper", "velocity"))
        if (self.goal.shape != (7,) or not np.all((lower <= self.goal) & (self.goal <= upper))
                or not np.isfinite([lower, upper, velocity]).all() or not np.all(velocity > 0)):
            raise ValueError("Invalid Home goal or joint limits in the configured Franka arm model")
        self.max_velocities = (velocity * HOME_SPEED_FACTOR).tolist()
        self.lock = threading.RLock()
        self.arm = self.controller = self.hand = None
        self.hand_commanded = False
        self.last_jaw = self.idle_since = self.open_sent_at = None

    def open(self):
        """Connect and confirm the arm is idle. The gripper is acquired after arrival."""
        import pylibfranka as franka
        with self.lock:
            self.last_jaw = self.open_sent_at = self.idle_since = None
            self.arm = franka.Robot(self.robot_ip, franka.RealtimeConfig.kIgnore)
            if self._read_arm_state().robot_mode != franka.RobotMode.Idle:
                raise RuntimeError("Franka must be Idle to begin Home")

    def _read_arm_state(self):
        import pylibfranka as franka

        state = self.arm.read_once()
        if (state.robot_mode not in (franka.RobotMode.Idle, franka.RobotMode.Move)
                or str(state.current_errors) != "[]" or np.any(state.cartesian_collision) or np.any(state.joint_collision)):
            raise RuntimeError(f"Franka controller reported {state.robot_mode}, errors {state.current_errors}")
        return state

    def start_home(self):
        from pylibfranka import AsyncPositionControlHandler as Controller, RobotMode
        with self.lock:
            if self.controller is not None or self.arm is None:
                raise RuntimeError("Home requires an idle arm session")
            state = self._read_arm_state()
            if state.robot_mode != RobotMode.Idle or np.any(state.cartesian_contact) or np.any(state.joint_contact):
                raise RuntimeError("Franka must be Idle and clear of contact to start Home")
            target = Controller.JointPositionTarget(self.goal.tolist())
            config = Controller.Configuration(self.max_velocities, GOAL_TOLERANCE_RAD)
            result = Controller.configure(self.arm, config)
            if result.error_message or result.handler is None:
                raise RuntimeError(f"Franka could not start Home: {result.error_message}")
            self.controller = result.handler
            sent = self.controller.set_joint_position_target(target)
            if sent.error_message or not sent.was_successful:
                raise RuntimeError(f"Franka rejected Home: {sent.error_message}")

    def goal_reached(self):
        from pylibfranka import RobotMode
        with self.lock:
            state = self._read_arm_state()
            feedback = self.controller.get_target_feedback(state)
            status = feedback.status.name
            if feedback.error_message or status not in ("kExecuting", "kTargetReached"):
                raise RuntimeError(f"Franka Home returned {status}: {feedback.error_message or 'goal interrupted'}")
            if not np.isfinite(state.q_d).all() or not np.isfinite(state.q).all():
                raise RuntimeError("Franka returned a non-finite joint reading during Home")
            if status == "kExecuting" and state.robot_mode == RobotMode.Idle:
                now = time.monotonic()
                if self.idle_since is None:
                    self.idle_since = now
                elif now - self.idle_since >= 1.:
                    raise RuntimeError("Franka stayed Idle before acknowledging Home")
            else:
                self.idle_since = None
            return status == "kTargetReached"

    def connect_gripper(self):
        """Claim the gripper after the arm reaches Home and read current feedback."""
        with self.lock:
            if self.arm is None or self.controller is None or not self.goal_reached():
                raise RuntimeError("Franka must reach Home before gripper activation")
            if self.hand is not None:
                return
            hand = Robotiq(self.host)
            try:
                if hand.request("status") != "0":
                    raise RuntimeError("The Robotiq is in use by another client")
                hand.socket.settimeout(20.)  # First activation can take several seconds.
                hand.request("connect")
                hand.socket.settimeout(.5)
                self.hand = hand
                deadline = time.monotonic() + 1.
                while True:
                    try:
                        self.last_jaw = hand.measure()
                        break
                    except GripperFault as exc:
                        if exc.code != 9 or time.monotonic() >= deadline:
                            raise
                        time.sleep(.03)
            except BaseException:
                if self.hand is None:
                    hand.close()
                raise

    def poll_home_gripper(self):
        with self.lock:
            if self.hand is None or not self.goal_reached():
                raise RuntimeError("Franka must hold Home while the jaws open")
            if self.open_sent_at is None:
                self.open_sent_at = time.monotonic()
                self.hand_commanded = True
                self.hand.target(1.)
                return False
            self.last_jaw = self.hand.measure()
            if self.hand.object_status == 3 and self.hand.raw_position <= ROBOTIQ_OPEN_RAW + 1:
                self.hand_commanded = False
                return True
            if time.monotonic() - self.open_sent_at >= HOME_GRIPPER_TIMEOUT_S:
                raise TimeoutError(f"Robotiq did not reach full open (measured {self.last_jaw:.1%})")
            return False

    def _wait_for_stop(self):
        import pylibfranka as franka

        deadline = time.monotonic() + 1.
        state = self.arm.read_once()
        while state.robot_mode == franka.RobotMode.Move and time.monotonic() < deadline:
            state = self.arm.read_once()
        return state

    def _stop_controller(self):
        import pylibfranka as franka

        # The 0.21.3 handler's stop_control() writes a zero joint vector with a finish
        # flag. StopMove and releasing the native handle finish without a position write.
        if self.arm.read_once().robot_mode == franka.RobotMode.Move:
            self.arm.stop()
        state = self._wait_for_stop()
        if state.robot_mode == franka.RobotMode.Move:
            self.arm.stop()
            state = self._wait_for_stop()
        if state.robot_mode not in (franka.RobotMode.Idle, franka.RobotMode.Reflex, franka.RobotMode.UserStopped):
            raise RuntimeError(f"Franka did not acknowledge Stop ({state.robot_mode})")
        self.controller = None

    def stop(self):
        """End the Franka session, hold the measured jaw position, and release both devices."""
        with self.lock:
            errors = []
            if self.controller is not None:
                try:
                    self._stop_controller()
                except Exception as exc:
                    errors.append(str(exc))
            if self.hand_commanded:
                try:
                    self.hand.target(self.hand.measure())
                    self.hand_commanded = False
                except Exception as exc:
                    errors.append(str(exc))
            if errors:
                raise RuntimeError(". ".join(errors))
            if self.hand:
                try:
                    self.hand.request("disconnect")
                finally:
                    self.hand.close()
                    self.hand = None
            self.arm = None
