"""No motors are touched: stateful fake-bus safety and wire-format tests."""

import http.client
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import DatasetWriter
from hardware import IDS, JOINTS, HardwareError, denormalized, normalized
from server import RequestError, RobotLab, create_server, is_usb_serial, validate_raw

DATASET_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("numpy", "PIL", "pyarrow")
)

CALIBRATION = {
    joint: {
        "id": motor_id,
        "drive_mode": 0,
        "homing_offset": 0,
        "range_min": 100,
        "range_max": 4000,
    }
    for joint, motor_id in IDS.items()
}


class FakeBus:
    joints = JOINTS

    def __init__(self, port="fake", baudrate=1_000_000):
        self.lock = threading.RLock()
        self.port = self
        self.opened = True
        self.motors = dict.fromkeys(IDS.values(), 777)
        self.raw = dict.fromkeys(JOINTS, 2047)
        self.calibration = json.loads(json.dumps(CALIBRATION))
        self.writes = []
        self.on_write = None
        self.follow_goals = True

    def ping(self, motor_id):
        return self.motors.get(motor_id)

    def write(self, register, motor_id, value):
        if self.on_write:
            self.on_write(register, motor_id, value)
        self.writes.append((register, motor_id, value))
        if register == "ID":
            self.motors[value] = self.motors.pop(motor_id)
        if register == "Goal_Position" and self.follow_goals:
            self.raw[JOINTS[motor_id - 1]] = value

    def write_positions(self, values, is_current=lambda: True):
        for joint, value in values.items():
            if not is_current() or not self.opened:
                raise HardwareError("Control session stopped before writing goals")
            self.write("Goal_Position", IDS[joint], value)

    def read(self, register, motor_id):
        for name, sid, value in reversed(self.writes):
            if name == register and sid == motor_id:
                return value
        return 1000 if register == "Max_Torque_Limit" else 0

    def positions(self):
        return {j: self.raw[j] for j in self.joints if j in self.raw}

    def read_calibration(self):
        return {j: self.calibration[j] for j in self.joints}

    def write_calibration(self, value):
        self.calibration = json.loads(json.dumps(value))

    def disable(self):
        for joint in self.joints:
            self.write("Torque_Enable", IDS[joint], 0)

    def check_six(self):
        if self.motors != dict.fromkeys(IDS.values(), 777):
            raise HardwareError("All six motors required")

    def setBaudRate(self, value):
        return True

    def close(self):
        self.opened = False


class FakeCamera:
    def discover(self):
        return [{"index": 0, "name": "USB Camera", "width": 640, "height": 480}]

    def close(self):
        pass

    def close_idle(self):
        pass


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="robot-lab-test-")
        self.root = Path(self.temp.name)
        self.buses = []

        def factory(*args):
            bus = FakeBus(*args)
            self.buses.append(bus)
            return bus

        self.lab = RobotLab(
            self.root / "data",
            bus_factory=factory,
            camera=FakeCamera(),
            port_provider=lambda: [{"device": "/dev/cu.fake"}],
            start_threads=False,
        )
        self.lab.calibration_root = self.root / "calibrations"
        path = self.lab.calibration_path("test", "follower")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(CALIBRATION))

    def tearDown(self):
        self.lab.close()
        self.temp.cleanup()

    def start(self, **extras):
        return self.lab.control_start(
            {
                "port": "/dev/cu.fake",
                "robot_id": "test",
                "mode": "manual",
                "confirm": "ENABLE MOTION",
                **extras,
            }
        )

    def step_request(self, direction="open"):
        from unittest.mock import Mock

        from camera import CameraPool

        self.lab.camera = CameraPool()
        pool = self.lab.camera
        now = time.monotonic()
        pool.readers[2] = (Mock(is_alive=lambda: True), threading.Event())
        pool.frame_times[2] = now
        pool.capture_times[2] = [now]
        return {
            "direction": direction,
            "expected_generation": self.lab.generation,
            "frames": {"2": int(now * 1_000_000)},
        }

    def test_joint_step_moves_only_the_selected_motor_from_its_hold(self):
        self.start()
        bus = self.buses[-1]
        for joint in JOINTS:
            if joint == "gripper":
                continue
            for delta in (2, -1, 5, -5):
                self.lab.last_jog -= 1
                before = bus.raw.copy()
                start = self.lab.commanded_raw[joint]
                bus.raw[joint] -= 4  # Simulate a small, steady tracking error.
                index = len(bus.writes)
                self.lab.arm_step({**self.step_request("joint"), "joint": joint, "delta": delta})
                expected = start + int(delta * 4095 / 360)
                self.assertEqual(bus.writes[index:], [("Goal_Position", IDS[joint], expected)])
                self.assertEqual(bus.raw, {**before, joint: expected})

    def test_joint_step_checks_feedback_frames_and_saved_roll_range(self):
        self.start()
        bus = self.buses[-1]
        joint = "wrist_roll"
        self.lab.wrist_range = (-2, 2)
        request = {**self.step_request("joint"), "joint": joint, "delta": 5}
        before = bus.writes.copy()
        for change in (
            {"joint": "gripper"},
            {"joint": "unknown"},
            {"delta": True},
            {"delta": 0},
            {"delta": 10},
            {"delta": 1.5},
            {"frames": {"2": 1}},
            {"expected_generation": -1},
            {"targets": {"elbow_flex": 5}},
        ):
            with self.assertRaises(RequestError):
                self.lab.arm_step({**request, **change})
        self.assertEqual(bus.writes, before)
        self.lab.arm_step(request)
        self.assertLessEqual(self.lab.action[joint], 2)
        self.assertGreater(self.lab.action[joint], 1.9)
        self.lab.last_jog -= 1
        with self.assertRaises(RequestError):
            self.lab.arm_step({**self.step_request("joint"), "joint": joint, "delta": 1})
        self.assertEqual(len(bus.writes), len(before) + 1)
        bus.follow_goals = False
        jog = {"joint": "elbow_flex", "delta": 1}
        self.lab.arm_step({**self.step_request("joint"), **jog})
        self.lab.last_jog -= 1
        with self.assertRaisesRegex(RequestError, "encoder"):
            self.lab.arm_step({**self.step_request("joint"), **jog})
        self.assertEqual(len(bus.writes), len(before) + 2)

    def test_arm_step_gripper_is_bounded_and_never_replays_a_frame(self):
        self.start()
        bus = self.buses[-1]
        payload = self.step_request()
        start = bus.raw.copy()
        self.lab.arm_step(payload)
        self.assertEqual(bus.raw["gripper"], start["gripper"] + 195)
        before = list(bus.writes)
        with self.assertRaises(RequestError):
            self.lab.arm_step(payload)
        self.lab.last_jog -= 0.41
        payload["frames"]["2"] -= 1
        with self.assertRaises(RequestError):
            self.lab.arm_step(payload)
        self.assertEqual(bus.writes, before)
        self.lab.arm_step(self.step_request("close"))
        self.assertEqual(bus.raw["gripper"], start["gripper"])

    def test_grip_target_only_writes_the_jaw_and_requires_live_manual_admission(self):
        self.start()
        bus = self.buses[-1]
        request = {**self.step_request("grip"), "opening_pct": 18.5}
        before = list(bus.writes)
        for change in [
            {"opening_pct": v} for v in (None, -1, 101, True, 0, 100, "1", float("inf"))
        ] + [
            {"frames": {"2": 1}},
            {"expected_generation": -1},
            {"targets": {"shoulder_pan": 20}},
        ]:
            with self.assertRaises(RequestError):
                self.lab.arm_step({**request, **change})
        self.assertEqual(bus.writes, before)
        self.lab.arm_step(request)
        self.assertEqual(
            bus.writes[len(before) :],
            [("Goal_Position", IDS["gripper"], denormalized("gripper", 18.5, CALIBRATION))],
        )
        with self.assertRaises(RequestError):
            self.lab.arm_step(request)

    def test_arm_step_checks_pose_limits_generation_and_live_views_before_any_write(self):
        self.start()
        bus = self.buses[-1]
        payload = self.step_request("up")
        measured = {j: self.lab.positions[j] for j in JOINTS if j != "gripper"}
        goals = {**measured, "elbow_flex": measured["elbow_flex"] - 1}
        payload.update(measured=measured, targets=goals)
        before = list(bus.writes)
        for change in [
            {"expected_generation": -1},
            {"frames": {}},
            {"frames": {"2": 1}},
            {"frames": {**payload["frames"], "3": 1}},
            {"targets": {**goals, "elbow_flex": 12}},
            {"measured": {**measured, "wrist_flex": 3}},
            {"direction": "unknown"},
        ]:
            with self.assertRaises(RequestError):
                self.lab.arm_step({**payload, **change})
        self.lab.heartbeat -= 3
        with self.assertRaises(RequestError):
            self.lab.arm_step(payload)
        self.assertEqual(bus.writes, before)
        self.lab.heartbeat = time.monotonic()
        self.lab.arm_step(payload)
        self.assertLess(bus.raw["elbow_flex"], 2047)
        self.assertEqual(bus.raw["gripper"], 2047)

    def test_human_control_accepts_small_endpoint_jitter_without_expanding_goals(self):
        self.start()
        bus = self.buses[-1]
        before = json.loads(json.dumps(self.lab.calibration))
        bus.follow_goals = False
        bus.raw["gripper"] = 99
        self.lab._tick()
        self.assertEqual(self.lab.mode, "manual")
        self.assertEqual(self.lab.positions["gripper"], 0)
        self.lab.jog({"joint": "gripper", "delta": -1})
        for register, motor_id, value in bus.writes:
            if register == "Goal_Position":
                entry = before[JOINTS[motor_id - 1]]
                self.assertGreaterEqual(value, entry["range_min"])
                self.assertLessEqual(value, entry["range_max"])
        self.assertEqual(self.lab.calibration, before)
        for value in [92, 4008]:
            bus.raw["gripper"] = value
            self.lab._tick()
        bus.raw["gripper"] = 91
        self.lab._tick()
        bus.raw["gripper"] = -1
        with self.assertRaisesRegex(HardwareError, "Invalid encoder reading"):
            self.lab._tick()

    def test_eight_tick_observation_allowance_is_bounded_at_each_joint_endpoint(self):
        for joint in JOINTS:
            for endpoint, direction in [(100, -1), (4000, 1)]:
                raw = dict.fromkeys(JOINTS, 2047)
                raw[joint] = endpoint + direction * 8
                self.assertEqual(validate_raw(raw, CALIBRATION, range_tolerance=8), raw)
                raw[joint] += direction
                with self.assertRaisesRegex(HardwareError, "outside its saved range"):
                    validate_raw(raw, CALIBRATION, range_tolerance=8)

    def test_encoder_noise_tolerance_keeps_invalid_samples_and_startup_strict(self):
        raw = dict.fromkeys(JOINTS, 2047)
        for value in [False, 1.5, -1, 4096]:
            raw["gripper"] = value
            with self.assertRaisesRegex(HardwareError, "Invalid encoder reading"):
                validate_raw(raw, CALIBRATION, range_tolerance=8)
        raw["gripper"] = 99
        with self.assertRaisesRegex(HardwareError, "outside its saved range"):
            validate_raw(raw, CALIBRATION)
        original_factory = self.lab.bus_factory

        def outside_factory(*args):
            bus = original_factory(*args)
            bus.raw["gripper"] = 99
            return bus

        self.lab.bus_factory = outside_factory
        with self.assertRaisesRegex(HardwareError, "outside its saved range"):
            self.start()
        self.assertFalse(
            any(name == "Torque_Enable" and value == 1 for name, _, value in self.buses[-1].writes)
        )

    def test_leader_and_handguide_follow_upstream_observations_with_valid_encoders(self):
        self.start(mode="handguide")
        bus = self.buses[-1]
        bus.raw["gripper"] = 4008
        self.lab._tick()
        self.assertEqual(self.lab.positions["gripper"], 100)
        self.lab.stop()
        leader_path = self.lab.calibration_path("guide", "leader")
        leader_path.parent.mkdir(parents=True)
        leader_path.write_text(json.dumps(CALIBRATION))
        self.lab.port_provider = lambda: [{"device": "/dev/cu.fake"}, {"device": "/dev/cu.guide"}]
        self.start(mode="leader", leader_port="/dev/cu.guide", leader_id="guide")
        self.lab.leader.raw["gripper"] = 99
        self.lab._tick()
        self.assertEqual(self.lab.action["gripper"], normalized("gripper", 108, CALIBRATION))
        self.lab.leader.raw["gripper"] = 91
        self.lab._tick()
        self.lab.leader.raw["gripper"] = -1
        with self.assertRaisesRegex(HardwareError, "Invalid encoder reading"):
            self.lab._tick()

    def test_operator_stop_acknowledges_previous_fault_without_reopening_hardware(self):
        for reason in (
            "Robot Lab page was hidden; motor torque disabled",
            "Robot Lab page was closed; motor torque disabled",
            "Browser heartbeat timed out; motor torque disabled",
            "Motor safety check failed: Motor scan cancelled by Stop",
            (
                "Motor safety check failed: Motor 3 write Goal_Position=3089 failed: "
                "Incorrect status packet!"
            ),
            "Reposition every joint clear of its stops before identification",
        ):
            with self.subTest(reason=reason):
                self.start()
                bus = self.buses[-1]
                self.lab.stop(reason)
                self.assertEqual(self.lab.error, reason)
                count = len(self.buses)
                writes = list(bus.writes)
                result = self.lab.stop()
                self.assertEqual(result["session"]["mode"], "idle")
                self.assertFalse(result["session"]["torque_enabled"])
                self.assertIsNone(result["session"]["error"])
                self.assertEqual(len(self.buses), count)
                self.assertEqual(bus.writes, writes)
                self.assertEqual(result["diagnostics"]["last_stop"]["reason"], reason)
                self.assertTrue(result["diagnostics"]["last_stop"]["torque_disable_acknowledged"])

    def test_operator_stop_preserves_unacknowledged_motor_cleanup_failure(self):
        self.start()
        with patch.object(
            self.lab.bus, "disable", side_effect=HardwareError("Motor 2 did not reply")
        ):
            self.lab.stop("Robot Lab page was closed; motor torque disabled")
        failure = self.lab.error
        self.assertIn("motor acknowledgement failed", failure)
        result = self.lab.stop()
        self.assertEqual(result["session"]["error"], failure)
        self.assertFalse(result["diagnostics"]["last_stop"]["torque_disable_acknowledged"])

    def test_probe_is_read_only_and_closes(self):
        result = self.lab.probe({"port": "/dev/cu.fake"})
        self.assertTrue(result["ready"])
        self.assertEqual(result["scan_scope"], "expected_ids")
        self.assertEqual(result["unexpected_ids"], [])
        self.assertEqual(self.buses[-1].writes, [])
        self.assertFalse(self.buses[-1].opened)

    def test_discovery_finds_partial_commit_addresses_without_writes(self):
        factory = self.lab.bus_factory
        calls = []

        def interrupted_bus(*args):
            bus = factory(*args)
            bus.motors = dict.fromkeys([1, 2, 3, 103, 104, 105], 777)
            original_ping = bus.ping

            def ping(motor_id):
                calls.append(motor_id)
                return original_ping(motor_id)

            bus.ping = ping
            return bus

        self.lab.bus_factory = interrupted_bus
        normal = self.lab.probe({"port": "/dev/cu.fake"})
        self.assertEqual([motor["id"] for motor in normal["motors"]], [1, 2, 3])
        calls.clear()
        result = self.lab.probe({"port": "/dev/cu.fake", "discover": True})
        self.assertEqual(result["scan_scope"], "all_addresses")
        self.assertEqual(result["unexpected_ids"], [103, 104, 105])
        self.assertEqual([motor["id"] for motor in result["motors"]], [1, 2, 3, 103, 104, 105])
        self.assertTrue(all(motor["stable"] for motor in result["motors"]))
        self.assertFalse(result["ready"])
        self.assertEqual(set(calls), set(range(254)))
        self.assertEqual(len(calls), 254 + 6 * 2)
        self.assertEqual(calls.count(4), 1)
        self.assertEqual(calls.count(103), 3)
        self.assertEqual(self.buses[-1].writes, [])
        self.assertFalse(self.buses[-1].opened)

    def test_discovery_includes_valid_zero_address(self):
        factory = self.lab.bus_factory

        def zero_bus(*args):
            bus = factory(*args)
            bus.motors[0] = bus.motors.pop(6)
            return bus

        self.lab.bus_factory = zero_bus
        result = self.lab.probe({"port": "/dev/cu.fake", "discover": True})
        self.assertEqual(result["unexpected_ids"], [0])
        self.assertEqual([motor["id"] for motor in result["motors"]], list(range(6)))
        self.assertFalse(result["ready"])

    def test_discovery_deadline_closes_bus_without_writes(self):
        with patch("hardware.time.monotonic", side_effect=[0, 0, 21]):
            with self.assertRaisesRegex(HardwareError, "budget; scan is incomplete"):
                self.lab.probe({"port": "/dev/cu.fake", "discover": True})
        self.assertEqual(self.buses[-1].writes, [])
        self.assertFalse(self.buses[-1].opened)

    def test_stop_cancels_discovery_before_next_read_without_writes(self):
        factory = self.lab.bus_factory
        calls = []

        def stopped_bus(*args):
            bus = factory(*args)

            def ping(motor_id):
                calls.append(motor_id)
                self.lab.stop()
                return None

            bus.ping = ping
            return bus

        self.lab.bus_factory = stopped_bus
        with self.assertRaisesRegex(RequestError, "cancelled by Stop"):
            self.lab.probe({"port": "/dev/cu.fake", "discover": True})
        self.assertEqual(calls, [0])
        self.assertEqual(self.buses[-1].writes, [])
        self.assertFalse(self.buses[-1].opened)

    def test_discovery_checks_extra_addresses_even_when_expected_ids_respond(self):
        factory = self.lab.bus_factory

        def extra_bus(*args):
            bus = factory(*args)
            bus.motors[103] = 777
            return bus

        self.lab.bus_factory = extra_bus
        result = self.lab.probe({"port": "/dev/cu.fake", "discover": True})
        self.assertEqual(result["unexpected_ids"], [103])
        self.assertFalse(result["ready"])
        self.assertEqual(self.buses[-1].writes, [])

    def test_discovery_flag_is_validated_before_serial_open(self):
        for invalid in (None, "true", 1, [], {}):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(RequestError, "true or false"):
                    self.lab.probe({"port": "/dev/cu.fake", "discover": invalid})
        self.assertEqual(self.buses, [])

    def test_discovery_failure_closes_without_torque_or_identity_writes(self):
        factory = self.lab.bus_factory

        def corrupt_bus(*args):
            bus = factory(*args)
            original_ping = bus.ping

            def ping(motor_id):
                if motor_id == 103:
                    raise HardwareError("Corrupt motor replies")
                return original_ping(motor_id)

            bus.ping = ping
            return bus

        self.lab.bus_factory = corrupt_bus
        with self.assertRaisesRegex(HardwareError, "Corrupt"):
            self.lab.probe({"port": "/dev/cu.fake", "discover": True})
        self.assertEqual(self.buses[-1].writes, [])
        self.assertFalse(self.buses[-1].opened)

    def test_port_inventory_excludes_bluetooth_and_debug_console(self):
        from types import SimpleNamespace

        for name in ("/dev/cu.Bluetooth-Incoming-Port", "/dev/cu.debug-console", "COM1"):
            self.assertFalse(is_usb_serial(SimpleNamespace(device=name, vid=None)))
        for name in (
            "/dev/cu.usbmodem-test",
            "/dev/cu.wchusbserial123",
            "/dev/ttyUSB0",
            "/dev/ttyACM0",
        ):
            self.assertTrue(is_usb_serial(SimpleNamespace(device=name, vid=None)))
        self.assertTrue(is_usb_serial(SimpleNamespace(device="COM4", vid=0x1A86)))

    def test_real_enumerated_port_required(self):
        with self.assertRaises(RequestError):
            self.lab.probe({"port": "/tmp/arbitrary-file"})
        self.assertEqual(self.buses, [])

    def test_setup_requires_fresh_physical_isolation_confirmation(self):
        with self.assertRaises(RequestError):
            self.lab.setup_motor(
                {"port": "/dev/cu.fake", "joint": "gripper", "confirm": "ASSIGN MOTOR ID"}
            )
        self.assertEqual(self.buses, [])

    def test_setup_rejects_multiple_ids_without_writes(self):
        with self.assertRaises(RequestError):
            self.lab.setup_motor(
                {
                    "port": "/dev/cu.fake",
                    "joint": "gripper",
                    "isolated": True,
                    "confirm": "ASSIGN MOTOR ID",
                }
            )
        self.assertEqual(self.buses[-1].writes, [])

    def test_setup_assigns_only_verified_isolated_motor(self):
        def factory(*args):
            bus = FakeBus(*args)
            bus.motors = {1: 777}
            self.buses.append(bus)
            return bus

        self.lab.bus_factory = factory
        result = self.lab.setup_motor(
            {
                "port": "/dev/cu.fake",
                "joint": "gripper",
                "isolated": True,
                "confirm": "ASSIGN MOTOR ID",
            }
        )
        self.assertEqual(result["assigned"]["id"], 6)
        self.assertIn(("ID", 1, 6), self.buses[-1].writes)
        self.assertEqual(self.buses[-1].writes[-1], ("Lock", 6, 1))
        self.assertEqual(self.buses[-1].read("Lock", 6), 1)
        self.assertFalse(
            any(
                register == "Torque_Enable" and value
                for register, _, value in self.buses[-1].writes
            )
        )

    def test_stop_cancels_isolated_scan_before_any_id_write(self):
        def factory(*args):
            bus = FakeBus(*args)
            bus.motors = {1: 777}
            original_ping = bus.ping

            def ping(motor_id):
                if motor_id == 2:
                    self.lab.stop()
                return original_ping(motor_id)

            bus.ping = ping
            self.buses.append(bus)
            return bus

        self.lab.bus_factory = factory
        with self.assertRaisesRegex(RequestError, "cancelled by Stop"):
            self.lab.setup_motor(
                {
                    "port": "/dev/cu.fake",
                    "joint": "gripper",
                    "isolated": True,
                    "confirm": "ASSIGN MOTOR ID",
                }
            )
        self.assertFalse(any(register == "ID" for register, _, _ in self.buses[-1].writes))
        self.assertFalse(self.buses[-1].opened)
        self.assertIsNone(self.lab.pending_bus)

    def test_start_requires_confirmation_and_calibration(self):
        with self.assertRaises(RequestError):
            self.start(confirm="yes")
        with self.assertRaises(RequestError):
            self.start(robot_id="missing")
        self.assertEqual(self.buses, [])

    def test_startup_hold_uses_sync_packet_and_verifies_before_enabling(self):
        factory = self.lab.bus_factory
        packets = []

        def sync_bus(*args):
            bus = factory(*args)
            write_positions = bus.write_positions
            bus.write_positions = lambda values, is_current: (
                packets.append(dict(values)),
                write_positions(values, is_current),
            )[-1]
            return bus

        self.lab.bus_factory = sync_bus
        self.start()
        self.assertEqual(packets, [dict.fromkeys(JOINTS, 2047)])

    def test_hold_current_position_before_any_torque_enable(self):
        result = self.start()
        bus = self.buses[-1]
        enables = [
            i
            for i, (register, _, value) in enumerate(bus.writes)
            if register == "Torque_Enable" and value == 1
        ]
        goals = [i for i, (register, _, _) in enumerate(bus.writes) if register == "Goal_Position"]
        self.assertEqual(len(enables), 6)
        self.assertLess(max(goals), min(enables))
        self.assertTrue(result["session"]["torque_enabled"])

    def test_gripper_protections_verified_before_any_torque_enable(self):
        original_read = FakeBus.read
        verified = []

        def read(bus, register, motor_id):
            if motor_id == 6 and register in (
                "Max_Torque_Limit",
                "Protection_Current",
                "Overload_Torque",
            ):
                self.assertFalse(any(r == "Torque_Enable" and v for r, _, v in bus.writes))
                verified.append((register, motor_id))
            return original_read(bus, register, motor_id)

        with patch.object(FakeBus, "read", read):
            self.start()
        self.assertEqual(
            verified,
            [("Max_Torque_Limit", 6), ("Protection_Current", 6), ("Overload_Torque", 6)],
        )

    def test_unverified_gripper_protection_aborts_before_any_torque_enable(self):
        original_read = FakeBus.read
        for failed_register in ("Max_Torque_Limit", "Protection_Current", "Overload_Torque"):
            for missing in (False, True):
                with self.subTest(register=failed_register, missing=missing):

                    def read(bus, register, motor_id):
                        if register == failed_register:
                            if missing:
                                raise HardwareError("No status packet")
                            return original_read(bus, register, motor_id) + 1
                        return original_read(bus, register, motor_id)

                    with patch.object(FakeBus, "read", read), self.assertRaises(HardwareError):
                        self.start()
                    bus = self.buses[-1]
                    self.assertFalse(any(r == "Torque_Enable" and v for r, _, v in bus.writes))
                    self.assertFalse(bus.opened)
                    self.assertIsNone(self.lab.pending_bus)
                    self.assertIsNone(self.lab.bus)
                    self.assertFalse(self.lab.torque)
                    self.assertEqual(self.lab.mode, "idle")
                    self.assertEqual(bus.calibration, CALIBRATION)

    def test_uncertain_torque_enable_never_publishes_control_and_disables_all_joints(self):
        def factory(*args):
            bus = FakeBus(*args)

            def fail_torque(register, motor_id, value):
                if register == "Torque_Enable" and value == 1 and motor_id == 3:
                    raise HardwareError("Torque state could not be verified")

            bus.on_write = fail_torque
            self.buses.append(bus)
            return bus

        self.lab.bus_factory = factory
        with self.assertRaisesRegex(HardwareError, "Torque state could not be verified"):
            self.start()
        bus = self.buses[-1]
        self.assertEqual(bus.writes[-6:], [("Torque_Enable", sid, 0) for sid in IDS.values()])
        self.assertFalse(bus.opened)
        self.assertIsNone(self.lab.bus)
        self.assertIsNone(self.lab.pending_bus)
        self.assertFalse(self.lab.torque)
        self.assertEqual(self.lab.mode, "idle")

    def test_recorded_middle_request_validates_before_opening_hardware(self):
        for extras in ({"move_to_middle": "yes"}, {"move_to_middle": True, "mode": "handguide"}):
            with self.assertRaises(RequestError):
                self.start(**extras)
        self.assertEqual(self.buses, [])
        invalid = json.loads(json.dumps(CALIBRATION))
        invalid["gripper"]["range_min"] = 2100
        self.lab.calibration_path("test", "follower").write_text(json.dumps(invalid))
        with self.assertRaisesRegex(ValueError, "Recorded middle for gripper"):
            self.start(move_to_middle=True)
        self.assertEqual(self.buses, [])

    def start_middle(self):
        def factory(*args):
            bus = FakeBus(*args)
            bus.raw = dict.fromkeys(JOINTS, 2200)
            self.buses.append(bus)
            return bus

        self.lab.bus_factory = factory
        return self.start(move_to_middle=True)

    def test_middle_holds_before_enable_then_sends_full_goal_and_waits_for_encoder(self):
        self.start_middle()
        bus = self.buses[-1]
        self.assertEqual(bus.raw, dict.fromkeys(JOINTS, 2200))
        self.lab._tick()
        self.assertTrue(all(abs(v - 2047) <= 1 for v in bus.raw.values()))
        self.assertIsNotNone(self.lab.middle_motion)
        self.lab._tick()
        self.assertIsNone(self.lab.middle_motion)
        self.assertTrue(self.lab.torque)

    def test_middle_retains_full_goal_when_arm_needs_time_to_lift(self):
        self.start_middle()
        bus = self.buses[-1]
        bus.follow_goals = False
        for _ in range(8):
            self.lab._tick()
        self.assertIsNotNone(self.lab.middle_motion)
        self.assertEqual(bus.raw, dict.fromkeys(JOINTS, 2200))
        self.assertTrue(all(abs(v - 2047) <= 1 for v in self.lab.commanded_raw.values()))
        bus.raw = dict.fromkeys(JOINTS, 2047)
        self.lab._tick()
        self.assertIsNone(self.lab.middle_motion)
        self.lab.stop()
        self.assertFalse(self.lab.torque)

    def test_middle_arrival_keeps_the_requested_goal_instead_of_holding_lagging_pose(self):
        self.start(move_to_middle=True)
        bus = self.buses[-1]
        bus.follow_goals = False
        bus.raw = dict.fromkeys(JOINTS, 2067)
        self.lab._tick()
        self.assertIsNone(self.lab.middle_motion)
        self.assertEqual(self.lab.commanded_raw, dict.fromkeys(JOINTS, 2047))
        self.assertEqual(bus.raw, dict.fromkeys(JOINTS, 2067))
        self.assertTrue(self.lab.torque)

    def test_middle_two_degree_default_and_five_degree_option(self):
        for tolerance, expected_arrival in ((2, False), (5, True)):
            with self.subTest(tolerance=tolerance):
                self.start(move_to_middle=True, middle_tolerance=tolerance)
                bus = self.buses[-1]
                bus.raw = dict.fromkeys(JOINTS, 2047)
                bus.raw["shoulder_lift"] += 50
                self.lab._tick()
                self.assertEqual(self.lab.middle_motion is None, expected_arrival)
                self.assertEqual(self.lab.status()["session"]["centering"]["tolerance"], tolerance)
                self.lab.stop()

    def test_middle_tolerance_validation_precedes_serial_open(self):
        for value in (True, "2", None, float("nan"), float("inf"), 0, 5.1):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(RequestError, "Middle tolerance"),
            ):
                self.start(move_to_middle=True, middle_tolerance=value)
        self.assertEqual(self.buses, [])

    def test_middle_allows_more_than_five_degrees_error_without_disabling_lifting(self):
        self.start(move_to_middle=True, middle_tolerance=5)
        bus = self.buses[-1]
        bus.follow_goals = False
        bus.raw["shoulder_lift"] += 150
        self.lab._tick()
        self.assertIsNotNone(self.lab.middle_motion)
        self.assertTrue(self.lab.torque)
        self.assertLess(self.lab.commanded_raw["shoulder_lift"], bus.raw["shoulder_lift"] - 100)

    def test_middle_arrival_outside_band_keeps_full_goal_and_blocks_manual_jogs(self):
        self.start(move_to_middle=True)
        bus = self.buses[-1]
        bus.follow_goals = False
        bus.raw["shoulder_lift"] += 30
        self.lab._tick()
        self.assertIsNotNone(self.lab.middle_motion)
        with self.assertRaisesRegex(RequestError, "recorded middle"):
            self.lab.jog({"joint": "shoulder_lift", "delta": 1})
        self.lab.stop()
        self.assertFalse(self.lab.torque)

    def test_middle_rejects_jogs_and_recordings_and_stop_cancels_future_targets(self):
        self.start_middle()
        with self.assertRaisesRegex(RequestError, "recorded middle"):
            self.lab.jog({"joint": "shoulder_pan", "delta": 1})
        with self.assertRaisesRegex(RequestError, "recorded middle"):
            self.lab.recording_start({})
        self.lab.stop()
        count = len(self.buses[-1].writes)
        self.lab._tick()
        self.assertEqual(len(self.buses[-1].writes), count)
        self.assertIsNone(self.lab.middle_motion)
        self.assertFalse(self.lab.torque)

    def test_stop_during_middle_packet_prevents_later_goal_writes(self):
        self.start_middle()
        bus = self.buses[-1]

        def stop_on_target(register, motor_id, value):
            if register == "Goal_Position":
                bus.on_write = None
                self.lab.stop()

        bus.on_write = stop_on_target
        with self.assertRaises(HardwareError):
            self.lab._tick()
        count = len(bus.writes)
        self.lab._tick()
        self.assertEqual(len(bus.writes), count)
        self.assertFalse(self.lab.torque)

    def test_manual_encoder_lag_keeps_full_goal_for_gravity_loaded_joint(self):
        self.start()
        bus = self.buses[-1]
        bus.follow_goals = False
        self.lab.jog({"joint": "shoulder_lift", "target": 30})
        self.lab._tick()
        self.assertGreater(self.lab.commanded_raw["shoulder_lift"] - bus.raw["shoulder_lift"], 300)
        self.assertTrue(self.lab.torque)
        self.assertIsNone(self.lab.error)

    def test_hold_target_mismatch_prevents_all_torque_enables(self):
        original = FakeBus.read

        def read(bus, register, motor_id):
            return 0 if register == "Goal_Position" else original(bus, register, motor_id)

        with (
            patch.object(FakeBus, "read", read),
            self.assertRaisesRegex(HardwareError, "hold target"),
        ):
            self.start()
        self.assertFalse(any(r == "Torque_Enable" and v for r, _, v in self.buses[-1].writes))

    def test_handguide_never_enables_torque(self):
        self.start(mode="handguide")
        self.assertFalse(
            any(
                register == "Torque_Enable" and value
                for register, _, value in self.buses[-1].writes
            )
        )
        self.assertFalse(self.lab.torque)

    def test_selected_motors_control_never_addresses_excluded_joints(self):
        selected = ["shoulder_pan", "shoulder_lift", "elbow_flex"]

        def factory(*args):
            bus = FakeBus(*args)
            bus.motors = {i: 777 for i in (1, 2, 3)}
            self.buses.append(bus)
            return bus

        self.lab.bus_factory = factory
        result = self.start(joints=selected)
        bus = self.buses[-1]
        self.assertEqual(result["session"]["active_joints"], selected)
        self.assertEqual(set(result["session"]["positions"]), set(selected))
        self.lab.jog({"joint": "elbow_flex", "delta": -1})
        self.lab._tick()
        with self.assertRaisesRegex(RequestError, "valid joint"):
            self.lab.jog({"joint": "gripper", "delta": -1})
        with self.assertRaisesRegex(RequestError, "all six joints"):
            self.lab.recording_start({})
        self.lab.stop()
        self.assertTrue(all(motor_id in (1, 2, 3) for _, motor_id, _ in bus.writes))
        self.assertEqual(bus.writes[-3:], [("Torque_Enable", i, 0) for i in (1, 2, 3)])

    def test_single_elbow_receives_full_middle_goal_without_other_motor_targets(self):
        self.start(joints=["elbow_flex"], move_to_middle=True)
        bus = self.buses[-1]
        bus.raw["elbow_flex"] = 2400
        self.lab._tick()
        self.assertLess(abs(self.lab.commanded_raw["elbow_flex"] - 2047), 2)
        self.assertTrue(all(i == 3 for _, i, _ in bus.writes))
        self.lab.stop()
        self.assertEqual(bus.writes[-1], ("Torque_Enable", 3, 0))

    def test_partial_selection_is_validated_before_serial_open(self):
        for selection in ([], ["elbow_flex", "elbow_flex"], ["missing"], "elbow_flex", [1]):
            with self.assertRaises(RequestError):
                self.start(joints=selection)
        with self.assertRaisesRegex(RequestError, "only in joint control"):
            self.start(joints=["elbow_flex"], mode="handguide")
        self.assertEqual(self.buses, [])

    def test_selected_motor_disappearance_remains_a_hardware_failure(self):
        self.start(joints=["elbow_flex"])
        bus = self.buses[-1]
        bus.raw.pop("elbow_flex")
        with self.assertRaises(HardwareError):
            self.lab._tick()
        self.lab.stop()
        self.assertEqual(bus.writes[-1], ("Torque_Enable", 3, 0))

    def test_missing_selected_motor_aborts_without_enabling_other_motors(self):
        def factory(*args):
            bus = FakeBus(*args)
            bus.motors.pop(3)
            self.buses.append(bus)
            return bus

        self.lab.bus_factory = factory
        with self.assertRaisesRegex(HardwareError, "Selected motor IDs 3"):
            self.start(joints=["elbow_flex"])
        self.assertFalse(any(r == "Torque_Enable" and v for r, _, v in self.buses[-1].writes))
        self.assertTrue(all(i == 3 for _, i, _ in self.buses[-1].writes))

    def test_slider_sends_full_selected_joint_goal_and_exposes_calibrated_limits(self):
        self.start(joints=["elbow_flex"])
        bus = self.buses[-1]
        bus.follow_goals = False
        result = self.lab.jog({"joint": "elbow_flex", "target": 30})
        self.assertGreater(self.lab.commanded_raw["elbow_flex"] - bus.raw["elbow_flex"], 300)
        self.assertEqual(set(result["session"]["joint_limits"]), {"elbow_flex"})
        self.assertAlmostEqual(result["session"]["slider_targets"]["elbow_flex"], 30, delta=0.2)
        self.assertTrue(all(i == 3 for _, i, _ in bus.writes))

    def test_slider_rejects_invalid_targets_and_ambiguous_commands_without_writes(self):
        self.start(joints=["elbow_flex"])
        bus = self.buses[-1]
        before = len(bus.writes)
        for payload in (
            {"joint": "elbow_flex", "target": value}
            for value in (True, None, float("nan"), float("inf"), 1000, -1000)
        ):
            with self.subTest(payload=payload), self.assertRaises(RequestError):
                self.lab.jog(payload)
        for payload in (
            {"joint": "gripper", "target": 20},
            {"joint": "elbow_flex", "target": 20, "delta": 1},
        ):
            with self.assertRaises(RequestError):
                self.lab.jog(payload)
        self.assertEqual(len(bus.writes), before)
        self.lab.heartbeat -= 3
        with self.assertRaisesRegex(RequestError, "heartbeat expired"):
            self.lab.jog({"joint": "elbow_flex", "target": 20})
        self.assertEqual(len(bus.writes), before)

    def test_slider_retarget_changes_only_that_joint_and_jog_uses_requested_target(self):
        self.start()
        bus = self.buses[-1]
        bus.follow_goals = False
        self.lab.jog({"joint": "elbow_flex", "target": 20})
        self.lab.jog({"joint": "gripper", "target": 80})
        gripper = self.lab.commanded_raw["gripper"]
        self.lab.jog({"joint": "elbow_flex", "target": -20})
        previous = self.lab.commanded_raw["elbow_flex"]
        self.lab.last_jog -= 0.2
        self.lab.jog({"joint": "elbow_flex", "delta": -1})
        self.assertLess(self.lab.commanded_raw["elbow_flex"], previous)
        self.assertEqual(self.lab.commanded_raw["gripper"], gripper)

    def test_repeated_slider_goals_do_not_drift_or_shrink_to_stalled_encoder(self):
        self.start()
        bus = self.buses[-1]
        bus.follow_goals = False
        self.lab.jog({"joint": "elbow_flex", "target": 30})
        target = self.lab.commanded_raw["elbow_flex"]
        for _ in range(12):
            self.lab._tick()
        goals = [v for r, i, v in bus.writes if r == "Goal_Position" and i == 3]
        self.assertTrue(all(v == target for v in goals[1:]))
        self.assertTrue(self.lab.torque)

    def test_stop_after_encoder_read_prevents_the_next_control_packet(self):
        self.start()
        bus = self.buses[-1]
        positions = bus.positions

        def stop_after_read():
            raw = positions()
            self.lab.stop()
            return raw

        bus.positions = stop_after_read
        before = len([w for w in bus.writes if w[0] == "Goal_Position"])
        self.lab._tick()
        self.assertEqual(len([w for w in bus.writes if w[0] == "Goal_Position"]), before)
        self.assertFalse(self.lab.torque)

    def test_stop_invalidates_cached_goals_before_a_later_tick(self):
        self.start()
        self.lab.jog({"joint": "elbow_flex", "target": 20})
        bus = self.buses[-1]
        self.lab.stop()
        before = len(bus.writes)
        self.lab._tick()
        self.assertEqual(len(bus.writes), before)
        self.assertIsNone(self.lab.controller)

    def test_large_steps_send_full_destinations_and_accumulate_when_encoder_lags(self):
        self.start(joints=["elbow_flex"])
        bus = self.buses[-1]
        bus.follow_goals = False
        initial = self.lab.commanded_raw["elbow_flex"]
        self.lab.jog({"joint": "elbow_flex", "delta": 10})
        first = self.lab.commanded_raw["elbow_flex"]
        self.lab.last_jog -= 0.2
        self.lab.jog({"joint": "elbow_flex", "delta": 10})
        second = self.lab.commanded_raw["elbow_flex"]
        self.assertGreater(first - initial, 110)
        self.assertGreater(second - first, 110)
        self.assertEqual(bus.raw["elbow_flex"], 2047)
        self.assertTrue(self.lab.torque)

    def test_large_steps_keep_calibration_margin_for_arm_and_gripper(self):
        for joint in ("elbow_flex", "gripper"):
            with self.subTest(joint=joint):
                self.start(joints=[joint])
                self.lab.commanded_raw[joint] = CALIBRATION[joint]["range_max"] - 9
                self.lab.last_jog -= 0.2
                self.lab.jog({"joint": joint, "delta": 10})
                self.assertLessEqual(
                    self.lab.commanded_raw[joint], CALIBRATION[joint]["range_max"] - 8
                )
                self.lab.stop()

    def test_stopped_large_step_cannot_send_any_more_goals(self):
        self.start(joints=["elbow_flex"])
        self.lab.jog({"joint": "elbow_flex", "delta": 10})
        bus = self.buses[-1]
        self.lab.stop()
        before = len(bus.writes)
        self.lab._tick()
        with self.assertRaises(RequestError):
            self.lab.jog({"joint": "elbow_flex", "delta": 10})
        self.assertEqual(len(bus.writes), before)

    def test_jog_bounds_and_rate_limit(self):
        self.start()
        for delta in (10.1, -10.1, 0, float("nan"), float("inf"), True):
            with self.assertRaises(RequestError):
                self.lab.jog({"joint": "shoulder_pan", "delta": delta})
        before = self.lab.positions["shoulder_pan"]
        self.lab.jog({"joint": "shoulder_pan", "delta": 2})
        actual = self.lab.action["shoulder_pan"] - before
        self.assertGreater(actual, 1.8)
        self.assertLessEqual(actual, 2)
        with self.assertRaises(RequestError):
            self.lab.jog({"joint": "shoulder_pan", "delta": 2})

    def test_repeated_jogs_advance_target_when_encoder_has_not_moved(self):
        self.start()
        bus = self.buses[-1]
        for joint in ("elbow_flex", "gripper"):
            origin = bus.raw[joint]
            targets = []
            for _ in range(3):
                bus.raw[joint] = origin
                self.lab.last_jog = 0
                result = self.lab.jog({"joint": joint, "delta": -1})
                targets.append(self.lab.commanded_raw[joint])
                self.assertEqual(result["session"]["targets"][joint], self.lab.action[joint])
            self.assertGreater(origin, targets[0])
            self.assertGreater(targets[0], targets[1])
            self.assertGreater(targets[1], targets[2])

    def test_jogs_can_build_a_le_robot_target_ahead_of_a_gravity_loaded_encoder(self):
        self.start(joints=["elbow_flex"])
        bus = self.buses[-1]
        bus.follow_goals = False
        for _ in range(12):
            self.lab.last_jog -= 0.2
            self.lab.jog({"joint": "elbow_flex", "delta": 1})
        self.assertGreater(self.lab.commanded_raw["elbow_flex"] - bus.raw["elbow_flex"], 110)
        self.assertTrue(self.lab.torque)

    def test_jog_still_rejects_invalid_encoder_data_before_any_new_target(self):
        self.start()
        bus = self.buses[-1]
        bus.raw["elbow_flex"] = -10000
        before = len(bus.writes)
        with self.assertRaises(HardwareError):
            self.lab.jog({"joint": "elbow_flex", "delta": 1})
        self.assertEqual(len(bus.writes), before)

    def test_encoder_displacement_never_becomes_the_base_of_a_button_target(self):
        self.start(joints=["elbow_flex"])
        bus = self.buses[-1]
        previous = self.lab.commanded_raw["elbow_flex"]
        bus.raw["elbow_flex"] = 3500
        self.lab.jog({"joint": "elbow_flex", "delta": 1})
        self.assertLessEqual(self.lab.commanded_raw["elbow_flex"] - previous, 12)

    def test_stop_cancels_startup_before_enable(self):
        def factory(*args):
            bus = FakeBus(*args)

            def on_write(register, motor_id, value):
                if register == "Goal_Position":
                    bus.on_write = None
                    self.lab.stop("Test Stop during startup")

            bus.on_write = on_write
            self.buses.append(bus)
            return bus

        self.lab.bus_factory = factory
        with self.assertRaises(RequestError):
            self.start()
        self.assertIsNone(self.lab.bus)
        self.assertEqual(self.lab.mode, "idle")
        self.assertFalse(
            any(
                register == "Torque_Enable" and value
                for register, _, value in self.buses[-1].writes
            )
        )
        self.assertFalse(self.buses[-1].opened)

    def test_stop_cancels_jog_after_position_read(self):
        self.start()
        bus = self.buses[-1]
        original = bus.positions

        def positions():
            self.lab.stop()
            return original()

        bus.positions = positions
        old_count = len([entry for entry in bus.writes if entry[0] == "Goal_Position"])
        with self.assertRaises(RequestError):
            self.lab.jog({"joint": "shoulder_pan", "delta": 1})
        self.assertEqual(
            old_count, len([entry for entry in bus.writes if entry[0] == "Goal_Position"])
        )

    def test_watchdog_disables_and_closes_without_new_command(self):
        self.start()
        self.lab.heartbeat = time.monotonic() - 3
        thread = threading.Thread(target=self.lab._watchdog, daemon=True)
        thread.start()
        time.sleep(0.25)
        self.lab.finished.set()
        thread.join(1)
        self.assertFalse(self.lab.torque)
        self.assertIsNone(self.lab.bus)
        self.assertFalse(self.buses[-1].opened)
        self.assertIn("heartbeat", self.lab.error)

    def test_watchdog_never_stops_a_session_that_is_still_starting(self):
        # The previous session ended long ago, so the remembered heartbeat is stale.
        self.lab.heartbeat = time.monotonic() - 60
        checks = []
        load = self.lab.rest_positions.load

        def load_during_watchdog(*args):
            # The watchdog thread looks while control start sets up the new session.
            thread = threading.Thread(target=self.lab._watchdog_check, daemon=True)
            thread.start()
            thread.join(0.3)
            checks.append(thread)
            return load(*args)

        with patch.object(self.lab.rest_positions, "load", side_effect=load_during_watchdog):
            self.start()
        checks[0].join(2)
        self.assertFalse(checks[0].is_alive())
        self.assertEqual(self.lab.mode, "manual")
        self.assertTrue(self.lab.torque)
        self.assertIsNone(self.lab.error)

    def test_recording_deadlines_do_not_accumulate_processing_jitter(self):
        from types import SimpleNamespace

        self.start(mode="handguide")
        times = []
        writer = SimpleNamespace(
            episode_active=True,
            fps=10,
            finalized=False,
            id="fake",
            frames=0,
            episodes=[],
            actual_fps=None,
        )
        writer.add_frame = lambda positions, action, image, captured_at: times.append(captured_at)
        self.lab.writer = writer
        self.lab.next_record = 100.0
        with patch("server.time.monotonic", return_value=100.03):
            self.lab._tick()
        self.assertAlmostEqual(self.lab.next_record, 100.1)
        with patch("server.time.monotonic", return_value=100.14):
            self.lab._tick()
        self.assertAlmostEqual(self.lab.next_record, 100.2)
        self.assertEqual(times, [100.03, 100.14])

    def begin_calibration_ranges(self):
        self.lab.calibration_start(
            {
                "port": "/dev/cu.fake",
                "robot_id": "test",
                "role": "follower",
                "confirm": "START CALIBRATION",
            }
        )
        self.lab.calibration_center({})
        self.lab.bus.raw["shoulder_pan"] = 1500
        self.lab._tick()

    def test_calibration_continues_with_expired_browser_heartbeat_and_never_powers_motors(self):
        self.begin_calibration_ranges()
        self.lab.heartbeat = time.monotonic() - 600
        thread = threading.Thread(target=self.lab._watchdog, daemon=True)
        thread.start()
        time.sleep(0.25)
        self.lab.finished.set()
        thread.join(1)
        self.assertEqual(self.lab.mode, "calibration")
        self.assertTrue(self.lab.bus.opened)
        self.assertIsNone(self.lab.status()["session"]["watchdog_seconds"])
        self.assertEqual(self.lab.calibration_state["mins"]["shoulder_pan"], 1500)
        self.assertFalse(any(r == "Torque_Enable" and v for r, _, v in self.lab.bus.writes))

    def test_concurrent_checkpoint_writers_keep_independent_atomic_files(self):
        import os
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from calibration_draft import CalibrationDraft

        self.begin_calibration_ranges()
        value = self.lab.calibration_draft.read()
        writers = [CalibrationDraft(self.root / "data") for _ in range(2)]
        barrier = Barrier(2)
        original_fsync = os.fsync

        def overlap(descriptor):
            original_fsync(descriptor)
            barrier.wait(timeout=5)

        with patch("calibration_draft.os.fsync", side_effect=overlap):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(writer.write, value, force=True) for writer in writers]
                for future in futures:
                    future.result(timeout=10)
        self.assertEqual(self.lab.calibration_draft.read(), value)
        self.assertEqual(list((self.root / "data").glob("*.pending")), [])

    def test_captured_ranges_resume_after_stop_without_repeating_middle(self):
        self.begin_calibration_ranges()
        before = json.loads(json.dumps(self.lab.calibration_state))
        original_file = self.lab.calibration_path("test", "follower").read_bytes()
        self.lab.stop("Cable disconnected")
        self.assertTrue(self.lab.calibration_state["recoverable"])
        self.assertEqual(self.buses[-1].calibration, CALIBRATION)
        self.lab.calibration_start({"resume": True, "confirm": "START CALIBRATION"})
        self.assertEqual(self.lab.mode, "calibration")
        self.assertEqual(self.lab.calibration_state["phase"], "ranges")
        for key in ("mins", "maxes", "offsets"):
            self.assertEqual(self.lab.calibration_state[key], before[key])
        self.assertEqual(self.lab.calibration_path("test", "follower").read_bytes(), original_file)
        self.assertFalse(any(r == "Torque_Enable" and v for r, _, v in self.buses[-1].writes))

    def test_process_restart_recovers_calibration_checkpoint_without_automatic_hardware_access(
        self,
    ):
        self.begin_calibration_ranges()
        self.lab.close()
        count = len(self.buses)
        recovered = RobotLab(
            self.root / "data",
            bus_factory=self.lab.bus_factory,
            camera=FakeCamera(),
            port_provider=self.lab.port_provider,
            start_threads=False,
        )
        recovered.calibration_root = self.lab.calibration_root
        try:
            self.assertEqual(len(self.buses), count)
            self.assertEqual(recovered.mode, "idle")
            self.assertTrue(recovered.calibration_state["recoverable"])
            self.assertIsNone(recovered.calibration_state["error"])
            self.assertIsNone(recovered.error)
            self.assertEqual(recovered.calibration_state["mins"]["shoulder_pan"], 1500)
            recovered.calibration_start({"resume": True, "confirm": "START CALIBRATION"})
            self.assertEqual(recovered.calibration_state["phase"], "ranges")
        finally:
            recovered.close()

    def test_resume_refuses_changed_profile_before_opening_serial(self):
        self.begin_calibration_ranges()
        self.lab.stop("Paused")
        path = self.lab.calibration_path("test", "follower")
        path.write_text(path.read_text() + " ")
        count = len(self.buses)
        with self.assertRaisesRegex(RequestError, "Saved calibration changed"):
            self.lab.calibration_start({"resume": True, "confirm": "START CALIBRATION"})
        self.assertEqual(len(self.buses), count)

    def test_resume_never_overwrites_an_unrecognized_motor_configuration(self):
        self.begin_calibration_ranges()
        self.lab.stop("Paused")
        original_factory = self.lab.bus_factory

        def factory(*args):
            bus = original_factory(*args)
            bus.calibration["elbow_flex"]["homing_offset"] = 42
            return bus

        self.lab.bus_factory = factory
        with self.assertRaisesRegex(RequestError, "Motor configuration changed"):
            self.lab.calibration_start({"resume": True, "confirm": "START CALIBRATION"})
        self.assertEqual(self.buses[-1].calibration["elbow_flex"]["homing_offset"], 42)
        self.assertTrue(all(r == "Torque_Enable" and not v for r, _, v in self.buses[-1].writes))

    def test_checkpoint_write_failure_does_not_prevent_torque_release_and_restoration(self):
        self.begin_calibration_ranges()
        bus = self.lab.bus
        with patch.object(self.lab.calibration_draft, "write", side_effect=OSError("Disk failure")):
            self.lab.stop("Stop requested")
        self.assertFalse(bus.opened)
        self.assertEqual(bus.calibration, CALIBRATION)
        self.assertEqual(bus.writes[-6:], [("Torque_Enable", i, 0) for i in IDS.values()])
        self.assertIn("checkpoint failed", self.lab.error)

    def test_cancel_archives_checkpoint_and_leaves_saved_calibration_untouched(self):
        self.begin_calibration_ranges()
        before = self.lab.calibration_path("test", "follower").read_bytes()
        self.lab.calibration_cancel()
        self.assertIsNone(self.lab.calibration_draft.read())
        self.assertEqual(self.lab.calibration_state["phase"], "idle")
        self.assertTrue(list((self.lab.data_dir / "calibration-history").glob("*-cancelled.json")))
        self.assertEqual(self.lab.calibration_path("test", "follower").read_bytes(), before)

    def test_invalid_calibration_reading_aborts(self):
        self.lab.calibration_start(
            {
                "port": "/dev/cu.fake",
                "robot_id": "new",
                "role": "follower",
                "confirm": "START CALIBRATION",
            }
        )
        self.lab.calibration_center({})
        self.lab.positions = dict.fromkeys(JOINTS, 2047)
        self.lab.bus.raw["elbow_flex"] = 4095
        with self.assertRaises(HardwareError):
            self.lab._tick()
        original = self.lab.original_calibration
        self.lab.stop("Invalid range")
        self.assertEqual(self.buses[-1].calibration, original)
        self.assertEqual(self.lab.calibration_state["phase"], "interrupted")
        self.assertEqual(self.lab.calibration_state["interrupted_stage"], "ranges")
        self.assertEqual(self.lab.calibration_state["error"], "Invalid range")

    def test_center_resets_position_baseline_after_offset_change(self):
        self.lab.calibration_start(
            {
                "port": "/dev/cu.fake",
                "robot_id": "new",
                "role": "follower",
                "confirm": "START CALIBRATION",
            }
        )
        self.lab.positions = dict.fromkeys(JOINTS, 4094)
        bus = self.lab.bus
        with patch.object(
            bus, "positions", side_effect=[dict.fromkeys(JOINTS, 4094), dict.fromkeys(JOINTS, 2047)]
        ):
            self.lab.calibration_center({})
        self.assertEqual(self.lab.positions, dict.fromkeys(JOINTS, 2047))
        self.lab._tick()
        self.assertEqual(self.lab.calibration_state["phase"], "ranges")
        bus.raw["shoulder_pan"] = 4095
        with self.assertRaisesRegex(HardwareError, "implausible jump"):
            self.lab._tick()

    def test_http_center_failure_preserves_interruption_and_allows_restart(self):
        self._check_http_center_failure()

    def test_http_center_decode_exception_restores_and_marks_interrupted(self):
        self._check_http_center_failure(decode=True)

    def _check_http_center_failure(self, decode=False):
        payload = {
            "port": "/dev/cu.fake",
            "robot_id": "new",
            "role": "follower",
            "confirm": "START CALIBRATION",
        }
        self.lab.calibration_start(payload)
        bus = self.lab.bus
        original = self.lab.original_calibration

        def fail_center(register, motor_id, value):
            if register == "Homing_Offset":
                raise HardwareError("Motor 1 write Homing_Offset failed: No status packet")

        def fail_read():
            raise IndexError("list index out of range")

        if decode:
            bus.positions = fail_read
        else:
            bus.on_write = fail_center
        expected = "list index out of range" if decode else "Homing_Offset"
        server = create_server(self.lab, "test-token-" + "a" * 32, port=0)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        try:
            connection.request(
                "POST",
                "/v1/calibration/center",
                "{}",
                {
                    "Authorization": "Bearer test-token-" + "a" * 32,
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            self.assertEqual(response.status, 409)
            self.assertIn(expected, json.loads(response.read())["error"])
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(2)
        self.assertFalse(bus.opened)
        self.assertEqual(bus.calibration, original)
        self.assertFalse(any(r == "Torque_Enable" and v for r, _, v in bus.writes))
        self.assertFalse(self.lab.calibration_path("new", "follower").exists())
        state = self.lab.status()
        self.assertEqual(state["session"]["mode"], "idle")
        self.assertEqual(state["calibration"]["phase"], "interrupted")
        self.assertEqual(state["calibration"]["interrupted_stage"], "center")
        self.assertIn(expected, state["calibration"]["error"])
        self.lab.stop()
        self.assertEqual(self.lab.status()["calibration"]["phase"], "interrupted")
        self.lab.calibration_start(payload)
        self.assertEqual(self.lab.calibration_state["phase"], "center")
        self.assertNotIn("error", self.lab.calibration_state)
        self.assertIsNone(self.lab.error)
        self.lab.stop()
        self.assertEqual(self.lab.calibration_state["phase"], "idle")

    def test_stop_during_center_capture_cannot_resurrect_calibration_phase(self):
        self.lab.calibration_start(
            {
                "port": "/dev/cu.fake",
                "robot_id": "new",
                "role": "follower",
                "confirm": "START CALIBRATION",
            }
        )
        bus = self.lab.bus
        original_positions = bus.positions
        reads = []

        def positions():
            reads.append(True)
            result = original_positions()
            if len(reads) == 2:
                self.lab.stop()
            return result

        bus.positions = positions
        with self.assertRaises(RequestError):
            self.lab.calibration_center({})
        self.assertEqual(self.lab.calibration_state["phase"], "idle")
        self.assertEqual(self.lab.mode, "idle")
        self.assertFalse(self.lab.calibration_path("new", "follower").exists())

    @unittest.skipUnless(DATASET_AVAILABLE, "Dataset dependencies required")
    def test_explicit_close_unsaved_recording_allows_lower_fps_without_deleting_files(self):
        self.start(mode="handguide")
        self.lab.recording_start(
            {"dataset_id": "too-fast", "task": "Reach", "fps": 20, "camera_index": None}
        )
        self.lab.recording_action("start")
        writer = self.lab.writer
        writer.add_frame(dict.fromkeys(JOINTS, 0.0), {}, captured_at=0)
        with self.assertRaises(ValueError):
            writer.add_frame(dict.fromkeys(JOINTS, 0.0), {}, captured_at=0.5)
        self.lab.recording_error = "Capture fell below requested FPS"
        pending = (writer.pending / "frames.jsonl").read_bytes()
        bus_writes = list(self.lab.bus.writes)
        for payload in ({"abandon_empty": True}, {"abandon_empty": "true"}):
            with self.assertRaises(RequestError):
                self.lab.recording_action("finish", payload)
            self.assertIs(self.lab.writer, writer)
        with self.assertRaises(ValueError):
            self.lab.recording_action("finish")
        self.assertIs(self.lab.writer, writer)
        with patch("dataset.atomic_json", side_effect=OSError("metadata unavailable")):
            with self.assertRaises(OSError):
                self.lab.recording_action(
                    "finish", {"abandon_empty": True, "confirm": "ABANDON EMPTY RECORDING"}
                )
        self.assertIs(self.lab.writer, writer)
        self.assertEqual((writer.pending / "frames.jsonl").read_bytes(), pending)
        result = self.lab.recording_action(
            "finish", {"abandon_empty": True, "confirm": "ABANDON EMPTY RECORDING"}
        )
        self.assertFalse(result["recording"]["active"])
        self.assertIsNone(self.lab.writer)
        self.assertEqual(self.lab.mode, "handguide")
        self.assertEqual(self.lab.bus.writes, bus_writes)
        self.assertEqual((writer.pending / "frames.jsonl").read_bytes(), pending)
        self.lab.recording_start(
            {"dataset_id": "lower-fps", "task": "Reach", "fps": 5, "camera_index": None}
        )
        self.assertEqual(self.lab.writer.fps, 5)
        self.assertTrue(writer.root.exists())

    @unittest.skipUnless(DATASET_AVAILABLE, "Dataset dependencies required")
    def test_unsaved_close_cannot_detach_dataset_with_saved_episode(self):
        self.start(mode="handguide")
        self.lab.recording_start(
            {"dataset_id": "keep-saved", "task": "Reach", "fps": 5, "camera_index": None}
        )
        self.lab.recording_action("start")
        writer = self.lab.writer
        for index in range(2):
            writer.add_frame(dict.fromkeys(JOINTS, 0.0), {}, captured_at=index / 5)
        self.lab.recording_action("save")
        with self.assertRaises(ValueError):
            self.lab.recording_action(
                "finish", {"abandon_empty": True, "confirm": "ABANDON EMPTY RECORDING"}
            )
        self.assertIs(self.lab.writer, writer)
        self.lab.recording_action("finish")
        self.assertTrue(writer.finalized)

    @unittest.skipUnless(DATASET_AVAILABLE, "Dataset dependencies required")
    def test_inflight_capture_cannot_append_after_unsaved_writer_is_detached(self):
        import numpy as np

        self.start(mode="handguide")
        writer = DatasetWriter(self.lab.datasets_dir, "in-flight", "Reach", 5, (2, 3, 3))
        self.lab.writer = writer
        self.lab.camera_index = 0
        writer.start_episode()
        entered, release = threading.Event(), threading.Event()

        def read(index):
            entered.set()
            release.wait(2)
            return np.zeros((2, 3, 3), dtype=np.uint8)

        self.lab.camera.read = read
        worker = threading.Thread(target=self.lab._tick)
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.lab.recording_action(
                "finish", {"abandon_empty": True, "confirm": "ABANDON EMPTY RECORDING"}
            )
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(writer.frames, 0)
        self.assertFalse((writer.pending / "frames.jsonl").exists())
        self.assertTrue(writer.abandoned)

    def test_normalization_roundtrip_and_clamped_limits(self):
        for joint in JOINTS:
            value = normalized(joint, 2047, CALIBRATION)
            self.assertLessEqual(abs(denormalized(joint, value, CALIBRATION) - 2047), 1)
            self.assertEqual(denormalized(joint, 1e5, CALIBRATION), 4000)
            self.assertEqual(denormalized(joint, -1e5, CALIBRATION), 100)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.lab = RobotLab(
            Path(self.temp.name), camera=FakeCamera(), port_provider=lambda: [], start_threads=False
        )
        self.token = "x" * 40
        self.server = create_server(self.lab, self.token, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.lab.close()
        self.temp.cleanup()

    def get(self, path, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
        connection.request("GET", path, headers=headers or {})
        response = connection.getresponse()
        value = json.loads(response.read())
        connection.close()
        return response.status, value

    def test_cancelled_scan_response_does_not_fault_or_stop_a_newer_session(self):
        self.lab.port_provider = lambda: [{"device": "/dev/cu.fake"}]
        buses = []

        def factory(*args):
            bus = FakeBus(*args)
            buses.append(bus)

            def ping(motor_id):
                self.lab.stop()
                self.lab.generation += 1
                self.lab.mode = "manual"
                return None

            bus.ping = ping
            return bus

        self.lab.bus_factory = factory
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
        connection.request(
            "POST",
            "/v1/probe",
            json.dumps({"port": "/dev/cu.fake", "discover": True}),
            {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        self.assertEqual(response.status, 422)
        self.assertIn("cancelled by Stop", json.loads(response.read())["error"])
        connection.close()
        self.assertEqual(self.lab.mode, "manual")
        self.assertIsNone(self.lab.error)
        self.assertEqual(buses[0].writes, [])
        self.assertFalse(buses[0].opened)

    def test_fast_preview_reuses_connection_and_authenticates_each_request(self):
        from unittest.mock import Mock

        self.lab.camera.preview_jpeg = Mock(side_effect=[(b"jpeg", 123), (None, 123)])
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        url = "/v1/camera.jpg?index=2&cameras=2,4&preview=fast"
        try:
            for after, code in [(0, 200), (123, 204)]:
                connection.request(
                    "GET", f"{url}&after={after}", headers={"Authorization": "Bearer " + self.token}
                )
                response = connection.getresponse()
                self.assertEqual(response.status, code)
                self.assertEqual(response.getheader("X-Capture-Us"), "123")
                self.assertEqual(response.read(), b"jpeg" if code == 200 else b"")
                self.assertFalse(response.will_close)
            connection.request("GET", url)
            self.assertEqual(connection.getresponse().status, 401)
        finally:
            connection.close()

    def test_token_required(self):
        self.assertEqual(self.get("/v1/status")[0], 401)
        self.assertEqual(self.get("/v1/status", {"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(self.get("/v1/status", {"Authorization": "Bearer " + self.token})[0], 200)

    def test_browser_direct_access_rejected_even_with_token(self):
        status, value = self.get(
            "/v1/status", {"Authorization": "Bearer " + self.token, "Origin": "https://example.com"}
        )
        self.assertEqual(status, 403)

    def test_non_loopback_bind_rejected(self):
        with self.assertRaises(ValueError):
            create_server(self.lab, self.token, host="0.0.0.0", port=0)


if __name__ == "__main__":
    unittest.main()
