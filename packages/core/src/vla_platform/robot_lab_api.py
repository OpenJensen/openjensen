"""Browser-facing Robot Lab API; credentials remain on the operator's server."""

import asyncio
import math
import time
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from vla_platform import robot_service_restart
from vla_platform.agent_control import kinematics
from vla_platform.robot_lab_bridge import RobotLabError, safe_id, strict_json
from vla_platform.robot_policy_install import PolicyInstallRequest, install_artifact

router = APIRouter(prefix="/api/v1", tags=["Robot Lab"])


class PolicyLoadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")


# A policy trained on several views names one camera of this computer for each of them.
PolicyCameras = Annotated[
    dict[
        Annotated[
            str,
            StringConstraints(
                pattern=r"^observation\.(?:images\.[a-zA-Z0-9_.-]{1,64}|image[0-9]*)$"
            ),
        ],
        Annotated[StrictInt, Field(ge=0, le=63)],
    ],
    Field(min_length=1, max_length=3),
]


class PolicyStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str = Field(default="", max_length=1000)
    confirm: Literal["RUN POLICY"]
    operator_present: Literal[True]
    workspace_clear: Literal[True]
    camera_index: StrictInt = Field(ge=0, le=63)
    cameras: PolicyCameras | None = None
    # The operator's choice to let this run pause while the policy plans its actions.
    allow_planning_pause: StrictBool = False
    # Plan again after this many steps of each plan; the robot service checks it against the
    # loaded policy's plan. Absent, the policy carries out every plan as it was trained.
    replan_steps: StrictInt | None = Field(default=None, ge=1, le=100)
    duration_seconds: StrictInt = Field(ge=1, le=600)
    expected_generation: StrictInt


class PolicyPreflightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str = Field(default="", max_length=1000)
    camera_index: StrictInt = Field(ge=0, le=63)
    cameras: PolicyCameras | None = None
    allow_planning_pause: StrictBool = False


class PolicyPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    synthetic: StrictBool = False
    camera_index: StrictInt | None = Field(default=None, ge=0, le=63)
    cameras: PolicyCameras | None = None
    state: list[float] | None = Field(default=None, min_length=6, max_length=6)
    jpeg: str | None = Field(default=None, max_length=3 * 1024**2)
    task: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def one_observation(self):
        if self.synthetic:
            if self.state is not None or self.camera_index is not None or self.jpeg is not None:
                raise ValueError("Use either synthetic test inputs or one supplied observation")
        elif self.state is None or (self.camera_index is None) == (self.jpeg is None):
            raise ValueError("Supply six state values and one image or camera")
        if self.cameras is not None and self.camera_index is None:
            raise ValueError("Choose cameras only together with a camera observation")
        return self


class PolicyHeartbeatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_generation: StrictInt


class PolicyStopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


POLICY_REQUESTS = {
    "policy/load": PolicyLoadRequest,
    "policy/preview": PolicyPreviewRequest,
    "policy/start": PolicyStartRequest,
    "policy/preflight": PolicyPreflightRequest,
    "policy/heartbeat": PolicyHeartbeatRequest,
    "policy/stop": PolicyStopRequest,
}


class DeviceConfigurationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=100)
    port: str = Field(max_length=256)
    name: str = Field(max_length=64)
    role: Literal["follower", "leader"]


class DeviceVisibilityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=100)


class CalibrationImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    robot_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    role: Literal["follower", "leader"]
    document: dict
    port: str | None = None
    replace_existing: StrictBool = False
    confirm: Literal["IMPORT CALIBRATION"]


class CalibrationReuseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    robot_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    role: Literal["follower", "leader"]
    port: str = Field(min_length=1, max_length=200)
    source: Literal["saved", "motors"]
    profile_key: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    same_arm: StrictBool
    confirm: Literal["REUSE CALIBRATION"]


class CameraModeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fourcc: str = Field(pattern=r"^[A-Z0-9]{4}$")
    width: StrictInt = Field(ge=1, le=8192)
    height: StrictInt = Field(ge=1, le=8192)
    fps: StrictInt | StrictFloat = Field(ge=1, le=240)


class CameraSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: StrictInt = Field(ge=0, le=63)
    mode: CameraModeRequest


class CameraConfigurationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cameras: list[CameraSelectionRequest] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def distinct(self):
        if len({camera.index for camera in self.cameras}) != len(self.cameras):
            raise ValueError("Choose each camera only once")
        return self


class RecordingCollectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    episode_time_s: StrictInt = Field(default=30, ge=1, le=300)
    reset_time_s: StrictInt = Field(default=10, ge=0, le=300)
    num_episodes: StrictInt = Field(default=10, ge=1, le=1000)
    countdown_s: StrictInt = Field(default=3, ge=0, le=30)


class RecordingStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    task: str = Field(min_length=1, max_length=1000)
    fps: StrictInt | None = Field(default=None, ge=1, le=40)
    camera_index: StrictInt | None = Field(default=0, ge=0, le=63)
    camera_indices: list[Annotated[StrictInt, Field(ge=0, le=63)]] | None = Field(
        default=None, max_length=4
    )
    collection: RecordingCollectionRequest | None = None

    @model_validator(mode="after")
    def distinct_cameras(self):
        if self.camera_indices is not None and len(set(self.camera_indices)) != len(
            self.camera_indices
        ):
            raise ValueError("Choose each camera only once")
        return self


class RecordingCollectionActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecordingFinishRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"abandon_empty": {"const": True}},
                        "required": ["abandon_empty"],
                    },
                    "then": {
                        "required": ["confirm"],
                        "properties": {"confirm": {"const": "ABANDON EMPTY RECORDING"}},
                    },
                }
            ],
        },
    )
    abandon_empty: StrictBool = False
    confirm: Literal["ABANDON EMPTY RECORDING"] | None = None

    @model_validator(mode="after")
    def require_abandonment_confirmation(self):
        if self.abandon_empty and self.confirm != "ABANDON EMPTY RECORDING":
            raise ValueError("Confirm abandoning an empty recording explicitly")
        return self


@router.get("/robot-lab/status")
async def status(request: Request):
    return with_tip(await request.app.state.robot_lab.status())


RESTART_SECONDS = 30


@router.post("/robot-lab/service/restart")
async def restart_service(request: Request):
    """Restart this computer's robot service so it finds newly connected devices.

    Returns the restarted service's status. The service stops the arm (torque off),
    closes the policy and finishes a recording before it exits.
    """
    bridge = request.app.state.robot_lab
    try:
        port = urlsplit(bridge.config()["url"]).port
    except RobotLabError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    before = await bridge.status()
    previous = (before.get("diagnostics") or {}).get("boot_id") if before.get("connected") else None
    try:
        await asyncio.to_thread(robot_service_restart.restart, port)
    except robot_service_restart.RestartError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    deadline = time.monotonic() + RESTART_SECONDS
    while True:
        after = await bridge.status()
        # A new boot id proves this answer comes from the restarted process.
        if after.get("connected") and (after.get("diagnostics") or {}).get("boot_id") != previous:
            return JSONResponse(after, headers={"Cache-Control": "no-store"})
        if time.monotonic() >= deadline:
            raise HTTPException(
                503,
                f"The robot connection service did not come back within {RESTART_SECONDS} "
                "seconds. Check its USB cables and try again.",
            )
        await asyncio.sleep(0.5)


class ArmCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_generation: StrictInt = Field(ge=0)
    frames: dict[
        Annotated[str, StringConstraints(pattern=r"^([0-9]|[1-5][0-9]|6[0-3])$")],
        Annotated[StrictInt, Field(gt=0)],
    ] = Field(min_length=1, max_length=4)


class ArmStep(ArmCommand):
    direction: Literal["forward", "back", "left", "right", "up", "down", "open", "close"]


class JointStep(ArmCommand):
    direction: Literal["joint"]
    joint: Literal["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    delta: StrictInt

    @model_validator(mode="after")
    def joint_increment(self):
        if abs(self.delta) not in (1, 2, 5):
            raise ValueError("Choose a joint step of 1, 2 or 5 degrees")
        return self


class TipTarget(ArmCommand):
    direction: Literal["tip"]
    tip_mm: dict[Literal["x", "y", "z"], Annotated[StrictFloat, Field(ge=-600, le=600)]] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def base_plane(self):
        if self.tip_mm.get("z", 0) < 0:
            raise ValueError("Height must be above the base plane")
        return self


class GripTarget(ArmCommand):
    direction: Literal["grip"]
    opening_pct: StrictFloat = Field(ge=0, le=100)


# Standard SO101 base_link axes, independent of how the cameras are mounted.
STEP_AXES = {
    "forward": (0, 1),
    "back": (0, -1),
    "left": (1, 1),
    "right": (1, -1),
    "up": (2, 1),
    "down": (2, -1),
}


# Leave the model's position tolerance plus the solver's 0.5 mm residual
# above the base. This estimate does not measure the height of the table.
MIN_HEIGHT_MM = kinematics.TOLERANCE_M * 1000 + 0.5


def tip_clearance(start, reference):
    # A loaded arm may sit below its held joint goals. Reserve that difference
    # as well as the model tolerance. Never add it to a motor command.
    height = start[2] * 1000
    held_z = reference[2] * 1000
    min_z = math.ceil((MIN_HEIGHT_MM + max(0.0, held_z - height)) * 10) / 10
    if 0 <= min(height, held_z) < min_z:
        # A typed lift should clear the held height by at least the solver
        # residual plus 0.5 mm of progress. Round the displayed floor upward.
        min_z = max(min_z, math.ceil((held_z + 1.0) * 10) / 10)
    available = min(5.0, height - min_z, held_z - MIN_HEIGHT_MM)
    return min_z, available if available >= 1 else 0.0


def with_tip(status):
    if not isinstance(status, dict):
        return status
    session = status.get("session")
    if not isinstance(session, dict) or session.get("mode") != "manual":
        return status
    try:
        start = kinematics.forward(session["positions"])
        reference = kinematics.forward(session.get("targets", session["positions"]))
        min_z, down = tip_clearance(start, reference)
        x, y, z = (p * 1000 for p in start)
    except KeyError, ValueError, TypeError, OverflowError:
        return status  # Partial manual sessions have no complete pose.
    held = {axis: p * 1000 for axis, p in zip("xyz", reference, strict=True)}
    tip = {"x": x, "y": y, "z": z, "held": held, "down": down, "min_z": min_z}
    return {**status, "session": {**session, "tip_mm": tip}}


def blocked(reason):
    # Only a local planning refusal proves that no motor request was sent.
    return HTTPException(409, reason, headers={"X-Arm-Plan": "blocked"})


def manual_target(step, start, reference):
    """Change only the requested coordinates of the held goal, in base metres."""
    min_z, remaining = tip_clearance(start, reference)
    lift_only = min(start[2], reference[2]) * 1000 < min_z
    vertical = isinstance(step, TipTarget) and set(step.tip_mm) == {"z"}
    if lift_only and step.direction not in {"up", "down"} and not vertical:
        raise blocked(f"Raise Z alone to at least {min_z:g} mm before moving sideways.")
    target = reference.copy()
    if isinstance(step, TipTarget):
        if "z" in step.tip_mm and step.tip_mm["z"] < min_z:
            raise blocked(f"Down limit. Use Z ≥ {min_z:g} mm or adjust the grip.")
        for axis, value in step.tip_mm.items():
            target["xyz".index(axis)] = value / 1000
        delta = kinematics.difference(target, reference)
        distance = kinematics.norm(delta)
        if distance < 0.001:
            raise blocked("Held goal already within 1 mm of this target. Check the arm.")
        scale = min(1.0, (kinematics.MAX_STEP_M - 0.0005) / distance)
        target = [p + d * scale for p, d in zip(reference, delta, strict=True)]
    elif step.direction == "down":
        if not remaining:
            raise blocked("Down limit at the base. Use Up or adjust the grip.")
        target[2] -= remaining / 1000
    else:
        axis, sign = STEP_AXES[step.direction]
        target[axis] += sign * 0.005
    return target


# The companion checks every new target against a fresh encoder read.
# Keep the change to a held goal smaller than that hard limit.
TICK_DEG = 360 / 4095
STEP_DEG = 2.7
READBACK_DEG = 3.0
MAX_GAP_M = kinematics.MAX_STEP_M + kinematics.TOLERANCE_M


def bounded_goal(measured, held, start, reference, target, limits):
    """Fit one motor packet. All trials below are local and never move the arm."""
    joints = kinematics.JOINTS
    current = [math.radians(measured[j]) for j in joints]
    previous = [math.radians(held[j]) for j in joints]
    bounds = kinematics.bounds_for(limits)
    if any(not lo <= q <= hi for q, (lo, hi) in zip(current, bounds, strict=True)):
        raise blocked("Current pose outside calibrated geometry. Check the arm.")
    gap = math.dist(start, reference)
    worst = max(joints, key=lambda j: abs(measured[j] - held[j]))
    lag = abs(measured[worst] - held[worst])
    # Distinguish a stationary vertical offset from travel requested by
    # this click. Do not use the loaded path near the base or for lateral lag.
    vertical_load = (
        reference[2] > start[2] >= tip_clearance(start, reference)[0] / 1000
        and math.dist(start[:2], reference[:2]) <= 0.005
        and kinematics.MAX_STEP_M - kinematics.TOLERANCE_M <= gap <= MAX_GAP_M
    )
    if lag > READBACK_DEG or (gap > kinematics.MAX_STEP_M + 0.0005 and not vertical_load):
        raise blocked(
            f"Tracking gap {gap * 1000:.1f} mm, {worst} {lag:.2f}°. "
            "Wait for the arm to settle. If unchanged, stop and check the arm."
        )

    # Check reachability and the calibrated held pose before fitting a local step.
    kinematics.solve(target, held, limits)
    movement = kinematics.difference(target, reference)
    # Prefer the normal readback margin, including for short vertical lifts.
    lift = (
        movement[:2] == (0.0, 0.0)
        and movement[2] > 0
        and reference[2] > start[2]
        and gap <= kinematics.MAX_STEP_M
        and math.dist(start[:2], reference[:2]) <= kinematics.TOLERANCE_M
    )

    for steady in (False, True) if vertical_load else (False,):
        result = fit_step(
            current, previous, bounds, limits, start, reference, target, lift=lift, steady=steady
        )
        if result:
            goals, verify = result
            return goals, verify or lag > STEP_DEG or gap > kinematics.MAX_STEP_M
    raise blocked("No checked step in that direction. Check the pose and the held position.")


def fine_horizontal_step(movement, changes):
    """A rounded half-millimetre jog must still travel mostly along the chosen axis."""
    if movement[2] or (movement[0] and movement[1]):
        return False
    axis = 0 if movement[0] else 1
    for change in changes:
        advance = change[axis] * math.copysign(1, movement[axis])
        if advance <= 0.00025 or math.hypot(change[1 - axis], change[2]) > advance / 2:
            return False
    return True


def fit_step(current, previous, bounds, limits, start, reference, target, *, lift, steady):
    """For a steady load, refit a short step up to the companion's readback limit.

    The held-goal increment stays bounded by STEP_DEG on both passes.
    No packet from the second pass is sent without a second observation.
    """
    joints = kinematics.JOINTS
    movement = kinematics.difference(target, reference)
    distance = kinematics.norm(movement)
    # Intersect the bounds for both the unloaded and tracking-error projections.
    # Fit in whole encoder ticks so rounding does not push an axis over its limit.
    tick = math.radians(TICK_DEG)
    readback = math.radians(READBACK_DEG if steady else STEP_DEG)
    span = math.radians(STEP_DEG)
    windows = []
    for now, old, (lo, hi) in zip(current, previous, bounds, strict=True):
        lower = max(lo, lo + old - now, now - readback, old - span)
        upper = min(hi, hi + old - now, now + readback, old + span)
        low = math.ceil((lower - now) / tick - 1e-9)
        high = math.floor((upper - now) / tick + 1e-9)
        if low > high:
            return None
        windows.append((now + low * tick - old, now + high * tick - old))

    _, columns = kinematics.forward_radians(previous, jacobian=True)
    scales = [0.75**i for i in range(16)]
    fine = (
        steady and movement[2] == 0 and start[2] * 1000 >= tip_clearance(start, reference)[0] + 0.5
    )
    if fine:
        # The geometric sequence can skip a whole pair of feasible motor
        # ticks. Sample the last half millimetre more closely, in order.
        scales = [s for s in scales if s * distance > 0.0005]
        scales.extend(mm / (1000 * distance) for mm in (0.5, 0.45, 0.4, 0.35, 0.3))
    for scale in scales:
        requested = [scale * d for d in movement]
        delta = kinematics.constrained_delta(columns, requested, windows)
        # The companion truncates positive raw counts. Stay just inside the
        # chosen tick when converting calibrated degrees back to raw counts.
        commanded = [
            now + round((old + d - now) / tick) * tick
            for now, old, d in zip(current, previous, delta, strict=True)
        ]
        projected = [
            now + new - old for now, new, old in zip(current, commanded, previous, strict=True)
        ]
        end = kinematics.forward_radians(commanded)
        loaded = kinematics.forward_radians(projected)
        travel = max(math.dist(end, reference), math.dist(loaded, start))
        gap_after = math.dist(end, start)
        extra_lift = gap_after > kinematics.MAX_STEP_M
        if steady:
            if gap_after > MAX_GAP_M or travel > kinematics.TOLERANCE_M:
                continue
            if (
                movement[2] == 0
                and max(abs(end[2] - reference[2]), abs(loaded[2] - start[2])) > 0.0005
            ):
                continue
        elif extra_lift and not (
            lift
            and travel <= kinematics.TOLERANCE_M
            and math.dist(end[:2], reference[:2]) <= 0.0005
            and math.dist(loaded[:2], start[:2]) <= 0.0005
        ):
            continue
        if (
            travel > min(distance + 0.0005, kinematics.MAX_STEP_M)
            or min(end[2], loaded[2]) < min(start[2], kinematics.TOLERANCE_M) - 1e-9
        ):
            continue
        actual = kinematics.difference(loaded, start)
        changes = (kinematics.difference(end, reference), actual)
        # A saturated joint can make a nominal step veer sideways. Refit
        # a shorter move if either prediction misses this increment by 1 mm.
        if max(math.dist(d, requested) for d in changes) > 0.001:
            continue
        if max(math.dist(end, target), math.dist(actual, movement)) >= distance - 0.0005:
            # At the readback limit, moving the remaining axes by whole
            # ticks can round a half-millimetre jog down. Never apply this
            # exception to height changes or a move close to the floor.
            if not (
                fine
                and scale * distance <= 0.0005
                and travel <= 0.0005
                and fine_horizontal_step(movement, changes)
            ):
                continue
        if not (
            kinematics.above_base_path(current, commanded)
            and kinematics.above_base_path(current, projected)
            and kinematics.above_base_path(previous, commanded)
        ):
            continue
        goals = {
            j: min(limits[j][1], math.degrees(q) + 1e-9)
            for j, q in zip(joints, commanded, strict=True)
        }
        return goals, steady or extra_lift
    return None


def plan_step(session, step):
    try:
        measured = {j: session["positions"][j] for j in kinematics.JOINTS}
        held = session.get("targets", measured)
        limits = {
            j: (session["joint_limits"][j]["min"], session["joint_limits"][j]["max"])
            for j in kinematics.JOINTS
        }
        start = kinematics.forward(measured)
        reference = kinematics.forward(held)
        if min(start[2], reference[2]) < 0:
            raise blocked("Tip estimated below base. Check the pose and midpoint calibration.")
        target = manual_target(step, start, reference)
        goals, recheck = bounded_goal(measured, held, start, reference, target, limits)
        return {"targets": goals, "measured": measured}, recheck
    except KeyError, TypeError, OverflowError:
        raise HTTPException(
            409, "Read all five arm positions and calibrated limits before stepping"
        ) from None
    except ValueError as exc:
        raise blocked(str(exc)) from None


def check_step_feedback(last, session, plan):
    """Do not keep advancing the same hold against a stationary arm."""
    if last is None or last[0] != session["generation"]:
        return
    _, before, goals = last
    held = session.get("targets", {})
    if any(j not in held or abs(held[j] - goals[j]) > TICK_DEG / 2 for j in goals):
        return  # A different command now owns the hold.
    if all(abs(plan["measured"][j] - before[j]) < 1.5 * TICK_DEG for j in goals):
        raise blocked("No encoder response to the last step. Stop and check the arm.")


@router.post("/robot-lab/control/step")
async def arm_step(step: ArmStep | JointStep | TipTarget | GripTarget, request: Request):
    """Send one joint increment, tip move or gripper opening with the displayed frame stamps."""
    bridge = request.app.state.robot_lab
    status = await bridge.status()
    session = status.get("session") or {}
    caps = status.get("capabilities", {})
    if not (
        caps.get("arm_steps")
        and (not isinstance(step, JointStep) or caps.get("joint_steps"))
        and (not isinstance(step, (TipTarget, GripTarget)) or caps.get("arm_targets"))
        and session.get("mode") == "manual"
        and session.get("torque_enabled")
        and session.get("generation") == step.expected_generation
    ):
        raise HTTPException(409, "Start a manual session with an updated robot companion")
    payload = step.model_dump()
    if isinstance(step, TipTarget) or step.direction in STEP_AXES:
        payload.pop("tip_mm", None)
        plan, recheck = await asyncio.to_thread(plan_step, session, step)
        check_step_feedback(getattr(request.app.state, "last_tip_step", None), session, plan)
        if recheck:
            # Require stable feedback across companion ticks. The companion
            # still checks the generation, frames, alarms and live bus on send.
            await asyncio.sleep(0.06)
            latest = (await bridge.status()).get("session") or {}
            if any(
                session.get(key) != latest.get(key)
                for key in ("mode", "generation", "torque_enabled", "joint_limits", "targets")
            ) or any(
                (latest.get("positions") or {}).get(j) != value
                for j, value in plan["measured"].items()
            ):
                raise blocked("Arm or hold changed. Wait for a steady pose before stepping.")
        payload.update(plan)
    elif isinstance(step, GripTarget):
        limits = (session.get("joint_limits") or {}).get("gripper") or {}
        if not limits.get("min", 101) <= step.opening_pct <= limits.get("max", -1):
            raise blocked("Choose a gripper opening inside the calibrated range.")
    try:
        result = await bridge.request("POST", "control/step", payload=payload)
        if "targets" in payload:
            request.app.state.last_tip_step = (
                step.expected_generation,
                payload["measured"],
                payload["targets"],
            )
        return JSONResponse(with_tip(result), headers={"Cache-Control": "no-store"})
    except RobotLabError as exc:
        raise HTTPException(exc.status, str(exc)) from None


async def proxy(path: str, request: Request):
    bridge = request.app.state.robot_lab
    try:
        payload = None
        if request.method == "POST":
            chunks, size = [], 0
            async for chunk in request.stream():
                size += len(chunk)
                maximum = 4 * 1024**2 if path == "policy/preview" else 64 * 1024
                if size > maximum:
                    raise HTTPException(
                        413, f"Robot Lab requests support at most {maximum // 1024} KiB"
                    )
                chunks.append(chunk)
            try:
                raw = b"".join(chunks)
                payload = strict_json(raw) if raw else {}
                if not isinstance(payload, dict):
                    raise ValueError
            except ValueError, UnicodeDecodeError, RecursionError:
                raise HTTPException(422, "Supply a JSON object for this operation") from None
        if path in POLICY_REQUESTS:
            try:
                POLICY_REQUESTS[path].model_validate(payload)
            except ValidationError:
                raise HTTPException(
                    422, "Choose valid policy settings and confirm attended operation"
                ) from None
        if path == "camera/configure":
            try:
                CameraConfigurationRequest.model_validate(payload)
            except ValidationError:
                raise HTTPException(422, "Choose valid camera capture settings") from None
        if path == "devices/configure":
            try:
                DeviceConfigurationRequest.model_validate(payload)
            except ValidationError:
                raise HTTPException(422, "Choose a device, name and default role") from None
        if path in {"devices/remove", "devices/restore"}:
            try:
                DeviceVisibilityRequest.model_validate(payload)
            except ValidationError:
                raise HTTPException(422, "Choose a saved device") from None
        if path == "calibration/reuse":
            try:
                CalibrationReuseRequest.model_validate(payload)
            except ValidationError:
                raise HTTPException(
                    422, "Choose a calibration source and confirm the same arm"
                ) from None
        if path == "calibration/import":
            try:
                CalibrationImportRequest.model_validate(payload)
            except ValidationError:
                raise HTTPException(
                    422, "Choose a calibration file, destination profile and arm role"
                ) from None
        if path == "recording/start" or path.startswith("recording/collection/"):
            try:
                schema = (
                    RecordingStartRequest
                    if path == "recording/start"
                    else RecordingCollectionActionRequest
                )
                schema.model_validate(payload)
            except ValidationError:
                raise HTTPException(422, "Choose valid recording settings") from None
        if path == "recording/finish":
            try:
                RecordingFinishRequest.model_validate(payload)
            except ValidationError:
                raise HTTPException(
                    422, "Confirm abandoning an empty recording explicitly"
                ) from None
        if len(str(request.url.query)) > 2048:
            raise HTTPException(413, "Robot Lab query is too large")
        image = path == "camera.jpg"
        headers = {"Cache-Control": "no-store"}
        result = await bridge.request(
            request.method,
            path,
            payload=payload,
            query=list(request.query_params.multi_items()),
            image=image,
            **({"image_headers": headers} if image else {}),
        )
        if image:
            content, media_type = result
            return Response(
                content, status_code=200 if content else 204, media_type=media_type, headers=headers
            )
        return JSONResponse(
            with_tip(result) if path.startswith("control/") else result, headers=headers
        )
    except RobotLabError as exc:
        raise HTTPException(exc.status, str(exc)) from None


PROTOCOL = {
    "GET": {
        "devices",
        "datasets",
        "camera.jpg",
        "camera/settings",
        "diagnostics",
        "calibration/export",
        "calibration/profiles",
        "policy/catalog",
    },
    "POST": {
        *POLICY_REQUESTS,
        "camera/configure",
        "devices/configure",
        "devices/remove",
        "devices/restore",
        "probe",
        "setup/motor",
        "mapping/wiggle",
        "mapping/confirm",
        "setup/assembled/start",
        "setup/assembled/observe",
        "setup/assembled/wiggle",
        "setup/assembled/accept",
        "setup/assembled/finish",
        "setup/assembled/cancel",
        "calibration/start",
        "calibration/reuse",
        "calibration/import",
        "calibration/center",
        "calibration/finish",
        "calibration/cancel",
        "agent/acquire",
        "agent/observe",
        "agent/execute",
        "agent/heartbeat",
        "agent/release",
        "control/start",
        "control/rest/save",
        "control/rest/return",
        "control/wrist-range/start",
        "control/wrist-range/save",
        "control/wrist-range/cancel",
        "control/wrist-range/clear",
        "control/jog",
        "control/heartbeat",
        "control/stop",
        "recording/start",
        "recording/collection/start",
        "recording/collection/pause",
        "recording/collection/resume",
        "recording/collection/next",
        "recording/collection/rerecord",
        "recording/episode/start",
        "recording/episode/save",
        "recording/episode/discard",
        "recording/finish",
        "stop",
    },
}


def proxy_endpoint(path):
    async def endpoint(request: Request):
        return await proxy(path, request)

    return endpoint


def request_schema(model):
    schema = model.model_json_schema()
    if model is CameraConfigurationRequest:
        definitions = schema.pop("$defs", {})

        def expand(value):
            if isinstance(value, list):
                return [expand(item) for item in value]
            if isinstance(value, dict):
                if "$ref" in value:
                    return expand(definitions[value["$ref"].rsplit("/", 1)[-1]])
                return {key: expand(item) for key, item in value.items()}
            return value

        schema = expand(schema)
    if model is RecordingStartRequest:
        # Inline nested settings: this schema is embedded in a request body,
        # so Pydantic's root-relative $defs references would not resolve.
        schema.pop("$defs", None)
        schema["properties"]["collection"] = {
            "anyOf": [RecordingCollectionRequest.model_json_schema(), {"type": "null"}],
            "default": None,
        }
    return schema


# Register the finite protocol as real routes, so API reference/client generation
# describe every operation and never expose an arbitrary proxy-path parameter.
for method, protocol_paths in PROTOCOL.items():
    for protocol_path in sorted(protocol_paths):
        ident = (
            "robot_lab_" + method.lower() + "_" + protocol_path.replace("/", "_").replace(".", "_")
        )
        router.add_api_route(
            "/robot-lab/" + protocol_path,
            proxy_endpoint(protocol_path),
            methods=[method],
            operation_id=ident,
            name=ident,
            openapi_extra={
                "requestBody": {
                    "required": False,
                    "content": {
                        "application/json": {
                            "schema": request_schema(
                                POLICY_REQUESTS[protocol_path]
                                if protocol_path in POLICY_REQUESTS
                                else CameraConfigurationRequest
                                if protocol_path == "camera/configure"
                                else DeviceConfigurationRequest
                                if protocol_path == "devices/configure"
                                else DeviceVisibilityRequest
                                if protocol_path in {"devices/remove", "devices/restore"}
                                else CalibrationReuseRequest
                                if protocol_path == "calibration/reuse"
                                else CalibrationImportRequest
                                if protocol_path == "calibration/import"
                                else RecordingStartRequest
                                if protocol_path == "recording/start"
                                else RecordingCollectionActionRequest
                                if protocol_path.startswith("recording/collection/")
                                else RecordingFinishRequest
                            ),
                        }
                    },
                }
            }
            if protocol_path
            in {
                *POLICY_REQUESTS,
                "camera/configure",
                "recording/finish",
                "recording/start",
                "recording/collection/start",
                "recording/collection/pause",
                "recording/collection/resume",
                "recording/collection/next",
                "recording/collection/rerecord",
                "calibration/import",
                "calibration/reuse",
                "devices/configure",
                "devices/remove",
                "devices/restore",
            }
            else None,
        )


@router.get("/robot-lab/agent/executions/{command_id}")
async def agent_execution(command_id: str, request: Request):
    import re

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", command_id):
        raise HTTPException(422, "Invalid agent command identity")
    try:
        value = await request.app.state.robot_lab.request("GET", "agent/executions/" + command_id)
        return JSONResponse(value, headers={"Cache-Control": "no-store"})
    except RobotLabError as error:
        raise HTTPException(error.status, str(error)) from None


@router.post("/projects/{project_id}/robot-lab/datasets/{dataset_id}/import", status_code=201)
async def import_recording(project_id: str, dataset_id: str, request: Request):
    if await request.app.state.projects.get(project_id) is None:
        raise HTTPException(404, "Project not found")
    try:
        safe_id(dataset_id)
        return await request.app.state.robot_lab.import_dataset(
            project_id, dataset_id, request.app.state.dataset_library
        )
    except RobotLabError as exc:
        raise HTTPException(exc.status, str(exc)) from None


@router.post("/projects/{project_id}/robot-lab/policies/{artifact_id}/install", status_code=201)
async def install_project_policy(
    project_id: str, artifact_id: str, payload: PolicyInstallRequest, request: Request
):
    try:
        return await install_artifact(request.app, project_id, artifact_id, payload)
    except RobotLabError as error:
        raise HTTPException(error.status, str(error)) from None
