"""Local companion admission and exact recording transfers, without robot movement."""

import asyncio
import hashlib
import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from vla_platform.datasets.library import DatasetLibrary, LibraryError
from vla_platform.robot_lab_api import router
from vla_platform.robot_lab_bridge import RobotLabBridge, RobotLabError

TOKEN = "private-companion-token-" + "a" * 32


def connection(root, **changes):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "robot-lab-connection.json"
    path.write_text(json.dumps({"url": "http://127.0.0.1:18101", "token": TOKEN, **changes}))
    path.chmod(0o600)
    return path


def bridge(root, handler):
    return RobotLabBridge(root, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def browser(root, companion):
    class Projects:
        async def get(self, ident):
            return {"id": ident} if ident == "project-one" else None

    app = FastAPI()
    app.include_router(router)
    app.state.robot_lab = companion
    app.state.projects = Projects()
    app.state.dataset_library = DatasetLibrary(root)

    @app.exception_handler(LibraryError)
    async def library_error(request, exc):
        from fastapi.responses import JSONResponse

        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    return TestClient(app)


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:18101",
        "http://localhost:18101",
        "http://example.com:18101",
        "http://127.0.0.1:80",
        "http://127.0.0.1:18101/private",
        "http://user:password@127.0.0.1:18101",
        "http://127.0.0.1:18101?redirect=example.com",
        "http://127.0.0.1:\n18101",
    ],
)
def test_configuration_only_allows_private_loopback_operator_targets(tmp_path, url):
    connection(tmp_path, url=url)
    companion = bridge(tmp_path, lambda _: pytest.fail("Invalid config contacted a target"))
    with pytest.raises(RobotLabError, match="operator setup"):
        companion.config()
    asyncio.run(companion.close())


def test_connection_file_must_be_private_owned_regular_file(tmp_path):
    path = connection(tmp_path)
    companion = bridge(tmp_path, lambda _: pytest.fail("Invalid config contacted a target"))
    path.chmod(0o644)
    with pytest.raises(RobotLabError):
        companion.config()
    path.chmod(0o600)
    path.rename(tmp_path / "actual.json")
    path.symlink_to(tmp_path / "actual.json")
    with pytest.raises(RobotLabError):
        companion.config()
    asyncio.run(companion.close())


def test_status_reports_missing_or_unavailable_companion_without_secret(tmp_path):
    def offline(request):
        raise httpx.ConnectError("network diagnostics " + TOKEN)

    companion = bridge(tmp_path, offline)
    with browser(tmp_path, companion) as client:
        missing = client.get("/api/v1/robot-lab/status")
        assert missing.status_code == 200 and missing.json()["connected"] is False
        connection(tmp_path)
        unavailable = client.get("/api/v1/robot-lab/status")
        assert unavailable.json()["connected"] is False
        assert TOKEN not in unavailable.text
        devices = client.get("/api/v1/robot-lab/devices")
        assert devices.status_code == 502 and TOKEN not in devices.text
    asyncio.run(companion.close())


def test_proxy_preserves_json_uses_bearer_and_redacts_response_secrets(tmp_path):
    connection(tmp_path, label="Lab Mac")
    calls = []

    def handler(request):
        assert request.headers["authorization"] == "Bearer " + TOKEN
        calls.append((request.method, request.url.path, request.content))
        return httpx.Response(200, json={"ok": True, "token": TOKEN, "message": "value " + TOKEN})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        payload = {"port": "/dev/cu.usbmodem123", "baudrate": 1000000}
        response = client.post("/api/v1/robot-lab/probe", json=payload)
        assert response.status_code == 200
        assert calls[0][:2] == ("POST", "/v1/probe")
        assert json.loads(calls[0][2]) == payload
        assert TOKEN not in response.text and "token" not in response.json()
        assert response.headers["cache-control"] == "no-store"
        status = client.get("/api/v1/robot-lab/status").json()
        assert status["connected"] and status["label"] == "Lab Mac"
    asyncio.run(companion.close())


def test_route_body_and_redirect_boundaries_never_become_a_general_proxy(tmp_path):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append(request.url)
        return httpx.Response(307, headers={"location": "https://example.com/?secret=" + TOKEN})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        for path in ("config", "datasets/example/files", "http://example.com", "control/unknown"):
            assert client.post("/api/v1/robot-lab/" + path, json={}).status_code == 404
        assert not calls
        assert client.post("/api/v1/robot-lab/probe", content=b"x" * 65537).status_code == 413
        assert client.post("/api/v1/robot-lab/probe", json=[]).status_code == 422
        assert client.post("/api/v1/robot-lab/probe", content=b'{"delta": NaN}').status_code == 422
        assert not calls
        response = client.get("/api/v1/robot-lab/devices")
        assert response.status_code == 502 and "redirect" in response.text
        assert TOKEN not in response.text and len(calls) == 1
    asyncio.run(companion.close())


def test_camera_returns_only_bounded_images_and_never_cache(tmp_path, monkeypatch):
    connection(tmp_path)
    mode = ["valid"]

    def handler(request):
        assert request.url.path == "/v1/camera.jpg" and request.url.params["index"] == "1"
        return httpx.Response(
            200,
            content=b"\xff\xd8camera",
            headers={"content-type": "image/jpeg" if mode[0] == "valid" else "text/html"},
        )

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        response = client.get("/api/v1/robot-lab/camera.jpg?index=1")
        assert response.status_code == 200 and response.content == b"\xff\xd8camera"
        assert response.headers["cache-control"] == "no-store"
        mode[0] = "wrong-type"
        assert client.get("/api/v1/robot-lab/camera.jpg?index=1").status_code == 502
        mode[0] = "valid"
        monkeypatch.setattr("vla_platform.robot_lab_bridge.MAX_IMAGE", 3)
        assert client.get("/api/v1/robot-lab/camera.jpg?index=1").status_code == 502
    asyncio.run(companion.close())


def test_preview_forwards_only_capture_time_and_no_duplicate_frame(tmp_path):
    connection(tmp_path)

    def handler(request):
        return httpx.Response(
            204 if "after" in request.url.params else 200,
            content=b"" if "after" in request.url.params else b"jpeg",
            headers={"content-type": "image/jpeg", "x-capture-us": "123", "x-private": TOKEN},
        )

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        for suffix, status in [("", 200), ("&after=123", 204)]:
            response = client.get("/api/v1/robot-lab/camera.jpg?index=2&preview=fast" + suffix)
            assert response.status_code == status
            assert response.headers["x-capture-us"] == "123"
            assert "x-private" not in response.headers
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    "direction,axis,sign",
    [
        ("forward", 0, 1),
        ("back", 0, -1),
        ("left", 1, 1),
        ("right", 1, -1),
        ("up", 2, 1),
        ("down", 2, -1),
    ],
)
def test_arm_step_plans_one_base_frame_move_from_current_encoders(tmp_path, direction, axis, sign):
    from vla_platform.agent_control import kinematics

    connection(tmp_path)
    measured = dict.fromkeys(kinematics.JOINTS, 0.0)
    session = {
        "mode": "manual",
        "torque_enabled": True,
        "generation": 3,
        "positions": measured,
        "joint_limits": dict.fromkeys(measured, {"min": -90, "max": 90}),
    }
    writes = []

    def handler(request):
        if request.method == "GET":
            assert request.url.path == "/v1/status"
            return httpx.Response(
                200, json={"session": session, "capabilities": {"arm_steps": True}}
            )
        assert request.url.path == "/v1/control/step"
        writes.append(json.loads(request.content))
        return httpx.Response(200, json={"session": session})

    companion = bridge(tmp_path, handler)
    payload = {"direction": direction, "expected_generation": 3, "frames": {"2": 123}}
    with browser(tmp_path, companion) as client:
        path = "/api/v1/robot-lab/control/step"
        for bad in [
            {"direction": "repeat"},
            {"frames": {}},
            {"targets": measured},
            {"expected_generation": True},
        ]:
            assert client.post(path, json={**payload, **bad}).status_code == 422
        assert client.post(path, json={**payload, "expected_generation": 2}).status_code == 409
        assert not writes
        assert client.post(path, json=payload).status_code == 200
        assert len(writes) == 1 and writes[0]["measured"] == measured
        goal = kinematics.forward(measured)
        goal[axis] += 0.005 * sign
        assert kinematics.forward(writes[0]["targets"]) == pytest.approx(goal, abs=0.0005)
        session["joint_limits"]["shoulder_pan"] = {"min": 20, "max": 21}
        assert client.post(path, json=payload).status_code == 409
        assert len(writes) == 1
    asyncio.run(companion.close())


def test_manual_tip_near_the_base_shortens_down_then_blocks_only_the_unsafe_plan(tmp_path):
    from vla_platform.agent_control import kinematics

    connection(tmp_path)
    measured = dict(zip(kinematics.JOINTS, [-9.27, 1.14, 41.0, 14.51, 0.13], strict=True))
    session = {
        "generation": 3,
        "mode": "manual",
        "torque_enabled": True,
        "positions": {**measured, "gripper": 18},
        "joint_limits": {
            **dict.fromkeys(measured, {"min": -90, "max": 90}),
            "gripper": {"min": 0.51, "max": 99.49},
        },
    }
    writes = []
    capabilities = {"arm_steps": True, "arm_targets": True}

    def handler(request):
        if request.method == "POST":
            assert request.url.path == "/v1/control/step"
            writes.append(json.loads(request.content))
        return httpx.Response(200, json={"session": session, "capabilities": capabilities})

    companion = bridge(tmp_path, handler)
    context = {"expected_generation": 3, "frames": {"2": 123}}
    path = "/api/v1/robot-lab/control/step"
    with browser(tmp_path, companion) as client:
        down = {**context, "direction": "down"}
        response = client.post(path, json=down)
        assert response.status_code == 200, response.text
        tip = response.json()["session"]["tip_mm"]
        assert tip["z"] == pytest.approx(4.59, abs=0.01)
        goal = kinematics.forward(writes[-1]["targets"])
        assert 0.003 <= goal[2] <= 0.004
        session["positions"].update(writes[-1]["targets"])
        status = client.get("/api/v1/robot-lab/status").json()
        assert status["session"]["tip_mm"]["down"] == 0
        blocked = client.post(path, json=down)
        assert blocked.status_code == 409
        assert blocked.headers["x-arm-plan"] == "blocked"
        assert "Down" in blocked.json()["detail"]
        assert len(writes) == 1
        for direction in ["close", "up"]:
            assert client.post(path, json={**context, "direction": direction}).status_code == 200
        assert len(writes) == 3
        session["positions"]["elbow_flex"] = 44
        assert client.post(path, json=down).status_code == 409
        assert len(writes) == 3
        assert client.post(path, json={**context, "direction": "open"}).status_code == 200
    asyncio.run(companion.close())


def test_manual_tip_keeps_clearance_when_encoders_are_below_the_held_pose(tmp_path):
    from vla_platform.agent_control import kinematics

    connection(tmp_path)
    measured = dict(zip(kinematics.JOINTS, [-10, 3, 39.5, 12, 0], strict=True))
    held = dict(measured, shoulder_lift=2.4, elbow_flex=39, wrist_flex=11.4)
    session = {
        "mode": "manual",
        "torque_enabled": True,
        "generation": 1,
        "positions": measured,
        "targets": held,
        "joint_limits": dict.fromkeys(measured, {"min": -90, "max": 90}),
    }
    writes = []

    def handler(request):
        if request.method == "POST":
            writes.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"session": session, "capabilities": {"arm_steps": True, "arm_targets": True}},
        )

    companion = bridge(tmp_path, handler)
    context = {"expected_generation": 1, "frames": {"0": 123}}
    path = "/api/v1/robot-lab/control/step"
    with browser(tmp_path, companion) as client:
        # At 6 mm the nominal shortened step still goes below zero if the same
        # joint tracking error persists. A numeric goal must not bypass the pad.
        down = {**context, "direction": "down"}
        refused = client.post(path, json=down)
        assert not writes
        assert refused.status_code == 409
        assert refused.headers["x-arm-plan"] == "blocked"
        tip = client.get("/api/v1/robot-lab/status").json()["session"]["tip_mm"]
        assert tip["down"] == 0 and tip["min_z"] == 12
        for request in [
            {"direction": "forward"},
            {"direction": "tip", "tip_mm": {"z": 4}},
            {"direction": "tip", "tip_mm": {"z": 9}},
            {"direction": "tip", "tip_mm": {"x": 260}},
            {"direction": "tip", "tip_mm": {"x": 260, "z": 14}},
        ]:
            response = client.post(path, json={**context, **request})
            assert response.status_code == 409
            assert response.headers["x-arm-plan"] == "blocked"
        assert not writes
        assert client.post(path, json={**context, "direction": "close"}).is_success
        assert writes == [{**context, "direction": "close"}]
        # A five millimetre lift from the encoder reading alone would just
        # re-send the same held height. Advance once from the held goal.
        assert client.post(path, json={**context, "direction": "up"}).is_success
        raised = writes[-1]["targets"]
        assert writes[-1]["measured"] == measured
        assert kinematics.forward(raised)[2] > kinematics.forward(held)[2] + 0.001
        assert kinematics.forward(raised)[2] <= kinematics.forward(held)[2] + 0.0055
        assert [tip["held"][key] for key in "xyz"] == pytest.approx(
            [p * 1000 for p in kinematics.forward(held)]
        )
        lift = {**context, "direction": "tip", "tip_mm": {"z": 14}}
        assert client.post(path, json=lift).is_success
        goals = writes[-1]["targets"]
        assert kinematics.forward(goals) == pytest.approx(
            [*kinematics.forward(held)[:2], 0.014], abs=0.0005
        )
        projected = {j: goals[j] + measured[j] - held[j] for j in measured}
        assert kinematics.forward(projected)[2] > kinematics.forward(measured)[2]
        assert max(abs(goals[j] - measured[j]) for j in goals) <= 2.701
        # A new reading restores travel. Recheck even if the previous UI
        # snapshot advertised a longer step.
        measured["elbow_flex"] = 38
        held["elbow_flex"] = 37.5
        assert client.post(path, json=down).is_success
        goals = writes[-1]["targets"]
        projected = {j: goals[j] + measured[j] - held[j] for j in measured}
        assert 0.003 <= kinematics.forward(projected)[2] < kinematics.forward(measured)[2]
        assert len(writes) == 4
        # A stalled or disconnected axis must not make relative steps stack up.
        held["shoulder_lift"] = -1
        assert client.post(path, json={**context, "direction": "up"}).status_code == 409
        assert len(writes) == 4
        held.update(measured)
        restored = client.get("/api/v1/robot-lab/status").json()["session"]["tip_mm"]
        assert restored["min_z"] == 3.5 and restored["down"] == 5
        # If the held pose is below the measured one, never lower the floor.
        held["elbow_flex"] = 39.5
        restored = client.get("/api/v1/robot-lab/status").json()["session"]["tip_mm"]
        assert restored["min_z"] == 3.5
        assert restored["down"] == pytest.approx(restored["held"]["z"] - 3.5)
        assert 1 < restored["down"] < 5
        # A lateral move holds the commanded height even with a tracking gap.
        measured["elbow_flex"] = 38.5
        held["elbow_flex"] = 38
        assert client.post(path, json={**context, "direction": "left"}).is_success
        goal = kinematics.forward(writes[-1]["targets"])
        reference = kinematics.forward(held)
        assert goal[1] > reference[1]
        assert goal[2] == pytest.approx(reference[2], abs=0.0005)
        same = {**context, "direction": "tip", "tip_mm": {"z": reference[2] * 1000}}
        assert client.post(path, json=same).status_code == 409
        # Either estimate below the base blocks even a lift, not the jaw.
        for actual, command in [(41.5, 40), (40, 41.5)]:
            measured["elbow_flex"] = actual
            held["elbow_flex"] = command
            before = len(writes)
            assert client.post(path, json=lift).status_code == 409
            assert client.post(path, json={**context, "direction": "up"}).status_code == 409
            assert client.post(path, json={**context, "direction": "open"}).is_success
            assert writes[before:] == [{**context, "direction": "open"}]
    asyncio.run(companion.close())


@pytest.mark.parametrize("lag", [(0, -1.4, -2, -0.8, 0), (0, -0.5, -2.73, -1, 0)])
def test_manual_pad_under_load_checks_the_new_goal_and_does_not_stack_lifts(tmp_path, lag):
    from vla_platform.agent_control import kinematics as k

    connection(tmp_path)
    measured = dict(zip(k.JOINTS, [-5, -2, 14, 1, 0], strict=True))
    held = {j: measured[j] + offset for j, offset in zip(k.JOINTS, lag, strict=True)}
    session = {
        "mode": "manual",
        "torque_enabled": True,
        "generation": 2,
        "positions": measured,
        "targets": held,
        "joint_limits": dict.fromkeys(measured, {"min": -90, "max": 90}),
    }
    writes = []
    change_readback = False
    reads = 0

    def handler(request):
        nonlocal reads
        if request.method == "POST":
            writes.append(json.loads(request.content))
        else:
            reads += 1
            if change_readback and reads == 2:
                measured["wrist_roll"] += 0.1
        return httpx.Response(
            200,
            json={"session": session, "capabilities": {"arm_steps": True, "arm_targets": True}},
        )

    companion = bridge(tmp_path, handler)
    path = "/api/v1/robot-lab/control/step"
    guard = {"expected_generation": 2, "frames": {"1": 101}}
    start, reference = k.forward(measured), k.forward(held)
    assert 0.019 < k.norm(k.difference(start, reference)) < k.MAX_STEP_M
    with browser(tmp_path, companion) as client:
        for direction, axis, sign in [
            ("up", 2, 1),
            ("down", 2, -1),
            ("left", 1, 1),
            ("right", 1, -1),
            ("forward", 0, 1),
            ("back", 0, -1),
            ("tip", 2, 1),
        ]:
            body = {**guard, "direction": direction}
            if direction == "tip":
                body["tip_mm"] = {"z": reference[2] * 1000 + 5}
            count = len(writes)
            result = client.post(path, json=body)
            assert result.is_success, (direction, result.text)
            assert len(writes) == count + 1
            goal = writes[-1]["targets"]
            assert set(goal) == set(k.JOINTS)
            assert max(abs(goal[j] - measured[j]) for j in goal) <= 2.7
            assert max(abs(goal[j] - held[j]) for j in goal) <= 2.7
            loaded = {j: measured[j] + goal[j] - held[j] for j in goal}
            for before, after in [(reference, k.forward(goal)), (start, k.forward(loaded))]:
                delta = k.difference(after, before)
                assert 0.0005 < sign * delta[axis] <= 0.0055
                assert k.norm(delta) <= 0.0055
            if direction not in ("up", "tip"):
                assert k.norm(k.difference(k.forward(goal), start)) <= k.MAX_STEP_M
            else:
                assert k.norm(k.difference(k.forward(goal), reference)) <= k.TOLERANCE_M
                assert k.norm(k.difference(k.forward(loaded), start)) <= k.TOLERANCE_M
                assert k.norm(k.difference(k.forward(goal), start)) <= k.MAX_STEP_M + k.TOLERANCE_M
        # A changing encoder during the second observation cancels the lift.
        reads = 0
        change_readback = True
        lift = {**guard, "direction": "up"}
        result = client.post(path, json=lift)
        assert reads == 2 and result.status_code == 409
        assert result.headers["x-arm-plan"] == "blocked" and len(writes) == 7
        measured["wrist_roll"] = 0
        change_readback = False
        # No new encoder movement after the lift. Do not wind up the hold.
        held.update(goal)
        assert k.norm(k.difference(k.forward(held), start)) > k.MAX_STEP_M
        result = client.post(path, json=lift)
        assert result.status_code == 409 and result.headers["x-arm-plan"] == "blocked"
        assert "raise the tip" not in result.text
        held.update(measured)
        held["wrist_roll"] += 3.1
        assert client.post(path, json=lift).status_code == 409
        assert len(writes) == 7
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    "offset, fine",
    [((0, -30, -4, -12, 0), False), ((0, -29, -15, 2, 0), False), ((0, -34, -5, -11, 0), True)],
)
def test_manual_pad_retracts_under_steady_load_and_checks_feedback(tmp_path, offset, fine):
    from vla_platform.agent_control import kinematics as k

    connection(tmp_path)
    measured = dict(zip(k.JOINTS, (0, 5, 10, -10, 0), strict=True))
    held = {j: measured[j] + ticks * 360 / 4095 for j, ticks in zip(k.JOINTS, offset, strict=True)}
    session = {
        "mode": "manual",
        "torque_enabled": True,
        "generation": 7,
        "positions": measured,
        "targets": held,
        "joint_limits": dict.fromkeys(measured, {"min": -90, "max": 90}),
    }
    writes = []
    reads = 0

    def handler(request):
        nonlocal reads
        if request.method == "POST":
            writes.append(json.loads(request.content))
        else:
            reads += 1
        return httpx.Response(200, json={"session": session, "capabilities": {"arm_steps": True}})

    companion = bridge(tmp_path, handler)
    path = "/api/v1/robot-lab/control/step"
    body = {"expected_generation": 7, "frames": {"0": 1}, "direction": "back"}
    with browser(tmp_path, companion) as client:
        start, reference = k.forward(measured), k.forward(held)
        result = client.post(path, json=body)
        assert result.is_success, result.text
        assert reads == 2 and len(writes) == 1
        goal = writes[0]["targets"]
        assert max(abs(goal[j] - measured[j]) for j in goal) <= 3
        assert max(abs(goal[j] - held[j]) for j in goal) <= 2.7
        loaded = {j: measured[j] + goal[j] - held[j] for j in goal}
        for before, after in [(reference, k.forward(goal)), (start, k.forward(loaded))]:
            progress = before[0] - after[0]
            if fine:
                assert 0.00025 < progress <= 0.0005
                assert k.norm(k.difference(after, before)) <= 0.0005
                assert k.norm(k.difference(after[1:], before[1:])) <= progress / 2
            else:
                assert progress > 0.0005
            assert k.norm(k.difference(after, before)) <= k.TOLERANCE_M
            assert abs(before[2] - after[2]) < 0.001
        # A new frame alone does not mean the first motion happened.
        held.update(goal)
        result = client.post(path, json={**body, "frames": {"0": 2}})
        assert result.status_code == 409 and result.headers["x-arm-plan"] == "blocked"
        assert len(writes) == 1
        # Also check a lateral command whose second packet would still fit.
        held.update(
            {j: measured[j] + ticks * 360 / 4095 for j, ticks in zip(k.JOINTS, offset, strict=True)}
        )
        left = {**body, "direction": "left", "frames": {"0": 3}}
        assert client.post(path, json=left).is_success
        held.update(writes[-1]["targets"])
        assert client.post(path, json={**left, "frames": {"0": 4}}).status_code == 409
        assert len(writes) == 2
        measured.update(held)
        assert client.post(path, json={**left, "frames": {"0": 5}}).is_success
        assert len(writes) == 3
    asyncio.run(companion.close())


def test_direct_joint_step_never_requests_a_tip_plan(tmp_path, monkeypatch):
    from vla_platform import robot_lab_api

    monkeypatch.setattr(robot_lab_api, "plan_step", lambda *_: pytest.fail("unexpected IK"))
    connection(tmp_path)
    writes = []
    session = {"generation": 3, "mode": "manual", "torque_enabled": True}
    caps = {"arm_steps": True, "arm_targets": True}

    def handler(request):
        if request.method == "POST":
            assert request.url.path == "/v1/control/step"
            writes.append(json.loads(request.content))
        return httpx.Response(200, json={"session": session, "capabilities": caps})

    companion = bridge(tmp_path, handler)
    path = "/api/v1/robot-lab/control/step"
    body = {
        "direction": "joint",
        "joint": "wrist_roll",
        "delta": -2,
        "expected_generation": 3,
        "frames": {"1": 123},
    }
    with browser(tmp_path, companion) as client:
        assert client.post(path, json=body).status_code == 409
        caps["joint_steps"] = True
        for change in ({"joint": "gripper"}, {"delta": True}, {"delta": 9}, {"tip_mm": {"z": 2}}):
            assert client.post(path, json={**body, **change}).status_code == 422
        assert not writes
        assert client.post(path, json=body).is_success
        assert writes == [body]
    asyncio.run(companion.close())


def test_fine_horizontal_step_requires_both_predictions_to_follow_one_axis():
    from vla_platform.robot_lab_api import fine_horizontal_step

    back = (-0.005, 0, 0)
    direct = (-0.0004, 0, 0)
    assert fine_horizontal_step(back, (direct, (-0.00035, 0, 0.0001)))
    for drift in [
        (0.0004, 0, 0),
        (-0.0002, 0, 0),
        (-0.0004, 0.00021, 0),
        (-0.0004, 0, -0.00021),
    ]:
        assert not fine_horizontal_step(back, (direct, drift))
        assert not fine_horizontal_step(back, (drift, direct))
    assert not fine_horizontal_step((-0.005, 0.0001, 0), (direct, direct))
    assert not fine_horizontal_step((-0.005, 0, 0.0001), (direct, direct))


def test_manual_targets_are_absolute_bounded_and_keep_grip_independent(tmp_path):
    from vla_platform.agent_control import kinematics

    connection(tmp_path)
    measured = dict.fromkeys(kinematics.JOINTS, 0.0)
    session = {
        "mode": "manual",
        "torque_enabled": True,
        "generation": 3,
        "positions": {**measured, "gripper": 18},
        "joint_limits": {
            **dict.fromkeys(measured, {"min": -90, "max": 90}),
            "gripper": {"min": 0.51, "max": 99.49},
        },
    }
    writes = []
    capabilities = {"arm_steps": True, "arm_targets": True}

    def handler(request):
        if request.method == "POST":
            assert request.url.path == "/v1/control/step"
            writes.append(json.loads(request.content))
        return httpx.Response(200, json={"session": session, "capabilities": capabilities})

    companion = bridge(tmp_path, handler)
    context = {"expected_generation": 3, "frames": {"2": 123}}
    path = "/api/v1/robot-lab/control/step"
    grip = {"direction": "grip", "opening_pct": 8.5}
    start = kinematics.forward(measured)
    tip = {"direction": "tip", "tip_mm": {"x": start[0] * 1000 + 5, "z": start[2] * 1000 + 4}}
    with browser(tmp_path, companion) as client:
        for bad in [
            {"direction": "tip"},
            {"direction": "tip", "tip_mm": {}},
            {"direction": "tip", "tip_mm": {"z": -1}},
            {"direction": "tip", "tip_mm": {"y": True}},
            {"direction": "tip", "tip_mm": {"roll": 3}},
            {"direction": "up", "tip_mm": {"x": 10}},
            {**grip, "opening_pct": -1},
            {**grip, "opening_pct": 101},
            {**grip, "opening_pct": "5"},
            {**grip, "tip_mm": {"x": 10}},
            {**tip, "targets": measured},
        ]:
            assert client.post(path, json={**context, **bad}).status_code == 422
        capabilities["arm_targets"] = False
        assert client.post(path, json={**context, **grip}).status_code == 409
        capabilities["arm_targets"] = True
        assert not writes
        assert client.post(path, json={**context, **grip}).status_code == 200
        assert writes == [{**context, **grip}]
        assert client.post(path, json={**context, **tip}).status_code == 200
        goal = kinematics.forward(writes[-1]["targets"])
        assert goal == pytest.approx([start[0] + 0.005, start[1], start[2] + 0.004], abs=0.0005)
        assert set(writes[-1]["targets"]) == set(kinematics.JOINTS)
        remote = {**context, "direction": "tip", "tip_mm": {"y": 120}}
        assert client.post(path, json=remote).status_code == 200
        assert len(writes) == 3
        partial = writes[-1]["targets"]
        assert max(map(abs, partial.values())) <= 3
        travel = kinematics.difference(kinematics.forward(partial), start)
        assert 0.005 < travel[1] <= kinematics.norm(travel) <= kinematics.MAX_STEP_M
    asyncio.run(companion.close())


def fixture_files():
    root = Path(__file__).parent / "fixtures" / "lerobot_v3_preview"
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name not in {"README.md", "manifest.json", "generate.py"}
    }


def manifest(files):
    return {
        "id": "pick-block",
        "name": "Pick block",
        "files": [
            {"path": path, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            for path, raw in files.items()
        ],
        "total_bytes": sum(map(len, files.values())),
    }


def test_project_import_keeps_original_bytes_and_reuses_a_finalized_dataset(tmp_path):
    connection(tmp_path)
    files, transfers = fixture_files(), []

    def handler(request):
        if request.url.path.endswith("/manifest"):
            return httpx.Response(200, json=manifest(files))
        assert request.url.path == "/v1/datasets/pick-block/files"
        path = request.url.params["path"]
        transfers.append(path)
        return httpx.Response(200, content=files[path])

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        route = "/api/v1/projects/project-one/robot-lab/datasets/pick-block/import"
        response = client.post(route)
        assert response.status_code == 201, response.text
        accepted = response.json()
        assert accepted["status"] == "ready" and accepted["project_id"] == "project-one"
        assert accepted["detection"]["frames"] == 6
        saved = client.app.state.dataset_library.resolve(accepted["id"], "project-one")
        assert {
            p.relative_to(saved).as_posix(): p.read_bytes() for p in saved.rglob("*") if p.is_file()
        } == files
        assert client.post(route).json()["id"] == accepted["id"]
        assert len(transfers) == len(files)
        assert client.post(route.replace("project-one", "missing")).status_code == 404
    asyncio.run(companion.close())


def test_interrupted_file_is_not_published_and_retry_resumes_saved_upload(tmp_path):
    connection(tmp_path)
    files, broken = fixture_files(), [True]
    first_path = sorted(files)[0]

    def handler(request):
        if request.url.path.endswith("/manifest"):
            return httpx.Response(200, json=manifest(files))
        path = request.url.params["path"]
        raw = files[path]
        return httpx.Response(200, content=raw[:-1] if broken[0] and path == first_path else raw)

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        route = "/api/v1/projects/project-one/robot-lab/datasets/pick-block/import"
        failed = client.post(route)
        assert failed.status_code == 502 and "changed during transfer" in failed.text
        library = client.app.state.dataset_library
        records = list(library.records())
        assert len(records) == 1 and records[0]["status"] == "uploading"
        assert not (library.directory(records[0]["id"]) / "source" / first_path).exists()
        broken[0] = False
        resumed = client.post(route)
        assert resumed.status_code == 201 and resumed.json()["id"] == records[0]["id"]
        assert len(list(library.records())) == 1
    asyncio.run(companion.close())


@pytest.mark.parametrize("unsafe", ["../escape", "/absolute", "a/../meta/info.json", "a\\file"])
def test_import_rejects_unsafe_manifest_before_creating_upload(tmp_path, unsafe):
    connection(tmp_path)
    files = {unsafe: b"data"}
    companion = bridge(tmp_path, lambda _: httpx.Response(200, json=manifest(files)))
    with browser(tmp_path, companion) as client:
        response = client.post("/api/v1/projects/project-one/robot-lab/datasets/pick-block/import")
        assert response.status_code == 502
        assert not list(client.app.state.dataset_library.records())
    asyncio.run(companion.close())


def test_recording_save_allows_compression_time_within_browser_deadline(tmp_path):
    connection(tmp_path)
    observed = []

    def handler(request):
        observed.append((request.url.path, request.extensions["timeout"]["read"]))
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)

    async def run():
        try:
            await companion.request("POST", "recording/episode/save", payload={})
            await companion.request("POST", "recording/finish", payload={})
            await companion.request("GET", "devices")
        finally:
            await companion.close()

    asyncio.run(run())
    assert observed == [
        ("/v1/recording/episode/save", 80),
        ("/v1/recording/finish", 80),
        ("/v1/devices", 30),
    ]


@pytest.mark.parametrize(
    "action,payload",
    [
        ("start", {"port": "/dev/cu.test", "supported": True, "confirm": "START ASSEMBLED SETUP"}),
        ("observe", {"joint": "elbow_flex"}),
        ("wiggle", {"motor_id": 12, "supported": True, "confirm": "WIGGLE MOTOR"}),
        ("accept", {"joint": "elbow_flex", "motor_id": 0}),
        ("finish", {"confirm": "SAVE MOTOR IDS"}),
        ("cancel", {}),
    ],
)
def test_assembled_setup_protocol_routes_preserve_body_and_do_not_expose_generic_proxy(
    tmp_path, action, payload
):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        route = "/api/v1/robot-lab/setup/assembled/" + action
        assert client.post(route, json=payload).status_code == 200
        assert client.get(route).status_code == 405
        assert (
            client.post("/api/v1/robot-lab/setup/assembled/arbitrary", json={}).status_code == 404
        )
    assert calls == [("POST", "/v1/setup/assembled/" + action, payload)]
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    "payload",
    [{}, {"abandon_empty": False}, {"abandon_empty": True, "confirm": "ABANDON EMPTY RECORDING"}],
)
def test_recording_finish_preserves_explicit_close_and_legacy_finalize_payloads(tmp_path, payload):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "recording": {"active": False},
                "datasets": [
                    {"id": "empty-demo", "finalized": False, "abandoned": True, "pending_frames": 3}
                ],
            },
        )

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        response = client.post("/api/v1/robot-lab/recording/finish", json=payload)
        assert response.status_code == 200
        assert response.json()["datasets"][0]["pending_frames"] == 3
        assert response.json()["datasets"][0]["abandoned"] is True
    assert calls == [("/v1/recording/finish", payload)]
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    "payload",
    [
        {"abandon_empty": True},
        {"abandon_empty": True, "confirm": None},
        {"abandon_empty": True, "confirm": "yes"},
        {"abandon_empty": "true"},
        {"abandon_empty": 1, "confirm": "ABANDON EMPTY RECORDING"},
        {"abandon_empty": True, "confirm": "ABANDON EMPTY RECORDING", "delete_files": True},
    ],
)
def test_recording_close_requires_strict_explicit_confirmation_before_contacting_companion(
    tmp_path, payload
):
    connection(tmp_path)
    companion = bridge(tmp_path, lambda _: pytest.fail("Invalid close request reached hardware"))
    with browser(tmp_path, companion) as client:
        assert client.post("/api/v1/robot-lab/recording/finish", json=payload).status_code == 422
    asyncio.run(companion.close())


def test_mapping_observation_route_preserves_run_identity_without_exposing_credentials(tmp_path):
    connection(tmp_path)
    observed = []

    def handler(request):
        assert request.headers["authorization"] == "Bearer " + TOKEN
        observed.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200, json={"mapping_checks": {"checks": {"gripper": {"correct": True}}}}
        )

    companion = bridge(tmp_path, handler)
    payload = {
        "port": "/dev/cu.usbmodem123",
        "joint": "gripper",
        "run_id": "completed-run",
        "correct": True,
        "confirm": "CONFIRM PHYSICAL JOINT",
    }
    with browser(tmp_path, companion) as client:
        response = client.post("/api/v1/robot-lab/mapping/confirm", json=payload)
        assert response.status_code == 200
        assert observed == [("/v1/mapping/confirm", payload)]
        assert TOKEN not in response.text
        assert response.headers["cache-control"] == "no-store"
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    "action,confirm",
    [
        ("save", "SAVE REST POSITION"),
        ("return", "RETURN TO REST"),
    ],
)
def test_rest_position_routes_forward_only_the_explicit_action(tmp_path, action, confirm):
    connection(tmp_path)
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        response = client.post(
            "/api/v1/robot-lab/control/rest/" + action, json={"confirm": confirm}
        )
    assert response.status_code == 200
    assert seen == [("/v1/control/rest/" + action, {"confirm": confirm})]
    asyncio.run(companion.close())


def test_diagnostics_proxy_is_read_only_and_redacts_private_token(tmp_path):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        return httpx.Response(200, json={"enabled": True, "events": [], "message": TOKEN})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        response = client.get("/api/v1/robot-lab/diagnostics")
        assert response.status_code == 200
        assert response.json()["enabled"]
        assert TOKEN not in response.text
    assert calls == [("GET", "/v1/diagnostics")]
    asyncio.run(companion.close())


def test_calibration_transfer_proxy_preserves_profile_destination_and_export_query(tmp_path):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append(
            (
                request.method,
                request.url.path,
                str(request.url.query),
                json.loads(request.content) if request.content else None,
            )
        )
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    payload = {
        "robot_id": "renamed-arm",
        "role": "follower",
        "document": {"example": {}},
        "replace_existing": False,
        "confirm": "IMPORT CALIBRATION",
    }
    with browser(tmp_path, companion) as client:
        assert (
            client.get(
                "/api/v1/robot-lab/calibration/export?robot_id=source&role=follower"
            ).status_code
            == 200
        )
        assert client.post("/api/v1/robot-lab/calibration/import", json=payload).status_code == 200
        assert (
            client.post(
                "/api/v1/robot-lab/calibration/import", json={**payload, "confirm": "yes"}
            ).status_code
            == 422
        )
    assert calls[0][0:2] == ("GET", "/v1/calibration/export")
    assert "robot_id=source" in calls[0][2]
    assert calls[1][0:2] == ("POST", "/v1/calibration/import")
    assert calls[1][3] == payload
    assert len(calls) == 2
    asyncio.run(companion.close())


def test_device_configuration_is_a_validated_finite_proxy_operation(tmp_path):
    connection(tmp_path)
    commands = []

    def handler(request):
        commands.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"saved_devices": [{"id": "arm-a", "name": "Desk arm"}]})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        payload = {"id": "arm-a", "port": "/dev/ttyACM0", "name": "Desk arm", "role": "leader"}
        response = client.post("/api/v1/robot-lab/devices/configure", json=payload)
        assert response.status_code == 200
        assert response.json()["saved_devices"][0]["name"] == "Desk arm"
        assert commands == [("POST", "/v1/devices/configure", payload)]
        for changes in ({"role": "unknown"}, {"name": "x" * 65}, {"unexpected": True}):
            assert (
                client.post(
                    "/api/v1/robot-lab/devices/configure", json=payload | changes
                ).status_code
                == 422
            )
        assert len(commands) == 1
    asyncio.run(companion.close())


def test_device_removal_and_restore_validate_identity_and_proxy_only_registry_operations(tmp_path):
    connection(tmp_path)
    commands = []

    def handler(request):
        commands.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"saved_devices": [], "removed_devices": []})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        for action in ("remove", "restore"):
            route = "/api/v1/robot-lab/devices/" + action
            assert client.post(route, json={"id": "arm-a"}).status_code == 200
            for payload in (
                {},
                {"id": ""},
                {"id": "x" * 101},
                {"id": "arm-a", "delete_calibration": True},
            ):
                assert client.post(route, json=payload).status_code == 422
    assert commands == [
        ("POST", "/v1/devices/" + action, {"id": "arm-a"}) for action in ("remove", "restore")
    ]
    asyncio.run(companion.close())


@pytest.mark.parametrize("action", ["start", "pause", "resume", "next", "rerecord"])
def test_guided_recording_actions_are_finite_proxy_routes(tmp_path, action):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        route = "/api/v1/robot-lab/recording/collection/" + action
        assert client.post(route, json={}).status_code == 200
        assert client.post(route, json={"move_arm": True}).status_code == 422
        assert (
            client.post("/api/v1/robot-lab/recording/collection/arbitrary", json={}).status_code
            == 404
        )
    assert calls == [("/v1/recording/collection/" + action, {})]
    asyncio.run(companion.close())


@pytest.mark.parametrize("fps", [None, 1, 40])
def test_recording_auto_rate_and_guided_configuration_reach_companion(tmp_path, fps):
    connection(tmp_path)
    payload = {
        "dataset_id": "pick-up-pen",
        "task": "Pick up the pen.",
        "fps": fps,
        "camera_index": 0,
        "collection": {
            "episode_time_s": 30,
            "reset_time_s": 10,
            "countdown_s": 3,
            "num_episodes": 10,
        },
    }
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        assert client.post("/api/v1/robot-lab/recording/start", json=payload).status_code == 200
    assert calls == [payload]
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    "changes",
    [
        {"camera_indices": [True]},
        {"camera_indices": [2, 2]},
        {"camera_indices": [64]},
        {"camera_indices": [0, 1, 2, 3, 4]},
        {"fps": True},
        {"fps": 41},
        {"fps": 0},
        {"collection": {"episode_time_s": 301}},
        {"collection": {"reset_time_s": -1}},
        {"collection": {"num_episodes": 0}},
        {"collection": {"countdown_s": True}},
    ],
)
def test_invalid_guided_recording_settings_never_contact_hardware(tmp_path, changes):
    connection(tmp_path)
    companion = bridge(tmp_path, lambda _: pytest.fail("Invalid settings reached hardware"))
    with browser(tmp_path, companion) as client:
        assert (
            client.post(
                "/api/v1/robot-lab/recording/start",
                json={"dataset_id": "test", "task": "Pick up the pen", **changes},
            ).status_code
            == 422
        )
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("policy/load", {"policy_id": "../escape"}),
        ("policy/load", {"policy_id": "pen", "python": "/tmp/untrusted"}),
        ("policy/preflight", {"camera_index": True}),
        ("policy/preflight", {"camera_index": 0, "cameras": {}}),
        ("policy/preflight", {"camera_index": 0, "allow_planning_pause": "yes"}),
        ("policy/preflight", {"camera_index": 0, "allow_planning_pause": 1}),
        ("policy/preflight", {"camera_index": 0, "replan_steps": 12}),
        ("policy/preflight", {"camera_index": 0, "cameras": {"front": 0}}),
        ("policy/preflight", {"camera_index": 0, "cameras": {"observation.images.front": 64}}),
        ("policy/preflight", {"camera_index": 0, "cameras": {"observation.images.front": "0"}}),
        (
            "policy/preflight",
            {"camera_index": 0, "cameras": {f"observation.images.c{n}": n for n in range(4)}},
        ),
        (
            "policy/preview",
            {"state": [0] * 6, "jpeg": "YQ==", "cameras": {"observation.images.front": 0}},
        ),
        ("policy/heartbeat", {"expected_generation": True}),
        (
            "policy/start",
            {
                "confirm": "RUN POLICY",
                "operator_present": False,
                "workspace_clear": True,
                "camera_index": 0,
                "duration_seconds": 10,
                "expected_generation": 42,
            },
        ),
        (
            "policy/start",
            {
                "confirm": "RUN POLICY",
                "operator_present": True,
                "workspace_clear": True,
                "camera_index": 0,
                "duration_seconds": 601,
                "expected_generation": 42,
            },
        ),
        ("policy/stop", {"unexpected": True}),
    ],
)
def test_policy_routes_reject_invalid_browser_authority_before_proxy(tmp_path, path, payload):
    connection(tmp_path)
    companion = bridge(tmp_path, lambda _: pytest.fail("Invalid policy request reached hardware"))
    with browser(tmp_path, companion) as client:
        assert client.post("/api/v1/robot-lab/" + path, json=payload).status_code == 422
    asyncio.run(companion.close())


def test_policy_catalog_load_and_explicit_start_are_finite_proxy_routes(tmp_path):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        assert client.get("/api/v1/robot-lab/policy/catalog").status_code == 200
        assert (
            client.post("/api/v1/robot-lab/policy/load", json={"policy_id": "pen"}).status_code
            == 200
        )
        assert calls[-1].extensions["timeout"]["read"] == 210
        payload = {
            "confirm": "RUN POLICY",
            "operator_present": True,
            "workspace_clear": True,
            "camera_index": 0,
            "duration_seconds": 600,
            "expected_generation": 42,
        }
        assert client.post("/api/v1/robot-lab/policy/start", json=payload).status_code == 200
        assert json.loads(calls[-1].content) == payload
        # A policy trained on two views names a camera for each; the choice reaches the arm.
        views = {"observation.images.front": 0, "observation.images.camera_4": 2}
        for path, body in (
            ("policy/preflight", {"camera_index": 0, "cameras": views}),
            ("policy/start", payload | {"cameras": views}),
            ("policy/preview", {"state": [0.0] * 6, "camera_index": 0, "cameras": views}),
        ):
            assert client.post("/api/v1/robot-lab/" + path, json=body).status_code == 200
            assert json.loads(calls[-1].content)["cameras"] == views
        # The operator's choice to allow planning pauses reaches the arm unchanged.
        for path, body in (
            ("policy/preflight", {"camera_index": 0, "allow_planning_pause": True}),
            ("policy/start", payload | {"allow_planning_pause": True}),
        ):
            assert client.post("/api/v1/robot-lab/" + path, json=body).status_code == 200
            assert json.loads(calls[-1].content)["allow_planning_pause"] is True
        # How often the policy plans again reaches the arm unchanged, within a plan's length.
        response = client.post(
            "/api/v1/robot-lab/policy/start", json=payload | {"replan_steps": 12}
        )
        assert response.status_code == 200
        assert json.loads(calls[-1].content)["replan_steps"] == 12
        sent = len(calls)
        for value in (0, 101, "12", True, 1.5):
            response = client.post(
                "/api/v1/robot-lab/policy/start", json=payload | {"replan_steps": value}
            )
            assert response.status_code == 422
        assert len(calls) == sent
        assert client.post("/api/v1/robot-lab/policy/arbitrary", json={}).status_code == 404
    asyncio.run(companion.close())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"synthetic": True, "state": [0] * 6},
        {"state": [0] * 5, "jpeg": "YQ=="},
        {"state": [0] * 6, "jpeg": "YQ==", "camera_index": 0},
        {"state": [0] * 6},
        {"synthetic": True, "python": "/tmp/custom"},
    ],
)
def test_prediction_preview_rejects_ambiguous_inputs_before_contact(tmp_path, payload):
    connection(tmp_path)
    companion = bridge(tmp_path, lambda _: pytest.fail("Invalid preview contacted companion"))
    with browser(tmp_path, companion) as client:
        assert client.post("/api/v1/robot-lab/policy/preview", json=payload).status_code == 422
    asyncio.run(companion.close())


def test_prediction_preview_forwards_an_image_and_state_without_hardware_start(tmp_path):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"policy": {"preview": {"executed": False}}})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        result = client.post(
            "/api/v1/robot-lab/policy/preview", json={"state": [0] * 6, "jpeg": "YQ=="}
        )
        assert result.status_code == 200
        assert result.json()["policy"]["preview"]["executed"] is False
    assert len(calls) == 1 and calls[0][0] == "/v1/policy/preview"
    assert calls[0][1]["state"] == [0] * 6
    asyncio.run(companion.close())


def test_multiple_recording_cameras_reach_companion(tmp_path):
    connection(tmp_path)
    payload = {"dataset_id": "two-views", "task": "Reach", "fps": None, "camera_indices": [2, 4]}
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    with browser(tmp_path, companion) as client:
        assert client.post("/api/v1/robot-lab/recording/start", json=payload).status_code == 200
    assert calls == [payload]
    asyncio.run(companion.close())


def test_camera_modes_proxy_and_strict_admission(tmp_path):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        return httpx.Response(200, json={"cameras": []})

    companion = bridge(tmp_path, handler)
    mode = {"fourcc": "MJPG", "width": 1280, "height": 720, "fps": 30}
    with browser(tmp_path, companion) as client:
        assert client.get("/api/v1/robot-lab/camera/settings?cameras=2,4").status_code == 200
        assert (
            client.post(
                "/api/v1/robot-lab/camera/configure",
                json={"cameras": [{"index": 2, "mode": mode}, {"index": 4, "mode": mode}]},
            ).status_code
            == 200
        )
        assert calls == [("GET", "/v1/camera/settings"), ("POST", "/v1/camera/configure")]
        for cameras in [
            [],
            [{"index": True, "mode": mode}],
            [{"index": 2, "mode": {**mode, "fps": True}}],
            [{"index": 2, "mode": mode}] * 2,
            [{"index": 2, "mode": {**mode, "width": 9000}}],
        ]:
            assert (
                client.post(
                    "/api/v1/robot-lab/camera/configure", json={"cameras": cameras}
                ).status_code
                == 422
            )
        assert len(calls) == 2
    asyncio.run(companion.close())


def test_local_calibration_recovery_proxy_and_strict_fields(tmp_path):
    connection(tmp_path)
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path, request.url.query))
        return httpx.Response(200, json={"ok": True})

    companion = bridge(tmp_path, handler)
    payload = {
        "robot_id": "arm",
        "role": "follower",
        "port": "fake",
        "source": "saved",
        "profile_key": "a" * 64,
        "same_arm": True,
        "confirm": "REUSE CALIBRATION",
    }
    with browser(tmp_path, companion) as client:
        assert (
            client.get(
                "/api/v1/robot-lab/calibration/profiles?robot_id=arm&role=follower"
            ).status_code
            == 200
        )
        assert client.post("/api/v1/robot-lab/calibration/reuse", json=payload).status_code == 200
        for invalid in [
            {"same_arm": "true"},
            {"source": "arbitrary"},
            {"profile_key": "../file"},
            {"confirm": "yes"},
            {"arbitrary": True},
        ]:
            assert (
                client.post(
                    "/api/v1/robot-lab/calibration/reuse", json={**payload, **invalid}
                ).status_code
                == 422
            )
    assert len(calls) == 2
    assert calls[0] == ("GET", "/v1/calibration/profiles", b"robot_id=arm&role=follower")
    assert calls[1][:2] == ("POST", "/v1/calibration/reuse")
    asyncio.run(companion.close())
