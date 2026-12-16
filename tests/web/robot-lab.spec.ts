import { readFile } from 'node:fs/promises';
import { fulfillApplicationUpdateRead } from './application-update-controls';
import { expect, test, type Page } from '@playwright/test';
import { selectProject } from './project-controls';
import { installedModules } from './module-fixtures';

const stamp = '2026-10-23T12:00:00Z';
const port = '/dev/cu.usbmodem-test';
const pixel = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jw1cAAAAASUVORK5CYII=',
  'base64',
);
const joints = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];
const transferCalibration = Object.fromEntries(
  joints.map((joint, i) => [joint, { id: i + 1, drive_mode: 0, homing_offset: 0, range_min: 100, range_max: 4000 }]),
);
const values = (value: number) => Object.fromEntries(joints.map((name) => [name, value]));
function initialStatus(calibrated = false): any {
  return {
    ok: true,
    connected: true,
    label: 'This Mac',
    version: '1',
    platform: 'Darwin',
    dependencies: {
      lerobot: { installed: false, version: null },
      serial: { installed: true, version: '3.5' },
      cv2: { installed: true, version: '4.12.0' },
      scservo_sdk: { installed: true, version: '1.0.0' },
    },
    capabilities: {
      rest_position: true,
      wrist_range: true,
      lerobot_position_control: true,
      large_joint_steps: true,
      arm_readiness: true,
      middle_tolerance: true,
      joint_sliders: true,
      calibration_persistence: true,
      calibration_transfer: true,
      calibration_profiles: true,
      device_registry: true,
      device_removal: true,
      run_policy: true,
      policy_install: true,
      policy_preview: true,
      native_policy_adapters: true,
      partial_control: true,
      move_to_middle: true,
      mapping_verification: true,
      assembled_setup: true,
      probe: true,
      camera: true,
      motor_setup: true,
      calibration: true,
      control: true,
      recording: true,
    },
    session: {
      generation: 1,
      mode: 'idle',
      robot_id: null,
      port: null,
      role: null,
      positions: {},
      torque_enabled: false,
      watchdog_seconds: 2,
      error: null,
    },
    calibration: { phase: 'idle', mins: {}, maxes: {}, offsets: {}, path: null },
    recording: { active: false, dataset_id: null, episode_active: false, frames: 0, episodes: 0, fps: 10, error: null },
    assembled: {
      phase: 'idle',
      ids: [],
      selected_joint: null,
      detected_id: null,
      candidate_delta: null,
      mapping: {},
      message: 'Start experimental assembled setup.',
      error: null,
      log: [],
      progress: null,
      calibration_required: false,
    },
    calibrations: calibrated ? [{ robot_id: 'my-so101', role: 'follower', path: 'private-calibration.json' }] : [],
    datasets: [],
  };
}
async function fixture(page: Page, calibrated = false, hostPlatform = 'Darwin', enterDevice = true) {
  const state = {
    status: initialStatus(calibrated),
    catalog: [
      {
        id: 'arm-a',
        port: hostPlatform === 'Linux' ? '/dev/ttyACM0' : port,
        name: 'my-so101',
        robot_id: 'my-so101',
        role: 'follower',
        profile_role: 'follower',
        serial_number: 'test-1',
        connected: true,
        description: 'SO-101 controller',
      },
      {
        id: 'arm-b',
        port: '/dev/cu.usbmodem-leader',
        name: 'my-so101-leader',
        robot_id: 'my-so101-leader',
        role: 'leader',
        profile_role: 'leader',
        serial_number: 'test-2',
        connected: true,
        description: 'Leader controller',
      },
    ] as any[],
    policyOffline: false,
    policyKind: 'act',
    policyViews: ['observation.images.front'],
    policyPlanningMs: 20,
    // Steps of one plan, as a robot service reports it; null stands for an older service.
    policyPlanSteps: 100 as number | null,
    policyCheckFailure: '',
    projectModels: [] as any[],
    removedDevices: [] as any[],
    removeDeviceError: null as string | null,
    restarts: 0,
    restartError: null as string | null,
    writes: [] as { path: string; body: any }[],
    errors: [] as string[],
    datasetReads: 0,
    cameraFailure: false,
    cameraConfigureError: null as string | null,
    cameraModes: [
      { fourcc: 'MJPG', width: 640, height: 480, fps: 30 },
      { fourcc: 'MJPG', width: 1280, height: 720, fps: 30 },
      { fourcc: 'YUYV', width: 800, height: 600, fps: 10 },
    ],
    cameraProfiles: {} as Record<number, any>,
    cameras: [{ index: 0, name: 'Robot camera', width: 640, height: 480 }],
    discoverySupported: true,
    probeIds: [1],
    discoveryIds: [1],
    probeError: null as string | null,
    stopError: null as string | null,
    centerError: null as string | null,
    calibrationStartError: null as string | null,
    calibrationImportError: null as string | null,
    portsConnected: true,
    middleInProgress: false,
    encoderLag: false,
    jogDelay: 0,
    jogStaleResponse: false,
    robotDatasetReads: 0,
    heartbeatFailures: 0,
    statusFailures: false,
    dropCalibrationReply: false,
    dropCalibrationStartReply: false,
    calibrationStartTransportFailure: false,
    releaseCalibrationStartReply: null as (() => void) | null,
  };
  if (hostPlatform === 'Linux') {
    state.status.platform = 'Linux';
    state.status.label = 'Linux robot computer';
  }
  page.on('pageerror', (error) => state.errors.push(error.message));
  await page.route('**/api/v1/**', async (route) => {
    if (await fulfillApplicationUpdateRead(route)) return;
    const request = route.request(),
      path = new URL(request.url()).pathname,
      body = request.method() === 'POST' ? request.postDataJSON() : undefined;
    if (path === '/api/v1/robot-lab/service/restart') {
      // Restarting the device service is not a robot operation; tests count it on its own.
      state.restarts += 1;
      return state.restartError
        ? route.fulfill({ status: 409, json: { detail: state.restartError } })
        : route.fulfill({ json: state.status });
    }
    if (request.method() === 'POST') state.writes.push({ path, body });
    if (path.startsWith('/api/v1/robot-lab/')) {
      const action = path.slice('/api/v1/robot-lab'.length);
      if (action === '/policy/catalog')
        return route.fulfill({
          json: {
            policies: [
              {
                id: 'pen',
                policy_type: state.policyKind,
                task_required: state.policyKind === 'smolvla',
                offline_only: state.policyOffline,
                name: 'Pen ACT',
                compatible: true,
                message: 'Native checkpoint',
                fps: 13,
                camera_key: 'observation.images.front',
                camera_keys: state.policyViews,
                image_shape: [3, 480, 640],
                ...(state.policyPlanSteps ? { plan_steps: state.policyPlanSteps } : {}),
              },
            ],
            runtime: { configured: true, device: 'cpu', message: 'Configured' },
            state: state.status.policy,
          },
        });
      if (action === '/policy/load') {
        state.status.policy = {
          phase: 'ready',
          policy_id: 'pen',
          policy_type: state.policyKind,
          task_required: state.policyKind === 'smolvla',
          offline_only: state.policyOffline,
          name: 'Pen ACT',
          error: null,
          fps: 13,
          steps: 0,
          inference_ms: null,
          preflight: null,
          device: 'cpu',
          limits: {},
        };
        return route.fulfill({ json: state.status });
      }
      if (action === '/policy/preview') {
        state.status.policy.preview = {
          action: [1, 2, 3, 4, 5, 6],
          input_state: body.state ?? [0, 0, 0, 0, 0, 0],
          policy_id: 'pen',
          source: body.synthetic ? 'Synthetic test inputs' : 'Uploaded observation',
          inference_ms: 25,
          executed: false,
        };
        return route.fulfill({ json: state.status });
      }
      if (action === '/policy/preflight') {
        // Planning time is reported, not judged: the arm holds while the policy plans.
        state.status.policy.preflight = {
          passed: !state.policyCheckFailure,
          camera_index: body.camera_index,
          ...(body.cameras ? { cameras: body.cameras } : {}),
          checked_at: performance.now() / 1000,
          measured_fps: 13,
          mean_latency_ms: 20,
          max_latency_ms: state.policyPlanningMs,
          message:
            state.policyCheckFailure ||
            `Cameras deliver frames and the policy answers; it plans in up to ${state.policyPlanningMs} ms while the arm holds.`,
        };
        return route.fulfill({ json: state.status });
      }
      if (action === '/policy/start') {
        state.status.policy.phase = 'running';
        state.status.session.mode = 'policy';
        return route.fulfill({ json: state.status });
      }
      if (action === '/policy/heartbeat') return route.fulfill({ json: state.status });
      if (action === '/status')
        return state.statusFailures ? route.abort('failed') : route.fulfill({ json: state.status });
      if (action === '/devices/remove' || action === '/devices/restore') {
        if (state.removeDeviceError) return route.fulfill({ status: 409, json: { detail: state.removeDeviceError } });
        if (action === '/devices/remove') {
          const device = state.catalog.find((d) => d.id === body.id);
          state.removedDevices.push({ ...device });
          state.catalog = state.catalog.filter((d) => d.id !== body.id);
          if (device.connected) state.catalog.push({ ...device, name: '', role: null, profile_role: null });
        } else {
          const device = state.removedDevices.find((d) => d.id === body.id);
          state.catalog = [...state.catalog.filter((d) => d.id !== body.id), device];
          state.removedDevices = state.removedDevices.filter((d) => d.id !== body.id);
        }
        return route.fulfill({
          json: {
            saved_devices: state.catalog,
            removed_devices: state.removedDevices,
            ports: state.catalog.filter((d) => d.connected).map((d) => ({ device: d.port })),
            cameras: [],
            camera_error: null,
          },
        });
      }
      if (action === '/devices/configure') {
        const device = state.catalog.find((d) => d.id === body.id);
        Object.assign(device, { name: body.name, role: body.role, port: body.port });
        return route.fulfill({
          json: {
            saved_devices: state.catalog,
            ports: state.catalog.filter((d) => d.connected).map((d) => ({ device: d.port })),
            cameras: state.cameras,
            camera_error: null,
          },
        });
      }
      if (action === '/devices')
        return route.fulfill({
          json: {
            removed_devices: state.removedDevices,
            saved_devices: state.catalog.map((d) => ({
              ...d,
              connected: d.connected && state.portsConnected,
              calibration: (state.status.calibrations ?? []).some(
                (p: any) => p.robot_id === d.robot_id && p.valid !== false,
              )
                ? 'saved'
                : 'missing',
              motor_ids: state.status.assembled?.port === d.port && state.status.assembled.phase === 'complete',
            })),
            ports: state.portsConnected
              ? [
                  {
                    device: hostPlatform === 'Linux' ? '/dev/ttyACM0' : port,
                    description: 'SO-101 controller',
                    manufacturer: 'USB serial',
                    serial_number: 'test-1',
                  },
                  {
                    device: '/dev/cu.usbmodem-leader',
                    description: 'Leader controller',
                    manufacturer: 'USB serial',
                    serial_number: 'test-2',
                  },
                ]
              : [],
            cameras: state.cameras,
            camera_error: null,
          },
        });
      if (action === '/camera/settings' || action === '/camera/configure') {
        if (action === '/camera/configure' && state.cameraConfigureError)
          return route.fulfill({ status: 409, json: { detail: state.cameraConfigureError } });
        const indices =
          action === '/camera/settings'
            ? (new URL(request.url()).searchParams.get('cameras') ?? '0').split(',').map(Number)
            : body.cameras.map((camera: any) => camera.index);
        if (action === '/camera/configure')
          for (const camera of body.cameras) state.cameraProfiles[camera.index] = camera.mode;
        return route.fulfill({
          json: {
            cameras: indices.map((index: number) => ({
              index,
              modes: state.cameraModes,
              configured: state.cameraProfiles[index] ?? state.cameraModes[0],
              actual: state.cameraProfiles[index] ?? state.cameraModes[0],
              measured_fps: null,
            })),
          },
        });
      }
      if (action === '/camera.jpg')
        return state.cameraFailure
          ? route.fulfill({ status: 503, json: { detail: 'Camera disconnected.' } })
          : route.fulfill({ contentType: 'image/png', body: pixel });
      if (action === '/diagnostics') return route.fulfill({ json: { ...state.status.diagnostics, samples: [] } });
      if (action === '/calibration/profiles') {
        const query = new URL(request.url()).searchParams;
        const profile = state.status.calibrations.find(
          (p: any) => p.robot_id === query.get('robot_id') && p.role === query.get('role'),
        );
        return route.fulfill({
          json: {
            needs_review: !profile || profile.setup_fresh === false || profile.valid === false,
            profiles: [
              {
                key: 'a'.repeat(64),
                robot_id: query.get('robot_id'),
                role: query.get('role'),
                saved_at: 1794000000,
                source: 'saved profile',
                current: true,
              },
              {
                key: 'b'.repeat(64),
                robot_id: query.get('robot_id'),
                role: query.get('role'),
                saved_at: 1793000000,
                source: 'backup',
                current: false,
              },
            ],
          },
        });
      }
      if (action === '/calibration/reuse') {
        if (state.calibrationImportError)
          return route.fulfill({ status: 422, json: { detail: state.calibrationImportError } });
        state.status.session.error = null;
        state.status.calibrations = [
          ...state.status.calibrations.filter((p: any) => p.robot_id !== body.robot_id || p.role !== body.role),
          {
            robot_id: body.robot_id,
            role: body.role,
            path: 'private-calibration.json',
            valid: true,
            setup_fresh: true,
          },
        ];
        return route.fulfill({ json: state.status });
      }
      if (action === '/calibration/export')
        return route.fulfill({
          json: {
            format: 'openjensen.so101.calibration',
            version: 1,
            robot_id: new URL(request.url()).searchParams.get('robot_id'),
            role: new URL(request.url()).searchParams.get('role'),
            calibration: transferCalibration,
          },
        });
      if (action === '/calibration/import') {
        if (state.calibrationImportError)
          return route.fulfill({ status: 422, json: { detail: state.calibrationImportError } });
        state.status.calibrations = [
          ...state.status.calibrations.filter(
            (profile: any) => profile.robot_id !== body.robot_id || profile.role !== body.role,
          ),
          {
            robot_id: body.robot_id,
            role: body.role,
            path: 'imported-calibration.json',
            valid: true,
            sha256: 'imported-hash',
          },
        ];
        state.status.calibration_transfer = {
          robot_id: body.robot_id,
          role: body.role,
          verified: !!body.port,
          backup_created: body.replace_existing,
        };
        return route.fulfill({ json: state.status });
      }
      if (action === '/datasets') {
        state.robotDatasetReads++;
        return route.fulfill({ json: { datasets: state.status.datasets } });
      }
      if (action === '/probe') {
        if (state.probeError) return route.fulfill({ status: 422, json: { detail: state.probeError } });
        return route.fulfill({
          json: {
            port: body.port,
            baudrate: 1000000,
            motors: (body.discover ? state.discoveryIds : state.probeIds).map((id) => ({
              id,
              model: 777,
              stable: true,
              responses: 3,
            })),
            ...(state.discoverySupported ? { scan_scope: body.discover ? 'all_addresses' : 'expected_ids' } : {}),
            unexpected_ids: body.discover ? state.discoveryIds.filter((id) => id < 1 || id > 6) : [],
            ready: false,
            expected_ids: [1, 2, 3, 4, 5, 6],
            warning: 'A response at one ID cannot prove that only one physical motor is connected.',
          },
        });
      }
      if (action === '/setup/motor')
        return route.fulfill({
          json: {
            assigned: { joint: body.joint, id: joints.indexOf(body.joint) + 1, baudrate: 1000000 },
            warning: 'Keep other motors disconnected.',
          },
        });
      if (action === '/mapping/confirm') {
        const checks = state.status.mapping_checks?.checks ?? {};
        state.status.mapping_checks = {
          port,
          revision: 'fixture-revision',
          error: null,
          checks: {
            ...checks,
            [body.joint]: { run_id: body.run_id, correct: body.correct, checked_at: Date.now() / 1000 },
          },
        };
      } else if (action === '/mapping/wiggle') {
        const verification = {
          phase: 'checking',
          port: body.port,
          joint: body.joint,
          motor_id: joints.indexOf(body.joint) + 1,
          ticks: null,
          motion_active: false,
          error: null,
          run_id: String(state.writes.length),
        };
        state.status.verification = verification;
        state.status.session.mode = 'verification';
        setTimeout(() => {
          if (verification.phase !== 'stopped') {
            Object.assign(verification, { phase: 'done', ticks: 24 });
            state.status.session.mode = 'idle';
          }
        }, 800);
      } else if (action === '/setup/assembled/start') {
        state.status.session = { ...state.status.session, mode: 'setup', port: body.port, torque_enabled: false };
        state.status.assembled = {
          ...state.status.assembled,
          phase: 'ready',
          port: body.port,
          ids: [11, 12, 13, 14, 15, 16],
          message: 'Distinct addresses ready. Identify each joint by hand.',
        };
      } else if (action === '/setup/assembled/wiggle') {
        state.status.assembled = { ...state.status.assembled, phase: 'wiggling', motion_active: true, wiggle_id: null };
        setTimeout(() => {
          state.status.assembled.phase = 'ready';
          state.status.assembled.motion_active = false;
          state.status.assembled.wiggle_id = body.motor_id;
          state.status.assembled.wiggle_ticks = 24;
        }, 150);
      } else if (action === '/setup/assembled/observe') {
        state.status.assembled = {
          ...state.status.assembled,
          phase: 'observing',
          selected_joint: body.joint,
          detected_id: joints.indexOf(body.joint) + 11,
          candidate_delta: 180,
          message: 'Joint movement detected.',
        };
      } else if (action === '/setup/assembled/accept') {
        state.status.assembled.mapping[body.joint] = body.motor_id;
        state.status.assembled.phase = Object.keys(state.status.assembled.mapping).length === 6 ? 'review' : 'ready';
        state.status.assembled.selected_joint = null;
        state.status.assembled.detected_id = null;
        state.status.assembled.wiggle_id = null;
      } else if (action === '/setup/assembled/finish') {
        state.status.assembled.phase = 'applying';
        state.status.assembled.message = 'Writing and verifying canonical IDs.';
        setTimeout(() => {
          state.status.assembled.phase = 'complete';
          state.status.assembled.mapping = Object.fromEntries(joints.map((name, index) => [name, index + 1]));
          state.status.assembled.calibration_required = true;
          state.status.session.mode = 'idle';
        }, 1000);
      } else if (action === '/setup/assembled/cancel') {
        state.status.assembled.phase = 'stopped';
        state.status.session.mode = 'idle';
      } else if (action === '/calibration/start') {
        if (state.calibrationStartTransportFailure) return route.abort('failed');
        if (state.calibrationStartError)
          return route.fulfill({ status: 409, json: { detail: state.calibrationStartError } });
        state.status.session = {
          ...state.status.session,
          mode: 'calibration',
          port: body.resume ? state.status.calibration.port : body.port,
          robot_id: body.resume ? state.status.calibration.robot_id : body.robot_id,
          role: body.resume ? state.status.calibration.role : body.role,
          generation: (state.status.session.generation ?? 0) + 1,
          positions: values(2048),
        };
        state.status.calibration = {
          ...state.status.calibration,
          phase: body.resume ? (state.status.calibration.interrupted_stage ?? 'ranges') : 'center',
          recoverable: false,
          error: null,
          interrupted_stage: undefined,
        };
        state.status.session.error = null;
      } else if (action === '/calibration/center') {
        if (state.centerError) {
          state.status.session.mode = 'idle';
          state.status.session.error = state.centerError;
          state.status.calibration = {
            ...state.status.calibration,
            phase: 'interrupted',
            interrupted_stage: 'center',
            error: state.centerError,
          };
          return route.fulfill({ status: 409, json: { detail: state.centerError } });
        }
        state.status.calibration = {
          ...state.status.calibration,
          phase: 'ranges',
          mins: values(700),
          maxes: values(3300),
          offsets: values(0),
        };
      } else if (action === '/calibration/finish') {
        state.status.calibration.phase = 'saved';
        state.status.assembled.calibration_required = false;
        state.status.session.mode = 'idle';
        state.status.calibrations = [{ robot_id: 'my-so101', role: 'follower', path: 'private-calibration.json' }];
      } else if (action === '/calibration/cancel' || action === '/stop') {
        if (state.status.session.mode === 'setup') state.status.assembled.phase = 'stopped';
        if (state.status.session.mode === 'verification') state.status.verification.phase = 'stopped';
        if (action === '/stop') state.status.session.error = state.stopError;
        state.status.session.mode = 'idle';
        state.status.session.torque_enabled = false;
        state.status.recording.episode_active = false;
      } else if (action === '/control/start') {
        state.status.session = {
          ...state.status.session,
          mode: body.mode,
          active_joints: body.joints ?? joints,
          port: body.port,
          robot_id: body.robot_id,
          positions: values(0),
          targets: values(0),
          slider_targets: values(0),
          joint_limits: Object.fromEntries(
            (body.joints ?? joints).map((j: string) => [
              j,
              { min: j === 'gripper' ? 0.3 : -100, max: j === 'gripper' ? 99.7 : 100 },
            ]),
          ),
          torque_enabled: body.mode !== 'handguide',
          wrist_range: { saved: state.wristSaved ?? null, recording: null },
          centering: {
            active: !!body.move_to_middle && state.middleInProgress,
            progress: 0.25,
            tolerance: body.middle_tolerance ?? 2,
          },
        };
      } else if (action === '/control/rest/save') {
        state.status.session.rest_position = { saved: true, phase: 'idle', progress: 0, targets: values(0) };
      } else if (action === '/control/wrist-range/start') {
        state.status.session.wrist_range.recording = { now: 0, low: 0, high: 0, span: 0 };
      } else if (action === '/control/wrist-range/save') {
        state.wristSaved = { min: -117, max: 87 };
        state.status.session.wrist_range = { saved: state.wristSaved, recording: null };
      } else if (action === '/control/wrist-range/cancel') {
        state.status.session.wrist_range.recording = null;
      } else if (action === '/control/wrist-range/clear') {
        state.wristSaved = null;
        state.status.session.wrist_range.saved = null;
      } else if (action === '/control/rest/return') {
        state.status.session.mode = 'manual';
        state.status.session.rest_position.phase = 'returning';
        state.status.session.rest_position.progress = 0.4;
      } else if (action === '/control/heartbeat') {
        if (state.heartbeatFailures > 0) {
          state.heartbeatFailures--;
          return route.abort('failed');
        }
      } else if (action === '/control/step') {
        return route.fulfill({ json: state.status });
      } else if (action === '/control/jog') {
        const before = structuredClone(state.status);
        if (state.jogDelay) await new Promise((resolve) => setTimeout(resolve, state.jogDelay));
        if (state.jogStaleResponse) return route.fulfill({ json: before });
        if (body.target !== undefined) {
          state.status.session.slider_targets[body.joint] = body.target;
        } else if (Math.abs(body.delta) > 2) {
          const limits = state.status.session.joint_limits[body.joint];
          state.status.session.slider_targets[body.joint] = Math.max(
            limits.min,
            Math.min(limits.max, state.status.session.slider_targets[body.joint] + body.delta),
          );
        } else {
          if (!state.encoderLag) state.status.session.positions[body.joint] += body.delta;
          state.status.session.targets[body.joint] += body.delta;
          state.status.session.slider_targets[body.joint] = state.status.session.targets[body.joint];
        }
      } else if (action === '/recording/start') {
        state.status.recording = {
          active: true,
          dataset_id: body.dataset_id,
          camera_indices: body.camera_indices ?? (body.camera_index == null ? [] : [body.camera_index]),
          episode_active: false,
          frames: 0,
          episodes: 0,
          fps: body.fps ?? 12,
          ...(state.status.capabilities.auto_recording_fps
            ? {
                fps_mode: body.fps == null ? 'auto' : 'manual',
                rate_status: 'ready',
                rate_message: 'Camera and robot capture measured.',
                collection: body.collection
                  ? {
                      ...body.collection,
                      enabled: true,
                      phase: 'idle',
                      remaining_s: 0,
                      completed: 0,
                      cue_id: 0,
                      cue: 'Prepare the scene.',
                      saving: false,
                    }
                  : null,
              }
            : {}),
          error: null,
        };
      } else if (action.startsWith('/recording/collection/')) {
        const collection = state.status.recording.collection;
        const command = action.split('/').at(-1);
        collection.phase = command === 'pause' ? 'paused' : 'countdown';
        collection.remaining_s = collection.countdown_s;
        collection.cue_id++;
        collection.cue = command === 'pause' ? 'Collection paused.' : 'Get ready.';
        state.status.recording.episode_active = false;
        if (command === 'rerecord') state.status.recording.frames = 0;
      } else if (action === '/recording/episode/start') {
        state.status.recording.episode_active = true;
        state.status.recording.frames = 10;
      } else if (action === '/recording/episode/save') {
        state.status.recording.episode_active = false;
        state.status.recording.episodes++;
        state.status.recording.frames = 0;
      } else if (action === '/recording/episode/discard') {
        state.status.recording.episode_active = false;
        state.status.recording.frames = 0;
      } else if (action === '/recording/finish') {
        const current = state.status.recording;
        state.status.datasets = [
          {
            id: current.dataset_id,
            path: 'private-local-dataset',
            episodes: current.episodes,
            frames: body.abandon_empty ? 0 : 10,
            fps: current.fps,
            task: 'Place the block in the tray.',
            format: 'lerobot',
            finalized: !body.abandon_empty,
            abandoned: !!body.abandon_empty,
            pending_frames: body.abandon_empty ? current.frames : 0,
          },
        ];
        state.status.recording = { ...current, active: false, episode_active: false, frames: 0 };
      } else return route.fulfill({ status: 404, json: { detail: `Unexpected robot route ${action}` } });
      if (state.dropCalibrationStartReply && action === '/calibration/start') {
        await new Promise<void>((resolve) => {
          state.releaseCalibrationStartReply = resolve;
        });
        return route.abort('failed');
      }
      if (state.dropCalibrationReply && ['/calibration/center', '/calibration/finish'].includes(action))
        return route.abort('failed');
      return route.fulfill({ json: state.status });
    }
    if (path.includes('/robot-lab/datasets/') && path.endsWith('/import'))
      return route.fulfill({ json: { id: 'library-entry', project_id: path.split('/')[4], status: 'ready' } });
    if (path === '/api/v1/health') return route.fulfill({ json: { status: 'ok', version: 'fixture' } });
    if (path === '/api/v1/modules')
      return route.fulfill({ json: installedModules.filter((item) => ['datasets', 'robot-lab'].includes(item.id)) });
    if (path === '/api/v1/projects')
      return route.fulfill({ json: ['alpha', 'beta'].map((id) => ({ id, name: `Robot ${id}`, created_at: stamp })) });
    if (/\/api\/v1\/projects\/[^/]+\/artifacts$/.test(path)) return route.fulfill({ json: state.projectModels });
    if (/\/robot-lab\/policies\/[^/]+\/install$/.test(path))
      return route.fulfill({ status: 201, json: { installed_policy_id: 'pen' } });
    if (path === '/api/v1/policy-options')
      return route.fulfill({
        json: { runtimes: [], sources: [], training_models: [], training_methods: [], default_training_method: 'full' },
      });
    if (path === '/api/v1/datasets') state.datasetReads++;
    return route.fulfill({ json: [] });
  });
  await page.goto('/robot-lab/');
  await expect(page.getByRole('heading', { level: 1, name: 'Robot Lab', exact: true })).toBeVisible();
  await expect(page.getByTestId('device-arm-a')).toBeVisible();
  if (enterDevice) await page.getByTestId('device-arm-a').click();
  return state;
}
const tab = (page: Page, title: string) => {
  if (['Teleoperate', 'Record', 'Devices', 'Run policy'].includes(title))
    return page
      .getByRole('navigation', { name: 'Robot Lab tabs' })
      .getByRole('button', { name: new RegExp(title === 'Teleoperate' ? 'Teleoperation' : title) });
  return page.getByRole('navigation', { name: 'Device sections' }).getByRole('button', {
    name: title === 'Connect' ? 'Overview' : title === 'Calibrate' ? 'Calibration' : title,
    exact: true,
  });
};
async function openTab(page: Page, title: string) {
  if (
    !['Teleoperate', 'Record', 'Devices', 'Run policy'].includes(title) &&
    !(await page.getByRole('navigation', { name: 'Device sections' }).isVisible())
  ) {
    await tab(page, 'Devices').click();
    await page.getByTestId('device-arm-a').click();
  }
  await tab(page, title).click();
}

// Choices are shown as buttons or cards, never in a dropdown.
const choices = (page: Page, name: string) => page.getByRole('radiogroup', { name, exact: true });
const choice = (page: Page, name: string, value: string | number) =>
  choices(page, name).locator(`[data-value="${value}"]`);
const chosen = (page: Page, name: string) => choices(page, name).getByRole('radio', { checked: true });
const writes = (state: Awaited<ReturnType<typeof fixture>>, path: string) =>
  state.writes.filter((item) => item.path.endsWith(path));
async function startManual(page: Page) {
  await openTab(page, 'Teleoperate');
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Increase Shoulder pan', exact: true })).toBeEnabled();
}

test('Robot Lab navigation and device discovery issue no motor commands', async ({ page }, testInfo) => {
  const state = await fixture(page);
  await expect(page.getByText('2 USB devices connected', { exact: true })).toBeVisible();
  await expect(page.getByText('Some hardware tools need installation.', { exact: true })).toHaveCount(0);
  for (const title of ['Motor IDs', 'Calibrate', 'Teleoperate', 'Record', 'Connect']) await openTab(page, title);
  await expect(page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true })).not.toBeVisible();
  expect(state.writes).toEqual([]);
  await page.getByRole('button', { name: 'Start preview', exact: true }).click();
  await expect(page.getByAltText('Live view from the selected robot camera')).toBeVisible();
  await page.getByRole('button', { name: 'Pause preview', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Start preview', exact: true })).toBeVisible();
  state.cameraFailure = true;
  await page.getByRole('button', { name: 'Start preview', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Retry camera', exact: true })).toBeVisible();
  await expect(page.locator('.robot-lab-camera-live')).toHaveCount(0);
  state.cameraFailure = false;
  await page.getByRole('button', { name: 'Retry camera', exact: true }).click();
  await expect(page.getByAltText('Live view from the selected robot camera')).toBeVisible();
  await page.evaluate(() => {
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    window.scrollTo(0, 0);
  });
  await page.screenshot({ path: testInfo.outputPath('robot-lab-connect.png'), fullPage: true });
  expect(state.errors).toEqual([]);
});

test('Restart devices restarts the device service and reads the devices again', async ({ page }) => {
  const state = await fixture(page);
  await expect(page.getByText('2 USB devices connected', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(page.getByText('Devices restarted.', { exact: true })).toBeVisible();
  expect(state.restarts).toBe(1);
  expect(state.writes).toEqual([]);

  state.restartError =
    'This workspace reaches a robot service on another computer. Restart it on the computer with the USB cables.';
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(page.locator('.robot-lab').getByRole('alert')).toContainText('robot service on another computer');
  await expect(page.getByRole('button', { name: 'Restart devices', exact: true })).toBeEnabled();
  expect(state.restarts).toBe(2);
  expect(state.errors).toEqual([]);
});

test('motor IDs require a fresh isolation acknowledgement for every motor', async ({ page }) => {
  const state = await fixture(page);
  await openTab(page, 'Motor IDs');
  await page.getByText('Advanced: configure one physically isolated motor', { exact: true }).click();
  const assign = page.getByRole('button', { name: 'Assign ID 6', exact: true });
  await expect(assign).toBeDisabled();
  await page.getByRole('checkbox', { name: /Only the gripper motor is connected/ }).check();
  await assign.click();
  await expect(page.getByRole('button', { name: 'Assign ID 5', exact: true })).toBeDisabled();
  expect(writes(state, '/setup/motor')).toEqual([
    {
      path: '/api/v1/robot-lab/setup/motor',
      body: { port, joint: 'gripper', isolated: true, confirm: 'ASSIGN MOTOR ID' },
    },
  ]);
  expect(writes(state, '/control/start')).toEqual([]);
});

test('device library has five main tabs and saves names independently of roles', async ({ page }, testInfo) => {
  const state = await fixture(page, false, 'Darwin', false);
  const tabs = page.getByRole('navigation', { name: 'Robot Lab tabs' });
  await expect(tabs.getByRole('button')).toHaveCount(5);
  await expect(tabs.getByRole('button', { name: 'AI collection' })).toBeVisible();
  await expect(page.getByRole('combobox', { name: 'Devices', exact: true })).toHaveCount(0);
  await expect(page.getByTestId('device-arm-a')).toContainText('Motor IDs');
  await page.getByTestId('device-arm-a').click();
  await page.getByLabel('Device name', { exact: true }).fill('Desk arm');
  await page.getByRole('button', { name: 'Save name', exact: true }).click();
  await page
    .getByRole('group', { name: 'Default device role' })
    .getByRole('button', { name: 'Leader', exact: true })
    .click();
  await openTab(page, 'Calibrate');
  await expect(page.getByRole('heading', { name: 'Leader calibration', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'All devices', exact: false }).click();
  await expect(page.getByTestId('device-arm-a')).toContainText('Desk arm');
  await expect(page.getByTestId('device-arm-a')).toContainText(port);
  await expect(page.getByTestId('device-arm-b')).toContainText('my-so101-leader');
  await page.reload();
  await expect(page.getByTestId('device-arm-a')).toContainText('Desk arm');
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/calibration/start')).toEqual([]);
  expect(writes(state, '/probe')).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('device-library.png'), fullPage: true });
});

test('calibration export downloads a portable file and imports into a different profile', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  await openTab(page, 'Calibrate');
  const transfer = page.getByRole('region', { name: 'Transfer calibration', exact: true });
  const downloadPromise = page.waitForEvent('download');
  await transfer.getByRole('button', { name: 'Export calibration', exact: true }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe('my-so101-follower-calibration.json');
  const document = JSON.parse(await readFile((await download.path())!, 'utf8'));
  expect(document.calibration).toEqual(transferCalibration);
  expect(document.role).toBe('follower');
  expect(state.writes).toEqual([]);
  await page.getByRole('button', { name: 'All devices', exact: false }).click();
  await page.getByTestId('device-arm-b').click();
  await page
    .getByRole('group', { name: 'Default device role' })
    .getByRole('button', { name: 'Follower', exact: true })
    .click();
  await openTab(page, 'Calibrate');
  const chooser = page.waitForEvent('filechooser');
  await transfer.getByRole('button', { name: 'Import calibration', exact: true }).click();
  await (
    await chooser
  ).setFiles({
    name: download.suggestedFilename(),
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(document)),
  });
  const review = transfer.getByRole('region', { name: 'Review calibration import', exact: true });
  await expect(review).toContainText('my-so101 · follower');
  await expect(review).toContainText('my-so101-leader · follower');
  expect(writes(state, '/calibration/import')).toHaveLength(0);
  await page.screenshot({ path: testInfo.outputPath('calibration-import-review.png'), fullPage: true });
  await review.getByRole('button', { name: 'Save imported calibration', exact: true }).click();
  await expect(page.getByText('Calibration imported. Connected motor settings match.', { exact: true })).toBeVisible();
  expect(writes(state, '/calibration/import')[0].body).toEqual({
    robot_id: 'my-so101-leader',
    role: 'follower',
    document,
    port: '/dev/cu.usbmodem-leader',
    replace_existing: false,
    confirm: 'IMPORT CALIBRATION',
  });
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/calibration/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('calibration import previews raw LeRobot files and requires explicit replacement', async ({ page }) => {
  const state = await fixture(page, true);
  await openTab(page, 'Calibrate');
  await page.getByLabel('Calibration JSON file', { exact: true }).setInputFiles({
    name: 'lerobot.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(transferCalibration)),
  });
  const review = page.getByRole('region', { name: 'Review calibration import', exact: true });
  await expect(review).toContainText('LeRobot calibration file');
  const save = review.getByRole('button', { name: 'Save imported calibration', exact: true });
  await expect(save).toBeDisabled();
  await review.getByRole('checkbox', { name: /Replace this profile/ }).check();
  state.calibrationImportError = 'Calibration file does not match the connected motors: elbow flex.';
  await save.click();
  await expect(page.locator('.robot-lab').getByRole('alert')).toContainText(state.calibrationImportError);
  await expect(review).toBeVisible();
  await expect(page.getByText('Calibration imported. Connected motor settings match.', { exact: true })).toHaveCount(0);
  expect(writes(state, '/calibration/import')[0].body.replace_existing).toBe(true);
  expect(writes(state, '/control/start')).toEqual([]);
});

test('calibration import rejects invalid files and wrong arm roles before saving', async ({ page }) => {
  const state = await fixture(page, true);
  await openTab(page, 'Calibrate');
  const input = page.getByLabel('Calibration JSON file', { exact: true });
  await input.setInputFiles({ name: 'broken.json', mimeType: 'application/json', buffer: Buffer.from('{') });
  await expect(
    page.getByRole('region', { name: 'Transfer calibration', exact: true }).getByRole('alert'),
  ).toContainText('This file is not valid JSON.');
  await input.setInputFiles({
    name: 'leader.json',
    mimeType: 'application/json',
    buffer: Buffer.from(
      JSON.stringify({
        format: 'openjensen.so101.calibration',
        version: 1,
        role: 'leader',
        robot_id: 'guide',
        calibration: transferCalibration,
      }),
    ),
  });
  await expect(
    page.getByRole('region', { name: 'Transfer calibration', exact: true }).getByRole('alert'),
  ).toContainText('This file is for a leader arm.');
  await input.setInputFiles({
    name: 'bad-ranges.json',
    mimeType: 'application/json',
    buffer: Buffer.from(
      JSON.stringify({
        ...transferCalibration,
        gripper: { id: 6, drive_mode: 0, homing_offset: 0, range_min: 4000, range_max: 100 },
      }),
    ),
  });
  await expect(
    page.getByRole('region', { name: 'Transfer calibration', exact: true }).getByRole('alert'),
  ).toContainText('Invalid calibration values for gripper.');
  expect(writes(state, '/calibration/import')).toEqual([]);
});

test('calibration profiles can be imported offline without claiming motor verification', async ({ page }) => {
  const state = await fixture(page);
  state.portsConnected = false;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await openTab(page, 'Calibrate');
  await page.getByLabel('Calibration JSON file', { exact: true }).setInputFiles({
    name: 'offline.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(transferCalibration)),
  });
  await page.getByRole('button', { name: 'Save imported calibration', exact: true }).click();
  await expect(
    page.getByText('Calibration imported. Check the connected arm before control.', { exact: true }),
  ).toBeVisible();
  expect(writes(state, '/calibration/import')[0].body.port).toBeUndefined();
  expect(writes(state, '/control/start')).toEqual([]);
});

test('calibration transfer explains an older companion instead of calling unsupported routes', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.capabilities.calibration_transfer = false;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await openTab(page, 'Calibrate');
  await expect(
    page.getByText('Update the robot companion to transfer calibration files.', { exact: true }),
  ).toBeVisible();
  await expect(page.getByRole('button', { name: 'Export calibration', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Import calibration', exact: true })).toBeDisabled();
  expect(state.writes).toEqual([]);
});

for (const reason of [
  'Robot Lab page was closed; motor torque disabled',
  'Motor safety check failed: Motor scan cancelled by Stop',
  'Motor safety check failed: Motor 3 write Goal_Position=3089 failed: Incorrect status packet!',
]) {
  test(`operator Stop acknowledges previous fault: ${reason}`, async ({ page }, testInfo) => {
    const state = await fixture(page, true, 'Linux');
    state.status.session.error = reason;
    await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
    await expect(page.locator('.robot-lab').getByRole('alert')).toContainText(reason);
    await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
    await expect(page.getByText('Arm stopped.', { exact: true })).toBeVisible();
    await expect(page.locator('.robot-lab').getByRole('alert')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Stop arm and disable torque', exact: true })).toHaveCount(0);
    expect(writes(state, '/stop')).toHaveLength(1);
    expect(writes(state, '/control/start')).toHaveLength(0);
    expect(state.errors).toEqual([]);
    await page.screenshot({ path: testInfo.outputPath('stop-confirmed.png'), fullPage: true });
  });
}

test('range and current faults give recovery steps without stale success or readiness', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  await startManual(page);
  state.status.session.mode = 'idle';
  state.status.session.torque_enabled = false;
  state.status.session.error =
    'Hardware session stopped: Gripper is outside its saved range (1733 ticks; allowed 1734–2948). Motion stopped';
  // Let normal polling deliver the fault so the preceding success notice is still in state.
  await expect(page.getByText('Gripper is outside its calibrated range.', { exact: true })).toBeVisible();
  await expect(page.getByText(/The reading is 1 tick below/)).toBeVisible();
  await expect(page.getByText('Control session started. Stop releases the motors.', { exact: true })).toHaveCount(0);
  await expect(page.getByRole('alert').filter({ hasText: 'Gripper is outside' })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('range-error.png'), fullPage: true });
  state.status.session.error = 'Motor 5 write Torque_Enable=0 failed: [RxPacketError] OverEle error!';
  await openTab(page, 'Calibrate');
  await expect(page.getByRole('alert', { name: 'Previous session error' })).toContainText(
    'The last session stopped by itself',
  );
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toHaveCount(0);
  // A real failure from starting calibration still appears as a calibration error.
  state.calibrationStartError = 'Motor 5 write Torque_Enable=0 failed: [RxPacketError] OverEle error!';
  await page.getByRole('button', { name: 'Recalibrate arm', exact: true }).click();
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toContainText(
    'Motor 5 (wrist roll) reports overcurrent.',
  );
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toContainText('switch off motor power');
  expect(state.errors).toEqual([]);
});

test('first entry asks for role and offline configured devices remain visible', async ({ page }) => {
  const state = await fixture(page, false, 'Darwin', false);
  state.catalog[0].role = null;
  state.catalog[0].name = '';
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(page.getByTestId('device-arm-a')).toContainText(port);
  await page.getByTestId('device-arm-a').click();
  await expect(page.getByRole('heading', { name: 'How will you usually use this arm?' })).toBeVisible();
  await expect(page.getByRole('navigation', { name: 'Device sections' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Follower', exact: true }).click();
  await expect(page.getByRole('navigation', { name: 'Device sections' })).toBeVisible();
  await page.getByRole('button', { name: 'All devices', exact: false }).click();
  state.portsConnected = false;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(page.getByTestId('device-arm-a')).toContainText('Disconnected');
  await page.getByTestId('device-arm-a').click();
  await expect(page.getByRole('button', { name: 'Scan motor IDs', exact: true })).toBeDisabled();
  expect(writes(state, '/probe')).toEqual([]);
  expect(writes(state, '/control/start')).toEqual([]);
});

test('leader device calibration recovers after reload without enabling motion', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  await page.getByTestId('device-arm-b').click();
  await openTab(page, 'Calibrate');
  await page.getByRole('button', { name: 'Begin calibration', exact: true }).click();
  await expect(tab(page, 'Teleoperate')).toBeDisabled();
  expect(writes(state, '/calibration/start')[0].body).toMatchObject({
    port: '/dev/cu.usbmodem-leader',
    robot_id: 'my-so101-leader',
    role: 'leader',
  });
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Leader calibration', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Cancel calibration', exact: true }).click();
  await openTab(page, 'Teleoperate');
  await expect(chosen(page, 'Follower device')).toHaveAttribute('data-value', 'arm-a');
  await expect(chosen(page, 'Leader device')).toHaveAttribute('data-value', 'arm-b');
  expect(writes(state, '/control/start')).toEqual([]);
});

test('calibration center and range save are explicit and use the official companion contract', async ({ page }) => {
  const state = await fixture(page);
  await openTab(page, 'Calibrate');
  await page.getByRole('button', { name: 'Begin calibration', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Record middle position', exact: true })).toBeEnabled();
  await expect(page.getByRole('group', { name: 'Measured encoder values', exact: true })).toContainText('2048');
  await page.getByRole('button', { name: 'Record middle position', exact: true }).click();
  await expect(page.getByRole('columnheader', { name: 'Range', exact: true })).toBeVisible();
  // A follower's wrist ends are followed through the sweep and become its safe range.
  state.status.calibration = {
    ...state.status.calibration,
    role: 'follower',
    wrist_sweep: { now: 10, low: -120, high: 90, span: 210 },
  };
  await expect(page.getByText(/Turn the wrist to both of its ends too/)).toBeVisible();
  await expect(page.getByText(/wrist -120° to \+90°/)).toBeVisible();
  await page.getByRole('button', { name: 'Save calibration', exact: true }).click();
  await expect(page.getByLabel('Selected arm calibration')).toContainText('my-so101 · follower');
  expect(writes(state, '/calibration/start')[0].body).toEqual({
    port,
    robot_id: 'my-so101',
    role: 'follower',
    confirm: 'START CALIBRATION',
  });
  expect(writes(state, '/calibration/center')[0].body).toEqual({});
  expect(writes(state, '/calibration/finish')[0].body).toEqual({ confirm: 'SAVE CALIBRATION' });
  expect(writes(state, '/control/start')).toEqual([]);
});

test('failed center capture stays at the interrupted stage and requires an explicit restart', async ({
  page,
}, testInfo) => {
  const state = await fixture(page);
  await openTab(page, 'Calibrate');
  await page.getByRole('button', { name: 'Begin calibration', exact: true }).click();
  state.centerError = 'Motor 1 write Homing_Offset acknowledgement missing; read-back failed.';
  await page.getByRole('button', { name: 'Record middle position', exact: true }).click();
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toHaveText(state.centerError);
  await expect(
    page.getByRole('region', { name: 'Calibrate', exact: true }).getByRole('alert', { name: 'Calibration error' }),
  ).toBeVisible();
  await expect(page.getByText('Calibration interrupted', { exact: true })).toBeVisible();
  await expect(
    page.getByText('Middle position was not saved. Restart calibration to continue.', { exact: true }),
  ).toBeVisible();
  await expect(page.locator('.robot-lab-calibration-steps .current')).toHaveText('2. Middle position');
  await expect(page.getByRole('button', { name: 'Begin calibration', exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Save calibration', exact: true })).toHaveCount(0);
  expect(writes(state, '/calibration/center')).toHaveLength(1);
  expect(writes(state, '/calibration/finish')).toHaveLength(0);
  await page.evaluate(() => {
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    window.scrollTo(0, 0);
  });
  await page.screenshot({ path: testInfo.outputPath('calibration-interrupted.png'), fullPage: true });
  state.centerError = null;
  await page.getByRole('button', { name: 'Restart calibration', exact: true }).click();
  await expect(page.getByText('Calibration interrupted', { exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'Record middle position', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Save calibration', exact: true })).toBeVisible();
  expect(writes(state, '/calibration/start')).toHaveLength(2);
  expect(writes(state, '/control/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('camera keeps the previous pixels on screen until a new frame finishes decoding', async ({ page }) => {
  const state = await fixture(page, true);
  Object.assign(state.status.capabilities, { timed_preview: true });
  const colors = await page.evaluate(() => {
    const sample = document.createElement('canvas');
    sample.width = 8;
    sample.height = 6;
    const ctx = sample.getContext('2d')!;
    return ['red', 'blue'].map((color) => {
      ctx.fillStyle = color;
      ctx.fillRect(0, 0, 8, 6);
      return sample.toDataURL().split(',')[1];
    });
  });
  await page.route('**/api/v1/robot-lab/camera.jpg?**', (route) => {
    const query = new URL(route.request().url()).searchParams;
    if (query.get('preview') !== 'fast') return route.fallback();
    const after = Number(query.get('after'));
    return route.fulfill({
      status: after < 2 ? 200 : 204,
      headers: { 'X-Capture-Us': String(Math.min(after + 1, 2)) },
      contentType: 'image/png',
      body: after < 2 ? Buffer.from(colors[after], 'base64') : undefined,
    });
  });
  await page.reload();
  await openTab(page, 'Teleoperate');
  // Hold the second decode to expose what the browser can paint in between frames.
  await page.evaluate(() => {
    const decode = HTMLImageElement.prototype.decode;
    let frames = 0;
    HTMLImageElement.prototype.decode = async function () {
      await decode.call(this);
      if (this.src.startsWith('blob:') && ++frames === 2) {
        document.body.dataset.decoding = 'true';
        await new Promise<void>((resolve) => window.addEventListener('finish-decode', () => resolve(), { once: true }));
      }
    };
  });
  await page.getByRole('button', { name: 'Big Picture', exact: true }).click();
  const view = page.getByRole('img', { name: 'Live view from the selected robot camera' });
  const displayedPixel = () =>
    view.evaluate((node) => {
      const ctx = document.createElement('canvas').getContext('2d')!;
      ctx.drawImage(node as HTMLImageElement | HTMLCanvasElement, 0, 0);
      return Array.from(ctx.getImageData(0, 0, 1, 1).data);
    });
  await expect(page.locator('body')).toHaveAttribute('data-decoding', 'true');
  expect(await displayedPixel()).toEqual([255, 0, 0, 255]);
  await page.evaluate(() => window.dispatchEvent(new Event('finish-decode')));
  await expect.poll(displayedPixel).toEqual([0, 0, 255, 255]);
});

test('timed preview waits at the camera before the next 30 fps frame is due', async ({ page }) => {
  await page.clock.install();
  const state = await fixture(page, true);
  Object.assign(state.status.capabilities, { timed_preview: true });
  const requests: string[] = [];
  await page.route('**/api/v1/robot-lab/camera.jpg?**', (route) => {
    const query = new URL(route.request().url()).searchParams;
    if (query.get('preview') !== 'fast') return route.fallback();
    const after = query.get('after')!;
    requests.push(after);
    return route.fulfill({
      status: after === '0' ? 200 : 204,
      headers: { 'X-Capture-Us': '1000000' },
      contentType: 'image/png',
      body: after === '0' ? pixel : undefined,
    });
  });
  await page.reload();
  await openTab(page, 'Teleoperate');
  await page.clock.pauseAt(new Date(await page.evaluate(() => Date.now() + 1000)));
  await page.getByRole('button', { name: 'Big Picture', exact: true }).click();
  await expect(page.locator('.robot-lab-camera-live')).toHaveCount(1);
  await page.clock.runFor(24);
  await expect.poll(() => requests).toContain('1000000');
  expect(requests.filter((after) => after === '1000000')).toHaveLength(1);
});

test('Big Picture keeps only selected cameras and single-step controls without starting motors', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  Object.assign(state.status.capabilities, { timed_preview: true, arm_steps: true, multi_camera_recording: true });
  state.cameras.push(
    { index: 4, name: 'Wrist USB', width: 640, height: 480 },
    { index: 5, name: 'Unused', width: 640, height: 480 },
  );
  let sequence = 100;
  await page.route('**/api/v1/robot-lab/camera.jpg?**', (route) =>
    route.fulfill({
      status: 200,
      headers: { 'X-Capture-Us': String(++sequence) },
      contentType: 'image/png',
      body: pixel,
    }),
  );
  await page.reload();
  await openTab(page, 'Teleoperate');
  await page.getByRole('switch', { name: /Wrist USB/ }).click();
  const enter = page.getByRole('button', { name: 'Big Picture', exact: true });
  const view = page.getByRole('dialog', { name: 'Big Picture' });
  await expect(enter).toBeVisible();
  await enter.click();
  await expect(view.locator('.robot-lab-camera-live')).toHaveCount(2);
  await expect(view.getByText('Unused')).toHaveCount(0);
  await expect(view.getByRole('navigation')).toHaveCount(0);
  await expect(view.getByRole('slider')).toHaveCount(0);
  await expect(view.getByRole('button', { name: /Restart devices|Enable & move|Enlarge|Joint setup/ })).toHaveCount(0);
  for (const name of ['Forward', 'Back', 'Left', 'Right', 'Up', 'Down', 'Open gripper', 'Close gripper']) {
    const button = view.getByRole('button', { name, exact: true });
    await expect(button).toBeInViewport({ ratio: 0.95 });
    await expect(button).toBeDisabled();
  }
  expect(writes(state, '/control/start')).toHaveLength(0);
  await page.keyboard.press('Escape');
  await expect(view).toHaveCount(0);
  await startManual(page);
  await enter.click();
  const stop = view.getByRole('button', { name: 'Stop arm and disable torque' });
  await expect(stop).toBeInViewport();
  const unlock = view.getByRole('checkbox', { name: /Enable steps/ });
  await unlock.check();
  await page.screenshot({ path: testInfo.outputPath('big-picture.png') });
  await view.getByRole('button', { name: 'Forward', exact: true }).dblclick();
  await expect.poll(() => writes(state, '/control/step').length).toBe(1);
  await view.getByRole('button', { name: 'Exit Big Picture' }).click();
  await enter.click();
  await expect(unlock).not.toBeChecked();
  await stop.click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  expect(state.errors).toEqual([]);
});

test('Big Picture defaults to direct joint buttons and sends one isolated step per click', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  Object.assign(state.status.capabilities, {
    timed_preview: true,
    arm_steps: true,
    arm_targets: true,
    joint_steps: true,
  });
  let sequence = 100;
  await page.route('**/api/v1/robot-lab/camera.jpg?**', (route) =>
    route.fulfill({ headers: { 'X-Capture-Us': String(++sequence) }, contentType: 'image/png', body: pixel }),
  );
  await page.reload();
  await startManual(page);
  state.status.session.positions.gripper = 20;
  state.status.session.targets.gripper = 20;
  state.status.session.joint_limits.wrist_roll = { min: -10, max: 10 };
  await page.getByRole('button', { name: 'Big Picture', exact: true }).click();
  const view = page.getByRole('dialog', { name: 'Big Picture' });
  const key = (name: string) => view.getByRole('button', { name, exact: true });
  await expect(key('Joints')).toHaveAttribute('aria-pressed', 'true');
  await expect(key('Forward')).toHaveCount(0);
  const enable = view.getByRole('checkbox', { name: /Enable steps/ });
  await expect(key('Rotate grip +2°')).toBeDisabled();
  await enable.check();
  await expect(key('Stop arm and disable torque')).toBeInViewport();
  const axes = ['Base', 'Shoulder', 'Elbow', 'Wrist tilt', 'Rotate grip'];
  for (const axis of axes) {
    for (const sign of ['−', '+']) {
      await expect(key(axis + ' ' + sign + '2°')).toBeInViewport({ ratio: 0.95 });
    }
  }
  await page.screenshot({ path: testInfo.outputPath('joints.png') });
  await key('5°').click();
  expect(writes(state, '/control/step')).toHaveLength(0);
  await key('Rotate grip +5°').dblclick();
  await expect.poll(() => writes(state, '/control/step').length).toBe(1);
  const command = (i: number) => writes(state, '/control/step')[i].body;
  expect(command(0)).toEqual({
    direction: 'joint',
    joint: 'wrist_roll',
    delta: 5,
    frames: expect.any(Object),
    expected_generation: state.status.session.generation,
  });
  expect(Object.keys(command(0).frames)).toHaveLength(1);
  await key('1°').click();
  for (const [index, axis] of axes.entries()) {
    await key(axis + ' −1°').click();
    await expect.poll(() => writes(state, '/control/step').length).toBe(index + 2);
    expect(command(index + 1)).toMatchObject({ direction: 'joint', joint: joints[index], delta: -1 });
  }
  await key('Open gripper').click();
  await expect.poll(() => writes(state, '/control/step').length).toBe(7);
  expect(command(6).direction).toBe('open');
  await key('Close gripper').click();
  await expect.poll(() => writes(state, '/control/step').length).toBe(8);
  expect(command(7).direction).toBe('close');
  state.status.session.targets.wrist_roll = 10;
  await expect(key('Rotate grip +1°')).toBeDisabled();
  await expect(key('Rotate grip −1°')).toBeEnabled();
  await key('XYZ').click();
  await expect(key('Forward')).toBeVisible();
  await key('Joints').click();
  await expect(key('Rotate grip +1°')).toBeDisabled();
  expect(writes(state, '/control/jog')).toHaveLength(0);
  expect(writes(state, '/control/step')).toHaveLength(8);
  await key('Stop arm and disable torque').click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
});

async function atBase(
  page: Page,
  tip = { x: 283, y: 40, z: 3.8, down: 0, min_z: 3.5, held: { x: 283, y: 40, z: 3.8 } },
) {
  const state = await fixture(page, true);
  Object.assign(state.status.capabilities, {
    timed_preview: true,
    arm_steps: true,
    arm_targets: true,
    multi_camera_recording: true,
  });
  state.status.session.tip_mm = tip;
  state.cameras.push({ index: 4, name: 'Wrist USB', width: 640, height: 480 });
  let sequence = 100;
  await page.route('**/api/v1/robot-lab/camera.jpg?**', (route) =>
    route.fulfill({ headers: { 'X-Capture-Us': String(++sequence) }, contentType: 'image/png', body: pixel }),
  );
  await page.reload();
  await startManual(page);
  state.status.session.positions.gripper = 18;
  await page.getByRole('switch', { name: /Wrist USB/ }).click();
  await page.getByRole('button', { name: 'Big Picture', exact: true }).click();
  const view = page.getByRole('dialog', { name: 'Big Picture' });
  const unlock = view.getByRole('checkbox', { name: /Enable steps/ });
  await unlock.check();
  return { state, view, unlock };
}

test('Big Picture at the base keeps grip and Up available after a refused plan but locks on uncertain motion', async ({
  page,
}) => {
  const { state, view, unlock } = await atBase(page);
  const up = view.getByRole('button', { name: 'Up', exact: true });
  await expect(view.getByRole('button', { name: 'Down', exact: true })).toBeDisabled();
  await expect(view.getByText(/Down limit/).first()).toBeVisible();
  await expect(up).toBeEnabled();
  await page.route(
    '**/robot-lab/control/step',
    (route) =>
      route.fulfill({ status: 409, headers: { 'X-Arm-Plan': 'blocked' }, json: { detail: 'Choose a nearer point.' } }),
    { times: 1 },
  );
  await up.click();
  await expect(view.getByText(/Choose a nearer point/)).toBeVisible();
  await expect(unlock).toBeChecked();
  await view.getByRole('button', { name: 'Close gripper' }).click();
  await expect.poll(() => writes(state, '/control/step').length).toBe(1);
  expect(writes(state, '/control/step')[0].body.direction).toBe('close');
  await page.route(
    '**/robot-lab/control/step',
    (route) => route.fulfill({ status: 409, json: { detail: 'Control session expired' } }),
    { times: 1 },
  );
  await up.click();
  await expect(unlock).not.toBeChecked();
  await expect(up).toBeDisabled();
  await view.getByRole('button', { name: 'Stop arm and disable torque' }).click();
});

test('Big Picture respects the live height margin in both Steps and Targets', async ({ page }) => {
  const { state, view } = await atBase(page, {
    x: 280,
    y: 38,
    z: 6,
    down: 0,
    min_z: 12,
    held: { x: 283, y: 40, z: 11 },
  });
  await expect(view.getByText(/Z 6.0 mm · Held Z 11.0 mm/)).toBeVisible();
  await expect(view.getByRole('button', { name: 'Down', exact: true })).toBeDisabled();
  await expect(view.getByRole('button', { name: 'Forward', exact: true })).toBeDisabled();
  await expect(view.getByRole('button', { name: 'Close gripper' })).toBeEnabled();
  await expect(view.getByText(/Z ≥ 12 mm/)).toBeVisible();
  await view.getByRole('button', { name: 'Targets', exact: true }).click();
  const move = view.getByRole('button', { name: 'Move tip', exact: true });
  const z = view.getByRole('spinbutton', { name: 'Z target in mm' });
  expect(Number(await z.inputValue())).toBe(11);
  await expect(view.getByRole('slider', { name: 'Z target slider' })).toHaveAttribute('min', '12');
  await expect(view.getByRole('spinbutton', { name: 'X target in mm' })).toBeDisabled();
  await z.fill('4');
  await expect(move).toBeDisabled();
  await view.getByRole('spinbutton', { name: 'Grip target in percent' }).fill('15');
  await expect(view.getByRole('button', { name: 'Set grip' })).toBeEnabled();
  await z.fill('14');
  await expect(move).toBeEnabled();
  expect(writes(state, '/control/step')).toHaveLength(0);
  await move.click();
  await expect.poll(() => writes(state, '/control/step').length).toBe(1);
  expect(writes(state, '/control/step')[0].body.tip_mm).toEqual({ z: 14 });
  await view.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  expect(state.errors).toEqual([]);
});

test('Big Picture targets stage numbers and long sliders until an explicit guarded move', async ({
  page,
}, testInfo) => {
  const { state, view, unlock } = await atBase(page);
  await view.getByRole('button', { name: 'Targets', exact: true }).click();
  const stop = view.getByRole('button', { name: 'Stop arm and disable torque' });
  const move = view.getByRole('button', { name: 'Move tip', exact: true });
  const grip = view.getByRole('button', { name: 'Set grip', exact: true });
  await expect(view.getByRole('slider')).toHaveCount(4);
  await expect(move).toBeDisabled();
  const z = view.getByRole('spinbutton', { name: 'Z target in mm' });
  await z.fill('-10');
  await expect(move).toBeDisabled();
  await z.fill('12');
  await view.getByRole('spinbutton', { name: 'X target in mm' }).fill('285');
  const opening = view.getByRole('slider', { name: 'Gripper opening' });
  await opening.fill('8');
  await expect(view.getByRole('spinbutton', { name: 'Grip target in percent' })).toHaveValue('8');
  for (const el of [stop, move, grip, opening, unlock]) await expect(el).toBeInViewport({ ratio: 0.98 });
  await page.screenshot({ path: testInfo.outputPath('targets.png') });
  expect(writes(state, '/control/step')).toHaveLength(0);
  await move.dblclick();
  await expect.poll(() => writes(state, '/control/step').length).toBe(1);
  const guard = { expected_generation: 1, frames: { 0: expect.any(Number), 4: expect.any(Number) } };
  expect(writes(state, '/control/step')[0].body).toEqual({ ...guard, direction: 'tip', tip_mm: { x: 285, z: 12 } });
  await grip.click();
  await expect.poll(() => writes(state, '/control/step').length).toBe(2);
  expect(writes(state, '/control/step')[1].body).toEqual({ ...guard, direction: 'grip', opening_pct: 8 });
  await expect(opening).toBeEnabled();
  await expect(grip).toBeDisabled();
  const percent = view.getByRole('spinbutton', { name: 'Grip target in percent' });
  await percent.fill('101');
  await expect(grip).toBeDisabled();
  await percent.fill('0');
  await expect(view.getByText('Calibrated end · 0.3% open')).toBeVisible();
  await grip.click();
  await expect.poll(() => writes(state, '/control/step').length).toBe(3);
  expect(writes(state, '/control/step')[2].body).toEqual({ ...guard, direction: 'grip', opening_pct: 0.3 });
  await unlock.uncheck();
  await expect(grip).toBeDisabled();
  await unlock.check();
  await expect(move).toBeDisabled();
  await expect(grip).toBeDisabled();
  await page.setViewportSize({ width: 844, height: 390 });
  for (const el of [stop, move, grip, opening, unlock]) await expect(el).toBeInViewport({ ratio: 0.98 });
  for (const box of await view.locator('.robot-lab-camera').all()) {
    const frame = await box.boundingBox();
    expect(frame?.height).toBeGreaterThan(90);
    expect(frame?.width).toBeGreaterThan(360);
  }
  await stop.click();
  expect(writes(state, '/control/jog')).toHaveLength(0);
  expect(state.errors).toEqual([]);
});

test('step controls require fresh views, send one action per click and keep Stop accessible', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  Object.assign(state.status.capabilities, { timed_preview: true, arm_steps: true, multi_camera_recording: true });
  state.cameras.push({ index: 4, name: 'Wrist USB', width: 640, height: 480 });
  let sequence = 100;
  let frozen = false;
  await page.route('**/api/v1/robot-lab/camera.jpg?**', (route) => {
    const query = new URL(route.request().url()).searchParams;
    if (query.get('preview') !== 'fast') return route.fallback();
    const delayed = frozen && query.get('index') === '4';
    return route.fulfill({
      status: delayed ? 204 : 200,
      headers: { 'X-Capture-Us': delayed ? query.get('after')! : String(++sequence) },
      contentType: 'image/png',
      body: delayed ? undefined : pixel,
    });
  });
  await page.reload();
  await startManual(page);
  await page.getByRole('button', { name: 'Step controls', exact: true }).click();
  const forward = page.getByRole('button', { name: 'Forward', exact: true });
  const unlock = page.getByRole('checkbox', { name: /Enable steps/ });
  await expect(forward).toBeDisabled();
  await expect(unlock).toBeDisabled();
  await page.getByRole('switch', { name: /Wrist USB/ }).click();
  await page.getByRole('button', { name: 'Large camera view', exact: true }).click();
  await expect(page.locator('.robot-lab-camera-live')).toHaveCount(2);
  await unlock.check();
  await expect(forward).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Stop arm and disable torque' })).toBeInViewport();
  await page.screenshot({ path: testInfo.outputPath('arm-pad.png') });
  await forward.dblclick();
  await expect.poll(() => writes(state, '/control/step').length).toBe(1);
  expect(writes(state, '/control/step')[0].body).toEqual({
    direction: 'forward',
    expected_generation: 1,
    frames: { 0: expect.any(Number), 4: expect.any(Number) },
  });
  await page.getByRole('button', { name: 'Open gripper', exact: true }).click();
  await expect.poll(() => writes(state, '/control/step').length).toBe(2);
  expect(writes(state, '/control/step')[1].body.direction).toBe('open');
  frozen = true;
  await expect(page.getByText('Feed delayed', { exact: true })).toBeVisible();
  await expect(unlock).not.toBeChecked();
  await expect(forward).toBeDisabled();
  frozen = false;
  await expect(unlock).toBeEnabled();
  await expect(forward).toBeDisabled();
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  expect(writes(state, '/control/jog')).toHaveLength(0);
  expect(writes(state, '/control/step')).toHaveLength(2);
  expect(state.errors).toEqual([]);
});

test('manual control is explicit, jogs are bounded, and navigating away stops the arm', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  await startManual(page);
  state.encoderLag = true;
  await choice(page, 'Joint step size', 2).click();
  await page.getByRole('button', { name: 'Increase Shoulder pan', exact: true }).click();
  await expect(page.getByLabel('Shoulder pan position')).toHaveText('0.0°');
  await expect(page.getByLabel('Shoulder pan target', { exact: true })).toHaveText('→ 2.0°');
  await page.screenshot({ path: testInfo.outputPath('joint-target-readback.png'), fullPage: true });
  expect(writes(state, '/control/start')[0].body).toEqual({
    port,
    robot_id: 'my-so101',
    mode: 'manual',
    joints,
    move_to_middle: true,
    middle_tolerance: 2,
    confirm: 'ENABLE MOTION',
  });
  expect(writes(state, '/control/jog')[0].body).toEqual({ joint: 'shoulder_pan', delta: 2 });
  await page
    .getByRole('navigation', { name: 'Policy lifecycle' })
    .getByRole('link', { name: 'Home', exact: true })
    .click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
});

test('manual teleoperation keeps its heartbeat when switching apps and explicit Stop still works', async ({ page }) => {
  const state = await fixture(page, true);
  await startManual(page);
  const heartbeats = writes(state, '/control/heartbeat').length;
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' });
    Object.defineProperty(document, 'hasFocus', { configurable: true, value: () => false });
    window.dispatchEvent(new Event('blur'));
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await expect.poll(() => writes(state, '/control/heartbeat').length).toBeGreaterThan(heartbeats + 1);
  expect(writes(state, '/stop')).toEqual([]);
  expect(state.status.session.torque_enabled).toBe(true);
  await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  expect(state.status.session.torque_enabled).toBe(false);
});

test('episode recording saves and finalizes before importing into the selected project', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  await selectProject(page, 'beta');
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('block-demo');
  await page.getByLabel('Task instruction', { exact: true }).fill('Place the block in the tray.');
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  await page.getByRole('button', { name: 'Start episode', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Finish dataset', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Record increase Shoulder pan', exact: true }).click();
  await page.getByRole('button', { name: 'Save episode', exact: true }).click();
  await page.getByRole('button', { name: 'Finish dataset', exact: true }).click();
  await page.getByRole('button', { name: 'Add to project', exact: true }).click();
  await expect(page.getByText('block-demo is in this project’s dataset library.', { exact: true })).toBeVisible();
  expect(writes(state, '/recording/start')[0].body).toEqual({
    dataset_id: 'block-demo',
    task: 'Place the block in the tray.',
    fps: 10,
    camera_index: 0,
  });
  expect(writes(state, '/import')[0].path).toBe('/api/v1/projects/beta/robot-lab/datasets/block-demo/import');
  expect(writes(state, '/recording/episode/save')).toHaveLength(1);
  await page.evaluate(() => {
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    window.scrollTo(0, 0);
  });
  await page.screenshot({ path: testInfo.outputPath('robot-lab-record.png'), fullPage: true });
  expect(state.errors).toEqual([]);
});

test('unsaved recording can be explicitly closed after Stop while retained files stay unfinalized', async ({
  page,
}) => {
  const state = await fixture(page, true);
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('empty-demo');
  await page.getByLabel('Task instruction', { exact: true }).fill('Place the block in the tray.');
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Finish dataset', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Start episode', exact: true }).click();
  await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Close unsaved recording', exact: true })).toBeEnabled();
  await page.getByRole('button', { name: 'Close unsaved recording', exact: true }).click();
  expect(writes(state, '/recording/finish')).toEqual([
    { path: '/api/v1/robot-lab/recording/finish', body: { abandon_empty: true, confirm: 'ABANDON EMPTY RECORDING' } },
  ]);
  const retained = page
    .getByRole('article')
    .filter({ has: page.getByRole('heading', { name: 'empty-demo', exact: true }) });
  await expect(retained.getByRole('button', { name: 'Closed · files retained', exact: true })).toBeDisabled();
  await expect(retained.getByText('10 unsaved frames', { exact: true })).toBeVisible();
  expect(writes(state, '/import')).toEqual([]);
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('next-demo');
  await choice(page, 'Recording frame rate', 5).click();
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  expect(writes(state, '/recording/start').at(-1)?.body).toEqual({
    dataset_id: 'next-demo',
    task: 'Place the block in the tray.',
    fps: 5,
    camera_index: 0,
  });
  expect(state.errors).toEqual([]);
});

test('offline companion cannot start hardware actions and does not retry mutations', async ({ page }) => {
  const state = await fixture(page, true);
  state.status = { connected: false, ok: false, label: 'This Mac', message: 'Companion is offline.' };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(page.getByText('Device connection service unavailable', { exact: true })).toBeVisible();
  await openTab(page, 'Motor IDs');
  await page.getByText('Advanced: configure one physically isolated motor', { exact: true }).click();
  await page.getByRole('checkbox', { name: /Only the gripper motor is connected/ }).check();
  await expect(page.getByRole('button', { name: 'Assign ID 6', exact: true })).toBeDisabled();
  await openTab(page, 'Teleoperate');
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await expect(page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true })).toBeDisabled();
  expect(state.writes).toEqual([]);
});

test('hand guiding is an explicit torque-off session and leader mode needs a second calibrated arm', async ({
  page,
}) => {
  const state = await fixture(page, true);
  await openTab(page, 'Teleoperate');
  await page.getByRole('button', { name: 'Leader → follower', exact: false }).click();
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await expect(page.getByRole('button', { name: 'Start leader teleoperation', exact: true })).toBeDisabled();
  expect(writes(state, '/control/start')).toEqual([]);
  await page.getByRole('button', { name: 'Hand guiding', exact: false }).click();
  await page.getByRole('checkbox', { name: /Arm supported/ }).check();
  await page.getByRole('button', { name: 'Start hand guiding', exact: true }).click();
  await expect(page.getByText('Hand guiding is active. Torque is off.', { exact: true })).toBeVisible();
  expect(writes(state, '/control/start')[0].body).toEqual({
    port,
    robot_id: 'my-so101',
    mode: 'handguide',
    confirm: 'ENABLE MOTION',
  });
  expect(state.status.session.torque_enabled).toBe(false);
  await expect.poll(() => writes(state, '/control/heartbeat').length).toBeGreaterThan(0);
  state.stopError = 'Stop attempted but motor acknowledgement failed. Keep supporting the arm.';
  await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
  await expect(page.locator('.robot-lab').getByRole('alert')).toContainText(state.stopError);
  await expect(page.getByText('Arm stopped.', { exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Start hand guiding', exact: true })).toBeVisible();
});

test('the wrist range is recorded by hand while hand guiding and then shown as the limit', async ({ page }) => {
  const state = await fixture(page, true);
  await openTab(page, 'Teleoperate');
  await page.getByRole('button', { name: 'Hand guiding', exact: false }).click();
  await page.getByRole('checkbox', { name: /Arm supported/ }).check();
  await page.getByRole('button', { name: 'Start hand guiding', exact: true }).click();
  const section = page.getByRole('region', { name: 'Wrist range' });
  await expect(section).toContainText('No limit yet: the wrist can be turned a full circle.');
  await section.getByRole('button', { name: 'Record wrist range', exact: true }).click();
  expect(writes(state, '/control/wrist-range/start')[0].body).toEqual({ confirm: 'RECORD WRIST RANGE' });
  state.status.session.wrist_range.recording = { now: 40, low: -120, high: 90, span: 210 };
  await expect(section).toContainText('Now +40° · recorded -120° to +90°');
  await section.getByRole('button', { name: 'Save wrist range', exact: true }).click();
  expect(writes(state, '/control/wrist-range/save')[0].body).toEqual({ confirm: 'SAVE WRIST RANGE' });
  await expect(section).toContainText("The follower's wrist stays between -117° and +87°.");
  await section.getByRole('button', { name: 'Remove limit', exact: true }).click();
  expect(writes(state, '/control/wrist-range/clear')[0].body).toEqual({ confirm: 'CLEAR WRIST RANGE' });
  await expect(section).toContainText('No limit yet');
  // Recording needs the motors off: outside hand guiding the button explains why it waits.
  await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
  await page.getByRole('button', { name: 'Joint control', exact: false }).click();
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: /Enable & move to recorded middle/ }).click();
  await expect(section).toContainText('Start hand guiding to record it.');
  await expect(section.getByRole('button', { name: 'Record wrist range', exact: true })).toBeDisabled();
});

test('leader selection renders the leader handle and trigger and switching roles replaces the CAD', async ({
  page,
}, testInfo) => {
  const meshes: string[] = [];
  page.on('request', (request) => {
    const path = new URL(request.url()).pathname;
    if (path.startsWith('/robots/so101/assets/')) meshes.push(path.split('/').at(-1)!);
  });
  const state = await fixture(page);
  state.status.assembled = {
    ...state.status.assembled,
    port,
    phase: 'complete',
    ids: [1, 2, 3, 4, 5, 6],
    mapping: Object.fromEntries(joints.map((name, index) => [name, index + 1])),
  };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  const picker = page.getByRole('group', { name: 'Default device role' });
  await picker.getByRole('button', { name: 'Leader', exact: true }).click();
  await openTab(page, 'Calibrate');
  const guide = page.getByRole('region', { name: 'SO-101 joint illustration', exact: true });
  await expect(guide).toHaveAttribute('data-arm-role', 'leader');
  await expect(page.getByText('IDs saved', { exact: true })).toHaveCount(0);
  await expect(guide.locator('canvas')).toHaveAttribute('data-renderer', 'webgl');
  await expect(guide.getByRole('heading', { name: 'Trigger', exact: true })).toBeVisible();
  await expect(guide.getByText('Leader arm ·', { exact: false })).toBeVisible();
  await expect(guide.getByRole('button', { name: 'Joint 6: Trigger', exact: true })).toBeVisible();
  for (const mesh of ['Handle_SO101.stl', 'Trigger_SO101.stl', 'Wrist_Roll_SO101.stl']) expect(meshes).toContain(mesh);
  expect(meshes).not.toContain('moving_jaw_so101_v1.stl');
  expect(meshes).not.toContain('wrist_roll_follower_so101_v1.stl');
  await page.getByRole('heading', { level: 1 }).click();
  await page.screenshot({ path: testInfo.outputPath('leader-cad.png'), fullPage: true });
  await guide.screenshot({ path: testInfo.outputPath('leader-guide.png') });
  const angle = guide.getByRole('slider', { name: 'Illustrated joint angle', exact: true });
  await angle.fill('20');
  await expect(guide).toHaveAttribute('data-angle', '20.00');
  await picker.getByRole('button', { name: 'Follower', exact: true }).click();
  await expect(guide).toHaveAttribute('data-arm-role', 'follower');
  await expect(guide.locator('canvas')).toHaveAttribute('data-renderer', 'webgl');
  await expect(guide.getByRole('heading', { name: 'Gripper', exact: true })).toBeVisible();
  await expect(guide).toHaveAttribute('data-angle', '0.00');
  expect(meshes).toContain('moving_jaw_so101_v1.stl');
  expect(meshes).toContain('wrist_roll_follower_so101_v1.stl');
  await picker.getByRole('button', { name: 'Leader', exact: true }).click();
  await expect(guide.locator('canvas')).toHaveAttribute('data-renderer', 'webgl');
  await expect(guide.getByRole('heading', { name: 'Trigger', exact: true })).toBeVisible();
  expect(state.writes.filter((w) => !w.path.endsWith('/devices/configure'))).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('all six illustrated joints work by pointer and keyboard without idle hardware requests', async ({
  page,
}, testInfo) => {
  const state = await fixture(page);
  await openTab(page, 'Motor IDs');
  const guide = page.getByRole('region', { name: 'SO-101 joint illustration', exact: true });
  await expect(guide.getByRole('slider', { name: 'Illustrated joint angle', exact: true })).toBeVisible();
  await expect(guide).toHaveAttribute('data-motion', 'reduced');
  for (let index = 0; index < joints.length; index++) {
    await guide
      .getByRole('group', { name: 'Choose an illustrated joint', exact: true })
      .getByRole('button')
      .nth(index)
      .click();
    await expect(guide).toHaveAttribute('data-selected-joint', joints[index]);
    await expect(
      guide.getByRole('group', { name: 'Choose an illustrated joint', exact: true }).getByRole('button').nth(index),
    ).toHaveAttribute('aria-pressed', 'true');
  }
  const gripper = guide.getByRole('button', { name: 'Joint 6: Gripper', exact: true });
  await gripper.focus();
  await page.keyboard.press('ArrowLeft');
  await expect(guide).toHaveAttribute('data-selected-joint', 'wrist_roll');
  await page.keyboard.press('Home');
  await expect(guide).toHaveAttribute('data-selected-joint', 'shoulder_pan');
  await page.keyboard.press('End');
  await expect(guide).toHaveAttribute('data-selected-joint', 'gripper');
  const before = await guide.getAttribute('data-angle');
  await guide.getByRole('slider', { name: 'Illustrated joint angle', exact: true }).focus();
  await page.keyboard.press('End');
  await expect(guide).not.toHaveAttribute('data-angle', before!);
  await openTab(page, 'Calibrate');
  await expect(page.getByRole('region', { name: 'SO-101 joint illustration', exact: true })).toHaveAttribute(
    'data-selected-joint',
    'gripper',
  );
  await expect(page.getByRole('group', { name: 'Measured encoder values', exact: true })).toHaveCount(0);
  expect(state.writes).toEqual([]);
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1),
  ).toBe(true);
  await page.evaluate(() => {
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    window.scrollTo(0, 0);
  });
  await page.screenshot({ path: testInfo.outputPath('so101-joint-explorer.png'), fullPage: true });
});

test('offline joint illustration still selects and never invents measurements or sends mutations', async ({ page }) => {
  const state = await fixture(page);
  state.status = { ok: false, connected: false, message: 'Companion offline.' };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(page.getByText('Device connection service unavailable', { exact: true })).toBeVisible();
  await openTab(page, 'Motor IDs');
  const guide = page.getByRole('region', { name: 'SO-101 joint illustration', exact: true });
  await guide.getByRole('button', { name: 'Joint 6: Gripper', exact: true }).click();
  await expect(guide.getByRole('heading', { name: 'Gripper', exact: true })).toBeVisible();
  await guide.getByRole('slider', { name: 'Illustrated joint angle', exact: true }).focus();
  await page.keyboard.press('End');
  await expect(page.getByRole('button', { name: 'Start assembled setup', exact: true })).toBeDisabled();
  expect(state.writes).toEqual([]);
});

test('motion preview is explicit, pauses, resets and ends without commanding hardware', async ({ page }) => {
  test.setTimeout(60_000);
  await page.clock.install({ time: new Date('2026-10-23T12:00:00Z') });
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  const state = await fixture(page);
  await openTab(page, 'Motor IDs');
  const guide = page.getByRole('region', { name: 'SO-101 joint illustration', exact: true });
  await expect(guide).toHaveAttribute('data-motion', 'static');
  await expect(guide.locator('canvas')).not.toHaveAttribute('data-renderer', 'loading');
  await page.clock.pauseAt(new Date(await page.evaluate(() => Date.now() + 1_000)));
  await guide.getByRole('button', { name: 'Preview motion', exact: true }).click();
  await expect(guide).toHaveAttribute('data-motion', 'playing');
  await page.clock.runFor(64);
  await expect(guide).not.toHaveAttribute('data-angle', '0.00');
  await guide.getByRole('button', { name: 'Pause motion', exact: true }).click();
  await expect(guide).toHaveAttribute('data-motion', 'paused');
  const paused = await guide.getAttribute('data-angle');
  await page.clock.fastForward(120);
  await expect(guide).toHaveAttribute('data-angle', paused!);
  await guide.getByRole('button', { name: 'Reset', exact: true }).click();
  await expect(guide).toHaveAttribute('data-motion', 'static');
  await guide.getByRole('button', { name: 'Preview motion', exact: true }).click();
  await expect(guide).toHaveAttribute('data-motion', 'playing');
  await page.clock.runFor(32);
  await page.clock.fastForward(2_000);
  await expect(guide).toHaveAttribute('data-motion', 'static');
  await guide.getByRole('button', { name: 'Joint 1: Shoulder pan', exact: true }).click();
  await expect(guide).toHaveAttribute('data-motion', 'static');
  expect(state.writes).toEqual([]);
});

test('assembled setup prepares explicitly then picks start only encoder observation until mapping is confirmed', async ({
  page,
}, testInfo) => {
  test.setTimeout(120_000);
  const state = await fixture(page, true);
  await openTab(page, 'Motor IDs');
  const start = page.getByRole('button', { name: 'Start assembled setup', exact: true });
  await expect(start).toBeDisabled();
  const guide = page.getByRole('region', { name: 'SO-101 joint illustration', exact: true });
  await guide.getByRole('button', { name: 'Joint 6: Gripper', exact: true }).click();
  expect(state.writes).toEqual([]);
  const consent = page.getByRole('checkbox', { name: /Six STS3215 motors; arm supported/ });
  await consent.check();
  await page.getByRole('button', { name: 'All devices', exact: false }).click();
  await page.getByTestId('device-arm-b').click();
  await openTab(page, 'Motor IDs');
  await expect(consent).not.toBeChecked();
  await expect(start).toBeDisabled();
  await page.getByRole('button', { name: 'All devices', exact: false }).click();
  await page.getByTestId('device-arm-a').click();
  await openTab(page, 'Motor IDs');
  await consent.check();
  await start.click();
  expect(writes(state, '/setup/assembled/start')[0].body).toEqual({
    port,
    supported: true,
    confirm: 'START ASSEMBLED SETUP',
  });
  for (let index = 5; index >= 0; index--) {
    const label = ['Shoulder pan', 'Shoulder lift', 'Elbow', 'Wrist flex', 'Wrist roll', 'Gripper'][index];
    const before = state.writes.length;
    await guide.getByRole('button', { name: `Joint ${index + 1}: ${label}`, exact: true }).click();
    await expect(page.getByText(`Movement detected at address ${index + 11}`, { exact: true })).toBeVisible();
    const selectedWrites = state.writes.slice(before).filter((item) => !item.path.endsWith('/control/heartbeat'));
    expect(selectedWrites.map((item) => item.path)).toEqual(['/api/v1/robot-lab/setup/assembled/observe']);
    expect(writes(state, '/setup/assembled/finish')).toEqual([]);
    if (index === 5) {
      await page.evaluate(() => {
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        window.scrollTo(0, 0);
      });
      await page.screenshot({ path: testInfo.outputPath('so101-assembled-detection.png'), fullPage: true });
    }
    await page
      .getByRole('button', { name: `Confirm ID ${index + 11} is the ${label.toLowerCase()}`, exact: true })
      .click();
    if (index === 5) {
      const observations = writes(state, '/setup/assembled/observe').length;
      await guide.getByRole('button', { name: 'Joint 6: Gripper', exact: true }).click();
      await expect(
        guide.getByText('Gripper is confirmed at address 16. Select the next joint.', { exact: true }),
      ).toBeVisible();
      expect(writes(state, '/setup/assembled/observe')).toHaveLength(observations);
    }
  }
  await expect(page.getByRole('button', { name: 'Save motor IDs 1–6', exact: true })).toBeEnabled();
  const heartbeatBeforeSave = writes(state, '/control/heartbeat').length;
  await page.getByRole('button', { name: 'Save motor IDs 1–6', exact: true }).click();
  await expect.poll(() => writes(state, '/control/heartbeat').length).toBeGreaterThan(heartbeatBeforeSave);
  expect(writes(state, '/setup/assembled/accept')).toHaveLength(6);
  expect(writes(state, '/setup/assembled/finish')[0].body).toEqual({ confirm: 'SAVE MOTOR IDS' });
  expect(writes(state, '/control/start')).toEqual([]);
  await expect(page.getByRole('heading', { name: 'Saved IDs', exact: true })).toBeVisible();
  const saved = page.getByRole('region', { name: 'Saved motor mapping', exact: true });
  await expect(saved.getByRole('row')).toHaveCount(7);
  await expect(saved.getByRole('row').filter({ hasText: 'Gripper' })).toContainText('6');
  await expect(page.getByRole('button', { name: 'Start assembled setup', exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Stop arm and disable torque', exact: true })).toHaveCount(0);
  await openTab(page, 'Teleoperate');
  await expect(page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true })).toBeDisabled();
  state.status.assembled = {
    ...state.status.assembled,
    phase: 'stopped',
    ids: [3],
    mapping: {},
    message: 'Setup stopped. Partial motor IDs are preserved; restart setup to scan and resume.',
    log: ['Separating factory IDs: round 8/12', 'Setup stopped with responding ID 3.'],
  };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await openTab(page, 'Motor IDs');
  await expect(page.getByText(state.status.assembled.message, { exact: true })).toBeVisible();
  await page.getByText('Setup details', { exact: true }).click();
  await expect(page.getByText('Setup stopped with responding ID 3.', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Start assembled setup', exact: true })).toBeDisabled();
  expect(writes(state, '/setup/assembled/start')).toHaveLength(1);
});

test('wiggle identification requires explicit motion then observed-joint confirmation', async ({ page }, testInfo) => {
  test.setTimeout(60_000);
  const state = await fixture(page);
  await openTab(page, 'Motor IDs');
  await page.getByRole('button', { name: 'Wiggle a motor', exact: true }).click();
  expect(state.writes).toEqual([]);
  await expect(page.getByRole('button', { name: 'Wiggle selected motor', exact: true })).toHaveCount(0);
  await page.getByRole('checkbox', { name: /Six STS3215 motors; arm supported/ }).check();
  await page.getByRole('button', { name: 'Start assembled setup', exact: true }).click();
  const pulse = page.getByRole('button', { name: 'Wiggle selected motor', exact: true });
  await expect(pulse).toBeDisabled();
  const guide = page.getByRole('region', { name: 'SO-101 joint illustration', exact: true });
  await guide.getByRole('button', { name: 'Joint 6: Gripper', exact: true }).click();
  expect(writes(state, '/setup/assembled/observe')).toHaveLength(0);
  expect(writes(state, '/setup/assembled/wiggle')).toHaveLength(0);
  await page.getByRole('checkbox', { name: /Arm supported; every joint clear of its stops/ }).check();
  await pulse.click();
  expect(writes(state, '/setup/assembled/wiggle')[0].body).toEqual({
    motor_id: 11,
    supported: true,
    confirm: 'WIGGLE MOTOR',
  });
  const assign = page.getByRole('button', { name: 'Assign address 11 to gripper', exact: true });
  await expect(assign).toBeVisible();
  expect(writes(state, '/setup/assembled/accept')).toHaveLength(0);
  await page.screenshot({ path: testInfo.outputPath('wiggle-identification.png'), fullPage: true });
  await assign.click();
  expect(writes(state, '/setup/assembled/accept')[0].body).toEqual({
    joint: 'gripper',
    motor_id: 11,
    method: 'wiggle',
    confirm: 'CONFIRM OBSERVED JOINT',
  });
  await expect(page.getByLabel('Motor address to identify')).toHaveValue('12');
  await expect(pulse).toBeDisabled();
  expect(writes(state, '/control/start')).toHaveLength(0);
  expect(state.errors).toEqual([]);
});

test('motor identification distinguishes preparation, listening and a stopped session', async ({ page }) => {
  const state = await fixture(page);
  state.status.assembled = { ...state.status.assembled, port, phase: 'stopped', ids: [2], progress: 1 };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await openTab(page, 'Motor IDs');
  const status = page.getByRole('status', { name: 'Motor identification status', exact: true });
  await expect(status).toContainText('Movement detection off');
  await expect(status).toContainText('1/6 addresses found');
  await page.getByRole('button', { name: 'Joint 6: Gripper', exact: true }).click();
  expect(writes(state, '/setup/assembled/observe')).toHaveLength(0);
  await page.getByRole('checkbox', { name: /Six STS3215 motors; arm supported/ }).check();
  await page.getByRole('button', { name: 'Start assembled setup', exact: true }).click();
  await expect(status).toContainText('Ready to identify joints');
  await expect(page.getByText('Experimental assembled setup started.', { exact: true })).toHaveCount(0);
  state.status.assembled = { ...state.status.assembled, phase: 'splitting', ids: [2], progress: 1 };
  await expect(status).toContainText('Preparing motor addresses');
  await expect(status).toContainText('Round 1/12 · 1/6 addresses found. No movement is commanded.');
  await page.getByRole('button', { name: 'Joint 6: Gripper', exact: true }).click();
  expect(writes(state, '/setup/assembled/observe')).toHaveLength(0);
  state.status.assembled = { ...state.status.assembled, phase: 'ready', ids: [11, 12, 13, 14, 15, 16] };
  await expect(status).toContainText('Ready to identify joints');
  await page.getByRole('button', { name: 'Start movement detection', exact: true }).click();
  await expect(status).toContainText('Listening for hand movement');
  expect(writes(state, '/setup/assembled/observe')).toHaveLength(1);
  await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
  await expect(status).toContainText('Movement detection off');
  await expect(page.getByRole('button', { name: 'Start movement detection', exact: true })).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test('hiding Robot Lab stops setup and visibly explains the cancellation', async ({ page }) => {
  const state = await fixture(page);
  await openTab(page, 'Motor IDs');
  await page.getByRole('checkbox', { name: /Six STS3215 motors; arm supported/ }).check();
  await page.getByRole('button', { name: 'Start assembled setup', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Start movement detection', exact: true })).toBeEnabled();
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'visible' });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await expect(page.locator('.robot-lab').getByRole('alert')).toContainText('Robot Lab was hidden');
  await expect(page.getByRole('status', { name: 'Motor identification status', exact: true })).toContainText(
    'Movement detection off',
  );
  expect(writes(state, '/setup/assembled/observe')).toHaveLength(0);
  expect(writes(state, '/setup/assembled/wiggle')).toHaveLength(0);
});

test('background polling keeps device refresh quiet and idle hardware has no active Stop control', async ({ page }) => {
  const state = await fixture(page, true);
  const check = page.getByRole('button', { name: 'Restart devices', exact: true });
  const stop = page.getByRole('button', { name: 'Stop arm and disable torque', exact: true });
  await expect(stop).toHaveCount(0);
  let unblock!: () => void,
    reads = 0;
  const gate = new Promise<void>((resolve) => {
    unblock = resolve;
  });
  await page.route('**/api/v1/robot-lab/status', async (route) => {
    reads++;
    await gate;
    await route.fulfill({ json: state.status });
  });
  await expect.poll(() => reads, { timeout: 10_000 }).toBeGreaterThan(0);
  await expect(check).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Restarting…', exact: true })).toHaveCount(0);
  await check.click();
  await expect(page.getByRole('button', { name: 'Restarting…', exact: true })).toBeDisabled();
  unblock();
  await expect(check).toBeEnabled();
  await startManual(page);
  await expect(stop).toBeVisible();
  await stop.click();
  await expect(stop).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

async function savedMapping(page: Page) {
  const state = await fixture(page);
  state.status.assembled = {
    ...state.status.assembled,
    port,
    phase: 'complete',
    ids: [1, 2, 3, 4, 5, 6],
    mapping: Object.fromEntries(joints.map((name, index) => [name, index + 1])),
    calibration_required: true,
  };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await openTab(page, 'Motor IDs');
  await expect(page.getByRole('heading', { name: 'Saved IDs', exact: true })).toBeVisible();
  return state;
}

test('saved mapping wiggles each selected ID only on click and requires observed confirmation', async ({
  page,
}, testInfo) => {
  const state = await savedMapping(page);
  const panel = page.getByRole('region', { name: 'Saved motor mapping', exact: true });
  await expect(panel.getByRole('button', { name: 'Wiggle gripper · ID 6', exact: true })).toBeDisabled();
  await panel.getByRole('checkbox', { name: /Arm supported; joints clear/ }).check();
  const labels = ['Shoulder pan', 'Shoulder lift', 'Elbow', 'Wrist flex', 'Wrist roll', 'Gripper'];
  for (let index = 0; index < 6; index++) {
    await panel.getByRole('button', { name: `Joint ${index + 1}: ${labels[index]}`, exact: true }).click();
    expect(writes(state, '/mapping/wiggle')).toHaveLength(index);
    const wiggle = panel.getByRole('button', {
      name: `Wiggle ${labels[index].toLowerCase()} · ID ${index + 1}`,
      exact: true,
    });
    await wiggle.click();
    expect(writes(state, '/mapping/wiggle')[index].body).toEqual({
      port,
      joint: joints[index],
      supported: true,
      confirm: 'WIGGLE SAVED MOTOR',
    });
    await expect(panel.getByRole('button', { name: 'Correct joint', exact: true })).toBeVisible();
    await expect(panel.getByText(`${index}/6 motion checks`, { exact: true })).toBeVisible();
    await panel.getByRole('button', { name: 'Correct joint', exact: true }).click();
    await expect(panel.getByText(`${index + 1}/6 motion checks`, { exact: true })).toBeVisible();
  }
  expect(writes(state, '/setup/assembled/start')).toEqual([]);
  expect(writes(state, '/setup/assembled/finish')).toEqual([]);
  expect(writes(state, '/calibration/start')).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('saved-mapping-checks.png'), fullPage: true });
  expect(state.errors).toEqual([]);
});

test('mapping mismatch and cancellation never claim a successful check', async ({ page }) => {
  const state = await savedMapping(page);
  await page.getByRole('checkbox', { name: /Arm supported; joints clear/ }).check();
  const wiggle = page.getByRole('button', { name: 'Wiggle gripper · ID 6', exact: true });
  await wiggle.click();
  await page.getByRole('button', { name: 'Wrong joint', exact: true }).click();
  await expect(page.getByRole('cell', { name: 'Mismatch', exact: true })).toBeVisible();
  await expect(page.getByText('0/6 motion checks', { exact: true })).toBeVisible();
  await wiggle.click();
  await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Correct joint', exact: true })).toHaveCount(0);
  await expect(wiggle).toBeDisabled();
  expect(state.status.assembled.mapping.gripper).toBe(6);
  expect(state.errors).toEqual([]);
});

test('orbiting the CAD model updates joint labels without hardware commands', async ({ page }) => {
  const state = await savedMapping(page);
  const view = page.getByRole('group', { name: '3D arm view', exact: true });
  const marker = page.getByRole('button', { name: 'Joint 6: Gripper', exact: true });
  const position = await marker.getAttribute('style');
  await view.focus();
  await page.keyboard.press('ArrowRight');
  await expect(view).toHaveAttribute('data-view-yaw', '15.0');
  expect(await marker.getAttribute('style')).not.toBe(position);
  await page.getByRole('button', { name: 'Reset view', exact: true }).click();
  const bounds = await view.boundingBox();
  if (!bounds) throw new Error('Missing CAD viewport');
  await page.mouse.move(bounds.x + 20, bounds.y + 20);
  await page.mouse.down();
  await page.mouse.move(bounds.x + 100, bounds.y + 55, { steps: 5 });
  await page.mouse.up();
  await expect(view).not.toHaveAttribute('data-view-yaw', '0.0');
  await page.getByRole('button', { name: 'Zoom in 3D view', exact: true }).click();
  await marker.click();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('USB disconnect disables remembered motor controls and reconnect requires fresh motion acknowledgement', async ({
  page,
}) => {
  const state = await savedMapping(page);
  const wiggle = page.getByRole('button', { name: 'Wiggle gripper · ID 6', exact: true });
  const acknowledge = page.getByRole('checkbox', { name: /Arm supported; joints clear/ });
  await acknowledge.check();
  await expect(wiggle).toBeEnabled();
  state.portsConnected = false;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(page.getByText('0 USB devices connected', { exact: true })).toBeVisible();
  await expect(wiggle).toBeDisabled();
  await expect(acknowledge).not.toBeChecked();
  await expect(acknowledge).toBeDisabled();
  await expect(page.getByRole('heading', { name: 'Saved IDs', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'my-so101', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'my-so101', exact: true }).locator('..')).toContainText(
    'Disconnected',
  );
  await openTab(page, 'Calibrate');
  await expect(page.getByRole('button', { name: 'Begin calibration', exact: true })).toBeDisabled();
  state.status.calibrations = [{ robot_id: 'my-so101', role: 'follower', path: 'saved.json' }];
  state.status.assembled.calibration_required = false;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  // A saved calibration is not enough to teleoperate without the robot USB.
  await expect(tab(page, 'Teleoperate')).toBeEnabled();
  await openTab(page, 'Teleoperate');
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await expect(page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true })).toBeDisabled();
  await openTab(page, 'Connect');
  await expect(page.getByRole('button', { name: 'Scan motor IDs', exact: true })).toBeDisabled();
  await openTab(page, 'Motor IDs');
  state.portsConnected = true;
  // Idle inventory polling notices USB return without refreshing or starting a session.
  await expect(page.getByText('2 USB devices connected', { exact: true })).toBeVisible({ timeout: 8000 });
  await expect(tab(page, 'Teleoperate')).toBeEnabled();
  await expect(acknowledge).toBeEnabled();
  await expect(acknowledge).not.toBeChecked();
  await expect(wiggle).toBeDisabled();
  await acknowledge.check();
  await expect(wiggle).toBeEnabled();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('moving to recorded middle blocks jogging and recording but keeps Stop available', async ({ page }) => {
  const state = await fixture(page, true);
  state.middleInProgress = true;
  await openTab(page, 'Teleoperate');
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true }).click();
  await expect(page.getByText('Moving to recorded middle · 25%')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Increase Shoulder pan', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Create a dataset', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Stop & release motors', exact: true })).toBeEnabled();
  state.status.session.centering = { active: false, progress: 1 };
  await expect(page.getByRole('button', { name: 'Increase Shoulder pan', exact: true })).toBeEnabled();
  await page.getByRole('button', { name: 'Stop & release motors', exact: true }).click();
  expect(writes(state, '/stop')).toHaveLength(1);
  expect(writes(state, '/control/jog')).toHaveLength(0);
});

test('selected motor control excludes disconnected motors and blocks dataset recording', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  await openTab(page, 'Teleoperate');
  await page.getByText('More options', { exact: true }).click();
  await page.getByRole('button', { name: 'Select connected motors', exact: true }).click();
  // Fixture probe reports only ID 1. Selection is explicit and never starts motion.
  const selection = page.getByRole('group', { name: 'Motors in this session' });
  await expect(selection.getByRole('checkbox', { name: '1 · Shoulder pan', exact: true })).toBeChecked();
  await expect(selection.getByRole('checkbox', { name: '6 · Gripper', exact: true })).not.toBeChecked();
  expect(writes(state, '/control/start')).toHaveLength(0);
  await expect(page.getByRole('button', { name: 'Enable selected motors', exact: true })).toBeDisabled();
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: 'Enable selected motors', exact: true }).click();
  expect(writes(state, '/control/start')[0].body).toMatchObject({ joints: ['shoulder_pan'], move_to_middle: false });
  await expect(page.getByRole('button', { name: 'Increase Shoulder pan', exact: true })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Increase Gripper', exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Create a dataset' })).toBeDisabled();
  await page.screenshot({ path: testInfo.outputPath('selected-motor-control.png'), fullPage: true });
  await openTab(page, 'Record');
  await expect(page.getByText('Dataset recording requires all six joints.')).toBeVisible();
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
});

for (const recording of [false, true]) {
  test(`joint buttons keep the page stable during ${recording ? 'recording' : 'teleoperation'}`, async ({
    page,
  }, testInfo) => {
    const state = await fixture(page, true);
    await startManual(page);
    if (recording) {
      await openTab(page, 'Record');
      await page.getByLabel('Dataset name', { exact: true }).fill('stable-controls');
      await page.getByLabel('Task instruction', { exact: true }).fill('Move the elbow.');
      await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
      await expect(page.getByRole('button', { name: 'Start episode', exact: true })).toBeEnabled();
    }
    await expect.poll(() => state.robotDatasetReads).toBeGreaterThan(recording ? 2 : 1);
    const reads = state.robotDatasetReads;
    const banner = page.locator('.robot-lab-event[role="status"]');
    const initialBanner = await banner.innerText();
    const plus = page.getByRole('button', {
      name: recording ? 'Record increase Elbow' : 'Increase Elbow',
      exact: true,
    });
    const minus = page.getByRole('button', {
      name: recording ? 'Record decrease Elbow' : 'Decrease Elbow',
      exact: true,
    });
    await plus.scrollIntoViewIfNeeded();
    const before = await plus.boundingBox();
    const scrollBefore = await page.evaluate(() => window.scrollY);
    let navigations = 0;
    page.on('framenavigated', (frame) => {
      if (frame === page.mainFrame()) navigations++;
    });
    state.jogDelay = 250;
    await plus.click();
    await expect.poll(() => writes(state, '/control/jog').length).toBe(1);
    await expect(banner).toHaveText(initialBanner);
    await expect(tab(page, recording ? 'Record' : 'Teleoperate')).toBeEnabled();
    await expect(page.getByRole('button', { name: 'Stop arm and disable torque' })).toBeEnabled();
    await expect.poll(async () => (await plus.boundingBox())?.y).toBeCloseTo(before!.y, 0);
    expect(await page.evaluate(() => window.scrollY)).toBe(scrollBefore);
    await expect(plus).toBeEnabled();
    await minus.click();
    await expect.poll(() => writes(state, '/control/jog').length).toBe(2);
    await expect(minus).toBeEnabled();
    await expect(banner).toHaveText(initialBanner);
    expect(state.robotDatasetReads).toBe(reads);
    expect(navigations).toBe(0);
    expect(state.errors).toEqual([]);
    await page.screenshot({ path: testInfo.outputPath('stable-joint-controls.png'), fullPage: true });
  });
}

test('Stop remains available during a joint request and a late reply cannot restore control', async ({ page }) => {
  const state = await fixture(page, true);
  await startManual(page);
  state.jogDelay = 500;
  state.jogStaleResponse = true;
  await page.getByRole('button', { name: 'Increase Elbow', exact: true }).click();
  await expect.poll(() => writes(state, '/control/jog').length).toBe(1);
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  await expect(page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Increase Elbow', exact: true })).toHaveCount(0);
  await expect.poll(() => state.status.session.mode).toBe('idle');
  // Wait for the deliberately stale manual-mode response to arrive.
  await page.waitForTimeout(650);
  await expect(page.getByRole('button', { name: 'Increase Elbow', exact: true })).toHaveCount(0);
  expect(writes(state, '/stop')).toHaveLength(1);
  expect(state.errors).toEqual([]);
});

test('calibration survives page reload, hidden tab and a temporary web disconnection', async ({ page }, testInfo) => {
  const state = await fixture(page);
  await openTab(page, 'Calibrate');
  await page.getByRole('button', { name: 'Begin calibration', exact: true }).click();
  await page.getByRole('button', { name: 'Record middle position', exact: true }).click();
  state.status.calibration.mins = values(777);
  await page.reload();
  const save = page.getByRole('button', { name: 'Save calibration', exact: true });
  await expect(save).toBeEnabled();
  await expect(page.getByRole('region', { name: 'Calibrate', exact: true })).toContainText('777');
  expect(writes(state, '/calibration/start')).toHaveLength(1);
  expect(writes(state, '/calibration/center')).toHaveLength(1);
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  expect(writes(state, '/stop')).toHaveLength(0);
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'visible' });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  state.statusFailures = true;
  await expect(
    page.getByText('Reconnecting… Calibration continues on the robot computer. Captured values are retained.', {
      exact: true,
    }),
  ).toBeVisible();
  await expect(save).toBeVisible();
  await expect(save).toBeDisabled();
  state.statusFailures = false;
  await expect(save).toBeEnabled();
  await page.getByRole('link', { name: 'Guide', exact: true }).filter({ visible: true }).first().click();
  await expect(page).toHaveURL(/\/guide\/(?:#robot-lab)?$/);
  await page.goBack();
  await expect(page).toHaveURL(/\/robot-lab\/?$/);
  await expect(save).toBeEnabled();
  expect(writes(state, '/stop')).toHaveLength(0);
  expect(writes(state, '/control/heartbeat')).toHaveLength(0);
  await page.screenshot({ path: testInfo.outputPath('calibration-reconnected.png'), fullPage: true });
});

test('calibration recovery is informational and resumes without repeating middle capture', async ({
  page,
}, testInfo) => {
  const state = await fixture(page);
  state.status.calibration = {
    ...state.status.calibration,
    phase: 'interrupted',
    interrupted_stage: 'ranges',
    recoverable: true,
    error: 'Calibration checkpoint recovered on the robot computer',
    port,
    robot_id: 'my-so101',
    role: 'follower',
    mins: values(777),
    maxes: values(3000),
    offsets: values(10),
  };
  await openTab(page, 'Calibrate');
  await expect(page.getByText('Calibration paused', { exact: true })).toBeVisible();
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toHaveCount(0);
  await expect(page.locator('.notice-info').filter({ hasText: 'Calibration paused' })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('calibration-recovery.png'), fullPage: true });
  await page.getByRole('button', { name: 'Resume captured calibration', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Save calibration', exact: true })).toBeEnabled();
  expect(writes(state, '/calibration/start')[0].body).toEqual({ resume: true, confirm: 'START CALIBRATION' });
  expect(writes(state, '/calibration/center')).toHaveLength(0);
  await expect(page.getByRole('region', { name: 'Calibrate', exact: true })).toContainText('777');
});

for (const action of ['start', 'resume'] as const) {
  test(`a lost calibration ${action} reply after polling does not leave a false error`, async ({ page }) => {
    const state = await fixture(page);
    state.dropCalibrationStartReply = true;
    if (action === 'resume') {
      state.status.calibration = {
        ...state.status.calibration,
        phase: 'interrupted',
        interrupted_stage: 'ranges',
        recoverable: true,
        port,
        robot_id: 'my-so101',
        role: 'follower',
        mins: values(777),
        maxes: values(3000),
        offsets: values(10),
      };
    }
    await openTab(page, 'Calibrate');
    await page
      .getByRole('button', {
        name: action === 'start' ? 'Begin calibration' : 'Resume captured calibration',
        exact: true,
      })
      .click();
    // Polling can observe the completed operation before its POST reply is lost.
    const next = page.getByRole('button', {
      name: action === 'start' ? 'Record middle position' : 'Save calibration',
      exact: true,
    });
    await expect(next).toBeVisible({ timeout: 10_000 });
    const working = page.getByText('Working… Keep this page open.', { exact: true });
    await expect(working).toBeVisible();
    expect(state.releaseCalibrationStartReply).not.toBeNull();
    state.releaseCalibrationStartReply!();
    await expect(working).toHaveCount(0);
    await expect(next).toBeEnabled();
    await expect(page.getByRole('alert', { name: 'Calibration error' })).toHaveCount(0);
    expect(writes(state, '/calibration/start')).toHaveLength(1);
    expect(writes(state, '/stop')).toHaveLength(0);
    expect(state.errors).toEqual([]);
  });
}

test('an unconfirmed calibration start remains an error and never retries motor writes', async ({ page }) => {
  const state = await fixture(page);
  state.calibrationStartTransportFailure = true;
  await openTab(page, 'Calibrate');
  const begin = page.getByRole('button', { name: 'Begin calibration', exact: true });
  await begin.click();
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toBeVisible();
  await expect(begin).toBeEnabled();
  await expect(page.getByText('Checking calibration progress on the robot computer…', { exact: true })).toHaveCount(0);
  expect(writes(state, '/calibration/start')).toHaveLength(1);
  expect(writes(state, '/stop')).toHaveLength(0);
});

test('calibration from a different arm cannot confirm a lost start reply', async ({ page }) => {
  const state = await fixture(page);
  state.dropCalibrationStartReply = true;
  await openTab(page, 'Calibrate');
  await page.getByRole('button', { name: 'Begin calibration', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Record middle position', exact: true })).toBeVisible({
    timeout: 10_000,
  });
  state.status.session.robot_id = 'different-arm';
  state.releaseCalibrationStartReply!();
  await expect(page.getByText('Working… Keep this page open.', { exact: true })).toHaveCount(0);
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toBeVisible();
  expect(writes(state, '/calibration/start')).toHaveLength(1);
  expect(writes(state, '/stop')).toHaveLength(0);
});

test('one failed heartbeat is retried and does not abandon powered-session ownership', async ({ page }) => {
  const state = await fixture(page, true);
  await startManual(page);
  const before = writes(state, '/control/heartbeat').length;
  state.heartbeatFailures = 1;
  await expect.poll(() => state.heartbeatFailures).toBe(0);
  await expect.poll(() => writes(state, '/control/heartbeat').length).toBeGreaterThan(before + 1);
  await expect(page.getByRole('button', { name: 'Increase Elbow', exact: true })).toBeEnabled();
  expect(writes(state, '/stop')).toHaveLength(0);
  await expect(page.locator('.robot-lab').getByText(/Connection lost:/)).toHaveCount(0);
});

test('lost calibration replies reconcile the completed stage without replaying motor writes', async ({ page }) => {
  const state = await fixture(page);
  await openTab(page, 'Calibrate');
  await page.getByRole('button', { name: 'Begin calibration', exact: true }).click();
  state.dropCalibrationReply = true;
  await page.getByRole('button', { name: 'Record middle position', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Save calibration', exact: true })).toBeEnabled();
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Save calibration', exact: true }).click();
  await expect(page.getByLabel('Selected arm calibration')).toContainText('my-so101 · follower');
  await expect(page.getByRole('alert', { name: 'Calibration error' })).toHaveCount(0);
  expect(writes(state, '/calibration/center')).toHaveLength(1);
  expect(writes(state, '/calibration/finish')).toHaveLength(1);
  expect(writes(state, '/stop')).toHaveLength(0);
});

for (const recording of [false, true]) {
  test(`joint sliders commit a bounded target on release during ${recording ? 'recording' : 'teleoperation'}`, async ({
    page,
  }, testInfo) => {
    const state = await fixture(page, true);
    await startManual(page);
    if (recording) {
      await openTab(page, 'Record');
      await page.getByLabel('Dataset name', { exact: true }).fill('slider-controls');
      await page.getByLabel('Task instruction', { exact: true }).fill('Move the arm.');
      await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
      await page.getByRole('button', { name: 'Start episode', exact: true }).click();
    }
    const slider = page.getByRole('slider', { name: 'Elbow target slider', exact: true });
    await expect(slider).toBeEnabled();
    await expect(page.getByRole('slider', { name: /target slider/ })).toHaveCount(6);
    expect(await slider.getAttribute('min')).toBe('-100');
    expect(await page.getByRole('slider', { name: 'Gripper target slider' }).getAttribute('max')).toBe('99.7');
    await slider.scrollIntoViewIfNeeded();
    const box = (await slider.boundingBox())!;
    const reads = state.robotDatasetReads;
    const before = await page.evaluate(() => window.scrollY);
    let navigations = 0;
    page.on('framenavigated', (frame) => {
      if (frame === page.mainFrame()) navigations++;
    });
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.7, box.y + box.height / 2, { steps: 5 });
    expect(writes(state, '/control/jog')).toHaveLength(0);
    await page.mouse.up();
    await expect.poll(() => writes(state, '/control/jog').length).toBe(1);
    const command = writes(state, '/control/jog')[0].body;
    expect(command.joint).toBe('elbow_flex');
    expect(command.target).toBeGreaterThan(0);
    expect(command.target).toBeLessThanOrEqual(100);
    expect(command.delta).toBeUndefined();
    await expect(slider).toBeEnabled();
    await expect(slider).toHaveValue(String(command.target));
    await expect(page.getByLabel('Elbow position', { exact: true })).toHaveText('0.0°');
    await expect(page.getByLabel('Elbow target', { exact: true })).toHaveText(`→ ${command.target.toFixed(1)}°`);
    expect(await page.evaluate(() => window.scrollY)).toBe(before);
    expect(state.robotDatasetReads).toBe(reads);
    expect(navigations).toBe(0);
    await slider.focus();
    await page.keyboard.press('ArrowLeft');
    await expect.poll(() => writes(state, '/control/jog').length).toBe(2);
    expect(writes(state, '/control/jog')[1].body.target).toBeCloseTo(command.target - 0.1, 1);
    expect(state.errors).toEqual([]);
    await page.screenshot({ path: testInfo.outputPath('joint-sliders.png'), fullPage: true });
    await page.locator('.robot-lab-joints').screenshot({ path: testInfo.outputPath('joint-sliders-controls.png') });
  });
}

test('joint sliders respect centering and excluded joints and reject stale replies after Stop', async ({ page }) => {
  const state = await fixture(page, true);
  state.middleInProgress = true;
  await openTab(page, 'Teleoperate');
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true }).click();
  await expect(page.getByRole('slider', { name: 'Elbow target slider' })).toBeDisabled();
  state.status.session.centering.active = false;
  await expect(page.getByRole('slider', { name: 'Elbow target slider' })).toBeEnabled();
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  await page.getByText('More options', { exact: true }).click();
  for (const name of ['Shoulder pan', 'Shoulder lift', 'Wrist flex', 'Wrist roll', 'Gripper']) {
    await page.getByRole('checkbox', { name: new RegExp(name) }).uncheck();
  }
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: 'Enable selected motors' }).click();
  const slider = page.getByRole('slider', { name: 'Elbow target slider', exact: true });
  await expect(slider).toBeEnabled();
  await expect(page.getByRole('slider', { name: /target slider/ })).toHaveCount(1);
  state.jogDelay = 500;
  state.jogStaleResponse = true;
  await slider.focus();
  await page.keyboard.press('ArrowRight');
  await expect.poll(() => writes(state, '/control/jog').length).toBe(1);
  await expect(page.getByRole('button', { name: 'Stop arm and disable torque' })).toBeEnabled();
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  await page.waitForTimeout(650);
  await expect(page.getByRole('slider', { name: /target slider/ })).toHaveCount(0);
  expect(state.status.session.mode).toBe('idle');
  expect(state.errors).toEqual([]);
});

test('middle tolerance defaults to two and five is explicit, fixed during motion and remembered', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  state.middleInProgress = true;
  await openTab(page, 'Teleoperate');
  await page.getByText('More options', { exact: true }).click();
  const tolerance = chosen(page, 'Middle tolerance');
  await expect(tolerance).toHaveAttribute('data-value', '2');
  await choice(page, 'Middle tolerance', 5).click();
  expect(writes(state, '/control/start')).toHaveLength(0);
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true }).click();
  expect(writes(state, '/control/start')[0].body).toMatchObject({ move_to_middle: true, middle_tolerance: 5 });
  // The tolerance belongs to starting a session; it is not offered while the arm moves.
  await expect(choices(page, 'Middle tolerance')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Increase Shoulder lift', exact: true })).toBeDisabled();
  state.status.session.centering.active = false;
  await expect(page.getByRole('button', { name: 'Increase Shoulder lift', exact: true })).toBeEnabled();
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  await page.reload();
  await openTab(page, 'Teleoperate');
  await page.getByText('More options', { exact: true }).click();
  await expect(tolerance).toHaveAttribute('data-value', '5');
  await expect(tolerance).toBeEnabled();
  expect(writes(state, '/control/start')).toHaveLength(1);
  expect(state.errors).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('middle-tolerance.png'), fullPage: true });
});

test('readiness separates USB, motor responses, mapping and selected calibration without automatic motor work', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  const readiness = page.getByRole('region', { name: 'Arm readiness', exact: true });
  await expect(readiness).toContainText('Not scanned');
  await expect(readiness).toContainText('Not identified');
  await expect(readiness).toContainText('Saved · not checked');
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  expect(state.writes).toEqual([]);
  await readiness.getByRole('button', { name: 'Scan arm', exact: true }).click();
  await expect(readiness).toContainText('1/6 expected IDs');
  const results = page.getByRole('region', { name: 'Motor scan results' });
  await expect(results.getByRole('row')).toHaveCount(7);
  await expect(results.getByText('No reply at this ID', { exact: true })).toHaveCount(5);
  expect(writes(state, '/probe')[0].body).toEqual({ port, robot_id: 'my-so101', role: 'follower' });
  expect(writes(state, '/mapping/wiggle')).toEqual([]);
  await openTab(page, 'Motor IDs');
  await expect(page.getByRole('button', { name: 'Start assembled setup', exact: true })).toBeDisabled();
  await openTab(page, 'Calibrate');
  await expect(page.getByLabel('Selected arm calibration')).toContainText('Saved · not checked');
  await page.getByLabel('Device name', { exact: true }).fill('different-arm');
  await page.getByRole('button', { name: 'Save name', exact: true }).click();
  await expect(page.getByLabel('Selected arm calibration')).toContainText('Saved · not checked');
  expect(writes(state, '/calibration/start')).toEqual([]);
  expect(writes(state, '/control/start')).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('readiness-selected-arm.png'), fullPage: true });
});

test('saved physical confirmations survive reload and guide the next unchecked joint without wiggling it', async ({
  page,
}) => {
  const state = await savedMapping(page);
  await page.getByRole('checkbox', { name: /Arm supported; joints clear/ }).check();
  await page.getByRole('button', { name: 'Wiggle gripper · ID 6', exact: true }).click();
  await page.getByRole('button', { name: 'Correct joint', exact: true }).click();
  await expect(page.getByText('1/6 motion checks', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Wiggle wrist roll · ID 5', exact: true })).toBeVisible();
  expect(writes(state, '/mapping/wiggle')).toHaveLength(1);
  expect(writes(state, '/mapping/confirm')[0].body).toMatchObject({
    port,
    joint: 'gripper',
    correct: true,
    confirm: 'CONFIRM PHYSICAL JOINT',
  });
  await page.reload();
  await openTab(page, 'Motor IDs');
  await expect(page.getByText('1/6 motion checks', { exact: true })).toBeVisible();
  await expect(page.getByRole('checkbox', { name: /Arm supported; joints clear/ })).not.toBeChecked();
  expect(writes(state, '/mapping/wiggle')).toHaveLength(1);
});

test('readiness never turns an invalid or stale profile green and shows hardware mismatch', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  const readiness = page.getByRole('region', { name: 'Arm readiness' });
  state.status.calibrations[0] = { ...state.status.calibrations[0], valid: false, error: 'Missing joint ranges' };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(readiness).toContainText('Invalid profile');
  await openTab(page, 'Teleoperate');
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await expect(page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true })).toBeDisabled();
  state.status.calibrations[0] = { ...state.status.calibrations[0], valid: true, setup_port: port, setup_fresh: false };
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await openTab(page, 'Calibrate');
  await expect(readiness).toContainText('Review needed');
  state.status.calibrations[0].setup_fresh = true;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await page.route('**/api/v1/robot-lab/probe', (route) =>
    route.fulfill({
      json: {
        port,
        baudrate: 1000000,
        ready: true,
        expected_ids: [1, 2, 3, 4, 5, 6],
        motors: joints.map((_, i) => ({ id: i + 1, model: 777, stable: true, responses: 3 })),
        profile: { robot_id: 'my-so101', role: 'follower', state: 'mismatch', joints: { shoulder_lift: false } },
      },
    }),
  );
  await readiness.getByRole('button', { name: 'Scan arm', exact: true }).click();
  await expect(readiness).toContainText('Settings differ');
  await page.screenshot({ path: testInfo.outputPath('readiness-mismatch.png'), fullPage: true });
  state.status.calibrations = [];
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(readiness).toContainText('Not saved');
  await openTab(page, 'Teleoperate');
  await expect(page.getByRole('button', { name: 'Enable & move to recorded middle', exact: true })).toBeDisabled();
  expect(writes(state, '/control/start')).toEqual([]);
});

test('calibration ranges indicate which joints still need movement before saving', async ({ page }) => {
  const state = await fixture(page);
  await openTab(page, 'Calibrate');
  await page.getByRole('button', { name: 'Begin calibration', exact: true }).click();
  await page.getByRole('button', { name: 'Record middle position', exact: true }).click();
  state.status.calibration.mins = values(2047);
  state.status.calibration.maxes = values(2047);
  await expect(page.getByText('0/5 ranges detected · wrist roll automatic', { exact: true })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'Move joint', exact: true })).toHaveCount(5);
  await expect(page.getByRole('button', { name: 'Save calibration', exact: true })).toBeDisabled();
  state.status.calibration.mins = values(700);
  state.status.calibration.maxes = values(3300);
  await expect(page.getByText('5/5 ranges detected · wrist roll automatic', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Save calibration', exact: true })).toBeEnabled();
  expect(writes(state, '/calibration/finish')).toEqual([]);
});

test('large joint steps offer five and ten and update only the requested destination without refreshing', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  await startManual(page);
  const selector = choices(page, 'Joint step size');
  await expect(selector.getByRole('radio')).toHaveText(['0.5°', '1°', '2°', '5°', '10°']);
  await choice(page, 'Joint step size', 5).click();
  await page.getByRole('button', { name: 'Increase Elbow', exact: true }).click();
  await expect(page.getByLabel('Elbow target', { exact: true })).toHaveText('→ 5.0°');
  await expect(page.getByLabel('Elbow position', { exact: true })).toHaveText('0.0°');
  await choice(page, 'Joint step size', 10).click();
  await page.getByRole('button', { name: 'Increase Elbow', exact: true }).click();
  await expect(page.getByLabel('Elbow target', { exact: true })).toHaveText('→ 15.0°');
  await page.getByRole('button', { name: 'Decrease Elbow', exact: true }).click();
  await expect(page.getByLabel('Elbow target', { exact: true })).toHaveText('→ 5.0°');
  await page.getByRole('button', { name: 'Increase Gripper', exact: true }).click();
  await expect(page.getByLabel('Gripper target', { exact: true })).toHaveText('→ 10.0%');
  expect(writes(state, '/control/jog').map((write) => write.body)).toEqual([
    { joint: 'elbow_flex', delta: 5 },
    { joint: 'elbow_flex', delta: 10 },
    { joint: 'elbow_flex', delta: -10 },
    { joint: 'gripper', delta: 10 },
  ]);
  await expect(chosen(page, 'Joint step size')).toHaveAttribute('data-value', '10');
  await page.screenshot({ path: testInfo.outputPath('large-joint-steps.png'), fullPage: true });
  await page.getByRole('button', { name: 'Stop & release motors', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Increase Elbow', exact: true })).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test('large joint steps are hidden when the connected companion does not support them', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.capabilities.large_joint_steps = false;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await startManual(page);
  await expect(choices(page, 'Joint step size').getByRole('radio')).toHaveText(['0.5°', '1°', '2°']);
  expect(writes(state, '/control/jog')).toEqual([]);
});

test('Linux companion discovers USB and camera without motor commands', async ({ page }) => {
  const state = await fixture(page, false, 'Linux');
  await expect(page.getByText('2 USB devices connected', { exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'my-so101', exact: true }).locator('..')).toContainText(
    '/dev/ttyACM0',
  );
  await openTab(page, 'Record');
  await expect(page.getByRole('heading', { name: 'Datasets on the robot computer', exact: true })).toBeVisible();
  state.cameraFailure = true;
  await page.getByRole('button', { name: 'Start preview', exact: true }).click();
  const camera = page.getByRole('region', { name: 'Camera preview', exact: true });
  await expect(camera.getByText('This camera won’t open.', { exact: true })).toBeVisible();
  await expect(camera).toContainText('check camera permission on the robot computer');
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('LeRobot control identifies direct goals and sends the full slider target', async ({ page }) => {
  const state = await fixture(page, true);
  await startManual(page);
  // Nothing is said about the control profile while it is the current one.
  await expect(page.getByText('Earlier control profile', { exact: true })).toHaveCount(0);
  const slider = page.getByRole('slider', { name: 'Shoulder pan target slider' });
  await slider.press('End');
  await expect.poll(() => writes(state, '/control/jog').length).toBeGreaterThan(0);
  expect(writes(state, '/control/jog').at(-1)?.body.target).toBeGreaterThan(99);
});

test('rest position is saved explicitly and returns while holding motors', async ({ page }) => {
  const state = await fixture(page, true);
  await startManual(page);
  const rest = page.getByRole('region', { name: 'Rest position', exact: true });
  await expect(rest.getByRole('button', { name: 'Return to rest', exact: true })).toBeDisabled();
  await rest.getByRole('button', { name: 'Save current position as rest' }).click();
  expect(writes(state, '/control/rest/save')[0].body).toEqual({ confirm: 'SAVE REST POSITION' });
  await rest.getByRole('button', { name: 'Return to rest', exact: true }).click();
  expect(writes(state, '/control/rest/return')[0].body).toEqual({ confirm: 'RETURN TO REST' });
  expect(writes(state, '/stop')).toHaveLength(0);
  await expect(page.getByText('Returning to rest · 40%', { exact: true })).toBeVisible();
  await expect(rest.getByRole('button', { name: 'Return to rest', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Stop & release motors', exact: true })).toBeEnabled();
  state.status.session.rest_position.phase = 'holding';
  await expect(page.getByText('Rest position reached. Motors are holding.', { exact: true })).toBeVisible();
  expect(state.status.session.torque_enabled).toBe(true);
  await page.getByRole('button', { name: 'Stop & release motors', exact: true }).click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  expect(state.status.session.torque_enabled).toBe(false);
});

test('saved robot stop remains visible after reconnect and logs download without motion', async ({
  page,
}, testInfo) => {
  const state = await fixture(page);
  state.status.diagnostics = {
    enabled: true,
    directory: '/private/robot-lab/diagnostics',
    error: null,
    dropped_entries: 0,
    retention_bytes: 64 * 1024 * 1024,
    last_stop: {
      id: 'stop-1',
      time: stamp,
      event: 'session_stopped',
      reason:
        'Gripper is outside its saved range (1838 ticks; allowed 1839–3402; 1 tick below minimum). Motion stopped.',
      context: { mode: 'manual', robot_id: 'my-so101', fault: { source: 'follower' } },
      cleanup_errors: [],
    },
    events: [{ id: 'start-2', time: stamp, event: 'companion_started' }],
  };
  await page.goto('/robot-lab/');
  const logs = page.locator('.robot-lab-diagnostics');
  await logs.locator('summary').click();
  await expect(logs).toContainText('1838 ticks');
  await expect(logs).toContainText('follower arm');
  await expect(logs).toContainText('History survives reconnects and restarts.');
  await page.reload();
  await logs.locator('summary').click();
  await expect(logs).toContainText('Last stop');
  const downloadPromise = page.waitForEvent('download');
  await logs.getByRole('button', { name: 'Download robot logs' }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe('openjensen-robot-logs.json');
  expect(state.writes).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('persistent-robot-logs.png'), fullPage: true });
});

test('robot log storage failure is visible', async ({ page }) => {
  const state = await fixture(page);
  state.status.diagnostics = {
    enabled: true,
    error: 'Cannot save diagnostics: disk full',
    dropped_entries: 1,
    retention_bytes: 64 * 1024 * 1024,
    last_stop: null,
    events: [],
  };
  await page.goto('/robot-lab/');
  const logs = page.locator('.robot-lab-diagnostics');
  await logs.locator('summary').click();
  await expect(logs.getByRole('alert')).toContainText('disk full');
  expect(state.writes).toEqual([]);
});

test('hiding Robot Lab records a distinct browser stop cause on capable companions', async ({ page }) => {
  const state = await fixture(page);
  state.status.capabilities.persistent_diagnostics = true;
  await openTab(page, 'Motor IDs');
  await page.getByRole('checkbox', { name: /Six STS3215 motors; arm supported/ }).check();
  await page.getByRole('button', { name: 'Start assembled setup', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Start movement detection', exact: true })).toBeEnabled();
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  expect(writes(state, '/stop')[0].body).toEqual({ cause: 'page_hidden' });
});

test('session slots select actual devices independently of default roles and lock during control', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  state.status.calibrations = [
    { robot_id: 'my-so101', role: 'follower', valid: true, path: 'a.json' },
    { robot_id: 'my-so101', role: 'leader', valid: true, path: 'a.json' },
    { robot_id: 'my-so101-leader', role: 'follower', valid: true, path: 'b.json' },
    { robot_id: 'my-so101-leader', role: 'leader', valid: true, path: 'b.json' },
  ];
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await openTab(page, 'Teleoperate');
  await page.getByRole('button', { name: /Leader → follower/ }).click();
  await choice(page, 'Follower device', 'arm-b').click();
  await choice(page, 'Leader device', 'arm-a').click();
  expect(writes(state, '/control/start')).toHaveLength(0);
  await expect(choice(page, 'Leader device', 'arm-b')).toHaveCount(0);
  await page.getByRole('checkbox', { name: /Arm secured; workspace clear/ }).check();
  await page.getByRole('button', { name: 'Start leader teleoperation', exact: true }).click();
  expect(writes(state, '/control/start')[0].body).toMatchObject({
    port: '/dev/cu.usbmodem-leader',
    robot_id: 'my-so101-leader',
    leader_port: port,
    leader_id: 'my-so101',
  });
  await expect(chosen(page, 'Follower device')).toBeDisabled();
  await openTab(page, 'Record');
  await expect(chosen(page, 'Follower device')).toHaveAttribute('data-value', 'arm-b');
  await expect(chosen(page, 'Leader device')).toHaveAttribute('data-value', 'arm-a');
  await expect(chosen(page, 'Leader device')).toBeDisabled();
  await page.screenshot({ path: testInfo.outputPath('recording-device-selection.png'), fullPage: true });
});

test('an unbound saved profile requires an explicit USB selection before binding', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.catalog.push({
    id: 'unbound-profile',
    port: '',
    name: 'Stored arm',
    robot_id: 'stored-arm',
    role: 'follower',
    profile_role: 'follower',
    serial_number: null,
    connected: false,
    description: 'Saved profile',
  });
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await page.getByTestId('device-unbound-profile').click();
  const connection = page.getByLabel('Device USB connection', { exact: true });
  await expect(connection).toHaveValue('');
  await expect(page.getByRole('button', { name: 'Scan motor IDs', exact: true })).toBeDisabled();
  expect(state.writes).toEqual([]);
  await connection.selectOption(port);
  await page.getByRole('button', { name: 'Save device', exact: true }).click();
  expect(writes(state, '/devices/configure')[0].body).toMatchObject({
    id: 'unbound-profile',
    port,
    name: 'Stored arm',
    role: 'follower',
  });
  expect(writes(state, '/control/start')).toEqual([]);
});

test('read-only discovery finds temporary motor IDs without claiming physical joints or enabling setup', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true);
  state.probeIds = [1, 2, 3];
  state.discoveryIds = [1, 2, 3, 103, 104, 105];
  await page.getByRole('button', { name: 'Scan motor IDs', exact: true }).click();
  const results = page.getByRole('region', { name: 'Motor scan results' });
  await expect(results).toContainText('6 motor addresses responding');
  await expect(results.getByText('No reply at this ID', { exact: true })).toHaveCount(3);
  await expect(results).toContainText('Other motor IDs found: 103, 104, 105');
  await expect(results).toContainText('6 addresses replied');
  await expect(results).toContainText('6 motor addresses responding');
  await expect(page.getByRole('region', { name: 'Arm readiness', exact: true })).toContainText(
    '6 addresses responding · 3/6 expected IDs',
  );
  expect(writes(state, '/probe').map((request) => request.body)).toEqual([
    { port, robot_id: 'my-so101', role: 'follower' },
    { port, robot_id: 'my-so101', role: 'follower', discover: true },
  ]);
  await openTab(page, 'Motor IDs');
  await expect(results.getByRole('button', { name: 'Find other motor IDs', exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Start assembled setup', exact: true })).toBeDisabled();
  expect(state.writes.every((request) => request.path.endsWith('/probe'))).toBe(true);
  expect(state.errors).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('temporary-motor-addresses.png'), fullPage: true });
});

test('a current scan failure remains visible alongside the retained motor safety fault', async ({ page }) => {
  const state = await fixture(page);
  state.status.session.error =
    'Motor safety check failed: Motor 4 read Torque_Enable failed: There is no status packet!';
  state.probeError = 'Serial device is busy; close the other motor application and retry.';
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await page.getByRole('button', { name: 'Scan motor IDs', exact: true }).click();
  await expect(page.getByRole('alert', { name: 'Latest operation error' })).toContainText(state.probeError);
  await expect(page.getByRole('alert', { name: 'Previous session error' })).toContainText('Motor safety check failed');
  state.probeError = null;
  await page.getByRole('button', { name: 'Scan motor IDs', exact: true }).click();
  await expect(page.getByRole('region', { name: 'Motor scan results' })).toBeVisible();
  await expect(page.getByRole('alert', { name: 'Latest operation error' })).toHaveCount(0);
  await expect(page.getByRole('alert', { name: 'Previous session error' })).toContainText('Motor safety check failed');
  expect(writes(state, '/control/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('an older robot service cannot silently report a full motor discovery', async ({ page }) => {
  const state = await fixture(page);
  state.discoverySupported = false;
  await page.getByRole('button', { name: 'Scan motor IDs', exact: true }).click();
  const results = page.getByRole('region', { name: 'Motor scan results' });
  await results.getByRole('button', { name: 'Find other motor IDs', exact: true }).click();
  await expect(page.getByRole('alert', { name: 'Latest operation error' })).toContainText(
    'Robot control service needs an update before searching all motor IDs.',
  );
  await expect(results).toContainText('1/6 expected IDs responding');
  await expect(results).not.toContainText('Searched addresses');
  expect(writes(state, '/probe')).toHaveLength(2);
  expect(state.writes.every((request) => request.path.endsWith('/probe'))).toBe(true);
  expect(state.errors).toEqual([]);
});

test('saved devices can be removed and restored without deleting calibration', async ({ page }, testInfo) => {
  const state = await fixture(page, true, 'Linux');
  await page.evaluate(() =>
    localStorage.setItem(
      'openjensen.robot-lab.preferences',
      JSON.stringify({ port: '/dev/ttyACM0', robotId: 'my-so101', leaderId: 'my-so101-leader' }),
    ),
  );
  await page.getByRole('button', { name: 'Remove device', exact: true }).click();
  await expect(page.getByRole('region', { name: 'Remove saved device' })).toContainText(
    'Calibration files and recordings are kept',
  );
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();
  expect(writes(state, '/devices/remove')).toHaveLength(0);
  await page.getByRole('button', { name: 'Remove device', exact: true }).click();
  await page.getByRole('button', { name: 'Remove saved device', exact: true }).click();
  await expect(page.getByTestId('device-arm-a')).toContainText('/dev/ttyACM0');
  await expect(page.getByTestId('device-arm-a')).toContainText('Choose a role to set up');
  await expect(page.getByTestId('device-arm-a')).not.toContainText('my-so101');
  expect(await page.evaluate(() => JSON.parse(localStorage.getItem('openjensen.robot-lab.preferences')!))).toEqual({
    port: '',
    robotId: '',
    leaderId: 'my-so101-leader',
  });
  await page.getByText('Removed devices (1)', { exact: true }).click();
  await expect(page.getByRole('button', { name: 'Restore my-so101', exact: true })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('removed-devices.png'), fullPage: true });
  await page.getByRole('button', { name: 'Restore my-so101', exact: true }).click();
  await expect(page.getByTestId('device-arm-a')).toContainText('my-so101');
  expect(state.status.calibrations).toHaveLength(1);
  expect(state.writes.map((w) => w.path)).toEqual([
    '/api/v1/robot-lab/devices/remove',
    '/api/v1/robot-lab/devices/restore',
  ]);
  expect(state.errors).toEqual([]);
});

test('device removal failures keep the device and older services do not offer removal', async ({ page }) => {
  const state = await fixture(page, false, 'Linux');
  state.removeDeviceError = 'Finish recording before changing devices';
  await page.getByRole('button', { name: 'Remove device', exact: true }).click();
  await page.getByRole('button', { name: 'Remove saved device', exact: true }).click();
  await expect(page.getByText('Finish recording before changing devices', { exact: true })).toBeVisible();
  await expect(page.getByLabel('Device name', { exact: true })).toHaveValue('my-so101');
  expect(state.catalog).toHaveLength(2);
  state.status.capabilities.device_removal = false;
  await page.reload();
  await page.getByTestId('device-arm-a').click();
  await expect(page.getByRole('button', { name: 'Remove device', exact: true })).toHaveCount(0);
});

test('guided recording defaults to measured FPS and follows server episode cues', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  state.status.capabilities.auto_recording_fps = true;
  state.status.capabilities.guided_recording = true;
  await page.evaluate(() => {
    (window as any).__spoken = [];
    Object.defineProperty(window, 'speechSynthesis', {
      configurable: true,
      value: {
        cancel() {},
        speak(message: any) {
          (window as any).__spoken.push(message.text);
        },
      },
    });
    Object.defineProperty(window, 'SpeechSynthesisUtterance', {
      configurable: true,
      value: class {
        text: string;
        constructor(text: string) {
          this.text = text;
        }
      },
    });
  });
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('pen-demo');
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the pen.');
  await expect(chosen(page, 'Collection mode')).toHaveAttribute('data-value', 'guided');
  await expect(choices(page, 'Recording frame rate')).not.toBeVisible();
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  expect(writes(state, '/recording/start')[0].body).toEqual({
    dataset_id: 'pen-demo',
    task: 'Pick up the pen.',
    fps: null,
    camera_index: 0,
    collection: { episode_time_s: 30, reset_time_s: 10, num_episodes: 10, countdown_s: 3 },
  });
  await expect(page.getByText(/12 fps · selected automatically/)).toBeVisible();
  await page.getByRole('button', { name: 'Start collection', exact: true }).click();
  const collection = page.getByRole('region', { name: 'Guided collection' });
  await expect(collection.getByLabel('Time remaining')).toHaveText('3s');
  await expect.poll(() => page.evaluate(() => (window as any).__spoken)).toEqual(['Get ready.']);
  state.status.recording.collection = {
    ...state.status.recording.collection,
    phase: 'recording',
    remaining_s: 24,
    cue_id: 2,
    cue: 'Recording episode 1.',
  };
  state.status.recording.episode_active = true;
  state.status.recording.frames = 72;
  await expect(collection.getByRole('heading')).toHaveText('Recording demonstration');
  await expect
    .poll(() => page.evaluate(() => (window as any).__spoken))
    .toEqual(['Get ready.', 'Recording episode 1.']);
  await expect(page.getByRole('button', { name: 'Finish dataset', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Pause collection', exact: true }).click();
  await expect(collection).toContainText('These frames are preserved.');
  await expect(page.getByRole('button', { name: 'Resume collection', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Re-record episode', exact: true }).click();
  expect(writes(state, '/recording/collection/rerecord')).toHaveLength(1);
  state.status.recording.collection = {
    ...state.status.recording.collection,
    phase: 'reset',
    remaining_s: 8,
    completed: 1,
    cue_id: 5,
    cue: 'Reset the scene.',
  };
  state.status.recording.episodes = 1;
  await expect(collection.getByRole('heading')).toHaveText('Reset the scene');
  await expect(collection.getByLabel('Collection progress')).toHaveAttribute('value', '1');
  expect(writes(state, '/recording/episode/start')).toEqual([]);
  expect(writes(state, '/recording/episode/save')).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('guided-recording-reset.png'), fullPage: true });
  expect(state.errors).toEqual([]);
});

test('advanced recording allows manual frame rate and manual episodes', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.capabilities.auto_recording_fps = true;
  state.status.capabilities.guided_recording = true;
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('manual-demo');
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the pen.');
  await choice(page, 'Collection mode', 'manual').click();
  await page.getByText('Advanced recording settings', { exact: true }).click();
  await choice(page, 'Recording frame rate', 5).click();
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  expect(writes(state, '/recording/start')[0].body).toEqual({
    dataset_id: 'manual-demo',
    task: 'Pick up the pen.',
    fps: 5,
    camera_index: 0,
  });
  await expect(page.getByRole('button', { name: 'Start episode', exact: true })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Guided collection' })).toHaveCount(0);
});

test('recording measurement errors keep capture blocked and allow a clean retry', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.capabilities.auto_recording_fps = true;
  state.status.capabilities.guided_recording = true;
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('measurement-demo');
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the pen.');
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  state.status.recording.rate_status = 'measuring';
  await expect(page.getByRole('button', { name: 'Start collection', exact: true })).toBeDisabled();
  state.status.recording.rate_message = 'Testing 23 FPS with cameras, robot samples and image saving together…';
  await expect(page.getByText('Checking recording speed', { exact: false })).toBeVisible();
  await expect(page.getByText('Testing 23 FPS', { exact: false })).toBeVisible();
  state.status.recording.rate_status = 'error';
  state.status.recording.rate_message = 'No fresh camera frames received.';
  await expect(page.getByText('No fresh camera frames received.', { exact: false })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Start collection', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Close unsaved recording', exact: true })).toBeEnabled();
  expect(writes(state, '/recording/collection/start')).toEqual([]);
});

test('recording signals use a local tone when speech voices are unavailable', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.capabilities.guided_recording = true;
  await page.evaluate(() => {
    (window as any).__tones = 0;
    Object.defineProperty(window, 'speechSynthesis', {
      configurable: true,
      value: {
        getVoices: () => [],
        cancel() {},
        speak() {
          throw new Error('No voices installed');
        },
      },
    });
    Object.defineProperty(window, 'AudioContext', {
      configurable: true,
      value: class {
        state = 'running';
        currentTime = 0;
        destination = {};
        resume() {
          return Promise.resolve();
        }
        close() {
          return Promise.resolve();
        }
        createOscillator() {
          return {
            frequency: { value: 0 },
            connect() {},
            disconnect() {},
            start() {
              (window as any).__tones++;
            },
            stop() {},
            onended: null,
          };
        }
        createGain() {
          return { gain: { setValueAtTime() {}, linearRampToValueAtTime() {} }, connect() {}, disconnect() {} };
        }
      },
    });
  });
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByRole('button', { name: 'Test voice', exact: true }).click();
  expect(await page.evaluate(() => (window as any).__tones)).toBe(1);
  expect(writes(state, '/recording/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('recording file work prevents overlapping dataset creation', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.recording.saving = true;
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('saving-demo');
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the pen.');
  await expect(page.getByRole('button', { name: 'Create recording dataset', exact: true })).toBeDisabled();
  state.status.recording.saving = false;
  await expect(page.getByRole('button', { name: 'Create recording dataset', exact: true })).toBeEnabled();
  expect(writes(state, '/recording/start')).toEqual([]);
});

const openRunPolicy = (page: Page) =>
  page
    .getByRole('navigation', { name: 'Robot Lab tabs' })
    .getByRole('button', { name: 'Run policy', exact: true })
    .click();
const startRun = (page: Page) => page.getByRole('button', { name: 'Start run', exact: true });
const atTheArm = (page: Page) => page.getByRole('checkbox', { name: /I am at the arm and its path is clear/ });

test('one Start loads the policy, checks it, holds the arm and runs, then renews only policy authority', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true, 'Darwin', false);
  await openRunPolicy(page);
  await expect(chosen(page, 'Installed policy')).toContainText('Pen ACT');
  // A policy drives the follower: the arm set up as a leader is not offered here.
  await expect(chosen(page, 'Follower device')).toHaveAttribute('data-value', 'arm-a');
  await expect(choice(page, 'Follower device', 'arm-b')).toHaveCount(0);
  const next = page.getByRole('status', { name: 'Next step' });
  await expect(startRun(page)).toBeDisabled();
  await expect(next).toHaveText('Tick the box above once you are at the arm.');
  // Nothing is loaded and no motor is powered until Start is pressed.
  expect(state.writes).toEqual([]);
  await atTheArm(page).check();
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/heartbeat').length).toBeGreaterThan(0);
  expect(
    state.writes
      .map((entry) => entry.path.replace('/api/v1/robot-lab', ''))
      .filter((path) => !path.endsWith('/heartbeat')),
  ).toEqual(['/policy/load', '/policy/preflight', '/control/start', '/policy/start']);
  expect(writes(state, '/policy/preflight')[0].body).toEqual({ camera_index: 0 });
  expect(writes(state, '/control/start')[0].body).toMatchObject({ mode: 'manual', move_to_middle: false, joints });
  expect(writes(state, '/policy/start')[0].body).toEqual({
    confirm: 'RUN POLICY',
    operator_present: true,
    workspace_clear: true,
    camera_index: 0,
    duration_seconds: 30,
    expected_generation: 1,
  });
  const progress = page.getByRole('list', { name: 'Run progress' });
  await expect(progress.getByRole('listitem')).toHaveText([
    'Load the policy',
    'Check the cameras and speed · 13 FPS',
    'Hold the arm where it is',
    'Run',
  ]);
  await expect(page.getByText(/^Running · /)).toBeVisible();
  await expect(startRun(page)).toHaveCount(0);
  await page.screenshot({ path: testInfo.outputPath('run-policy.png'), fullPage: true });
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  await expect.poll(() => state.status.session.mode).toBe('idle');
  // The box stays ticked, so the next run is one press.
  await expect(startRun(page)).toBeEnabled();
  expect(state.errors).toEqual([]);
});

test('a failed camera check stops the run before any motor is powered', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.policyCheckFailure = 'The camera delivers 6 frames per second; this policy needs 13.';
  await openRunPolicy(page);
  await atTheArm(page).check();
  await startRun(page).click();
  await expect(page.getByText('The run did not start.', { exact: true })).toBeVisible();
  await expect(page.getByText('The camera delivers 6 frames per second; this policy needs 13.')).toBeVisible();
  await expect(page.getByRole('list', { name: 'Run progress' }).locator('[data-state="failed"]')).toHaveText(
    'Check the cameras and speed',
  );
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/policy/start')).toEqual([]);
  // Fix the cause and Start checks again from the top.
  state.policyCheckFailure = '';
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/start').length).toBe(1);
  expect(writes(state, '/policy/load')).toHaveLength(1);
  expect(writes(state, '/policy/preflight')).toHaveLength(2);
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  expect(state.errors).toEqual([]);
});

test('Stop while a run is starting sends no further motor command', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  let release = () => {};
  await page.route('**/api/v1/robot-lab/policy/preflight', async (route) => {
    await new Promise<void>((resolve) => {
      release = resolve;
    });
    await route.fallback();
  });
  await openRunPolicy(page);
  await atTheArm(page).check();
  await startRun(page).click();
  await expect(page.getByRole('list', { name: 'Run progress' }).locator('[data-state="active"]')).toHaveText(
    'Check the cameras and speed…',
  );
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();
  release();
  await expect(startRun(page)).toBeEnabled();
  await page.waitForTimeout(300);
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/policy/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('a policy trained on two views is checked and run with a camera for each', async ({ page }, testInfo) => {
  const state = await fixture(page, true, 'Darwin', false);
  const front = 'observation.images.front',
    side = 'observation.images.camera_4';
  state.policyViews = [front, side];
  state.cameras = [
    { index: 0, name: 'Laptop camera', width: 640, height: 480 },
    { index: 1, name: 'USB Camera', width: 640, height: 480 },
    { index: 2, name: 'USB Camera', width: 640, height: 480 },
  ];
  await page.reload();
  await openTab(page, 'Run policy');
  await expect(chosen(page, 'Installed policy')).toContainText('2 cameras');
  // Two cameras of one model are numbered so they can be told apart.
  await expect(choices(page, 'Camera for front').getByRole('radio')).toHaveText([
    'Laptop camera',
    'USB Camera 1',
    'USB Camera 2',
  ]);
  // Camera 4 does not exist here, so the second view starts on the next free camera.
  await expect(chosen(page, 'Camera for front')).toHaveAttribute('data-value', '0');
  await expect(chosen(page, 'Camera for camera_4')).toHaveAttribute('data-value', '1');
  // One camera cannot feed both views: taking the other view's camera swaps the two.
  await choice(page, 'Camera for front', 1).click();
  await expect(chosen(page, 'Camera for camera_4')).toHaveAttribute('data-value', '0');
  await choice(page, 'Camera for camera_4', 2).click();
  // The preview beside the form shows each view under the policy's own name for it.
  const preview = page.getByRole('region', { name: 'Camera preview', exact: true });
  await expect(preview).toContainText('front · USB Camera 1');
  await expect(preview).toContainText('camera_4 · USB Camera 2');
  await atTheArm(page).check();
  await page.screenshot({ path: testInfo.outputPath('run-policy-two-cameras.png'), fullPage: true });
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/start').length).toBe(1);
  expect(writes(state, '/policy/preflight').at(-1)?.body).toEqual({
    camera_index: 1,
    cameras: { [front]: 1, [side]: 2 },
  });
  expect(writes(state, '/policy/start').at(-1)?.body).toMatchObject({
    camera_index: 1,
    cameras: { [front]: 1, [side]: 2 },
  });
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  expect(state.errors).toEqual([]);
});

test('Run policy says what is still missing before Start', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.policyKind = 'smolvla';
  await page.reload();
  await openTab(page, 'Run policy');
  const next = page.getByRole('status', { name: 'Next step' });
  // A greyed-out Start is never a riddle: the page names the one thing to do next.
  await expect(next).toContainText('Type the task');
  await expect(startRun(page)).toBeDisabled();
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the duck.');
  await expect(next).toHaveText('Tick the box above once you are at the arm.');
  await atTheArm(page).check();
  await expect(next).toHaveCount(0);
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/start').length).toBe(1);
  expect(writes(state, '/policy/preflight')[0].body).toEqual({ camera_index: 0, task: 'Pick up the duck.' });
  expect(writes(state, '/policy/start')[0].body).toMatchObject({ task: 'Pick up the duck.' });
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  // The words are kept for this policy, ready for the next visit.
  await page.reload();
  await openTab(page, 'Run policy');
  await expect(page.getByLabel('Task instruction', { exact: true })).toHaveValue('Pick up the duck.');
  expect(state.errors).toEqual([]);
});

test('an unplugged saved follower profile is neither offered nor preselected over the connected arm', async ({
  page,
}) => {
  const state = await fixture(page, true, 'Darwin', false);
  // A saved profile whose arm is unplugged has an empty port, as an unchosen device does.
  state.catalog.unshift({
    id: 'profile-old-follower',
    port: '',
    name: 'so101_follower',
    robot_id: 'so101_follower',
    role: 'follower',
    profile_role: 'follower',
    serial_number: null,
    connected: false,
    description: 'Saved device',
  });
  await page.reload();
  await openTab(page, 'Run policy');
  await expect(chosen(page, 'Follower device')).toHaveAttribute('data-value', 'arm-a');
  await expect(choice(page, 'Follower device', 'profile-old-follower')).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test('an arm plugged in after the page opened is chosen without a click', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  const arms = state.catalog;
  state.catalog = arms.map((device: any) => ({ ...device, connected: false }));
  state.portsConnected = false;
  await page.reload();
  await openTab(page, 'Run policy');
  await expect(page.getByText(/No arm is plugged in/)).toBeVisible();
  await expect(page.getByRole('status', { name: 'Next step' })).toHaveText('Plug in the arm.');
  state.catalog = arms;
  state.portsConnected = true;
  await page.getByRole('button', { name: 'Restart devices', exact: true }).click();
  await expect(chosen(page, 'Follower device')).toHaveAttribute('data-value', 'arm-a');
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('a policy that plans slowly runs straight away while the arm holds between plans', async ({ page }, testInfo) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.policyPlanningMs = 1680;
  await openTab(page, 'Run policy');
  await expect(page.getByText('The arm moves at the speed the policy was trained at.', { exact: false })).toBeVisible();
  await atTheArm(page).check();
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/start').length).toBe(1);
  expect(writes(state, '/policy/preflight').at(-1)?.body).toEqual({ camera_index: 0 });
  expect(writes(state, '/policy/start').at(-1)?.body).not.toHaveProperty('allow_planning_pause');
  await expect(page.getByRole('button', { name: 'Allow planning pauses and start', exact: true })).toHaveCount(0);
  await page.screenshot({ path: testInfo.outputPath('run-policy-slow-planner.png'), fullPage: true });
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  expect(state.errors).toEqual([]);
});

test('the operator chooses how often a policy looks at the cameras again, and the choice is kept', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  await openTab(page, 'Run policy');
  const looks = choices(page, 'How often the policy looks again');
  // A 13 FPS policy with a 100-step plan: half a second, one, two, and its whole plan.
  await expect(looks.getByRole('radio')).toHaveText(['0.5 s', '1 s', '2 s', '7.7 s · as trained']);
  await expect(chosen(page, 'How often the policy looks again')).toHaveText('7.7 s · as trained');
  await atTheArm(page).check();
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/start').length).toBe(1);
  // Running as trained sends nothing new, so an older robot service accepts the run.
  expect(writes(state, '/policy/start').at(-1)?.body).not.toHaveProperty('replan_steps');
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();

  await choice(page, 'How often the policy looks again', 26).click();
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/start').length).toBe(2);
  expect(writes(state, '/policy/start').at(-1)?.body.replan_steps).toBe(26);
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();

  await page.reload();
  await openTab(page, 'Run policy');
  await expect(chosen(page, 'How often the policy looks again')).toHaveText('2 s');
  expect(state.errors).toEqual([]);
});

test('a robot service that does not say how long a plan is shows no choice and sends none', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.policyPlanSteps = null;
  await page.reload();
  await openTab(page, 'Run policy');
  await expect(choices(page, 'Policy run duration')).toBeVisible();
  await expect(choices(page, 'How often the policy looks again')).toHaveCount(0);
  await atTheArm(page).check();
  await startRun(page).click();
  await expect.poll(() => writes(state, '/policy/start').length).toBe(1);
  expect(writes(state, '/policy/start').at(-1)?.body).not.toHaveProperty('replan_steps');
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  expect(state.errors).toEqual([]);
});

test('a two-view policy on a computer with one camera says what is missing', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.policyViews = ['observation.images.front', 'observation.images.camera_4'];
  await page.reload();
  await openTab(page, 'Run policy');
  await expect(page.getByRole('status', { name: 'Next step' })).toHaveText(
    'Connect 2 cameras: this policy was trained on 2 views.',
  );
  await atTheArm(page).check();
  await expect(startRun(page)).toBeDisabled();
  expect(writes(state, '/policy/preflight')).toEqual([]);
});

const penModel = {
  id: 'native-act',
  project_id: 'alpha',
  job_id: 'training-one',
  label: 'Pen ACT imported',
  format: 'training_checkpoint',
  metadata: { architecture: 'act', training_backend: 'lerobot', reload_verified: true },
};
const installs = (state: Awaited<ReturnType<typeof fixture>>) =>
  state.writes.filter((entry) => entry.path.endsWith('/policies/native-act/install'));

test('a trained model is put on the robot computer with one click, without loading or starting hardware', async ({
  page,
}) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.projectModels = [penModel];
  await openRunPolicy(page);
  const models = page.getByRole('region', { name: 'Trained models', exact: true });
  await expect(models).toContainText('Pen ACT imported');
  await models.getByRole('button', { name: 'Install Pen ACT imported', exact: true }).click();
  await expect.poll(() => installs(state).length).toBe(1);
  // Ready for the arm by default; the units come from the training recording.
  expect(installs(state)[0].body).toEqual({
    name: 'Pen ACT imported',
    confirm_so101_units: false,
    offline_only: false,
  });
  expect(writes(state, '/policy/load')).toEqual([]);
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/policy/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('install options state a missing frame rate and units for a model saved without them', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.projectModels = [penModel];
  await openRunPolicy(page);
  const models = page.getByRole('region', { name: 'Trained models', exact: true });
  await models.getByRole('button', { name: 'Options', exact: true }).click();
  await expect(models.getByRole('checkbox', { name: 'Offline inference only (no arm control)' })).not.toBeChecked();
  await models.getByLabel('Training FPS, if missing from the model').fill('13');
  await models.getByRole('checkbox', { name: /If the model has no saved units/ }).check();
  await models.getByRole('button', { name: 'Install with these options', exact: true }).click();
  await expect.poll(() => installs(state).length).toBe(1);
  expect(installs(state)[0].body).toEqual({
    name: 'Pen ACT imported',
    fps: 13,
    confirm_so101_units: true,
    offline_only: false,
  });
  expect(writes(state, '/policy/load')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('two runs of one recipe are told apart when choosing a model to install', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  const checkpoint = (job: string) => ({
    id: `${job}:operation`,
    project_id: 'alpha',
    job_id: job,
    label: 'ACT checkpoint',
    run_name: 'act-20000-sft',
    format: 'training_checkpoint',
    metadata: { architecture: 'act', training_backend: 'lerobot', reload_verified: true, method: 'full', step: 20000 },
  });
  state.projectModels = [checkpoint('morning-run'), checkpoint('evening-run')];
  const run = (id: string, created_at: string) => ({
    id,
    project_id: 'alpha',
    kind: 'policy.finetune',
    status: 'succeeded',
    created_at,
    updated_at: created_at,
    request: {
      operation: 'policy.finetune',
      runtime_id: 'fixture',
      dataset_job_id: 'duck-inspection',
      training_method: 'full',
      training: { model_id: 'code://lerobot/act', steps: 20000 },
    },
  });
  await page.route('**/api/v1/projects/alpha/jobs', (route) =>
    route.fulfill({
      json: [
        run('morning-run', '2026-11-12T09:05:00'),
        run('evening-run', '2026-11-12T20:17:00'),
        {
          id: 'duck-inspection',
          project_id: 'alpha',
          kind: 'dataset.inspect',
          status: 'succeeded',
          created_at: '2026-11-12T08:00:00',
          updated_at: '2026-11-12T08:00:00',
          request: { source: 'local', library_id: 'a'.repeat(32), revision: 'main' },
        },
      ],
    }),
  );
  await page.route('**/api/v1/datasets?project_id=alpha', (route) =>
    route.fulfill({
      json: [
        {
          id: 'a'.repeat(32),
          project_id: 'alpha',
          name: 'pick-up-duck-home',
          source: 'local',
          status: 'ready',
          created_at: '2026-11-12T08:00:00',
        },
      ],
    }),
  );
  await openRunPolicy(page);
  const models = page.getByRole('region', { name: 'Trained models', exact: true });
  // Model, dataset, when the run started, and which checkpoint: no two lines alike.
  await expect(models.locator('.robot-lab-policy-model strong')).toHaveText([
    'ACT · pick-up-duck-home · Nov 12, 9:05 AM · step 20,000',
    'ACT · pick-up-duck-home · Nov 12, 8:17 PM · step 20,000',
  ]);
  // The name offered for the installed policy says what it is, not "ACT checkpoint".
  await models.getByRole('button', { name: 'Options', exact: true }).first().click();
  await expect(models.getByRole('textbox', { name: 'Installed policy name', exact: true })).toHaveAttribute(
    'placeholder',
    'ACT · pick-up-duck-home · step 20,000',
  );
  expect(state.errors).toEqual([]);
});

test('every Run policy button is drawn as one of the application buttons', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.projectModels = [penModel];
  await openRunPolicy(page);
  const run = page.getByRole('region', { name: 'Run policy', exact: true });
  await run.getByText('Test the policy without moving the arm', { exact: true }).click();
  await run.getByText('Use an observation image and state', { exact: true }).click();
  for (const name of [
    'Install Pen ACT imported',
    'Start run',
    'Load policy',
    'Try with test inputs',
    'Preview uploaded observation',
  ])
    await expect(run.getByRole('button', { name, exact: true })).toBeVisible();
  // A button without one of these classes falls back to the browser's own grey button.
  // Choices drawn as cards or segments have their own look.
  const plain = await run
    .locator('button:not([role="radio"])')
    .evaluateAll((buttons) =>
      buttons
        .filter(
          (button) =>
            !['primary-button', 'secondary-button', 'text-button', 'danger-button', 'text-link'].some((name) =>
              button.classList.contains(name),
            ),
        )
        .map((button) => button.textContent?.trim()),
    );
  expect(plain).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('Run policy previews an offline ACT observation without devices or motor authority', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.catalog = [];
  state.portsConnected = false;
  state.policyOffline = true;
  await openTab(page, 'Run policy');
  await expect(chosen(page, 'Installed policy')).toContainText('Test only');
  await page.getByRole('button', { name: 'Load policy', exact: true }).click();
  await expect(page.getByLabel('Task instruction', { exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'Try with test inputs', exact: true }).click();
  await expect(page.getByText('Latest prediction · 25 ms · no movement')).toBeVisible();
  expect(writes(state, '/policy/preview').at(-1)?.body).toEqual({ synthetic: true });
  await page.getByText('Use an observation image and state', { exact: true }).click();
  await page.getByLabel('Observation image', { exact: true }).setInputFiles({
    name: 'observation.png',
    mimeType: 'image/png',
    buffer: pixel,
  });
  await page.getByLabel('State 1', { exact: true }).fill('12.5');
  await page.getByRole('button', { name: 'Preview uploaded observation', exact: true }).click();
  await expect.poll(() => writes(state, '/policy/preview').length).toBe(2);
  expect(writes(state, '/policy/preview').at(-1)?.body).toEqual({
    state: [12.5, 0, 0, 0, 0, 0],
    jpeg: pixel.toString('base64'),
  });
  // A policy installed for testing only is never offered a run.
  await expect(startRun(page)).toHaveCount(0);
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/policy/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('Run policy supplies a task only for the language-conditioned offline adapter', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.policyKind = 'smolvla';
  state.policyOffline = true;
  await openTab(page, 'Run policy');
  await page.getByRole('button', { name: 'Load policy', exact: true }).click();
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the white pen.');
  await page.getByRole('button', { name: 'Try with test inputs', exact: true }).click();
  await expect.poll(() => writes(state, '/policy/preview').length).toBe(1);
  expect(writes(state, '/policy/preview').at(-1)?.body).toEqual({
    synthetic: true,
    task: 'Pick up the white pen.',
  });
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/policy/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('Home lists the steps in order and each opens its Robot Lab tab', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  await page.goto('/dashboard/');
  const journey = page.getByRole('region', { name: 'From robot to trained policy', exact: true });
  await expect(journey.getByRole('listitem').locator('strong')).toHaveText([
    'Set up the robot',
    'Record data',
    'Run it on the arm',
  ]);
  // Each step says where it stands, from the same service Robot Lab talks to.
  await expect(journey.getByRole('button', { name: /Set up the robot/ })).toContainText('2 arms plugged in');
  await journey.getByRole('button', { name: /Run it on the arm/ }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Robot Lab', exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { level: 2, name: 'Run policy', exact: true })).toBeVisible();
  await expect(chosen(page, 'Follower device')).toHaveAttribute('data-value', 'arm-a');
  await page.goto('/dashboard/');
  await journey.getByRole('button', { name: /Record data/ }).click();
  await expect(page.getByRole('heading', { level: 2, name: 'Recording', exact: true })).toBeVisible();
  // Opening a page never commands a motor.
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('a link names the Robot Lab tab to open, also while the page is already showing', async ({ page }) => {
  const state = await fixture(page, true, 'Darwin', false);
  await page.goto('/robot-lab/#run-policy');
  await expect(page.getByRole('heading', { level: 2, name: 'Run policy', exact: true })).toBeVisible();
  await page.evaluate(() => {
    window.location.hash = 'teleoperation';
  });
  await expect(page.getByRole('heading', { level: 2, name: 'Teleoperation', exact: true })).toBeVisible();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('AI collection runs with the model the operator picks and asks for no typed phrase', async ({
  page,
}, testInfo) => {
  const state = await fixture(page, true, 'Darwin', false);
  state.cameras = [
    { index: 0, name: 'USB Camera', width: 640, height: 480 },
    { index: 1, name: 'USB Camera', width: 640, height: 480 },
  ];
  const runs: any[] = [];
  await page.route('**/api/v1/projects/beta/robot-lab/collection-runs', (route) => {
    if (route.request().method() === 'GET') return route.fulfill({ json: runs });
    const config = route.request().postDataJSON();
    state.writes.push({ path: '/collection-runs', body: config });
    runs.unshift({
      id: 'a'.repeat(32),
      status: 'saved',
      frames: 24,
      error: null,
      config,
      proposal: null,
      dataset: null,
    });
    return route.fulfill({ status: 201, json: runs[0] });
  });
  await page.reload();
  await selectProject(page, 'beta');
  await startManual(page);
  await page.getByRole('navigation', { name: 'Robot Lab tabs' }).getByRole('button', { name: 'AI collection' }).click();
  // The practice run is the default: it needs no arm, no key and no model.
  await expect(chosen(page, 'Run mode')).toHaveAttribute('data-value', 'mock');
  await expect(choices(page, 'Model')).toHaveCount(0);
  await choice(page, 'Run mode', 'physical').click();
  await expect(choices(page, 'Model').getByRole('radio')).toHaveText([
    'GPT-6.1 Sol',
    'GPT-6 Astra',
    'GPT-6.1 Terra',
    'GPT-6 Luna',
    'Other…',
  ]);
  await choice(page, 'Model', 'gpt-6.1-sol').click();
  const start = page.getByRole('button', { name: 'Start collection', exact: true });
  await expect(start).toBeDisabled();
  await expect(page.getByText('Tick both boxes once you are at the arm.', { exact: true })).toBeVisible();
  await expect(page.getByRole('textbox', { name: /ARM AI CONTROL/ })).toHaveCount(0);
  // Taking the other view's camera swaps the two.
  await choice(page, 'Wrist camera', 1).click();
  await expect(chosen(page, 'Side camera')).toHaveAttribute('data-value', '0');
  await page.getByRole('checkbox', { name: /I am at the arm and can stop it/ }).check();
  await page.getByRole('checkbox', { name: /The workspace is clear/ }).check();
  await page.screenshot({ path: testInfo.outputPath('ai-collection.png'), fullPage: true });
  await start.click();
  await expect.poll(() => writes(state, '/collection-runs').length).toBe(1);
  expect(writes(state, '/collection-runs')[0].body).toMatchObject({
    mode: 'physical',
    model: 'gpt-6.1-sol',
    camera_indices: [1, 0],
    confirm: 'ARM AI CONTROL',
    operator_present: true,
    workspace_clear: true,
  });
  await expect(page.getByRole('region', { name: 'Collection progress' })).toContainText('GPT-6.1 Sol');
  // Any other model the key can use is typed in.
  await choice(page, 'Model', 'other').click();
  await page.getByRole('textbox', { name: 'Model ID', exact: true }).fill('gpt-7-nova');
  await start.click();
  await expect.poll(() => writes(state, '/collection-runs').length).toBe(2);
  expect(writes(state, '/collection-runs')[1].body).toMatchObject({ model: 'gpt-7-nova' });
  await page.getByRole('button', { name: 'Stop arm and disable torque' }).click();
  expect(state.errors).toEqual([]);
});

test('recording creation explains every missing requirement beside the disabled button', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  state.status.capabilities.guided_recording = true;
  state.status.datasets = [
    { id: 'toy-home', episodes: 0, frames: 0, fps: 10, task: 'Pick up the toy.', abandoned: true },
  ];
  await page.reload();
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('toy-home');
  const requirements = page.getByRole('region', { name: 'Recording requirements', exact: true });
  const create = page.getByRole('button', { name: 'Create recording dataset', exact: true });
  await expect(requirements).toContainText('Start teleoperation for the follower arm.');
  await expect(requirements).toContainText('“toy-home” already exists.');
  await expect(requirements).toContainText('Enter a task instruction.');
  await expect(create).toBeDisabled();
  await expect(create).toHaveAttribute('aria-describedby', 'recording-requirements');
  await page.screenshot({ path: testInfo.outputPath('recording-requirements.png'), fullPage: true });
  await requirements.getByRole('button', { name: 'Open teleoperation', exact: true }).click();
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('toy-home-2');
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the toy.');
  await page.getByLabel('Episode length in seconds', { exact: true }).fill('0');
  await expect(requirements).toContainText('Set the episode length to a whole number from 1 to 300 seconds.');
  await expect(requirements).not.toContainText('Start teleoperation');
  await expect(requirements).not.toContainText('already exists');
  await expect(create).toBeDisabled();
  await page.getByLabel('Episode length in seconds', { exact: true }).fill('5');
  await expect(requirements).toHaveCount(0);
  await expect(create).toBeEnabled();
  expect(writes(state, '/recording/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('selected cameras preview together and both are sent to recording', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  state.status.capabilities.multi_camera_recording = true;
  state.cameras = [
    { index: 0, name: 'Front USB', width: 640, height: 480 },
    { index: 4, name: 'Side USB', width: 640, height: 480 },
  ];
  await page.reload();
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByRole('checkbox', { name: 'Record Side USB', exact: true }).check();
  await page.getByRole('button', { name: 'Start preview', exact: true }).click();
  const front = page.getByAltText('Live view from the selected robot camera', { exact: true });
  const side = page.getByAltText('Live view from camera 4', { exact: true });
  await expect(front).toBeVisible();
  await expect(side).toBeVisible();
  await expect(front).toHaveAttribute('src', /index=0.*cameras=0,4/);
  await expect(side).toHaveAttribute('src', /index=4.*cameras=0,4/);
  await page.getByLabel('Dataset name', { exact: true }).fill('two-views');
  await page.getByLabel('Task instruction', { exact: true }).fill('Pick up the toy.');
  await expect(page.getByRole('region', { name: 'Cameras for this dataset' })).toContainText('2 selected');
  await page.screenshot({ path: testInfo.outputPath('two-camera-recording.png'), fullPage: true });
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  expect(writes(state, '/recording/start').at(-1)?.body).toMatchObject({ camera_index: 0, camera_indices: [0, 4] });
  await page.getByText('2 cameras in this dataset', { exact: true }).click();
  await expect(page.getByRole('checkbox', { name: 'Record Side USB', exact: true })).toBeDisabled();
  expect(state.errors).toEqual([]);
});

test('native camera resolution and rate settings apply together and persist', async ({ page }, testInfo) => {
  const state = await fixture(page, true, 'Linux', false);
  state.status.capabilities.multi_camera_recording = true;
  state.status.capabilities.camera_mode_controls = true;
  state.cameras = [
    { index: 0, name: 'Front USB', width: 640, height: 480 },
    { index: 4, name: 'Side USB', width: 640, height: 480 },
  ];
  await page.reload();
  await openTab(page, 'Record');
  await page.getByRole('checkbox', { name: 'Record Side USB', exact: true }).check();
  await page.getByText('Resolution and frame rate', { exact: true }).click();
  // Every mode is a visible choice, never a dropdown.
  await expect(choices(page, 'Camera 0 resolution')).toBeVisible();
  await expect(page.locator('.robot-lab-side select')).toHaveCount(0);
  await choice(page, 'Camera 0 format', 'YUYV').click();
  await expect(chosen(page, 'Camera 0 resolution')).toHaveText('800×600');
  await expect(chosen(page, 'Camera 0 frame rate')).toHaveText('10 fps');
  await choice(page, 'Camera 4 resolution', '1280×720').click();
  await expect(chosen(page, 'Camera 4 frame rate')).toHaveText('30 fps');
  await page.getByRole('button', { name: 'Apply camera settings', exact: true }).click();
  await expect(
    page.getByText('Camera settings saved. All selected cameras opened together.', { exact: true }),
  ).toBeVisible();
  expect(writes(state, '/camera/configure').at(-1)?.body).toEqual({
    cameras: [
      { index: 0, mode: state.cameraModes[2] },
      { index: 4, mode: state.cameraModes[1] },
    ],
  });
  await page.screenshot({ path: testInfo.outputPath('native-camera-mode-controls.png'), fullPage: true });
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/recording/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('each camera is one card with a plain name and an On/Off switch', async ({ page }, testInfo) => {
  const state = await fixture(page, true, 'Linux', false);
  state.status.capabilities.multi_camera_recording = true;
  state.status.capabilities.camera_mode_controls = true;
  // Linux names cameras by driver and device; two of these are the same model.
  state.cameras = [
    { index: 0, name: 'EasyCamera: EasyCamera · /dev/video0', width: 640, height: 480 },
    { index: 2, name: 'USB Camera: USB Camera · /dev/video2', width: 640, height: 480 },
    { index: 4, name: 'USB Camera: USB Camera · /dev/video4', width: 640, height: 480 },
  ];
  await page.reload();
  await page.route('**/api/v1/robot-lab/camera.jpg?**', (route) =>
    new URL(route.request().url()).searchParams.get('index') === '4'
      ? route.fulfill({ status: 503, json: { detail: 'Camera busy.' } })
      : route.fulfill({ contentType: 'image/png', body: pixel }),
  );
  await openTab(page, 'Teleoperate');
  const panel = page.getByRole('region', { name: 'Camera preview', exact: true });
  const use = (name: string) => panel.getByRole('switch', { name: `Use ${name}`, exact: true });
  await expect(panel.locator('.robot-lab-camera-tile-heading strong')).toHaveText([
    'EasyCamera',
    'USB Camera 1',
    'USB Camera 2',
  ]);
  await expect(use('EasyCamera')).toHaveAttribute('aria-checked', 'true');
  // The only camera that is on cannot be switched off.
  await expect(use('EasyCamera')).toBeDisabled();
  await use('USB Camera 1').click();
  await use('USB Camera 2').click();
  await expect(use('EasyCamera')).toBeEnabled();
  await use('EasyCamera').click();
  await expect(use('EasyCamera')).toHaveAttribute('aria-checked', 'false');
  await panel.getByRole('button', { name: 'Start preview', exact: true }).click();
  // The first camera that is on leads; a camera that fails says so in its own card.
  await expect(panel.getByAltText('Live view from the selected robot camera', { exact: true })).toHaveAttribute(
    'src',
    /index=2.*cameras=2,4/,
  );
  const failed = panel.locator('.robot-lab-camera-tile').filter({ hasText: 'USB Camera 2' });
  await expect(failed.getByText('This camera won’t open.', { exact: true })).toBeVisible();
  await expect(panel.getByRole('button', { name: 'Retry cameras', exact: true })).toBeVisible();
  await expect(panel.locator('select')).toHaveCount(0);
  await panel.screenshot({ path: testInfo.outputPath('camera-cards.png') });
  expect(writes(state, '/control/start')).toEqual([]);
  expect(writes(state, '/recording/start')).toEqual([]);
  expect(state.errors).toEqual([]);
});

test('camera settings report pair failures and lock during control', async ({ page }) => {
  const state = await fixture(page, true, 'Linux', false);
  state.status.capabilities.camera_mode_controls = true;
  state.cameraConfigureError =
    'Could not start the selected cameras together; previous settings kept. USB bandwidth unavailable.';
  await page.reload();
  await openTab(page, 'Record');
  await page.getByText('Resolution and frame rate', { exact: true }).click();
  await page.getByRole('button', { name: 'Apply camera settings', exact: true }).click();
  await expect(page.getByRole('alert').filter({ hasText: 'previous settings kept' })).toBeVisible();
  expect(state.cameraProfiles).toEqual({});
  state.status.session.mode = 'manual';
  await expect(page.getByRole('button', { name: 'Apply camera settings', exact: true })).toBeDisabled();
  await expect(
    page.getByText(
      'Stop teleoperation or policy control and finish the current dataset before changing camera modes.',
      { exact: true },
    ),
  ).toBeVisible();
  expect(writes(state, '/camera/configure')).toHaveLength(1);
});

test('local calibration profiles recover a stale arm without starting motion', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  state.status.calibrations[0].setup_fresh = false;
  state.status.session.error =
    'Motor setup changed on this port. Review a saved calibration or use the calibration on the motors before control';
  await page
    .getByRole('navigation', { name: 'Robot Lab tabs' })
    .getByRole('button', { name: 'Teleoperation', exact: true })
    .click();
  await expect(page.getByRole('region', { name: 'Arm calibration status' })).toBeVisible();
  await page.getByRole('button', { name: 'Review calibration', exact: true }).click();
  const recovery = page.getByRole('region', { name: 'Calibration profile' });
  await expect(recovery).toContainText('This arm needs a calibration check');
  await expect(recovery.getByRole('button', { name: 'Verify saved calibration', exact: true })).toBeDisabled();
  await recovery.getByRole('combobox', { name: 'Saved calibration' }).selectOption('b'.repeat(64));
  await recovery.getByRole('checkbox').check();
  await recovery.getByRole('button', { name: 'Use this profile', exact: true }).click();
  await expect(page.getByRole('status').filter({ hasText: 'Calibration saved locally and verified' })).toBeVisible();
  expect(writes(state, '/calibration/reuse')[0].body).toEqual({
    robot_id: 'my-so101',
    role: 'follower',
    port,
    source: 'saved',
    profile_key: 'b'.repeat(64),
    same_arm: true,
    confirm: 'REUSE CALIBRATION',
  });
  expect(writes(state, '/calibration/start')).toEqual([]);
  expect(writes(state, '/control/start')).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('local-calibration-profiles.png'), fullPage: true });
});

test('motor calibration recovery retains mismatched-file error until an explicit choice', async ({ page }) => {
  const state = await fixture(page, true);
  state.calibrationImportError = 'Saved profile differs from the motors: gripper. No settings were changed.';
  await openTab(page, 'Calibrate');
  const recovery = page.getByRole('region', { name: 'Calibration profile' });
  await recovery.getByRole('button', { name: 'Change profile', exact: true }).click();
  await recovery.getByRole('checkbox').check();
  await recovery.getByRole('button', { name: 'Use this profile', exact: true }).click();
  await expect(page.getByRole('alert').filter({ hasText: 'Saved profile differs' })).toBeVisible();
  expect(writes(state, '/calibration/reuse')).toHaveLength(1);
  state.calibrationImportError = null;
  await recovery.getByRole('button', { name: 'Settings on motors', exact: true }).click();
  await recovery.getByRole('checkbox').check();
  await recovery.getByRole('button', { name: 'Read and save motor settings', exact: true }).click();
  expect(writes(state, '/calibration/reuse')[1].body.source).toBe('motors');
  expect(writes(state, '/calibration/reuse')[1].body.profile_key).toBeUndefined();
  await expect(recovery.getByRole('checkbox')).toHaveCount(0);
  await expect(recovery).toContainText('Your calibration is saved. You do not need to save it again.');
  expect(writes(state, '/control/start')).toEqual([]);
});

test('a saved follower is not requested again when only the leader needs review', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  state.status.calibrations[0].setup_fresh = true;
  state.status.calibrations.push({
    robot_id: 'my-so101-leader',
    role: 'leader',
    path: 'leader.json',
    valid: true,
    setup_fresh: false,
  });
  state.status.session.error =
    'Motor setup changed on this port. Review a saved calibration or use the calibration on the motors before control';
  await openTab(page, 'Teleoperate');
  await page.getByRole('button', { name: /Leader → follower/ }).click();
  const readiness = page.getByRole('region', { name: 'Arm calibration status' });
  const follower = readiness.getByLabel('my-so101', { exact: true });
  const leader = readiness.getByLabel('my-so101-leader', { exact: true });
  await expect(follower).toContainText('Saved — no action needed');
  await expect(follower.getByRole('button', { name: 'Review calibration' })).toHaveCount(0);
  await expect(leader).toContainText('Needs review');
  await expect(page.getByRole('alert').filter({ hasText: 'Motor setup changed' })).toHaveCount(0);
  await page.screenshot({ path: testInfo.outputPath('per-arm-calibration.png'), fullPage: true });
  await leader.getByRole('button', { name: 'Review calibration' }).click();
  const profile = page.getByRole('region', { name: 'Calibration profile' });
  await profile.getByRole('checkbox').check();
  await profile.getByRole('button', { name: 'Verify saved calibration' }).click();
  await expect(profile).toContainText('Saved and ready');
  await expect(profile.getByRole('checkbox')).toHaveCount(0);
  await profile.getByRole('button', { name: 'Continue to teleoperation' }).click();
  await expect(readiness.getByText('Saved — no action needed', { exact: true })).toHaveCount(2);
  await page.reload();
  await openTab(page, 'Teleoperate');
  await page.getByRole('button', { name: /Leader → follower/ }).click();
  await expect(readiness.getByText('Saved — no action needed', { exact: true })).toHaveCount(2);
  await expect(readiness.getByRole('button', { name: 'Review calibration' })).toHaveCount(0);
  expect(writes(state, '/calibration/reuse')).toHaveLength(1);
  expect(writes(state, '/calibration/reuse')[0].body.robot_id).toBe('my-so101-leader');
  expect(writes(state, '/control/start')).toHaveLength(0);
});

test('dataset camera checkboxes exclude the laptop and lock the saved views', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  state.status.capabilities.multi_camera_recording = true;
  state.cameras = [
    { index: 0, name: 'Laptop camera', width: 640, height: 480 },
    { index: 2, name: 'Front USB', width: 1280, height: 720 },
    { index: 4, name: 'Side USB', width: 1280, height: 720 },
  ];
  await page.reload();
  await startManual(page);
  await openTab(page, 'Record');
  const cameras = page.getByRole('region', { name: 'Cameras for this dataset' });
  await cameras.getByRole('checkbox', { name: 'Record Front USB', exact: true }).check();
  await cameras.getByRole('checkbox', { name: 'Record Side USB', exact: true }).check();
  await cameras.getByRole('checkbox', { name: 'Record Laptop camera', exact: true }).uncheck();
  await expect(cameras).toContainText('2 selected');
  await page.getByLabel('Dataset name', { exact: true }).fill('usb-views');
  await page.getByLabel('Task instruction', { exact: true }).fill('Move the block.');
  await cameras.scrollIntoViewIfNeeded();
  await page.screenshot({ path: testInfo.outputPath('dataset-camera-choices.png'), fullPage: true });
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  expect(writes(state, '/recording/start').at(-1)?.body).toMatchObject({ camera_index: 2, camera_indices: [2, 4] });
  await page.getByText('2 cameras in this dataset', { exact: true }).click();
  await expect(cameras.getByRole('checkbox', { name: 'Record Laptop camera', exact: true })).not.toBeChecked();
  await expect(cameras.getByRole('checkbox', { name: 'Record Front USB', exact: true })).toBeDisabled();
  await expect(cameras.getByRole('checkbox', { name: 'Record Side USB', exact: true })).toBeChecked();
  expect(state.errors).toEqual([]);
});

test('unchecking every dataset camera records robot data without images', async ({ page }) => {
  const state = await fixture(page, true);
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByRole('checkbox', { name: 'Record Robot camera', exact: true }).uncheck();
  await expect(page.getByRole('region', { name: 'Cameras for this dataset' })).toContainText('0 selected');
  await page.getByLabel('Dataset name', { exact: true }).fill('robot-only');
  await page.getByLabel('Task instruction', { exact: true }).fill('Move the block.');
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  expect(writes(state, '/recording/start').at(-1)?.body.camera_index).toBeNull();
  expect(state.errors).toEqual([]);
});

test('large camera view expands either feed and preserves the session and form', async ({ page }, testInfo) => {
  const state = await fixture(page, true);
  state.status.capabilities.multi_camera_recording = true;
  state.cameras = [
    { index: 0, name: 'Front USB', width: 1280, height: 720 },
    { index: 4, name: 'Side USB', width: 1280, height: 720 },
  ];
  await page.reload();
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByRole('checkbox', { name: 'Record Side USB', exact: true }).check();
  await page.getByLabel('Dataset name', { exact: true }).fill('screen-demo');
  await page.getByLabel('Task instruction', { exact: true }).fill('Move the block.');
  const heartbeats = writes(state, '/control/heartbeat').length;
  await page.getByRole('button', { name: 'Large camera view', exact: true }).click();
  const view = page.getByRole('dialog', { name: 'Large camera view' });
  await expect(view).toBeVisible();
  await expect(view.getByText('LIVE', { exact: true })).toHaveCount(2);
  const front = page.getByAltText('Live view from the selected robot camera', { exact: true });
  const side = page.getByAltText('Live view from camera 4', { exact: true });
  const first = await front.boundingBox(),
    second = await side.boundingBox();
  expect(first).not.toBeNull();
  expect(second).not.toBeNull();
  expect(Math.abs(first!.y - second!.y)).toBeLessThan(2);
  expect(second!.x).toBeGreaterThan(first!.x);
  const stop = view.getByRole('button', { name: 'Stop arm and disable torque', exact: true });
  await expect(stop).toBeInViewport();
  await expect(view.getByRole('button', { name: 'Exit large view', exact: true })).toBeInViewport();
  await page.screenshot({ path: testInfo.outputPath('large-camera-view.png'), fullPage: true });
  await view.getByRole('button', { name: 'Enlarge camera 4', exact: true }).click();
  await expect(front).toBeHidden();
  await expect(side).toBeVisible();
  await view.getByRole('button', { name: 'Show all cameras', exact: true }).click();
  await expect(front).toBeVisible();
  await view.getByRole('button', { name: 'Enlarge camera 0', exact: true }).click();
  await expect(side).toBeHidden();
  await page.keyboard.press('Escape');
  await expect(view).toHaveCount(0);
  await expect(page.getByLabel('Dataset name', { exact: true })).toHaveValue('screen-demo');
  await expect(page.getByLabel('Task instruction', { exact: true })).toHaveValue('Move the block.');
  expect(writes(state, '/recording/start')).toEqual([]);
  expect(writes(state, '/stop')).toEqual([]);
  expect(writes(state, '/control/start')).toHaveLength(1);
  await expect.poll(() => writes(state, '/control/heartbeat').length).toBeGreaterThan(heartbeats);
  await page.getByRole('button', { name: 'Large camera view', exact: true }).click();
  await stop.click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  expect(state.errors).toEqual([]);
});

test('large camera view keeps collection countdown and pause controls available', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.capabilities.auto_recording_fps = true;
  state.status.capabilities.guided_recording = true;
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByLabel('Dataset name', { exact: true }).fill('screen-collection');
  await page.getByLabel('Task instruction', { exact: true }).fill('Move the block.');
  await page.getByRole('button', { name: 'Create recording dataset', exact: true }).click();
  await page.getByRole('button', { name: 'Large camera view', exact: true }).click();
  await page.getByRole('button', { name: 'Start collection', exact: true }).click();
  const summary = page.getByLabel('Camera view recording status', { exact: true });
  await expect(summary).toContainText('Get ready');
  await expect(page.getByLabel('Camera view time remaining', { exact: true })).toBeVisible();
  await expect(page.getByRole('checkbox', { name: 'Record view from camera 0', exact: true })).toBeDisabled();
  state.status.recording.collection.phase = 'recording';
  state.status.recording.collection.remaining_s = 17;
  state.status.recording.episode_active = true;
  state.status.recording.frames = 80;
  await expect(summary).toContainText('80 frames');
  await expect(page.getByLabel('Camera view time remaining', { exact: true })).toHaveText('17s');
  await page.getByRole('button', { name: 'Exit large view', exact: true }).click();
  expect(writes(state, '/recording/collection/pause')).toEqual([]);
  expect(writes(state, '/stop')).toEqual([]);
  await page.getByRole('button', { name: 'Large camera view', exact: true }).click();
  await page.getByRole('button', { name: 'Pause collection', exact: true }).click();
  await expect(summary).toContainText('Collection paused');
  expect(state.errors).toEqual([]);
});

test('large camera view marks stalled frames without piling up requests', async ({ page }) => {
  const state = await fixture(page, true);
  state.status.capabilities.multi_camera_recording = true;
  state.cameras = [
    { index: 0, name: 'Front USB', width: 640, height: 480 },
    { index: 4, name: 'Side USB', width: 640, height: 480 },
  ];
  await page.reload();
  await startManual(page);
  await openTab(page, 'Record');
  await page.getByRole('checkbox', { name: 'Record Side USB', exact: true }).check();
  let sideRequests = 0,
    frontRequests = 0;
  await page.route('**/api/v1/robot-lab/camera.jpg?**', async (route) => {
    if (new URL(route.request().url()).searchParams.get('index') === '4') {
      sideRequests++;
      if (sideRequests > 1) return;
    } else frontRequests++;
    await route.fulfill({ contentType: 'image/png', body: pixel });
  });
  await page.getByRole('button', { name: 'Large camera view', exact: true }).click();
  await expect(page.getByText('Feed delayed — waiting for a new image', { exact: true })).toBeVisible();
  expect(sideRequests).toBe(2);
  expect(frontRequests).toBeGreaterThan(2);
  await expect(page.getByText('LIVE', { exact: true })).toHaveCount(1);
  await page.getByRole('button', { name: 'Stop arm and disable torque', exact: true }).click();
  await expect.poll(() => writes(state, '/stop').length).toBe(1);
  expect(state.errors).toEqual([]);
});

test('camera preview refreshes promptly in both layouts without overlapping slow requests', async ({ page }) => {
  await fixture(page, true);
  const requests: number[] = [];
  let outstanding = 0;
  let maximumOutstanding = 0;
  await page.route('**/api/v1/robot-lab/camera.jpg?**', async (route) => {
    requests.push(Date.now());
    outstanding++;
    maximumOutstanding = Math.max(maximumOutstanding, outstanding);
    // Include real response time in the pacing, without queuing another fetch.
    await new Promise((resolve) => setTimeout(resolve, 80));
    outstanding--;
    await route.fulfill({ contentType: 'image/png', body: pixel });
  });
  await openTab(page, 'Teleoperate');
  await page.getByRole('button', { name: 'Start preview', exact: true }).click();
  // Starting a preview replaces the initial image URL. Measure steady playback
  // after those cancelled setup requests have settled.
  await expect.poll(() => requests.length).toBeGreaterThanOrEqual(3);
  maximumOutstanding = outstanding;
  const normalStart = requests.length;
  await expect.poll(() => requests.length).toBeGreaterThanOrEqual(normalStart + 6);
  expect(requests[normalStart + 5] - requests[normalStart]).toBeLessThan(1800);
  expect(maximumOutstanding).toBe(1);
  await page.getByRole('button', { name: 'Large camera view', exact: true }).click();
  const start = requests.length;
  await expect.poll(() => requests.length).toBeGreaterThanOrEqual(start + 8);
  expect(requests[start + 7] - requests[start]).toBeLessThan(1200);
  expect(maximumOutstanding).toBe(1);
});
