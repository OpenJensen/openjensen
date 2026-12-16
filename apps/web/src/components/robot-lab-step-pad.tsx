'use client';

import { useEffect, useRef, useState } from 'react';
import type { ArmDirection, ArmMove } from '@/lib/robot-api';
import { ArmTargets } from './robot-lab-arm-targets';
import type { RobotLabState } from './robot-lab-state';

const labels = {
  forward: 'Forward',
  back: 'Back',
  left: 'Left',
  right: 'Right',
  up: 'Up',
  down: 'Down',
  open: 'Open gripper',
  close: 'Close gripper',
};
const arrows = { forward: '↑', back: '↓', left: '←', right: '→', up: '↑', down: '↓', open: '↤ ↦', close: '↦ ↤' };

const jointLabels = {
  shoulder_pan: 'Base',
  shoulder_lift: 'Shoulder',
  elbow_flex: 'Elbow',
  wrist_flex: 'Wrist tilt',
  wrist_roll: 'Rotate grip',
};
const axes = Object.keys(jointLabels) as (keyof typeof jointLabels)[];
type PadMode = 'joints' | 'steps' | 'targets';

function moveName(request: ArmMove) {
  if (request.direction === 'joint')
    return jointLabels[request.joint] + (request.delta > 0 ? ' +' : ' −') + Math.abs(request.delta) + '°';
  if (request.direction === 'tip') return 'Tip move';
  if (request.direction === 'grip') return 'Grip ' + request.opening_pct + '%';
  return labels[request.direction];
}

function frameStamps(lab: RobotLabState, after: number) {
  if (document.hidden || !lab.preview || lab.cameraError || !lab.selectedCameraIndices.length) return null;
  const stamps: Record<number, number> = {};
  for (const index of lab.selectedCameraIndices) {
    const frame = lab.displayedFrames.current.get(index);
    if (!frame || frame.displayed <= after || performance.now() - frame.displayed > 350) return null;
    stamps[index] = frame.capture;
  }
  return stamps;
}

export function ArmStepPad({ lab }: { lab: RobotLabState }) {
  const {
    session,
    active,
    online,
    canAct,
    ownsSession,
    partialControl,
    centering,
    jogging,
    recording,
    state,
    stepArm,
  } = lab;
  const big = lab.cameraWorkspace === 'big';
  const tip = session?.tip_mm;
  const minZ = tip?.min_z ?? 3.5;
  const height = tip ? Math.min(tip.z, tip.held?.z ?? tip.z) : undefined;
  const belowBase = height !== undefined && height < 0;
  const liftOnly = height !== undefined && height < minZ;
  const grip = session?.positions.gripper;
  const limits = session?.joint_limits?.gripper;
  const supportsJoints = big && !!state?.capabilities?.joint_steps;
  const supportsTargets = big && !!state?.capabilities?.arm_targets;
  const canTarget = supportsTargets && tip && limits && typeof grip === 'number';
  const [mode, setMode] = useState<PadMode>(supportsJoints ? 'joints' : 'steps');
  const [increment, setIncrement] = useState(2);
  const targets = mode === 'targets';
  const direct = mode === 'joints';
  const [enabled, setEnabled] = useState(false);
  const [fresh, setFresh] = useState(false);
  const [last, setLast] = useState('');
  const after = useRef(-Infinity);
  const pending = useRef(false);
  useEffect(() => {
    const lock = () => {
      if (document.hidden) setEnabled(false);
    };
    document.addEventListener('visibilitychange', lock);
    const timer = setInterval(() => {
      const ready = !!frameStamps(lab, after.current);
      setFresh(ready && !pending.current && performance.now() - after.current > 450);
      if (!ready && !pending.current && performance.now() - after.current > 450) setEnabled(false);
    }, 80);
    return () => {
      clearInterval(timer);
      document.removeEventListener('visibilitychange', lock);
    };
  }, [lab]);
  function lockReason() {
    if (!online) return 'Connect the robot service.';
    if (!state?.capabilities?.arm_steps) return 'Update the robot companion to use step controls.';
    if (direct && !supportsJoints) return 'Connect a robot companion with joint steps.';
    if (!active)
      return big
        ? 'Locked · Exit Big Picture to start joint control.'
        : 'Start joint control below, then enable steps.';
    if (session?.mode !== 'manual') return 'Start your own manual session.';
    if (!ownsSession || !session?.torque_enabled) return 'Start your own manual session.';
    if (partialControl) return 'Select all six motors in Joint setup.';
    if (recording?.active) return 'Finish recording before stepping.';
    if (centering) return 'Waiting for the arm to settle.';
    if (!canAct || session.error) return 'Check the arm connection.';
    if (!lab.preview) return 'Start the camera preview.';
    if (!fresh) return 'Waiting for a fresh frame from every view.';
    return '';
  }
  const unavailable = lockReason();
  const locked = !!unavailable || !enabled || jogging;
  async function move(request: ArmMove) {
    const frames = frameStamps(lab, after.current);
    if (locked || !frames || pending.current || performance.now() - after.current <= 450) return;
    pending.current = true;
    const name = moveName(request);
    setLast('Sending ' + name + '…');
    const accepted = await stepArm(request, frames);
    if (!accepted) setEnabled(false);
    setLast(
      accepted === true
        ? name + ' sent · Check the video'
        : accepted
          ? accepted.blocked
          : 'Step unconfirmed · Check the arm',
    );
    after.current = performance.now();
    setFresh(false);
    pending.current = false;
  }
  function modeButton(value: PadMode, label: string) {
    return (
      <button
        type="button"
        aria-pressed={mode === value}
        disabled={value === 'targets' && !canTarget}
        onClick={() => {
          setLast('');
          setMode(value);
        }}
      >
        {label}
      </button>
    );
  }
  function jointButton(joint: keyof typeof jointLabels, delta: number) {
    const position = session?.positions[joint];
    const goal = session?.targets?.[joint];
    const range = session?.joint_limits?.[joint];
    const blocked =
      !range ||
      typeof position !== 'number' ||
      typeof goal !== 'number' ||
      (delta < 0 ? goal - range.min : range.max - goal) < 360 / 4095 - 1e-8;
    const request = { direction: 'joint', joint, delta } as const;
    return (
      <button
        type="button"
        disabled={locked || blocked}
        data-limit={blocked}
        aria-label={moveName(request)}
        onClick={() => void move(request)}
      >
        {delta < 0 ? '−' : '+'}
        {Math.abs(delta)}°
      </button>
    );
  }
  function jawButton(direction: 'open' | 'close') {
    const blocked =
      !limits || typeof grip !== 'number' || (direction === 'open' ? grip >= limits.max : grip <= limits.min);
    return (
      <button
        type="button"
        disabled={locked || blocked}
        data-limit={blocked}
        aria-label={labels[direction]}
        onClick={() => void move({ direction })}
      >
        {direction === 'open' ? 'Open' : 'Close'}
      </button>
    );
  }
  function button(direction: ArmDirection) {
    const blocked =
      direction === 'open' || direction === 'close'
        ? limits && typeof grip === 'number' && (direction === 'open' ? grip >= limits.max : grip <= limits.min)
        : tip && (belowBase || (liftOnly && direction !== 'up') || (direction === 'down' && !tip.down));
    return (
      <button
        type="button"
        className={'step-' + direction}
        disabled={locked || !!blocked}
        data-limit={!!blocked}
        onClick={() => void move({ direction })}
      >
        <span aria-hidden="true">{arrows[direction]}</span>
        {labels[direction]}
      </button>
    );
  }
  return (
    <section
      className="robot-lab-step-pad"
      data-session={active}
      aria-label="Arm step controls"
      onKeyDown={(event) => {
        if (event.repeat && event.target instanceof HTMLButtonElement) event.preventDefault();
      }}
    >
      {(supportsJoints || supportsTargets) && (
        <div className="target-toolbar">
          <div role="group" aria-label="Arm input">
            {supportsJoints && modeButton('joints', 'Joints')}
            {modeButton('steps', supportsJoints ? 'XYZ' : 'Steps')}
            {supportsTargets && modeButton('targets', 'Targets')}
          </div>
          {direct ? (
            <>
              <span className="joint-note">One motor per press · Check table clearance · Grip 5%</span>
              <div className="joint-increment" role="group" aria-label="Joint step size">
                {[1, 2, 5].map((size) => (
                  <button type="button" key={size} aria-pressed={increment === size} onClick={() => setIncrement(size)}>
                    {size}°
                  </button>
                ))}
              </div>
            </>
          ) : (
            canTarget && (
              <>
                {!targets && <small>Step 5 mm · Grip 5%</small>}
                <span>
                  Est. X {tip.x.toFixed(1)} · Y {tip.y.toFixed(1)} · Z {tip.z.toFixed(1)} mm
                  {tip.held && ' · Held Z ' + tip.held.z.toFixed(1) + ' mm'}
                </span>
                <strong>Grip {grip.toFixed(1)}% open</strong>
              </>
            )
          )}
        </div>
      )}
      {direct ? (
        <div className="joint-pad">
          {axes.map((joint) => (
            <div key={joint} role="group" aria-label={jointLabels[joint]} data-joint={joint}>
              <div>
                <b>{jointLabels[joint]}</b>
                <span>{session?.positions[joint]?.toFixed(1) ?? '—'}°</span>
              </div>
              {jointButton(joint, -increment)}
              {jointButton(joint, increment)}
            </div>
          ))}
          <div role="group" aria-label="Gripper" data-joint="gripper">
            <div>
              <b>Gripper</b>
              <span>{grip?.toFixed(1) ?? '—'}%</span>
            </div>
            {jawButton('open')}
            {jawButton('close')}
          </div>
        </div>
      ) : canTarget && targets ? (
        <ArmTargets key={String(enabled)} tip={tip} grip={grip} limits={limits} locked={locked} send={move} />
      ) : big ? (
        <div className="big-actions">
          {button('forward')}
          {button('back')}
          {button('left')}
          {button('right')}
          {button('up')}
          {button('down')}
          {button('open')}
          {button('close')}
        </div>
      ) : (
        <>
          <div className="step-row">
            <strong>Move tip</strong>
            <span>5 mm · relative to base</span>
          </div>
          <div className="step-plane" role="group" aria-label="Horizontal movement">
            {button('forward')}
            {button('left')}
            <span className="step-base" aria-hidden="true">
              Base
            </span>
            {button('right')}
            {button('back')}
          </div>
          <div className="step-pair" role="group" aria-label="Height">
            {button('up')}
            {button('down')}
          </div>
          <div className="step-row">
            <strong>Gripper</strong>
            <span>
              {typeof session?.positions.gripper === 'number'
                ? Math.round(session.positions.gripper) + '% open · '
                : ''}
              5% per step
            </span>
          </div>
          <div className="step-pair" role="group" aria-label="Gripper opening">
            {button('open')}
            {button('close')}
          </div>
        </>
      )}
      {big && !direct && !canTarget && (
        <span className="big-units">
          5 mm from base · Grip step 5%
          {typeof session?.positions.gripper === 'number'
            ? ' · ' + Math.round(session.positions.gripper) + '% open'
            : ''}
        </span>
      )}
      {tip && mode === 'steps' && (belowBase || tip.down < 5) && (
        <span className="step-limit">
          {belowBase
            ? 'Below base · Stop and check pose and calibration'
            : liftOnly
              ? `Down limit · Z ≥ ${minZ} mm · Lift or adjust grip`
              : tip.down
                ? 'Down limited to ' + tip.down.toFixed(1) + ' mm'
                : 'Down limit · Use Up or adjust grip'}
        </span>
      )}
      {active && (
        <label className="robot-lab-check">
          <input
            type="checkbox"
            checked={enabled}
            disabled={!!unavailable || jogging}
            onChange={(event) => {
              setLast('');
              setEnabled(event.target.checked);
            }}
          />
          <span>Enable steps · SO101, midpoint calibrated, path clear.</span>
        </label>
      )}
      <p className="step-status" role="status">
        {(!fresh && last && enabled ? last : unavailable) ||
          last ||
          (enabled ? (targets ? 'Type a target or drag a slider' : 'Ready for one step') : 'Steps locked')}
      </p>
      {!big && (
        <p className="robot-lab-subtle">
          Forward is +X, left is +Y and up is +Z from the base. Tip travel is estimated. Watch for obstacles and changes
          in wrist angle.
        </p>
      )}
    </section>
  );
}
