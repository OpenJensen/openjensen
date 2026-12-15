'use client';

import { useEffect, useRef, useState } from 'react';
import type { ArmDirection } from '@/lib/robot-api';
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
  async function move(direction: ArmDirection) {
    const frames = frameStamps(lab, after.current);
    if (locked || !frames || pending.current || performance.now() - after.current <= 450) return;
    pending.current = true;
    setLast('Sending ' + labels[direction] + '…');
    const accepted = await stepArm(direction, frames);
    if (!accepted) setEnabled(false);
    setLast(accepted ? labels[direction] + ' sent · Check the video' : 'Step unconfirmed · Check the arm');
    after.current = performance.now();
    setFresh(false);
    pending.current = false;
  }
  function button(direction: ArmDirection) {
    return (
      <button
        type="button"
        className={'step-' + direction}
        disabled={locked}
        onKeyDown={(event) => {
          if (event.repeat) event.preventDefault();
        }}
        onClick={() => void move(direction)}
      >
        <span aria-hidden="true">{arrows[direction]}</span>
        {labels[direction]}
      </button>
    );
  }
  return (
    <section className="robot-lab-step-pad" data-session={active} aria-label="Arm step controls">
      {big ? (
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
      {big && (
        <span className="big-units">
          5 mm from base · Grip step 5%
          {typeof session?.positions.gripper === 'number'
            ? ' · ' + Math.round(session.positions.gripper) + '% open'
            : ''}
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
          <span>Enable steps · Standard SO101, calibrated at midpoint, path clear.</span>
        </label>
      )}
      <p className="step-status" role="status">
        {(!fresh && last && enabled ? last : unavailable) || last || (enabled ? 'Ready for one step' : 'Steps locked')}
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
