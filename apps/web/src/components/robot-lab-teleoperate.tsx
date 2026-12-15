'use client';

import { useState } from 'react';
import { ArmStepPad } from './robot-lab-step-pad';
import { RobotLabControlDevices } from './robot-lab-devices';
import { Icon } from '@/components/icon';
import { robotApi, robotJoints, type RobotStatus } from '@/lib/robot-api';
import { Notice, RangeTable, JointControl } from './robot-lab-shared';
import type { RobotLabState } from './robot-lab-state';
import { Segmented } from './ui/choice';

export function RobotLabTeleoperate({ lab }: { lab: RobotLabState }) {
  const {
    active,
    busy,
    calibrated,
    canAct,
    canUseArm,
    centering,
    controlJointOptions,
    controlJoints,
    controlling,
    followerMismatch,
    jog,
    jogging,
    jointStep,
    leaderCalibrated,
    leaderConnected,
    leaderId,
    leaderPort,
    middleTolerance,
    mode,
    motionReady,
    online,
    ownSession,
    ownsSession,
    partialControl,
    partialSelection,
    perform,
    port,
    recording,
    robotId,
    session,
    sessionJoints,
    setJogStep,
    setMiddleTolerance,
    setMode,
    setMotionReady,
    setStep,
    state,
    stop,
    targetJoint,
  } = lab;
  const [showSteps, setShowSteps] = useState(false);
  const manual = active ? session?.mode === 'manual' : mode === 'manual';
  if (lab.cameraWorkspace === 'big') {
    return <ArmStepPad lab={lab} key={String(session?.generation) + '/' + lab.selectedCameraIndices.join(',')} />;
  }
  return (
    <>
      <div className="robot-lab-panel-heading robot-lab-step-heading">
        <h2>{manual && showSteps ? 'Step controls' : 'Teleoperation'}</h2>
        {manual && (
          <button className="secondary-button" type="button" onClick={() => setShowSteps((value) => !value)}>
            {showSteps ? 'Joint setup' : 'Step controls'}
          </button>
        )}
      </div>
      {showSteps && manual && (
        <ArmStepPad lab={lab} key={String(session?.generation) + '/' + lab.selectedCameraIndices.join(',')} />
      )}
      <div hidden={showSteps && manual && active} className="robot-lab-form">
        {mode !== 'handguide' && online && !state?.capabilities?.lerobot_position_control && (
          <Notice kind="warning">
            <strong>Earlier control profile</strong>Update the robot companion to use LeRobot SO101 control.
          </Notice>
        )}
        <RobotLabControlDevices lab={lab} />
        <span className="robot-lab-field-label">How to move it</span>
        <div className="robot-lab-mode-grid" role="group" aria-label="Control mode">
          {(
            [
              {
                value: 'manual',
                title: 'Joint control',
                detail: 'Move each joint from this page',
                icon: 'sliders',
              },
              { value: 'handguide', title: 'Hand guiding', detail: 'Motors off; move it by hand', icon: 'robot' },
              { value: 'leader', title: 'Leader → follower', detail: 'A second arm drives this one', icon: 'layers' },
            ] as const
          ).map((item) => (
            <button
              key={item.value}
              className={`robot-lab-mode${mode === item.value ? ' selected' : ''}`}
              onClick={() => {
                setMode(item.value);
                setMotionReady(false);
              }}
              disabled={active || busy}
              aria-pressed={mode === item.value}
            >
              <Icon name={item.icon} size={19} />
              <strong>{item.title}</strong>
              <small>{item.detail}</small>
            </button>
          ))}
        </div>
        {mode === 'manual' && !active && (
          <details className="robot-lab-details robot-lab-more-options" open={partialSelection}>
            <summary>More options</summary>
            <div className="robot-lab-form">
              {controlJointOptions}
              {mode === 'manual' && !partialSelection && state?.capabilities?.middle_tolerance && (
                <div className="robot-lab-field">
                  <span className="robot-lab-field-label">How close to the middle counts as there</span>
                  <Segmented
                    label="Middle tolerance"
                    value={active ? (session?.centering?.tolerance ?? middleTolerance) : middleTolerance}
                    disabled={active || busy}
                    onChange={(value) => {
                      setMiddleTolerance(value);
                      setMotionReady(false);
                    }}
                    options={[
                      { value: 2, label: '2° / 2%' },
                      { value: 5, label: '5° / 5%' },
                    ]}
                  />
                </div>
              )}
            </div>
          </details>
        )}
        {!active && (
          <>
            {!calibrated && (
              <Notice kind="warning">
                <strong>{followerMismatch ? 'Calibration settings differ' : 'Calibration required'}</strong>
                Follower: {robotId}.
                <button className="text-button" onClick={() => setStep(2)}>
                  Open calibration
                </button>
              </Notice>
            )}
            <label className="robot-lab-check">
              <input
                type="checkbox"
                checked={motionReady}
                disabled={busy}
                onChange={(event) => setMotionReady(event.target.checked)}
              />
              <span>
                <strong>{mode === 'handguide' ? 'Arm supported.' : 'Arm secured; workspace clear.'}</strong>
                {mode === 'handguide'
                  ? 'Torque stays off.'
                  : mode === 'leader'
                    ? 'Enable torque; the follower starts tracking the leader immediately.'
                    : partialSelection
                      ? 'Enable selected motors and hold their current pose.'
                      : 'Move to the recorded middle. Keep the full path clear.'}
              </span>
            </label>
            <button
              className="primary-button"
              disabled={
                !canUseArm ||
                !calibrated ||
                !motionReady ||
                !state?.capabilities?.control ||
                (mode === 'manual' &&
                  (!controlJoints.length ||
                    !state?.capabilities?.move_to_middle ||
                    (partialSelection && !state?.capabilities?.partial_control))) ||
                (mode === 'leader' && (!leaderConnected || !leaderCalibrated || leaderPort === port))
              }
              onClick={() =>
                void perform(
                  mode === 'handguide'
                    ? 'Hand guiding started. Torque remains off.'
                    : 'Control session started. Stop releases the motors.',
                  () =>
                    robotApi.startControl({
                      port,
                      robot_id: robotId,
                      mode,
                      ...(mode === 'manual'
                        ? {
                            joints: controlJoints,
                            move_to_middle: !partialSelection,
                            ...(!partialSelection && state?.capabilities?.middle_tolerance
                              ? { middle_tolerance: middleTolerance }
                              : {}),
                          }
                        : {}),
                      ...(mode === 'leader' ? { leader_port: leaderPort, leader_id: leaderId } : {}),
                    }),
                  ownSession,
                )
              }
            >
              {mode === 'handguide'
                ? 'Start hand guiding'
                : mode === 'leader'
                  ? 'Start leader teleoperation'
                  : partialSelection
                    ? 'Enable selected motors'
                    : 'Enable & move to recorded middle'}
            </button>
          </>
        )}
        {controlling && (
          <>
            <Notice kind="success">
              <strong>
                {session?.mode === 'manual'
                  ? session?.rest_position?.phase === 'returning'
                    ? `Returning to rest · ${Math.round(session.rest_position.progress * 100)}%`
                    : session?.rest_position?.phase === 'holding'
                      ? 'Rest position reached. Motors are holding.'
                      : centering
                        ? `Moving to recorded middle · ${Math.round((session.centering?.progress ?? 0) * 100)}%`
                        : 'On-screen controls are active.'
                  : session?.mode === 'leader'
                    ? 'Leader teleoperation is active.'
                    : 'Hand guiding is active. Torque is off.'}
              </strong>
              {ownsSession
                ? 'Switching apps keeps control active. Closing this page or losing the heartbeat stops control.'
                : 'Session owned by another client. Stop it to take control.'}
            </Notice>
            {session?.mode === 'manual' ? (
              <>
                {partialControl && <p className="robot-lab-subtle">Selected motors only · recording unavailable</p>}
                <div className="robot-lab-control-heading">
                  <h3>Joint controls</h3>
                  <span className="robot-lab-subtle">Release a slider to move · step per press</span>
                  <Segmented
                    label="Joint step size"
                    value={jointStep}
                    onChange={setJogStep}
                    options={[0.5, 1, 2, ...(state?.capabilities?.large_joint_steps ? [5, 10] : [])].map((value) => ({
                      value,
                      label: `${value}°`,
                      name: `${value}° / %`,
                    }))}
                  />
                </div>
                <div className="robot-lab-joints" aria-busy={jogging}>
                  {robotJoints
                    .filter((joint) => sessionJoints.includes(joint.name))
                    .map((joint) => (
                      <JointControl
                        key={joint.name}
                        joint={joint}
                        position={session.positions[joint.name]}
                        target={session.targets?.[joint.name]}
                        sliderTarget={session.slider_targets?.[joint.name]}
                        limits={session.joint_limits?.[joint.name]}
                        sliders={!!state?.capabilities?.joint_sliders}
                        disabled={!canAct || !ownsSession || jogging || centering || !!recording?.episode_active}
                        step={jointStep}
                        onJog={jog}
                        onTarget={targetJoint}
                      />
                    ))}
                </div>
              </>
            ) : (
              <RangeTable positions={session?.positions} />
            )}
            {state?.capabilities?.rest_position ? (
              <section aria-label="Rest position" className="robot-lab-form">
                <h3>Rest position</h3>
                <p className="robot-lab-subtle">
                  {session?.rest_position?.saved
                    ? 'Return gradually to your saved pose, then hold it. Release the motors when the arm is supported.'
                    : 'Position the full arm in your preferred closed or supported pose, then save it. Hand guiding keeps torque off while you position it.'}
                </p>
                <div className="robot-lab-actions">
                  <button
                    className="primary-button"
                    disabled={
                      !canAct ||
                      !ownsSession ||
                      jogging ||
                      centering ||
                      partialControl ||
                      !session?.torque_enabled ||
                      !session?.rest_position?.saved ||
                      !!recording?.episode_active
                    }
                    onClick={() =>
                      void perform(
                        'Returning to rest. The motors will hold when it arrives.',
                        robotApi.returnToRest,
                        undefined,
                        false,
                      )
                    }
                  >
                    Return to rest
                  </button>
                  <button
                    className="secondary-button"
                    disabled={
                      !canAct || !ownsSession || jogging || centering || partialControl || !!recording?.episode_active
                    }
                    onClick={() =>
                      void perform(
                        'Current arm position saved as rest for this calibration.',
                        robotApi.saveRestPosition,
                      )
                    }
                  >
                    {session?.rest_position?.saved
                      ? 'Replace rest with current position'
                      : 'Save current position as rest'}
                  </button>
                </div>
                {partialControl && <p className="robot-lab-subtle">Rest positions require all six joints.</p>}
              </section>
            ) : (
              online && (
                <p className="robot-lab-subtle">Update the robot companion to save and return to a rest position.</p>
              )
            )}
            {state?.capabilities?.wrist_range && !partialControl && (
              <WristRange
                range={session?.wrist_range}
                handGuiding={session?.mode === 'handguide'}
                disabled={!canAct || !ownsSession || jogging || centering || !!recording?.episode_active}
                perform={perform}
              />
            )}
            <div className="robot-lab-actions">
              <button className="danger-button robot-lab-stop" onClick={stop}>
                <span />
                Stop & release motors
              </button>
              <button
                className="secondary-button"
                disabled={busy || !ownsSession || centering || partialControl}
                onClick={() => setStep(4)}
              >
                Create a dataset
                <Icon name="arrow" size={14} />
              </button>
            </div>
          </>
        )}
      </div>
    </>
  );
}

const degrees = (value: number) => `${value > 0 ? '+' : ''}${Math.round(value)}°`;

function WristRange({
  range,
  handGuiding,
  disabled,
  perform,
}: {
  range: NonNullable<RobotStatus['session']>['wrist_range'];
  handGuiding: boolean;
  disabled: boolean;
  perform: (label: string, action: () => Promise<RobotStatus>) => Promise<unknown>;
}) {
  const recording = range?.recording;
  const saved = range?.saved;
  return (
    <section aria-label="Wrist range" className="robot-lab-form">
      <h3>Wrist range</h3>
      {recording ? (
        <>
          <p className="robot-lab-subtle">
            Turn the follower&apos;s wrist slowly to each end. Now {degrees(recording.now)} · recorded{' '}
            {degrees(recording.low)} to {degrees(recording.high)}
          </p>
          <div className="robot-lab-actions">
            <button
              className="primary-button"
              disabled={disabled}
              onClick={() => void perform('Wrist range saved. The follower stays inside it.', robotApi.saveWristRange)}
            >
              Save wrist range
            </button>
            <button
              className="secondary-button"
              disabled={disabled}
              onClick={() => void perform('Wrist range recording cancelled.', robotApi.cancelWristRange)}
            >
              Cancel
            </button>
          </div>
        </>
      ) : (
        <>
          <p className="robot-lab-subtle">
            {saved
              ? `The follower's wrist stays between ${degrees(saved.min)} and ${degrees(saved.max)}.`
              : 'No limit yet: the wrist can be turned a full circle.'}
            {!handGuiding && ' Start hand guiding to record it.'}
          </p>
          <div className="robot-lab-actions">
            <button
              className={saved ? 'secondary-button' : 'primary-button'}
              disabled={disabled || !handGuiding}
              onClick={() => void perform('Turn the wrist to each end, then save.', robotApi.recordWristRange)}
            >
              {saved ? 'Record again' : 'Record wrist range'}
            </button>
            {saved && (
              <button
                className="secondary-button"
                disabled={disabled}
                onClick={() => void perform('Wrist limit removed.', robotApi.clearWristRange)}
              >
                Remove limit
              </button>
            )}
          </div>
        </>
      )}
    </section>
  );
}
