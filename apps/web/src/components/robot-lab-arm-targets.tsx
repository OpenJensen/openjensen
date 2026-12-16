'use client';

import { useState } from 'react';
import type { ArmMove, ArmTip, TipAxis } from '@/lib/robot-api';

const axes = { x: 'X · Forward', y: 'Y · Left', z: 'Z · Height' };
const axisKeys = Object.keys(axes) as TipAxis[];
type GripLimits = { min: number; max: number };

export function ArmTargets({
  tip,
  grip,
  limits,
  locked,
  send,
}: {
  tip: ArmTip;
  grip: number;
  limits: GripLimits;
  locked: boolean;
  send: (move: ArmMove) => void;
}) {
  const [draft, setDraft] = useState<Partial<Record<TipAxis | 'grip', string>>>({});
  const target: Partial<Record<TipAxis, number>> = {};
  // Round inward so even a typed 0 or 100 stays inside the motor's calibrated stops.
  const low = Math.ceil(limits.min * 10) / 10;
  const high = Math.floor(limits.max * 10) / 10;
  const opening = Number(draft.grip);
  const validGrip = draft.grip !== '' && Number.isFinite(opening) && opening >= 0 && opening <= 100;
  const safeGrip = Math.min(high, Math.max(low, opening));
  const minZ = tip.min_z ?? 3.5;
  const held = tip.held ?? tip;
  const height = Math.min(tip.z, held.z);
  const liftOnly = height < minZ;
  const resetXY = liftOnly && (draft.x !== undefined || draft.y !== undefined);
  let validTip = !resetXY;
  let distance = 0;
  for (const key of axisKeys) {
    const value = draft[key];
    if (value === undefined) continue;
    const mm = Number(value);
    if (value === '' || !Number.isFinite(mm) || mm > 600 || mm < (key === 'z' ? minZ : -600)) validTip = false;
    target[key] = mm;
    distance = Math.hypot(distance, mm - held[key]);
  }
  function field(axis: TipAxis | 'grip') {
    const jaw = axis === 'grip';
    const current = jaw ? grip : tip[axis];
    const goal = jaw ? grip : held[axis];
    const label = jaw ? 'Grip' : axis.toUpperCase();
    const min = jaw ? low : Math.max(axis === 'z' ? minZ : -600, Math.round(goal) - 20);
    const max = jaw ? high : Math.max(min, Math.min(600, Math.round(goal) + 20));
    const disabled = locked || (!jaw && (height < 0 || (liftOnly && axis !== 'z')));
    const value = draft[axis] ?? goal.toFixed(1);
    function edit(next: string) {
      setDraft((values) => ({ ...values, [axis]: next }));
    }
    return (
      <div className="target-field" data-edited={draft[axis] !== undefined}>
        <label htmlFor={'arm-' + axis}>
          {jaw ? 'Grip' : axes[axis]}
          <small>
            {current.toFixed(1)}
            {jaw ? '%' : ' mm'}
          </small>
        </label>
        <input
          type="range"
          aria-label={jaw ? 'Gripper opening' : label + ' target slider'}
          min={min}
          max={max}
          step="0.1"
          value={Math.min(max, Math.max(min, value === '' ? goal : Number(value)))}
          disabled={disabled || max <= min}
          onChange={(e) => edit(e.target.value)}
        />
        <input
          id={'arm-' + axis}
          type="number"
          aria-label={label + ' target in ' + (jaw ? 'percent' : 'mm')}
          min={jaw ? 0 : axis === 'z' ? (draft.z === undefined ? 0 : minZ) : -600}
          max={jaw ? 100 : 600}
          step="any"
          value={value}
          onFocus={(e) => e.currentTarget.select()}
          onChange={(e) => edit(e.target.value)}
          disabled={disabled}
        />
      </div>
    );
  }
  return (
    <div className="arm-targets" role="group" aria-label="Absolute targets">
      <div className="target-axes">
        {axisKeys.map((axis) => (
          <div key={axis}>{field(axis)}</div>
        ))}
      </div>
      <div className="target-grip">
        {field('grip')}
        <small>
          {draft.grip !== undefined && !validGrip
            ? 'Enter 0–100%.'
            : validGrip && safeGrip !== opening
              ? 'Calibrated end · ' + safeGrip + '% open'
              : 'Closed ' + low + '% · Open ' + high + '%'}
        </small>
      </div>
      <div className="target-submit">
        <button type="button" className="target-reset" disabled={locked} onClick={() => setDraft({})}>
          Reset fields
        </button>
        <button
          type="button"
          className="target-tip"
          disabled={locked || height < 0 || !validTip || distance < 1}
          onClick={() => send({ direction: 'tip', tip_mm: target })}
        >
          Move tip
        </button>
        <button
          type="button"
          className="target-jaw"
          disabled={locked || !validGrip || Math.abs(safeGrip - grip) < 0.1}
          onClick={() => {
            send({ direction: 'grip', opening_pct: safeGrip });
            setDraft((values) => ({ ...values, grip: undefined }));
          }}
        >
          Set grip
        </button>
      </div>
      <small className="target-hint">
        {height < 0
          ? 'Below base · Stop and check pose and calibration.'
          : resetXY
            ? `Reset fields, then raise Z alone to at least ${minZ} mm.`
            : liftOnly
              ? `Raise Z alone · Z ≥ ${minZ} mm · Check the path before moving.`
              : !validTip
                ? `Enter X/Y from −600 to 600 mm and Z from ${minZ} to 600 mm.`
                : `${distance >= 1 ? 'Target ' + distance.toFixed(1) + ' mm away' : 'Base coordinates'} · Z ≥ ${minZ} mm · Up to 20 mm or 3° per joint.`}
      </small>
    </div>
  );
}
