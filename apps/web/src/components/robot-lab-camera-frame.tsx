'use client';

import { useEffect, useRef, useState, type RefObject } from 'react';
import { robotApi } from '@/lib/robot-api';

type FrameProps = {
  index: number;
  indices: number[];
  stamp: number;
  large: boolean;
  alt: string;
  onError: () => void;
  frames: RefObject<Map<number, { capture: number; displayed: number }>>;
  timed: boolean;
};

export function RobotLabCameraFrame(props: FrameProps) {
  return props.timed ? <TimedPreview {...props} /> : <SnapshotPreview {...props} />;
}

function TimedPreview({ index, indices, stamp, frames, alt, onError }: FrameProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [status, setStatus] = useState('Loading camera…');
  const url = robotApi.cameraUrl(index, stamp, indices);
  const fail = useRef(onError);
  useEffect(() => {
    fail.current = onError;
  }, [onError]);
  useEffect(() => {
    const surface = canvas.current!;
    const context = surface.getContext('2d', { alpha: false });
    const decoder = new Image();
    const seen = frames.current;
    const controller = new AbortController();
    const { signal } = controller;
    let after = 0,
      count = 0,
      since = performance.now(),
      last = since;
    let next: ReturnType<typeof setTimeout>;
    const watch = setInterval(() => {
      if (performance.now() - last > 350) {
        seen.delete(index);
        setStatus('Feed delayed');
      }
    }, 100);
    async function poll() {
      const start = performance.now();
      const deadline = setTimeout(() => controller.abort(), after ? 2500 : 10000);
      try {
        const response = await fetch(url + '&preview=fast&after=' + after, { cache: 'no-store', signal });
        if (!response.ok) throw new Error('Camera unavailable');
        const capture = Number(response.headers.get('X-Capture-Us'));
        if (!Number.isSafeInteger(capture) || capture <= 0) throw new Error('Missing capture time');
        if (response.status !== 204 && capture > after) {
          const blob = await response.blob();
          if (signal.aborted) throw new Error('Camera response timed out');
          // Keep the displayed pixels intact while WebKit loads the next JPEG.
          // Resizing a canvas clears it, so resize only for a new capture size.
          const source = URL.createObjectURL(blob);
          try {
            decoder.src = source;
            await decoder.decode();
            if (signal.aborted) throw new Error('Camera response timed out');
            if (!context) throw new Error('Camera display unavailable');
            if (surface.width !== decoder.naturalWidth) surface.width = decoder.naturalWidth;
            if (surface.height !== decoder.naturalHeight) surface.height = decoder.naturalHeight;
            context.drawImage(decoder, 0, 0);
          } finally {
            URL.revokeObjectURL(source);
          }
          after = capture;
          last = performance.now();
          const elapsed = last - since;
          count++;
          if (last - start <= 350) {
            seen.set(index, { capture, displayed: last });
            if (elapsed >= 1000) {
              setStatus('LIVE · ' + Math.round((count * 1000) / elapsed) + ' fps');
              count = 0;
              since = last;
            } else setStatus((value) => (value.startsWith('LIVE') ? value : 'LIVE'));
          } else {
            seen.delete(index);
            setStatus('Feed delayed');
          }
        }
        // The server waits for a newer capture. A second 30 Hz clock here
        // drifts past the next frame. Only throttle unusually fast responses.
        if (signal.aborted) throw new Error('Camera response timed out');
        const wait = 1000 / 60 - (performance.now() - start);
        if (wait > 0) next = setTimeout(() => void poll(), wait);
        else void poll();
      } catch {
        if (!disposed) {
          seen.delete(index);
          fail.current();
        }
      } finally {
        clearTimeout(deadline);
      }
    }
    let disposed = false;
    void poll();
    return () => {
      disposed = true;
      controller.abort();
      clearTimeout(next);
      clearInterval(watch);
      seen.delete(index);
      decoder.removeAttribute('src');
    };
  }, [url, frames, index]);
  return (
    <>
      <canvas ref={canvas} role="img" aria-label={alt} />
      <span className={status.startsWith('LIVE') ? 'robot-lab-camera-live' : 'robot-lab-camera-delayed'}>{status}</span>
    </>
  );
}

function SnapshotPreview({ index, indices, stamp, large, alt, onError }: FrameProps) {
  const [sequence, setSequence] = useState(0);
  const [frameState, setFrameState] = useState<'loading' | 'live' | 'delayed'>('loading');
  const lastFrame = useRef(0);
  const nextFrame = useRef<ReturnType<typeof setTimeout> | null>(null);
  const requestedAt = useRef(0);
  const interval = useRef(large ? 1000 / 30 : 1000 / 15);
  useEffect(() => {
    interval.current = large ? 1000 / 30 : 1000 / 15;
  }, [large]);
  useEffect(() => {
    const started = Date.now();
    const timer = setInterval(() => {
      if (Date.now() - (lastFrame.current || started) > 2500) setFrameState('delayed');
    }, 500);
    return () => {
      clearInterval(timer);
      if (nextFrame.current) clearTimeout(nextFrame.current);
    };
  }, []);
  return (
    <>
      <img
        alt={alt}
        src={robotApi.cameraUrl(index, stamp + sequence, indices)}
        onLoad={() => {
          lastFrame.current = Date.now();
          setFrameState('live');
          if (nextFrame.current) clearTimeout(nextFrame.current);
          // One request at a time, paced from its start rather than adding a
          // fixed pause after every response. Slow responses never build a queue.
          const wait = Math.max(0, interval.current - (performance.now() - requestedAt.current));
          nextFrame.current = setTimeout(() => {
            requestedAt.current = performance.now();
            setSequence((value) => value + 1);
          }, wait);
        }}
        onError={() => {
          if (nextFrame.current) clearTimeout(nextFrame.current);
          onError();
        }}
      />
      <span className={frameState === 'live' ? 'robot-lab-camera-live' : 'robot-lab-camera-delayed'} role="status">
        {frameState === 'live'
          ? 'LIVE'
          : frameState === 'delayed'
            ? 'Feed delayed — waiting for a new image'
            : 'Loading camera…'}
      </span>
    </>
  );
}
