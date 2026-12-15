"""Background frame freshness, bounded writes and independent motor control."""

import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_robot_lab as fixtures
from camera import CameraPool
from image_writer import AsyncImageWriter


class Image:
    def __init__(self, value):
        self.value = value

    def copy(self):
        return Image(self.value)


class ImageWriterTests(unittest.TestCase):
    def test_slow_write_is_off_thread_bounded_and_copies_the_camera_buffer(self):
        entered, release = threading.Event(), threading.Event()
        saved = []

        def write(image, path):
            entered.set()
            release.wait(2)
            saved.append((image.value, path))

        writer = AsyncImageWriter(capacity=1, write=write)
        first = Image(1)
        try:
            writer.save_image(first, Path("first.png"))
            self.assertTrue(entered.wait(1))
            first.value = 99
            writer.save_image(Image(2), Path("second.png"))
            started = time.monotonic()
            with self.assertRaisesRegex(ValueError, "cannot keep up"):
                writer.save_image(Image(3), Path("third.png"))
            self.assertLess(time.monotonic() - started, 0.1)
            self.assertEqual(writer.pending, 2)
            with self.assertRaisesRegex(ValueError, "still pending"):
                writer.wait_until_done(timeout=0.01)
            release.set()
            writer.wait_until_done()
            self.assertEqual(saved, [(1, Path("first.png")), (2, Path("second.png"))])
        finally:
            release.set()
            writer.stop(ignore_error=True)
        self.assertFalse(writer.thread.is_alive())
        with self.assertRaisesRegex(ValueError, "closed"):
            writer.save_image(Image(4), Path("four.png"))

    def test_failed_buffers_can_be_retried_without_losing_queued_images(self):
        entered, release = threading.Event(), threading.Event()
        first = [True]
        saved = []

        def write(image, path):
            if image.value == 1 and first[0]:
                entered.set()
                release.wait(2)
                first[0] = False
                raise OSError("temporary storage error")
            saved.append(image.value)

        writer = AsyncImageWriter(write=write)
        try:
            writer.save_image(Image(1), Path("one.png"))
            self.assertTrue(entered.wait(1))
            writer.save_image(Image(2), Path("two.png"))
            release.set()
            writer.wait_until_done(ignore_error=True)
            self.assertEqual(saved, [2])
            self.assertEqual(len(writer.failed), 1)
            writer.retry_failed()
            self.assertEqual(sorted(saved), [1, 2])
            self.assertFalse(writer.failed)
            self.assertIsNone(writer.error)
        finally:
            release.set()
            writer.stop(ignore_error=True)

    def test_parallel_writes_retain_failures_and_wait_for_every_worker(self):
        entered = {number: threading.Event() for number in (1, 2)}
        release = threading.Event()
        failing = [True]
        saved = []

        def write(image, path):
            entered[image.value].set()
            release.wait(2)
            if image.value == 1 and failing[0]:
                raise OSError("temporary image error")
            saved.append(image.value)

        writer = AsyncImageWriter(workers=2, write=write)
        try:
            for number in (1, 2):
                writer.save_image(Image(number), Path(f"{number}.png"))
            self.assertTrue(all(event.wait(1) for event in entered.values()))
            with self.assertRaisesRegex(ValueError, "still pending"):
                writer.wait_until_done(timeout=0.01)
            release.set()
            with self.assertRaisesRegex(ValueError, "temporary image error"):
                writer.wait_until_done()
            self.assertEqual(saved, [2])
            self.assertEqual(len(writer.failed), 1)
            failing[0] = False
            writer.retry_failed()
            self.assertEqual(sorted(saved), [1, 2])
            self.assertEqual(writer.pending, 0)
        finally:
            release.set()
            writer.stop(ignore_error=True)
        self.assertTrue(all(not thread.is_alive() for thread in writer.threads))

    def test_background_disk_error_is_visible_and_discard_can_recover(self):
        write = Mock(side_effect=OSError("disk full"))
        writer = AsyncImageWriter(write=write)
        try:
            writer.save_image(Image(1), Path("one.png"))
            with self.assertRaisesRegex(ValueError, "disk full"):
                writer.wait_until_done()
            with self.assertRaisesRegex(ValueError, "disk full"):
                writer.save_image(Image(2), Path("two.png"))
            writer.wait_until_done(ignore_error=True)
            writer.clear_error()
            write.side_effect = None
            writer.save_image(Image(3), Path("three.png"))
            writer.wait_until_done()
            self.assertEqual(write.call_count, 2)
        finally:
            writer.stop(ignore_error=True)


class LatestCameraTests(unittest.TestCase):
    def fake_cv(self, capture):
        return SimpleNamespace(
            VideoCapture=lambda *a: capture,
            CAP_V4L2=1,
            CAP_AVFOUNDATION=2,
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            CAP_PROP_BUFFERSIZE=5,
            CAP_PROP_FOURCC=6,
            VideoWriter_fourcc=lambda *chars: int.from_bytes("".join(chars).encode(), "little"),
        )

    def test_switching_preview_releases_old_usb_stream_before_opening_next(self):
        operations = []
        captures = {
            index: SimpleNamespace(
                isOpened=lambda: True,
                set=lambda *args: True,
                read=lambda: (True, object()),
                release=lambda index=index: operations.append(("release", index)),
            )
            for index in (2, 4)
        }
        cv = self.fake_cv(None)
        cv.VideoCapture = lambda index, backend: (
            operations.append(("open", index)),
            captures[index],
        )[-1]
        pool = CameraPool()
        with patch.dict(sys.modules, cv2=cv):
            pool.read(2)
            pool.read(4)
            self.assertEqual(operations, [("open", 2), ("release", 2), ("open", 4)])
            self.assertNotIn(2, pool.last_frames)
            pool.close()

    def test_switching_preview_preserves_a_recording_reader(self):
        operations = []
        captures = {
            index: SimpleNamespace(
                isOpened=lambda: True,
                set=lambda *args: True,
                read=lambda: (True, object()),
                release=lambda index=index: operations.append(("release", index)),
            )
            for index in (2, 4)
        }
        cv = self.fake_cv(None)
        cv.VideoCapture = lambda index, backend: captures[index]
        pool = CameraPool()
        with patch.dict(sys.modules, cv2=cv):
            pool.read(2)
            pool.readers[2] = (Mock(), threading.Event())
            pool.read(4)
            self.assertEqual(operations, [])
            self.assertIn(2, pool.handles)
            self.assertIn(2, pool.last_frames)
            pool.close()

    def test_latest_peek_does_not_wait_for_blocked_camera_and_rejects_stale_frames(self):
        entered, release = threading.Event(), threading.Event()
        first = object()
        reads = []

        def read():
            reads.append(1)
            if len(reads) > 1:
                entered.set()
                release.wait(2)
            return True, first

        capture = SimpleNamespace(
            isOpened=lambda: True, set=lambda *a: None, read=read, release=lambda: None
        )
        pool = CameraPool()
        with patch.dict(sys.modules, cv2=self.fake_cv(capture)):
            try:
                self.assertIs(pool.read(), first)
                pool.start_reader()
                self.assertTrue(entered.wait(1))
                started = time.monotonic()
                self.assertIs(pool.read_latest(), first)
                self.assertLess(time.monotonic() - started, 0.05)
                with pool.frame_lock:
                    pool.frame_times[0] = time.monotonic() - 1
                with self.assertRaisesRegex(TimeoutError, "stale"):
                    pool.read_latest()
            finally:
                release.set()
                pool.close()
        self.assertFalse(pool.handles or pool.readers or pool.last_frames)

    def test_live_preview_keeps_delivering_while_second_camera_opens(self):
        from concurrent.futures import ThreadPoolExecutor

        opening, release = threading.Event(), threading.Event()
        frame = SimpleNamespace(shape=(480, 640, 3))

        def open_device(index, backend):
            if index == 1:
                opening.set()
                release.wait(3)
            return SimpleNamespace(
                isOpened=lambda: True,
                set=lambda *a: True,
                read=lambda: (True, frame),
                release=lambda: None,
            )

        cv = self.fake_cv(None)
        cv.CAP_PROP_FPS = 7
        cv.VideoCapture = open_device
        cv.IMWRITE_JPEG_QUALITY = 1
        cv.imencode = lambda *args: (True, SimpleNamespace(tobytes=lambda: b"jpeg"))
        pool = CameraPool()
        with patch.dict(sys.modules, cv2=cv):
            requests = ThreadPoolExecutor(2)
            try:
                _, stamp = pool.preview_jpeg(0, [0], after=0, shared=False)
                second = requests.submit(pool.preview_jpeg, 1, [0, 1], after=0, shared=False)
                self.assertTrue(opening.wait(1))
                next_frame = requests.submit(
                    pool.preview_jpeg, 0, [0, 1], after=stamp, shared=False
                )
                data, fresh = next_frame.result(timeout=1)
                self.assertEqual(data, b"jpeg")
                self.assertGreater(fresh, stamp)
                release.set()
                self.assertEqual(second.result(timeout=1)[0], b"jpeg")
                pool.preview_jpeg(0, [0], after=fresh, shared=False)
                self.assertEqual(pool.preview_readers, {0})
            finally:
                release.set()
                requests.shutdown(wait=True)
                pool.close()

    def test_fast_preview_encodes_only_new_frames_and_preserves_capture(self):
        pool = CameraPool()
        pool.readers[2] = (Mock(is_alive=lambda: True), threading.Event())
        original = SimpleNamespace(shape=(1080, 1920, 3))
        pool.last_frames[2] = original
        pool.frame_times[2] = time.monotonic()
        cv = SimpleNamespace(
            resize=Mock(return_value="small"),
            imencode=Mock(return_value=(True, SimpleNamespace(tobytes=lambda: b"jpeg"))),
            IMWRITE_JPEG_QUALITY=1,
        )
        with patch.dict(sys.modules, cv2=cv):
            data, stamp = pool.preview_jpeg(2, [2], after=0, shared=True)
            self.assertEqual(data, b"jpeg")
            self.assertEqual(stamp, int(pool.frame_times[2] * 1_000_000))
            cv.resize.assert_called_once_with(original, (960, 540))
            self.assertIs(pool.last_frames[2], original)
            self.assertEqual(pool.preview_jpeg(2, [2], after=stamp, shared=True), (None, stamp))
            cv.imencode.assert_called_once()
            pool.frame_times[2] = time.monotonic() - 1
            with self.assertRaises(TimeoutError):
                pool.preview_jpeg(2, [2], after=0, shared=True)
        pool.close()

    def test_recording_preview_rejects_stale_reader_frames_without_waiting_for_device(self):
        pool = CameraPool()
        pool.readers[2] = (Mock(is_alive=lambda: True), threading.Event())
        pool.last_frames[2] = object()
        pool.frame_times[2] = 0
        cv = SimpleNamespace(
            imencode=Mock(return_value=(True, SimpleNamespace(tobytes=lambda: b"jpeg"))),
            IMWRITE_JPEG_QUALITY=1,
        )
        with patch.dict(sys.modules, cv2=cv), patch("camera.time.monotonic", return_value=61):
            with self.assertRaisesRegex(TimeoutError, "stale"):
                pool.cached_jpeg(2)
        cv.imencode.assert_not_called()
        pool.close()

    def test_repeated_capture_failures_are_bounded_and_visible(self):
        read = Mock(return_value=(False, None))
        released, opened = [], []
        capture = SimpleNamespace(
            isOpened=lambda: True,
            set=lambda *a: None,
            read=read,
            release=lambda: released.append(1),
        )
        cv = self.fake_cv(capture)
        cv.VideoCapture = lambda *args: opened.append(1) or capture
        pool = CameraPool()
        with (
            patch.dict(sys.modules, cv2=cv),
            patch("camera.READER_RECOVERY_SECONDS", 0.8),
        ):
            pool.start_reader()
            thread = pool.readers[0][0]
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            # It tried to reopen the camera before giving up, then said so.
            self.assertGreater(len(opened), 1)
            with self.assertRaisesRegex(RuntimeError, "Camera capture failed"):
                pool.read_latest()
            pool.close()
        self.assertEqual(len(released), len(opened))

    def test_a_camera_that_resets_is_reopened_and_its_reader_continues(self):
        """The gripper camera stopped returning frames as the arm swung; every later run
        failed until the service restarted."""
        state = {"reads": 0, "opened": 0}

        def read():
            state["reads"] += 1
            # The first handle dies after a few frames; a reopened one works.
            if state["opened"] == 1 and state["reads"] > 3:
                return False, None
            return True, object()

        capture = SimpleNamespace(
            isOpened=lambda: True, set=lambda *a: None, read=read, release=lambda: None
        )
        cv = self.fake_cv(capture)

        def open_capture(*args):
            state["opened"] += 1
            return capture

        cv.VideoCapture = open_capture
        pool = CameraPool()
        with patch.dict(sys.modules, cv2=cv):
            pool.start_reader()
            deadline = time.monotonic() + 3
            while state["opened"] < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.1)
            self.assertEqual(state["opened"], 2)
            self.assertTrue(pool.readers[0][0].is_alive())
            frame = pool.read_latest(0, max_age=0.5)
            self.assertIsNotNone(frame)
            pool.close()

    def test_close_during_capture_does_not_reopen_or_publish_an_old_frame(self):
        entered, release = threading.Event(), threading.Event()
        opened = []

        def read():
            entered.set()
            release.wait(2)
            return True, object()

        capture = SimpleNamespace(
            isOpened=lambda: True, set=lambda *a: None, read=read, release=lambda: None
        )
        cv = self.fake_cv(capture)
        cv.VideoCapture = lambda *args: opened.append(1) or capture
        pool = CameraPool()
        with patch.dict(sys.modules, cv2=cv):
            pool.start_reader()
            self.assertTrue(entered.wait(1))
            close = threading.Thread(target=pool.close)
            close.start()
            deadline = time.monotonic() + 1
            while pool.readers and time.monotonic() < deadline:
                time.sleep(0.001)
            release.set()
            close.join(timeout=2)
            self.assertFalse(close.is_alive())
        self.assertEqual(opened, [1])
        self.assertFalse(pool.handles or pool.last_frames)

    def test_slow_preview_consumes_latest_frame_instead_of_replaying_device_queue(self):
        from queue import Empty, Full, Queue

        frames = Queue(maxsize=4)
        stopped = threading.Event()

        def sensor():
            while not stopped.is_set():
                try:
                    frames.put_nowait(time.monotonic())
                except Full:
                    pass  # A full USB buffer retains old frames until dequeued.
                stopped.wait(0.005)

        def read():
            try:
                return True, frames.get(timeout=1)
            except Empty:
                return False, None

        capture = SimpleNamespace(
            isOpened=lambda: True, set=lambda *a: None, read=read, release=lambda: None
        )
        cv = self.fake_cv(capture)
        cv.IMWRITE_JPEG_QUALITY = 1
        cv.imencode = lambda ext, frame, options: (
            True,
            SimpleNamespace(tobytes=lambda: str(frame).encode()),
        )
        pool = CameraPool()
        producer = threading.Thread(target=sensor)
        producer.start()
        try:
            with patch.dict(sys.modules, cv2=cv):
                pool.jpeg()
                # A slow or hidden browser must not slow down device capture.
                time.sleep(0.2)
                captured = float(pool.jpeg())
                self.assertLess(time.monotonic() - captured, 0.08)
                self.assertGreater(len(pool.capture_times[0]), 15)
        finally:
            stopped.set()
            producer.join(timeout=1)
            pool.close()
        self.assertFalse(pool.readers or pool.preview_readers or pool.handles)

    def test_preview_switch_closes_unused_reader_but_keeps_recording_owner(self):
        pool = CameraPool()
        closed = []
        for index in (2, 4):
            pool.handles[index] = SimpleNamespace(release=lambda i=index: closed.append(i))
            pool.readers[index] = (Mock(is_alive=lambda: True), threading.Event())
            pool.preview_readers.add(index)
        # Recording adopts an existing preview reader without opening it again.
        original = pool.readers[2]
        pool.start_reader(2)
        self.assertIs(pool.readers[2], original)
        with patch.object(pool, "cached_jpeg", return_value=b"jpeg"):
            self.assertEqual(pool.jpeg(2), b"jpeg")
        self.assertEqual(closed, [4])
        self.assertEqual(set(pool.readers), {2})
        self.assertFalse(pool.preview_readers)
        pool.close()

    def test_preview_does_not_dequeue_alongside_an_existing_reader(self):
        pool = CameraPool()
        pool.readers[2] = (Mock(is_alive=lambda: True), threading.Event())
        pool.preview_readers.add(2)
        with (
            patch.object(pool, "read") as read,
            patch.object(pool, "cached_jpeg", return_value=b"latest") as latest,
        ):
            self.assertEqual(pool.jpeg(2), b"latest")
        read.assert_not_called()
        latest.assert_called_once_with(2)
        pool.close()

    def test_ai_timed_capture_still_uses_a_fresh_read_and_reports_host_bounds(self):
        pool = CameraPool()
        image = object()
        cv = SimpleNamespace(
            imencode=lambda *args: (True, SimpleNamespace(tobytes=lambda: b"jpeg")),
            IMWRITE_JPEG_QUALITY=1,
        )
        with (
            patch.dict(sys.modules, cv2=cv),
            patch.object(pool, "read", return_value=image) as read,
        ):
            result = pool.capture_timed(2)
        read.assert_called_once_with(2)
        self.assertFalse(result["image_sensor_timestamp_verified"])
        self.assertLessEqual(result["read_start_monotonic_ns"], result["read_end_monotonic_ns"])


class RecordingIsolationTests(unittest.TestCase):
    setUp = fixtures.SafetyTests.setUp
    tearDown = fixtures.SafetyTests.tearDown
    start = fixtures.SafetyTests.start

    def writer(self):
        return SimpleNamespace(
            episode_active=True,
            fps=10,
            finalized=False,
            actual_fps=None,
            id="test",
            frames=3,
            episodes=[],
            add_frame=Mock(),
        )

    def test_waiting_recording_keeps_both_readers_beyond_preview_idle_timeout(self):
        pool = CameraPool()
        frames = {index: object() for index in (2, 4, 6)}
        released = []
        for index, frame in frames.items():
            pool.handles[index] = SimpleNamespace(release=lambda i=index: released.append(i))
            pool.last_used[index] = 0
            pool.last_frames[index] = frame
            pool.frame_times[index] = 61
        for index in (2, 4):
            pool.readers[index] = (Mock(is_alive=lambda: True), threading.Event())
        self.lab.camera = pool
        self.lab.camera_index = 2
        self.lab.camera_indices = [2, 4]
        self.lab.writer = self.writer()
        self.lab.writer.episode_active = False
        original = self.lab.finished
        self.lab.finished = Mock(is_set=lambda: False, wait=lambda timeout: True)
        try:
            with patch.object(self.lab, "_tick"), patch("camera.time.monotonic", return_value=61):
                self.lab._loop()
                self.assertEqual(released, [6])
                for index in (2, 4):
                    self.assertIs(pool.read_latest(index), frames[index])
                # Finalization releases ownership; idle cleanup can reclaim both devices.
                self.lab.writer.finalized = True
                pool.last_used.update({2: 0, 4: 0})
                self.lab._loop()
                self.assertEqual(set(released), {2, 4, 6})
                self.assertFalse(pool.readers or pool.handles)
        finally:
            self.lab.finished = original

    def test_recording_preparation_is_not_interrupted_by_idle_cleanup(self):
        self.lab.recording_io = True
        self.lab.camera.close_idle = Mock()
        original = self.lab.finished
        self.lab.finished = Mock(is_set=lambda: False, wait=lambda timeout: True)
        try:
            with patch.object(self.lab, "_tick"):
                self.lab._loop()
            self.lab.camera.close_idle.assert_not_called()
        finally:
            self.lab.finished = original
            self.lab.recording_io = False

    def test_capture_failure_pauses_recording_and_keeps_control_until_explicit_stop(self):
        self.start()
        writer = self.writer()
        self.lab.writer = writer
        writer.add_frame.side_effect = OSError("disk full")
        self.lab._tick()
        self.assertFalse(writer.episode_active)
        self.assertIn("disk full", self.lab.status()["recording"]["error"])
        self.assertEqual(self.lab.mode, "manual")
        self.assertTrue(self.lab.torque)
        self.assertIsNone(self.lab.diagnostics.snapshot()["last_stop"])
        self.lab._tick()
        writer.add_frame.assert_called_once()
        self.lab.stop()
        self.assertFalse(self.lab.torque or self.buses[-1].opened)

    def test_stop_does_not_wait_for_a_blocked_image_writer(self):
        entered, release = threading.Event(), threading.Event()

        def write(image, path):
            entered.set()
            release.wait(2)

        images = AsyncImageWriter(write=write)
        try:
            self.start()
            self.lab.writer = self.writer()
            images.save_image(Image(1), Path("blocked.png"))
            self.assertTrue(entered.wait(1))
            started = time.monotonic()
            self.lab.stop()
            self.assertLess(time.monotonic() - started, 0.2)
            self.assertFalse(self.lab.torque or self.buses[-1].opened)
        finally:
            release.set()
            images.stop(ignore_error=True)

    def test_control_cycle_accounts_for_work_time_and_does_not_accumulate_catchup_commands(self):
        for work, expected_wait in ((0.01, 0.015), (0.04, 0.0)):
            with self.subTest(work=work):
                clock = [0.0]
                waits = []

                class Finished:
                    done = False

                    def is_set(self):
                        return self.done

                    def set(self):
                        self.done = True

                    def wait(self, timeout):
                        waits.append(timeout)
                        clock[0] += timeout
                        self.done = len(waits) >= 3
                        return self.done

                def tick():
                    clock[0] += work

                original = self.lab.finished
                self.lab.finished = Finished()
                try:
                    with (
                        patch.object(self.lab, "_tick", side_effect=tick),
                        patch("server.time", SimpleNamespace(monotonic=lambda: clock[0])),
                    ):
                        self.lab._loop()
                finally:
                    self.lab.finished = original
                self.assertEqual(len(waits), 3)
                for delay in waits:
                    self.assertAlmostEqual(delay, expected_wait)

    def test_stale_recording_frame_does_not_become_a_motor_fault(self):
        self.start()
        writer = self.writer()
        self.lab.writer = writer
        self.lab.camera_index = 0
        self.lab.camera.read = Mock(side_effect=AssertionError("fresh camera I/O in motor loop"))
        self.lab.camera.read_latest = Mock(side_effect=TimeoutError("stale frame"))
        self.lab._tick()
        self.assertTrue(self.lab.torque)
        self.assertFalse(writer.episode_active)
        self.lab.camera.read.assert_not_called()
        writer.add_frame.assert_not_called()
        self.assertIn("stale frame", self.lab.recording_error)
        events = self.lab.diagnostics.snapshot(full=True)["events"]
        self.assertEqual(sum(e["event"] == "recording_paused" for e in events), 1)


if __name__ == "__main__":
    unittest.main()
