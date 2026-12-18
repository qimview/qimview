import unittest
import base64
import json
import os
import runpy
import tempfile
import gc
import shutil
import subprocess
import weakref
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest

from qimview.image_viewers.multi_view import MultiView, ViewerType
from qimview.image_viewers.gl_image_viewer_base import GLImageViewerBase
from qimview.video_player.video_player_av import VideoPlayerAV
from qimview.video_player.video_player_base import VideoPlayerBase
from qimview.video_player.video_scheduler import VideoScheduler
from qimview.video_player import video_player_config
from qimview.video_player.video_frame_provider_cpp import VideoFrameProviderCpp
from qimview.video_player.video_frame_buffer_cpp import VideoFrameBufferCpp
from qimview.video_player.video_frame import VideoFrame
from qimview.utils.viewer_image import ViewerImage
import decode_video_py as decode_lib


class ZeroCopyFrameTests(unittest.TestCase):
    def test_ffmpeg_frame_reference_survives_decoder_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'frames.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MJPEG video')
            for value in (20, 60, 100, 140, 180):
                writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
            writer.release()
            decoder = decode_lib.VideoDecoder(2)
            self.assertTrue(decoder.open(path, None, 0, 1, 'FRAME', False))
            self.assertEqual(decoder.nextFrame(), 0)
            frame = decoder.getFrame().clone()
            pts = frame.pts
            pixels = bytes(frame.getData(0, 32, frame.getLinesize(0)))
            for _ in range(3):
                self.assertEqual(decoder.nextFrame(), 0)
            self.assertNotEqual(decoder.getFrame().pts, pts)
            self.assertEqual(frame.pts, pts)
            self.assertEqual(bytes(frame.getData(0, 32, frame.getLinesize(0))), pixels)
            del decoder
            gc.collect()
            self.assertEqual(frame.pts, pts)
            self.assertEqual(bytes(frame.getData(0, 32, frame.getLinesize(0))), pixels)

    def test_hardware_frame_is_owned_only_in_zero_copy_mode(self):
        decoder = MagicMock()
        frame = decoder.getFrame.return_value
        buffer = VideoFrameBufferCpp(decoder)
        for zero_copy, hardware, should_clone in ((True, True, True), (True, False, False),
                                                   (False, True, False)):
            with self.subTest(zero_copy=zero_copy, hardware=hardware):
                decoder.reset_mock()
                decoder.nextFrame.return_value = 0
                decoder.useHw.return_value = hardware
                with patch('qimview.video_player.video_frame_buffer_cpp._HW_ZERO_COPY', zero_copy):
                    result = buffer.decodeNextFrame()
                self.assertIs(result, frame.clone.return_value if should_clone else frame)
                decoder.nextFrame.assert_called_once_with(convert=not zero_copy)
                self.assertEqual(frame.clone.call_count, int(should_clone))

    def test_iosurface_image_retains_frame(self):
        frame = MagicMock()
        frame.getFormat.return_value = decode_lib.AVPixelFormat.AV_PIX_FMT_VIDEOTOOLBOX
        frame.getLinesizeAll.return_value = []
        frame.getShape.return_value = (64, 128)
        frame.getIOSurface.return_value = 123
        frame_ref = weakref.ref(frame)
        with patch.object(VideoFrame, 'videotoolbox_is_10bit', return_value=False):
            image = VideoFrame(frame)._libFrameToViewer()
        del frame
        gc.collect()
        self.assertIsNotNone(frame_ref())
        self.assertTrue(image.ioSurfaceMode())
        self.assertEqual(image.shape, (64, 128))
        del image
        gc.collect()
        self.assertIsNone(frame_ref())

    def test_iosurface_draw_finishes_before_return(self):
        surface = ViewerImage()
        surface.setIOSurface(123, 128, 64)
        normal = ViewerImage(np.zeros((64, 128), dtype=np.uint8))
        for image, reference, should_finish in ((surface, None, True), (normal, surface, True),
                                                  (normal, None, False)):
            with self.subTest(surface=image.ioSurfaceMode(), reference=reference is not None):
                viewer = MagicMock()
                viewer.isValid.return_value = True
                viewer.isVisible.return_value = True
                viewer.trace_calls = False
                viewer._image = image
                viewer._image_ref = reference
                viewer._show_text = False
                viewer.show_histogram = False
                viewer.show_cursor = False
                viewer._show_overlap = False
                viewer.gl_paint_callbacks = {}
                viewer.gl_nonnative_paint_callbacks = {}
                with patch('qimview.image_viewers.gl_image_viewer_base.QtGui.QPainter'), \
                     patch('qimview.image_viewers.gl_image_viewer_base.gl') as gl:
                    GLImageViewerBase.paintAll(viewer, make_current=False)
                self.assertEqual(gl.glFinish.call_count, int(should_finish))

    def test_paint_retains_replaced_surface_until_gpu_finishes(self):
        viewer = MagicMock()
        viewer.isValid.return_value = True
        viewer.trace_calls = False
        viewer._image = ViewerImage()
        viewer._image.setIOSurface(123, 128, 64)
        image_ref = weakref.ref(viewer._image)
        viewer._image_ref = None
        viewer._show_text = False
        viewer.show_histogram = False
        viewer.show_cursor = False
        viewer._show_overlap = False
        viewer.gl_nonnative_paint_callbacks = {}
        viewer.gl_paint_callbacks = {'replace': lambda _: setattr(viewer, '_image', None)}
        with patch('qimview.image_viewers.gl_image_viewer_base.QtGui.QPainter'), \
             patch('qimview.image_viewers.gl_image_viewer_base.gl') as gl:
            gl.glFinish.side_effect = lambda: self.assertIsNotNone(image_ref())
            GLImageViewerBase.paintAll(viewer, make_current=False)
            gl.glFinish.assert_called_once()
        gc.collect()
        self.assertIsNone(image_ref())


class ComparisonPlayer:
    def __init__(self):
        self.audio_enabled = True

    def set_audio_enabled(self, enabled):
        self.audio_enabled = enabled


class ComparisonOwner:
    def __init__(self, filters_widget):
        self.filters_widget = filters_widget
        self._compare_players = []
        self._compare_timeshift = []
        self.position_updates = 0

    def _position_controls_overlay(self):
        self.position_updates += 1


class VideoFilterControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.player = VideoPlayerBase()
        self.panel = self.player.filters_widget

    def tearDown(self):
        self.player.close()

    def test_timeline_click_seeks_to_clicked_position(self):
        self.player.resize(800, 400)
        self.player.show()
        self.app.processEvents()
        slider = self.player.play_position_gui
        slider.setRange(0, 100)
        slider.setValue(50)
        changes = MagicMock()
        slider.valueChanged.connect(changes)
        QTest.mouseClick(slider, QtCore.Qt.MouseButton.LeftButton,
                         pos=QtCore.QPoint(slider.width() - 1, slider.height() // 2))
        self.assertEqual(slider.value(), 100)
        QTest.mouseClick(slider, QtCore.Qt.MouseButton.LeftButton,
                         pos=QtCore.QPoint(0, slider.height() // 2))
        self.assertEqual(slider.value(), 0)
        self.assertEqual(changes.call_count, 2)
        slider.setInvertedAppearance(True)
        slider.setValue(50)
        QTest.mouseClick(slider, QtCore.Qt.MouseButton.LeftButton,
                 pos=QtCore.QPoint(0, slider.height() // 2))
        self.assertEqual(slider.value(), 100)
        QTest.mouseClick(slider, QtCore.Qt.MouseButton.LeftButton,
                 pos=QtCore.QPoint(slider.width() - 1, slider.height() // 2))
        self.assertEqual(slider.value(), 0)

    def test_timeline_preview_ignores_transient_leave_after_fullscreen(self):
        window = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(window)
        layout.addWidget(self.player)
        window.resize(800, 400)
        window.show()
        self.app.processEvents()
        slider = self.player.play_position_gui
        slider.set_preview_source('preview.mp4')
        previous_cursor = QtGui.QCursor.pos()
        try:
            self.assertTrue(self.player.widget._fullscreen.enter_fullscreen(self.player.widget))
            self.app.processEvents()
            self.assertTrue(self.player.widget._fullscreen.exit_fullscreen(self.player.widget))
            self.app.processEvents()
            point = slider.mapToGlobal(slider.rect().center())
            QtGui.QCursor.setPos(point)
            slider._preview.hover(1.0, point.x())
            self.app.sendEvent(slider, QtCore.QEvent(QtCore.QEvent.Type.Leave))
            self.assertTrue(slider._preview._popup.isVisible())
            QtGui.QCursor.setPos(window.mapToGlobal(QtCore.QPoint(0, 0)))
            self.app.sendEvent(slider, QtCore.QEvent(QtCore.QEvent.Type.Leave))
            self.assertFalse(slider._preview._popup.isVisible())
        finally:
            slider.stop_preview()
            QtGui.QCursor.setPos(previous_cursor)
            self.player.setParent(None)
            window.close()

    def test_fullscreen_window_remains_owned_by_main_window(self):
        window = QtWidgets.QMainWindow()
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.addWidget(self.player)
        window.setCentralWidget(content)
        window.resize(800, 400)
        window.show()
        window.activateWindow()
        self.app.processEvents()
        try:
            self.assertTrue(self.player.widget._fullscreen.enter_fullscreen(self.player.widget))
            self.app.processEvents()
            self.assertIs(self.player.widget.windowHandle().transientParent(), window.windowHandle())
            self.assertTrue(self.player.widget._fullscreen.exit_fullscreen(self.player.widget))
        finally:
            self.player.widget._fullscreen.exit_fullscreen(self.player.widget)
            self.player.setParent(None)
            window.close()

    def test_preview_decoder_keeps_playback_decoder_position(self):
        from qimview.video_player.timeline_preview_worker import PreviewDecoder
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'preview.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MJPEG video')
            for value in (20, 60, 100, 140, 180):
                writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
            writer.release()
            playback = decode_lib.VideoDecoder(2)
            self.assertTrue(playback.open(path, None, 0, 1, 'FRAME', False))
            self.assertEqual(playback.nextFrame(), 0)
            playback_pts = playback.getFrame().pts
            preview = PreviewDecoder(path, 0)
            first_time, first_image = preview.decode(0.0)
            later_time, later_image = preview.decode(0.6)
            self.assertLessEqual(first_time, later_time)
            self.assertNotEqual(first_image, later_image)
            self.assertFalse(QtGui.QImage.fromData(later_image).isNull())
            self.assertEqual(playback.getFrame().pts, playback_pts)
            del preview, playback

    def test_preview_decoder_seeks_to_requested_frame(self):
        from qimview.video_player.timeline_preview_worker import PreviewDecoder
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'keyframes.mp4')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 64))
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MPEG-4 video')
            for value in range(40):
                writer.write(np.full((64, 64, 3), value * 5, dtype=np.uint8))
            writer.release()
            preview = PreviewDecoder(path, 0)
            try:
                timestamp, image = preview.decode(2.2)
                self.assertAlmostEqual(timestamp, 2.2, places=2)
                self.assertFalse(QtGui.QImage.fromData(image).isNull())
            finally:
                del preview

    def test_timeline_precomputes_and_refines_hover_preview(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cached-preview.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MJPEG video')
            for value in range(20):
                writer.write(np.full((32, 32, 3), value * 10, dtype=np.uint8))
            writer.release()
            slider = self.player.play_position_gui
            preview = slider._preview
            slider.set_preview_source(path)
            count_patch = patch.object(video_player_config.VideoConfig, 'timeline_preview_count', 10)
            count_patch.start()
            self.addCleanup(count_patch.stop)
            slider.precompute_previews(3.8)
            try:
                for _ in range(200):
                    if len(preview._cache) == 10:
                        break
                    QTest.qWait(25)
                self.assertEqual(len(preview._cache), 10)
                self.assertEqual(list(preview._cache), [3.8 * i / 9 for i in range(10)])
                self.player.show()
                self.app.processEvents()
                preview.hover(1.2, slider.mapToGlobal(slider.rect().center()).x())
                closest = min(preview._cache, key=lambda value: abs(value - 1.2))
                cached_time, cached_image = preview._cache[closest]
                self.assertEqual(preview._image.pixmap().toImage(), cached_image)
                self.assertNotAlmostEqual(cached_time, 1.2, places=2)
                serial = preview._serial
                preview.hover(1.2, 0)
                self.assertEqual(preview._serial, serial)
                for _ in range(200):
                    if preview._exact_serial == serial:
                        break
                    QTest.qWait(25)
                self.assertEqual(preview._exact_serial, serial)
                pixel = preview._image.pixmap().toImage().pixelColor(16, 16)
                self.assertLess(abs(pixel.red() - 60), 10)
                preview.hide()
                self.assertFalse(preview._popup.isVisible())
                slider.precompute_previews(3.8)
                self.assertTrue(preview._inflight)
                slider.set_preview_source(path + '.other')
                self.assertFalse(preview._cache)
                self.assertIsNone(preview._process)
                QTest.qWait(50)
                self.assertFalse(preview._cache)
            finally:
                slider.stop_preview()

    def test_timeline_preview_count_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'qimview.cfg')
            with patch('os.path.expanduser', return_value=path):
                result = runpy.run_path(video_player_config.__file__)
                self.assertEqual(result['VideoConfig'].timeline_preview_count, 10)
                with open(path, 'w', encoding='utf-8') as config:
                    config.write('[VIDEOPLAYER]\n')
                result = runpy.run_path(video_player_config.__file__)
                self.assertEqual(result['VideoConfig'].timeline_preview_count, 10)
                for value, expected in (('0', 0), ('1', 1), ('4', 4)):
                    with self.subTest(value=value):
                        with open(path, 'w', encoding='utf-8') as config:
                            config.write(f'[VIDEOPLAYER]\ntimeline_preview_count = {value}\n')
                        result = runpy.run_path(video_player_config.__file__)
                        self.assertEqual(result['VideoConfig'].timeline_preview_count, expected)
                for value in ('-1', 'invalid'):
                    with self.subTest(value=value):
                        with open(path, 'w', encoding='utf-8') as config:
                            config.write(f'[VIDEOPLAYER]\ntimeline_preview_count = {value}\n')
                        with self.assertRaises(ValueError):
                            runpy.run_path(video_player_config.__file__)

    def test_timeline_precompute_uses_configured_count(self):
        slider = self.player.play_position_gui
        preview = slider._preview
        for count, positions in ((0, []), (1, [5.0]), (3, [0.0, 5.0, 10.0])):
            with self.subTest(count=count):
                slider.set_preview_source('preview.mp4')
                with patch.object(video_player_config.VideoConfig, 'timeline_preview_count', count), \
                     patch.object(preview, '_start_process') as start, \
                     patch.object(preview, '_send_pending'):
                    slider.precompute_previews(10.0)
                    self.assertEqual(preview._cache_positions, positions)
                    self.assertEqual(start.call_count, int(count > 0))
                    if count == 0:
                        preview.hover(4.0, 0)
                        preview._timer.stop()
                        preview._request()
                        self.assertEqual(preview._pending['position'], 4.0)
                        start.assert_called_once()
                preview.stop()

    def test_timeline_hover_requests_take_priority_over_precomputation(self):
        slider = self.player.play_position_gui
        preview = slider._preview
        slider.set_preview_source('preview.mp4')
        process = MagicMock()
        process.state.return_value = QtCore.QProcess.ProcessState.Running
        preview._process = process
        preview._cache_positions = [0.0, 10.0]
        image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB32)
        image.fill(QtGui.QColor('red'))
        data = QtCore.QByteArray()
        buffer = QtCore.QBuffer(data)
        self.assertTrue(buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly))
        self.assertTrue(image.save(buffer, 'PNG'))
        encoded = base64.b64encode(bytes(data)).decode('ascii')

        def deliver(request_id, timestamp):
            result = {'id': request_id, 'timestamp': timestamp, 'image': encoded}
            line = preview._RESULT_PREFIX + json.dumps(result) + '\n'
            process.canReadLine.side_effect = [True, False]
            process.readLine.return_value = QtCore.QByteArray(line.encode())
            with patch.object(preview, 'sender', return_value=process):
                preview._read_output()

        try:
            preview._send_pending()
            preview.hover(4.0, 0)
            preview._timer.stop()
            preview._request()
            deliver(-1, 0.0)
            self.assertIn(0.0, preview._cache)
            self.assertEqual(preview._inflight_request['position'], 4.0)
            old_serial = preview._serial
            preview.hover(8.0, 0)
            preview._timer.stop()
            preview._request()
            deliver(old_serial, 4.0)
            self.assertIsNone(preview._exact_serial)
            self.assertEqual(preview._inflight_request['position'], 8.0)
            deliver(preview._serial, 8.0)
            self.assertEqual(preview._exact_serial, preview._serial)
            self.assertEqual(preview._inflight_request['position'], 10.0)
            deliver(-1, 10.0)
            self.assertEqual(preview._exact_serial, preview._serial)
            self.assertEqual(preview._time.text(), '0:08')
        finally:
            preview._process = None
            preview.stop()

    def test_preview_decoder_decodes_past_keyframe(self):
        from qimview.video_player.timeline_preview_worker import PreviewDecoder
        planes = [np.full((8, 8), 100, dtype=np.uint8),
                  np.full((4, 4), 128, dtype=np.uint8),
                  np.full((4, 4), 128, dtype=np.uint8)]
        frames = []
        for pts in (0, 1, 2):
            frame = MagicMock()
            frame.pts = pts
            frame.getShape.return_value = (8, 8)
            frame.getFormat.return_value = decode_lib.AVPixelFormat.AV_PIX_FMT_YUV420P
            frame.getLinesize.side_effect = lambda index: planes[index].strides[0]
            frame.getData.side_effect = lambda index, height, width: memoryview(planes[index])
            frames.append(frame)
        decoder = PreviewDecoder.__new__(PreviewDecoder)
        decoder.time_base = 1.0
        decoder.decoder = MagicMock()
        decoder.decoder.seek.return_value = True
        decoder.decoder.nextFrame.return_value = 0
        decoder.decoder.getFrame.side_effect = frames
        timestamp, image = decoder.decode(1.5)
        self.assertEqual(timestamp, 2.0)
        self.assertEqual(decoder.decoder.nextFrame.call_count, 3)
        self.assertFalse(QtGui.QImage.fromData(image).isNull())

    def test_preview_decoder_handles_padded_color_formats(self):
        from qimview.video_player.timeline_preview_worker import PreviewDecoder
        formats = decode_lib.AVPixelFormat
        for pixel_format, dtype, luma, chroma, interlaced, is_422 in (
            (formats.AV_PIX_FMT_YUV420P, np.uint8, 100, 128, False, False),
            (formats.AV_PIX_FMT_YUV422P, np.uint8, 100, 128, False, True),
            (formats.AV_PIX_FMT_NV12, np.uint8, 100, 128, True, False),
            (formats.AV_PIX_FMT_YUV420P10LE, np.uint16, 400, 512, False, False),
            (formats.AV_PIX_FMT_P010LE, np.uint16, 400 << 6, 512 << 6, True, False),
        ):
            with self.subTest(pixel_format=pixel_format):
                chroma_height = 8 if is_422 else 4
                planes = [np.full((8, 16), luma, dtype=dtype)]
                if interlaced:
                    planes.append(np.full((chroma_height, 16), chroma, dtype=dtype))
                else:
                    planes.extend(np.full((chroma_height, 8), chroma, dtype=dtype) for _ in range(2))
                frame = MagicMock()
                frame.pts = 0
                frame.getShape.return_value = (8, 8)
                frame.getFormat.return_value = pixel_format
                frame.getLinesize.side_effect = lambda index: planes[index].strides[0]
                frame.getData.side_effect = lambda index, height, width: memoryview(planes[index])
                decoder = PreviewDecoder.__new__(PreviewDecoder)
                decoder.time_base = 1.0
                decoder.decoder = MagicMock()
                decoder.decoder.seek.return_value = True
                decoder.decoder.nextFrame.return_value = 0
                decoder.decoder.getFrame.return_value = frame
                _, encoded = decoder.decode(0)
                image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, (8, 8, 3))
                self.assertGreater(float(image.mean()), 60)
                self.assertLess(float(image.mean()), 130)

    def test_preview_decoder_selects_video_stream(self):
        from qimview.video_player.timeline_preview_worker import PreviewDecoder
        ffmpeg = shutil.which('ffmpeg')
        if ffmpeg is None:
            self.skipTest('ffmpeg executable unavailable')
        with tempfile.TemporaryDirectory() as directory:
            inputs = []
            for index, color in enumerate(((0, 0, 220), (0, 220, 0))):
                path = os.path.join(directory, f'input{index}.avi')
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 64))
                if not writer.isOpened():
                    self.skipTest('OpenCV cannot create an MJPEG video')
                for _ in range(5):
                    writer.write(np.full((64, 64, 3), color, dtype=np.uint8))
                writer.release()
                inputs.append(path)
            combined = os.path.join(directory, 'streams.mkv')
            subprocess.run([ffmpeg, '-v', 'error', '-i', inputs[0], '-i', inputs[1],
                            '-map', '0:v:0', '-map', '1:v:0', '-c', 'copy', combined],
                           check=True, capture_output=True)
            preview = PreviewDecoder(combined, 1)
            try:
                _, encoded = preview.decode(0.0)
                image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertGreater(float(image[:, :, 1].mean()), float(image[:, :, 2].mean()) + 100)
            finally:
                del preview

    def test_timeline_click_seeks_while_playing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'seek.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 25, (64, 64))
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MJPEG video')
            for value in range(100):
                writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
            writer.release()
            player = VideoPlayerAV(use_decode_video_py=True, codec='cpu')
            player._audio_enabled = False
            provider = player.frame_provider
            try:
                player.set_video(path)
                with patch.object(video_player_config.VideoConfig, 'timeline_preview_count', 10):
                    player.init_video_av()
                self.assertIsNotNone(player.play_position_gui._preview._process)
                provider.set_time(0.0)
                player.resize(800, 400)
                player.show()
                self.app.processEvents()
                player.scheduler.set_players([player])
                with patch.object(player.scheduler, '_display_remaining_frames'), \
                     patch.object(player, 'display_frame'):
                    player.scheduler.play()
                    slider = player.play_position_gui
                    QTest.mouseClick(slider, QtCore.Qt.MouseButton.LeftButton,
                                     pos=QtCore.QPoint(3 * slider.width() // 4, slider.height() // 2))
                    self.assertTrue(player.scheduler.is_running)
                    self.assertTrue(provider.playing)
                    self.assertGreater(provider.get_time(), 2.0)
                    self.assertLess(abs(provider.get_time() - player.play_position), 0.1)
                    timeline = player._audio_timeline
                    timeline.set_source(path, 0, provider._duration, True)
                    timeline.set_waveform([(-0.5, 0.5)])
                    timeline.show()
                    self.app.processEvents()
                    rect = timeline._timeline_rect()
                    point = QtCore.QPoint(rect.left() + rect.width() // 4, rect.center().y())
                    QTest.mousePress(timeline, QtCore.Qt.MouseButton.LeftButton, pos=point)
                    self.assertFalse(player.scheduler.is_running)
                    QTest.mouseRelease(timeline, QtCore.Qt.MouseButton.LeftButton, pos=point)
                    self.assertTrue(player.scheduler.is_running)
                    self.assertTrue(provider.playing)
                    self.assertLess(abs(provider.get_time() - player.play_position), 0.1)
                    self.assertLess(provider.get_time(), 1.5)
            finally:
                player.scheduler.pause()
                player.close()
                provider._frame = None
                provider._frame_buffer = None
                provider._video_stream = None
                provider._container = None
                player._container = None

    def test_timeline_hover_shows_preview_without_seeking(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'hover.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MJPEG video')
            for value in (20, 60, 100, 140, 180):
                writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
            writer.release()
            window = QtWidgets.QMainWindow()
            splitter = QtWidgets.QSplitter()
            tabs = QtWidgets.QTabWidget()
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            with patch('qimview.video_player.video_player_av.VideoFrameProviderCpp'):
                player = VideoPlayerAV(page, use_decode_video_py=True)
            layout.addWidget(player)
            tabs.addTab(page, 'Video')
            splitter.addWidget(QtWidgets.QWidget())
            splitter.addWidget(tabs)
            splitter.setSizes([200, 600])
            window.setCentralWidget(splitter)
            player.set_video(path)
            slider = player.play_position_gui
            slider.blockSignals(True)
            slider.setRange(0, 8000)
            slider.setValue(1000)
            slider.blockSignals(False)
            window.resize(800, 400)
            window.show()
            self.app.processEvents()
            try:
                point = QtCore.QPoint(slider.width() // 2, slider.height() // 2)
                event = QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove, QtCore.QPointF(point),
                    QtCore.QPointF(slider.mapToGlobal(point)), QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                )
                self.app.sendEvent(slider, event)
                self.assertIs(slider._preview._popup.windowHandle().transientParent(),
                              slider.window().windowHandle())
                for _ in range(100):
                    pixmap = slider._preview._image.pixmap()
                    if pixmap is not None and not pixmap.isNull():
                        break
                    QTest.qWait(50)
                self.assertTrue(slider._preview._popup.isVisible())
                self.assertIsNotNone(slider._preview._image.pixmap())
                self.assertFalse(slider._preview._image.pixmap().isNull())
                self.assertEqual(slider.value(), 1000)
                global_x = slider.mapToGlobal(point).x()
                slider._preview.hover(0.6, global_x)
                slider._preview._timer.stop()
                slider._preview._request()
                self.assertTrue(slider._preview._inflight)
                slider._preview.hover(0.2, global_x)
                slider._preview._timer.stop()
                slider._preview._request()
                for _ in range(100):
                    pixmap = slider._preview._image.pixmap()
                    if pixmap is not None and not pixmap.isNull():
                        break
                    QTest.qWait(50)
                self.assertFalse(slider._preview._image.pixmap().isNull())
                pixel = slider._preview._image.pixmap().toImage().pixelColor(16, 16)
                self.assertLess(pixel.red(), 90)
                self.assertTrue(player.widget._fullscreen.enter_fullscreen(player.widget))
                self.app.processEvents()
                point = QtCore.QPoint(slider.width() // 2, slider.height() // 2)
                event = QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove, QtCore.QPointF(point),
                    QtCore.QPointF(slider.mapToGlobal(point)), QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                )
                self.app.sendEvent(slider, event)
                self.assertIs(slider._preview._popup.windowHandle().transientParent(),
                              slider.window().windowHandle())
                for _ in range(100):
                    pixmap = slider._preview._image.pixmap()
                    if pixmap is not None and not pixmap.isNull():
                        break
                    QTest.qWait(50)
                self.assertTrue(slider._preview._popup.isVisible())
                self.assertFalse(slider._preview._image.pixmap().isNull())
                self.assertTrue(player.widget._fullscreen.exit_fullscreen(player.widget))
                self.app.processEvents()
                point = QtCore.QPoint(slider.width() // 2, slider.height() // 2)
                event = QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove, QtCore.QPointF(point),
                    QtCore.QPointF(slider.mapToGlobal(point)), QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                )
                self.app.sendEvent(slider, event)
                self.assertIs(slider._preview._popup.windowHandle().transientParent(),
                              slider.window().windowHandle())
                for _ in range(100):
                    pixmap = slider._preview._image.pixmap()
                    if pixmap is not None and not pixmap.isNull():
                        break
                    QTest.qWait(50)
                self.assertTrue(slider._preview._popup.isVisible())
                self.assertFalse(slider._preview._image.pixmap().isNull())
                with patch.object(QtGui.QCursor, 'pos', return_value=slider.mapToGlobal(QtCore.QPoint(-10, -10))):
                    self.app.sendEvent(slider, QtCore.QEvent(QtCore.QEvent.Type.Leave))
                self.assertFalse(slider._preview._popup.isVisible())
                player.set_video(path + ':1')
                self.assertIsNone(slider._preview._process)
                self.assertEqual(slider._preview._filename, path)
                self.assertEqual(slider._preview._stream_index, 1)
                QTest.qWait(50)
                self.assertIsNone(slider._preview._process)
            finally:
                player.widget._fullscreen.exit_fullscreen(player.widget)
                player.close()
                window.close()
                self.assertIsNone(slider._preview._process)

    def test_timeline_preview_handles_unreadable_video(self):
        slider = self.player.play_position_gui
        slider.set_preview_source(os.path.join(tempfile.gettempdir(), 'missing-qimview-preview.mp4'))
        self.player.resize(800, 400)
        self.player.show()
        self.app.processEvents()
        try:
            slider._preview.hover(1.0, slider.mapToGlobal(slider.rect().center()).x())
            for _ in range(100):
                if slider._preview._image.text() == 'Preview unavailable':
                    break
                QTest.qWait(50)
            self.assertEqual(slider._preview._image.text(), 'Preview unavailable')
            self.assertTrue(slider._preview._popup.isVisible())
        finally:
            slider.stop_preview()

    def test_audio_volume_popup_and_mute(self):
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp"):
            player = VideoPlayerAV(use_decode_video_py=True)
        self.addCleanup(player.close)
        player._audio_available = True
        player.set_audio_enabled(True)
        self.assertFalse(player._audio_mute_button.isHidden())
        self.assertEqual(player._audio_volume_slider.orientation(), QtCore.Qt.Orientation.Vertical)
        self.assertFalse(player._audio_volume_slider.isVisible())
        option = QtWidgets.QStyleOptionToolButton()
        player._audio_mute_button.initStyleOption(option)
        arrow = player.style().subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_ToolButton, option,
            QtWidgets.QStyle.SubControl.SC_ToolButtonMenu, player._audio_mute_button,
        ).center()
        popup_visible = []
        def close_popup():
            popup_visible.append(player._audio_volume_slider.isVisible())
            player._audio_volume_slider.setFocus()
            QTest.keyClick(player._audio_volume_slider, QtCore.Qt.Key.Key_Up)
            player._audio_volume_menu.close()
        QtCore.QTimer.singleShot(100, close_popup)
        QTest.mouseClick(player._audio_mute_button, QtCore.Qt.MouseButton.LeftButton, pos=arrow)
        self.assertEqual(popup_visible, [True])
        self.assertEqual(player._audio_volume_slider.value(), 71)

        self.assertTrue(player.widget._fullscreen.enter_fullscreen(player.widget))
        self.addCleanup(player.widget._fullscreen.exit_fullscreen, player.widget)
        player._audio_volume_menu.popup(player._audio_mute_button.mapToGlobal(QtCore.QPoint(0, 0)))
        self.app.processEvents()
        self.assertTrue(player._audio_volume_slider.isVisible())
        player._audio_volume_menu.close()
        self.assertTrue(player.widget._fullscreen.exit_fullscreen(player.widget))

        player._audio_sink = MagicMock()
        player._audio_mute_button.click()
        player._audio_sink.setVolume.assert_called_with(0.0)
        player._audio_volume_slider.setValue(30)
        player._audio_sink.setVolume.assert_called_with(0.0)
        player._audio_mute_button.click()
        player._audio_sink.setVolume.assert_called_with(0.3)
        player._audio_volume_menu.popup(player._audio_mute_button.mapToGlobal(QtCore.QPoint(0, 0)))
        self.app.processEvents()
        with patch.object(player, '_stop_audio'):
            player.set_audio_enabled(False)
        self.assertTrue(player._audio_mute_button.isHidden())
        self.assertFalse(player._audio_volume_menu.isVisible())

    def test_playback_speed_popup(self):
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp"):
            player = VideoPlayerAV(use_decode_video_py=True)
        self.addCleanup(player.close)
        slider = player.playback_speed_gui
        self.assertEqual(slider.orientation(), QtCore.Qt.Orientation.Vertical)
        self.assertEqual((slider.minimum(), slider.maximum()), (-300, 300))
        self.assertEqual(player._playback_speed_button.text(), '1.00x')
        self.assertFalse(slider.isVisible())
        popup_visible = []
        pressed = MagicMock()
        released = MagicMock()
        slider.sliderPressed.connect(pressed)
        slider.sliderReleased.connect(released)
        def close_popup():
            popup_visible.append(slider.isVisible())
            option = QtWidgets.QStyleOptionSlider()
            slider.initStyleOption(option)
            handle = slider.style().subControlRect(
                QtWidgets.QStyle.ComplexControl.CC_Slider, option,
                QtWidgets.QStyle.SubControl.SC_SliderHandle, slider,
            ).center()
            QTest.mousePress(slider, QtCore.Qt.MouseButton.LeftButton, pos=handle)
            QTest.mouseRelease(slider, QtCore.Qt.MouseButton.LeftButton, pos=handle)
            slider.setValue(100)
            player._playback_speed_menu.close()
        QtCore.QTimer.singleShot(100, close_popup)
        with patch.object(player, 'set_play_position') as set_play_position:
            QTest.mouseClick(player._playback_speed_button, QtCore.Qt.MouseButton.LeftButton)
            set_play_position.assert_called_once_with(fromGUI=True)
        self.assertEqual(popup_visible, [True])
        pressed.assert_called_once()
        released.assert_called_once()
        self.assertEqual(player.scheduler._playback_speed, 2.0)
        self.assertEqual(player._playback_speed_button.text(), '2.00x')
        self.assertEqual(slider.label.text(), 'x 2.00')
        slider.reset()
        self.assertEqual(player.scheduler._playback_speed, 1.0)
        self.assertEqual(player._playback_speed_button.text(), '1.00x')
        self.assertTrue(player.widget._fullscreen.enter_fullscreen(player.widget))
        self.addCleanup(player.widget._fullscreen.exit_fullscreen, player.widget)
        player._playback_speed_menu.popup(player._playback_speed_button.mapToGlobal(QtCore.QPoint(0, 0)))
        self.app.processEvents()
        self.assertTrue(slider.isVisible())
        player._playback_speed_menu.close()
        self.assertTrue(player.widget._fullscreen.exit_fullscreen(player.widget))
        self.app.processEvents()

    def test_filter_grid_reflows(self):
        sliders = self.player.filter_params_gui
        controls = [slider.parentWidget() for slider in (
            sliders.bl_gui, sliders.wl_gui, sliders.gamma_gui, sliders.sharpness_gui,
            sliders.g_r_gui, sliders.g_b_gui, sliders.interpolation_gui, sliders.imdiff_factor_gui,
        )]
        grid = cast(QtWidgets.QGridLayout, self.panel.layout())
        for width, columns in ((800, 4), (500, 2), (250, 1)):
            with self.subTest(width=width):
                self.panel.set_available_width(width)
                for index, control in enumerate(controls):
                    position = grid.getItemPosition(grid.indexOf(control))
                    self.assertEqual(position[:2], (index // columns, index % columns))

    def test_comparison_control_tracks_comparisons(self):
        slider = self.player.filter_params_gui.imdiff_factor_gui
        control = slider.parentWidget()
        owner = ComparisonOwner(self.panel)
        reference = ComparisonPlayer()
        self.assertTrue(control.isHidden())
        self.assertIs(slider.label.parentWidget(), control)

        VideoPlayerAV.compare(owner, reference)
        self.assertFalse(control.isHidden())
        self.assertFalse(reference.audio_enabled)
        self.assertEqual(owner.position_updates, 1)

        VideoPlayerAV.empty_compare(owner)
        self.assertTrue(control.isHidden())
        self.assertTrue(reference.audio_enabled)
        self.assertEqual(owner.position_updates, 2)

    def test_sliders_still_update_viewer(self):
        self.player.filter_params_gui.sharpness_gui.setValue(75)
        self.assertEqual(self.player.widget.filter_params.sharpness.float, 0.75)

    def test_interpolation_checkbox_updates_and_resets(self):
        checkbox = self.player.filter_params_gui.interpolation_gui
        self.assertFalse(checkbox.isChecked())
        checkbox.setChecked(True)
        self.assertEqual(self.player.widget.filter_params.interpolation.value, 1)
        self.player.filter_params_gui.reset_all()
        self.assertFalse(checkbox.isChecked())
        self.assertEqual(self.player.widget.filter_params.interpolation.value, 0)

    def test_interpolation_multi_view_sync_and_reset(self):
        viewer = MultiView(viewer_mode=ViewerType.OPENGL_SHADERS_VIEWER)
        viewer.update_image_buttons()
        viewer.update_layout()
        checkbox = viewer.filter_params_gui.interpolation_gui
        checkbox.setChecked(True)
        self.assertEqual(viewer.image_viewers[0].filter_params.interpolation.value, 1)
        viewer.reset_intensities()
        self.assertFalse(checkbox.isChecked())
        self.assertEqual(viewer.image_viewers[0].filter_params.interpolation.value, 0)
        viewer.close()

    def test_hover_focus_routes_keys_to_player(self):
        window = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(window)
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp"):
            players = [VideoPlayerAV(window, use_decode_video_py=True) for _ in range(2)]
        for player in players:
            layout.addWidget(player)
        window.resize(800, 400)
        window.show()
        window.activateWindow()
        self.app.processEvents()
        self.addCleanup(window.close)
        if not window.isActiveWindow():
            self.skipTest("Test window could not be activated")

        for player in players:
            self.app.sendEvent(player.widget, QtCore.QEvent(QtCore.QEvent.Type.Enter))
            self.assertIs(self.app.focusWidget(), player.widget)
            QTest.keyClick(self.app.focusWidget(), QtCore.Qt.Key.Key_F)
            self.assertTrue(player.filters_widget.isVisible())

        players[0].widget.setFocus()
        slider = players[1].filter_params_gui.gamma_gui
        self.app.sendEvent(slider, QtCore.QEvent(QtCore.QEvent.Type.Enter))
        self.assertIs(self.app.focusWidget(), players[1].widget)
        slider.setFocus()
        other_slider = players[1].filter_params_gui.bl_gui
        self.app.sendEvent(other_slider, QtCore.QEvent(QtCore.QEvent.Type.Enter))
        self.assertIs(self.app.focusWidget(), slider)
        self.app.sendEvent(players[1].widget, QtCore.QEvent(QtCore.QEvent.Type.Enter))
        self.assertIs(self.app.focusWidget(), players[1].widget)

        players[0].widget.setFocus()
        self.app.sendEvent(players[1]._center_play_pause, QtCore.QEvent(QtCore.QEvent.Type.Enter))
        self.assertIs(self.app.focusWidget(), players[1].widget)

        dialog = QtWidgets.QDialog(window)
        dialog.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        dialog.show()
        dialog.activateWindow()
        self.app.processEvents()
        self.assertFalse(window.isActiveWindow())
        self.app.sendEvent(players[0].widget, QtCore.QEvent(QtCore.QEvent.Type.Enter))
        self.assertIsNot(self.app.focusWidget(), players[0].widget)
        dialog.close()

    def test_image_fullscreen_routes_unhandled_keys_to_player(self):
        window = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(window)
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp"):
            player = VideoPlayerAV(window, use_decode_video_py=True)
        layout.addWidget(player)
        window.show()
        self.app.processEvents()
        self.addCleanup(window.close)

        video_filter = MagicMock(return_value=True)
        play_pause = MagicMock(return_value=True)
        next_frame = MagicMock(return_value=True)
        video_stats = MagicMock(return_value=True)
        image_stats = MagicMock(return_value=True)
        player._key_events.keys_callback.update({
            'F': video_filter, 'Space': play_pause, 'Right': next_frame, 'S': video_stats,
        })
        player.widget._key_events.keys_callback['S'] = image_stats

        QTest.keyClick(player.widget, QtCore.Qt.Key.Key_F)
        self.assertEqual(video_filter.call_count, 1)
        self.addCleanup(player.widget._fullscreen.exit_fullscreen, player.widget)
        QTest.keyClick(player.widget, QtCore.Qt.Key.Key_F11)
        self.app.processEvents()
        self.assertTrue(player.widget.isFullScreen())
        for key in (QtCore.Qt.Key.Key_F, QtCore.Qt.Key.Key_Space,
                    QtCore.Qt.Key.Key_Right, QtCore.Qt.Key.Key_S):
            QTest.keyClick(player.widget, key)
        self.assertEqual(video_filter.call_count, 2)
        play_pause.assert_called_once()
        next_frame.assert_called_once()
        image_stats.assert_called_once()
        video_stats.assert_not_called()
        image_stats.return_value = False
        QTest.keyClick(player.widget, QtCore.Qt.Key.Key_S)
        self.assertEqual(image_stats.call_count, 2)
        video_stats.assert_called_once()

        QTest.keyClick(player.widget, QtCore.Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(player.widget.isFullScreen())
        QTest.keyClick(player.widget, QtCore.Qt.Key.Key_F)
        self.assertEqual(video_filter.call_count, 3)

    def test_center_play_pause_visibility_and_action(self):
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp") as provider:
            provider.return_value.get_time.return_value = 0.0
            player = VideoPlayerAV(use_decode_video_py=True)
        self.addCleanup(player.close)
        player.resize(500, 400)
        self.app.processEvents()
        button = player._center_play_pause
        self.assertTrue(button.isVisible())
        self.assertEqual(button.accessibleName(), "Play")
        self.assertEqual(player._button_play_pause.icon().cacheKey(), player._icon_play.cacheKey())
        self.assertLessEqual((button.geometry().center() - player.widget.rect().center()).manhattanLength(), 2)

        class Scheduler:
            def __init__(self):
                self._players = [player]
                self.is_running = False

            def play(self):
                self.is_running = True
                player.set_play()

            def pause(self):
                self.is_running = False
                player.set_pause()

        player._scheduler = Scheduler()
        with patch.object(player, "_start_audio"), patch.object(player, "_stop_audio"), \
             patch.object(player.widget, "resetTextureBuffers"):
            self.app.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Type.Enter))
            QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
            self.assertTrue(player._scheduler.is_running)
            self.assertTrue(button.isVisible())
            self.assertEqual(button.accessibleName(), "Pause")
            self.assertEqual(player._button_play_pause.icon().cacheKey(), player._icon_pause.cacheKey())

            self.app.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Type.Leave))
            self.assertTrue(button.isHidden())
            center = QtCore.QPointF(player.widget.rect().center())
            move = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseMove, center, center,
                                     QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.NoButton,
                                     QtCore.Qt.KeyboardModifier.NoModifier)
            self.app.sendEvent(player.widget, move)
            self.assertTrue(button.isVisible())
            QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
            self.assertFalse(player._scheduler.is_running)
            self.app.sendEvent(player.widget, QtCore.QEvent(QtCore.QEvent.Type.Leave))
            self.assertTrue(button.isVisible())
            self.assertEqual(button.accessibleName(), "Play")
            self.assertEqual(player._button_play_pause.icon().cacheKey(), player._icon_play.cacheKey())

        for icon in (player._icon_play, player._icon_pause, player._center_icon_play, player._center_icon_pause):
            image = icon.pixmap(QtCore.QSize(28, 28)).toImage()
            colors = [image.pixelColor(x, y) for y in range(image.height()) for x in range(image.width())]
            self.assertTrue(any(color.alpha() > 0 and min(color.red(), color.green(), color.blue()) > 200
                                for color in colors))

    def test_center_controls_follow_comparison_scheduler(self):
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp") as provider:
            provider.return_value.get_time.return_value = 0.0
            provider.return_value._ticks_per_frame = 1
            players = [VideoPlayerAV(use_decode_video_py=True) for _ in range(2)]
        for player in players:
            self.addCleanup(player.close)
            player._audio_enabled = False
        scheduler = VideoScheduler()
        scheduler.set_players(players)
        with patch.object(scheduler, "_display_remaining_frames"), \
             patch.object(players[0].widget, "resetTextureBuffers"), \
             patch.object(players[1].widget, "resetTextureBuffers"), \
             patch.object(players[0], "update_position"):
            scheduler.play()
            self.assertTrue(all(player._center_play_pause.isHidden() for player in players))
            scheduler.pause()
            self.assertTrue(all(not player._center_play_pause.isHidden() for player in players))

    def test_decoded_frame_survives_queue_prefill(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'frames.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 25.0, (32, 32))
            if not writer.isOpened():
                self.skipTest('MJPEG video writer unavailable')
            for value in range(40):
                writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
            writer.release()

            player = VideoPlayerAV(use_decode_video_py=True, codec='cpu')
            player._audio_enabled = False
            provider = player.frame_provider
            try:
                player.set_video(path)
                player.init_video_av()
                provider.set_time(0.0)
                self.assertAlmostEqual(provider.get_time(), 0.0)
                player.set_play()
                self.assertAlmostEqual(provider.get_time(), 0.0)
                for index in range(1, 6):
                    self.assertTrue(provider.get_next_frame())
                    self.assertAlmostEqual(provider.get_time(), index / 25.0)
            finally:
                player.set_pause()
                provider._frame = None
                provider._frame_buffer = None
                provider._video_stream = None
                provider._container = None
                player._container = None
                player.close()

    def test_slow_playback_dialog_responses(self):
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp"):
            player = VideoPlayerAV(use_decode_video_py=True)
        self.addCleanup(player.close)
        scheduler = player.scheduler
        scheduler._is_running = True
        try:
            with patch.object(player, '_stop_audio') as stop_audio, \
                 patch.object(scheduler, 'reset_clock') as reset_clock:
                player.offer_slower_playback()
                dialog = player._slow_playback_dialog
                self.assertIsNotNone(dialog)
                self.assertTrue(dialog.isVisible())
                player.offer_slower_playback()
                self.assertIs(player._slow_playback_dialog, dialog)
                dialog.button(QtWidgets.QMessageBox.StandardButton.No).click()
                self.assertIsNone(player._slow_playback_dialog)
                self.assertEqual(scheduler._playback_speed, 1.0)
                reset_clock.assert_not_called()

                player.offer_slower_playback()
                dialog = player._slow_playback_dialog
                self.assertIn('Audio', dialog.informativeText())
                dialog.button(QtWidgets.QMessageBox.StandardButton.Yes).click()
                self.assertIsNone(player._slow_playback_dialog)
                self.assertEqual(player.playback_speed_gui.value(), -100)
                self.assertEqual(scheduler._playback_speed, 0.5)
                self.assertEqual(player.playback_speed_gui.label.text(), 'x 0.50')
                stop_audio.assert_called_once()
                reset_clock.assert_called_once()
        finally:
            scheduler._is_running = False

    def test_slow_playback_dialog_ignores_stale_speed(self):
        with patch("qimview.video_player.video_player_av.VideoFrameProviderCpp"):
            player = VideoPlayerAV(use_decode_video_py=True)
        self.addCleanup(player.close)
        player.offer_slower_playback()
        dialog = player._slow_playback_dialog
        player.playback_speed_gui.setValue(20)
        dialog.button(QtWidgets.QMessageBox.StandardButton.Yes).click()
        self.assertEqual(player.playback_speed_gui.value(), 20)
        player.playback_speed_gui.setValue(player.playback_speed_gui.minimum())
        player.offer_slower_playback()
        self.assertIsNone(player._slow_playback_dialog)


class SchedulerProvider:
    def __init__(self):
        self.position = 0.0
        self.frame_duration = 0.04
        self._ticks_per_frame = 1
        self._frame = SimpleNamespace(pts=0.0)
        self.frame_buffer = MagicMock()
        self.playing = True

    def get_time(self):
        return self.position

    @property
    def frame(self):
        return self._frame

    def get_next_frame(self, timeout=6):
        self.set_time(round(self.position + self.frame_duration, 6))
        return True

    def set_time(self, position, exact=True):
        self.position = position
        self._frame = SimpleNamespace(pts=position)
        return True


class VideoSchedulerTests(unittest.TestCase):
    def queue_timer(self, scheduler, timers, include_delay=True):
        def schedule(delay):
            generation = scheduler._timer_generation
            callback = lambda: scheduler._run_scheduled(generation)
            timers.append((delay, callback) if include_delay else callback)
        return patch.object(scheduler._timer, 'start', side_effect=schedule)

    def make_scheduler(self):
        scheduler = VideoScheduler()
        provider = SchedulerProvider()
        player = MagicMock()
        player.frame_provider = provider
        player._frame_provider = provider
        player._start_video_time = 0.0
        player.play_position = 0.0
        player.play_position_gui.param.float = 0.0
        player.loop_start_time = 0.0
        player.loop_end_time = -1.0
        scheduler.set_players([player])
        scheduler.set_timeshifts([0.0])
        return scheduler, player, provider

    def test_precise_timer_runs_and_stops(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        scheduler, player, _ = self.make_scheduler()
        self.assertEqual(scheduler._timer.timerType(), QtCore.Qt.TimerType.PreciseTimer)
        self.assertTrue(scheduler._timer.isSingleShot())
        scheduler.play()
        QTest.qWait(160)
        self.assertGreater(player.display_frame.call_count, 1)
        scheduler.pause()
        count = player.display_frame.call_count
        QTest.qWait(80)
        self.assertEqual(player.display_frame.call_count, count)
        self.assertIsNotNone(app)

    def test_late_timer_skips_frames_and_catches_up(self):
        scheduler, player, provider = self.make_scheduler()
        clock = [100.0]
        timers = []
        with patch('qimview.video_player.video_scheduler.time.perf_counter', side_effect=lambda: clock[0]), \
             self.queue_timer(scheduler, timers):
            scheduler.play()
            self.assertAlmostEqual(provider.get_time(), 0.04)
            clock[0] = 100.16
            timers.pop(0)[1]()
            self.assertGreater(provider.get_time(), 0.08)
            self.assertLessEqual(abs(provider.get_time() - 0.16), provider.frame_duration + 1e-9)
            self.assertEqual(player.display_frame.call_count, 2)
            self.assertGreater(scheduler._total_fps_count, scheduler._fps_count)

    def test_display_rate_tracks_screen_and_playback_speed(self):
        cases = ((25, 60.0, 1.0), (120, 60.0, 1.0), (800, 59.94, 1.0), (120, 75.0, 1.0),
                 (120, 144.0, 1.0), (120, 60.0, 0.5), (120, 60.0, 2.0))
        for source_fps, refresh_rate, speed in cases:
            with self.subTest(source_fps=source_fps, refresh_rate=refresh_rate, speed=speed):
                scheduler, player, provider = self.make_scheduler()
                provider.frame_duration = 1.0 / source_fps
                player.screen.return_value = SimpleNamespace(refreshRate=lambda: refresh_rate)
                scheduler._playback_speed = speed
                clock = [100.0]
                timers = []
                display_times = []
                player.display_frame.side_effect = lambda **kwargs: display_times.append(clock[0])
                with patch('qimview.video_player.video_scheduler.time.perf_counter', side_effect=lambda: clock[0]), \
                     self.queue_timer(scheduler, timers):
                    scheduler.play()
                    while clock[0] - 100.0 < 5.0:
                        delay, callback = timers.pop(0)
                        clock[0] += delay / 1000
                        callback()
                elapsed = clock[0] - 100.0
                display_rate = len(display_times) / elapsed
                target_rate = min(source_fps * speed, refresh_rate)
                self.assertGreater(display_rate, target_rate * 0.94)
                self.assertLess(display_rate, target_rate * 1.01)
                self.assertLess(abs(provider.get_time() - elapsed * speed), max(0.06, 2 / source_fps))
                slots = [int((display_time - display_times[0]) * refresh_rate + 1e-7)
                         for display_time in display_times]
                self.assertTrue(all(later > earlier for earlier, later in zip(slots, slots[1:])))
                if source_fps * speed > refresh_rate * 1.1:
                    self.assertGreater(scheduler._total_fps_count, scheduler._fps_count)
                player.offer_slower_playback.assert_not_called()

    def test_slow_playback_recovers_from_timer_jitter(self):
        scheduler, player, provider = self.make_scheduler()
        provider.frame_duration = 1 / 120
        player.screen.return_value = SimpleNamespace(refreshRate=lambda: 60.0)
        scheduler._playback_speed = 0.5
        clock = [100.0]
        timers = []
        with patch('qimview.video_player.video_scheduler.time.perf_counter', side_effect=lambda: clock[0]), \
             self.queue_timer(scheduler, timers):
            scheduler.play()
            count = 0
            while clock[0] - 100.0 < 10.0:
                delay, callback = timers.pop(0)
                count += 1
                clock[0] += delay / 1000 + (0.005 if count % 5 == 0 else 0)
                callback()
        elapsed = clock[0] - 100.0
        self.assertGreater(player.display_frame.call_count / elapsed, 59.0)
        self.assertLess(player.display_frame.call_count / elapsed, 60.2)
        self.assertLess(abs(provider.get_time() - elapsed * 0.5), 0.03)
        player.offer_slower_playback.assert_not_called()

    def test_refresh_rate_changes_and_invalid_screen_fallback(self):
        scheduler, player, _ = self.make_scheduler()
        for refresh_rate, expected in ((60.0, 60.0), (144.0, 144.0),
                                       (0.0, 60.0), (float('nan'), 60.0)):
            player.screen.return_value = SimpleNamespace(refreshRate=lambda: refresh_rate)
            self.assertAlmostEqual(scheduler._display_interval(), 1 / expected)
        player.screen.return_value = None
        self.assertAlmostEqual(scheduler._display_interval(), 1 / 60.0)

    def test_playback_tracks_monitor_change(self):
        scheduler, player, provider = self.make_scheduler()
        provider.frame_duration = 1 / 240
        refresh_rate = [60.0]
        player.screen.return_value = SimpleNamespace(refreshRate=lambda: refresh_rate[0])
        clock = [100.0]
        timers = []
        with patch('qimview.video_player.video_scheduler.time.perf_counter', side_effect=lambda: clock[0]), \
             self.queue_timer(scheduler, timers):
            scheduler.play()
            while clock[0] - 100.0 < 2.0:
                delay, callback = timers.pop(0)
                clock[0] += delay / 1000
                callback()
            first_count = player.display_frame.call_count
            refresh_rate[0] = 120.0
            while clock[0] - 100.0 < 4.0:
                delay, callback = timers.pop(0)
                clock[0] += delay / 1000
                callback()
        self.assertGreater(first_count, 115)
        self.assertGreater(player.display_frame.call_count - first_count, 230)
        self.assertLess(abs(provider.get_time() - (clock[0] - 100.0)), 0.04)

    def test_fractional_ticks_per_frame(self):
        provider = VideoFrameProviderCpp()
        for fps, time_base in ((120.0, float(np.float32(1 / 120))), (20.0, 1 / 30)):
            with self.subTest(fps=fps, time_base=time_base):
                provider._video_stream = SimpleNamespace(avg_frame_rate=fps, time_base=time_base, duration=1200)
                provider.copyStreamInfo()
                self.assertAlmostEqual(provider._ticks_per_frame, 1 / (fps * time_base))
                self.assertGreater(provider._ticks_per_frame, 0)

    def test_high_rate_comparison_players_stay_in_sync(self):
        scheduler, player, provider = self.make_scheduler()
        provider.frame_duration = 1 / 120
        player.screen.return_value = SimpleNamespace(refreshRate=lambda: 60.0)
        other_provider = SchedulerProvider()
        other_provider.frame_duration = 1 / 120
        other_provider.set_time(1.0)
        other = MagicMock()
        other.frame_provider = other_provider
        other._frame_provider = other_provider
        other.play_position = 1.0
        other.play_position_gui.param.float = 1.0
        scheduler.set_players([player, other])
        scheduler.set_timeshifts([0.0, 1.0])
        clock = [100.0]
        timers = []
        with patch('qimview.video_player.video_scheduler.time.perf_counter', side_effect=lambda: clock[0]), \
             self.queue_timer(scheduler, timers):
            scheduler.play()
            while clock[0] - 100.0 < 3.0:
                delay, callback = timers.pop(0)
                clock[0] += delay / 1000
                callback()
        self.assertAlmostEqual(other_provider.get_time() - provider.get_time(), 1.0, places=5)
        self.assertLess(abs(provider.get_time() - (clock[0] - 100.0)), 0.04)
        self.assertEqual(player.display_frame.call_count, other.display_frame.call_count)

    def test_sustained_lag_prompts_once_until_recovery(self):
        scheduler, player, _ = self.make_scheduler()
        for delay, now in ((-0.6, 0.0), (-0.6, 2.9), (-0.1, 3.0),
                           (-0.6, 4.0), (-0.6, 6.9)):
            scheduler._check_playback_lag(delay, now)
        player.offer_slower_playback.assert_not_called()
        for now in (7.0, 8.0, 10.0):
            scheduler._check_playback_lag(-0.6, now)
        player.offer_slower_playback.assert_called_once()
        scheduler._check_playback_lag(-0.1, 11.0)
        scheduler._check_playback_lag(-0.6, 12.0)
        scheduler._check_playback_lag(-0.6, 15.0)
        self.assertEqual(player.offer_slower_playback.call_count, 2)

    def test_sustained_overload_after_skipping(self):
        scheduler, player, provider = self.make_scheduler()
        clock = [100.0]
        timers = []
        get_next_frame = provider.get_next_frame

        def slow_frame(timeout=6):
            clock[0] += 0.08
            return get_next_frame(timeout)

        provider.get_next_frame = slow_frame
        with patch('qimview.video_player.video_scheduler.time.perf_counter', side_effect=lambda: clock[0]), \
             self.queue_timer(scheduler, timers):
            scheduler.play()
            for _ in range(20):
                delay, callback = timers.pop(0)
                clock[0] += delay / 1000
                callback()
            player.offer_slower_playback.assert_called_once()
            self.assertGreater(scheduler._total_fps_count, scheduler._fps_count)

    def test_slow_warning_disabled_without_skipping_or_at_minimum_speed(self):
        scheduler, player, _ = self.make_scheduler()
        scheduler._allow_skipping = False
        scheduler._check_playback_lag(-1.0, 0.0)
        scheduler._check_playback_lag(-1.0, 10.0)
        scheduler._allow_skipping = True
        scheduler._playback_speed = 0.125
        scheduler._check_playback_lag(-1.0, 11.0)
        scheduler._check_playback_lag(-1.0, 20.0)
        player.offer_slower_playback.assert_not_called()

    def test_speed_change_preserves_elapsed_media_time(self):
        scheduler, _, _ = self.make_scheduler()
        scheduler._is_running = True
        scheduler._start_clock_time = 100.0
        with patch('qimview.video_player.video_scheduler.time.perf_counter', return_value=104.0):
            scheduler.set_playback_speed(2.0)
            self.assertAlmostEqual(scheduler.get_time_spent(), 4.0)
        with patch('qimview.video_player.video_scheduler.time.perf_counter', return_value=105.0):
            self.assertAlmostEqual(scheduler.get_time_spent(), 6.0)

    def test_pause_resume_invalidates_old_timer(self):
        scheduler, player, _ = self.make_scheduler()
        timers = []
        with patch('qimview.video_player.video_scheduler.time.perf_counter', return_value=100.0), \
             self.queue_timer(scheduler, timers, include_delay=False):
            scheduler.play()
            old_timer = timers.pop(0)
            scheduler.pause()
            scheduler.play()
            count = player.display_frame.call_count
            old_timer()
            self.assertEqual(player.display_frame.call_count, count)
            self.assertEqual(len(timers), 1)

    def test_skipping_across_loop_resets_clock_and_audio(self):
        scheduler, player, provider = self.make_scheduler()
        player.loop_end_time = 0.1
        provider.set_time(0.08)
        scheduler._is_running = True
        with patch('qimview.video_player.video_scheduler.time.perf_counter', return_value=123.0):
            self.assertFalse(scheduler._skip_next_frame())
        self.assertEqual(provider.get_time(), 0.0)
        self.assertEqual(player._start_video_time, 0.0)
        self.assertEqual(scheduler._start_clock_time, 123.0)
        provider.frame_buffer.clear_frames.assert_called_once()
        provider.frame_buffer.start_thread.assert_called_once()
        player._restart_audio_sink.assert_called_once()

    def test_loop_preserves_negative_comparison_offset(self):
        scheduler, player, provider = self.make_scheduler()
        other_provider = SchedulerProvider()
        other = MagicMock()
        other.frame_provider = other_provider
        scheduler.set_players([player, other])
        scheduler.set_timeshifts([0.0, -2.0])
        scheduler._is_running = True
        with patch('qimview.video_player.video_scheduler.time.perf_counter', return_value=123.0):
            scheduler._loop_to_start()
        self.assertEqual(provider.get_time(), 2.0)
        self.assertEqual(other_provider.get_time(), 0.0)
        self.assertEqual(player._start_video_time, 2.0)
        self.assertEqual(other._start_video_time, 0.0)

    def test_live_seek_restarts_buffer_and_rebases_clock(self):
        scheduler, player, provider = self.make_scheduler()
        player._scheduler = scheduler
        player._audio_enabled = False
        player._compare_players = []
        player.play_position = 5.0
        scheduler._is_running = True
        with patch('qimview.video_player.video_scheduler.time.perf_counter', return_value=321.0):
            VideoPlayerAV.set_play_position(player)
        self.assertEqual(provider.get_time(), 5.0)
        provider.frame_buffer.reset.assert_called_once()
        provider.frame_buffer.start_thread.assert_called_once()
        self.assertEqual(player._start_video_time, 5.0)
        self.assertEqual(scheduler._start_clock_time, 321.0)


if __name__ == "__main__":
    unittest.main()