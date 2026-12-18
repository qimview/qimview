import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest

from qimview.video_player.audio_timeline import AudioTimelineWidget
from qimview.video_player.audio_transient import TransientDetector
from qimview.video_player.audio_waveform_worker import WaveformAccumulator


class TransientDetectorTests(unittest.TestCase):
    def test_detects_impacts_over_sustained_audio_and_silence(self):
        sample_rate = 8000
        samples = np.zeros(sample_rate * 2, dtype=np.int16)
        tone = 1000 * np.sin(2 * np.pi * 500 * np.arange(sample_rate) / sample_rate)
        samples[:sample_rate] = tone.astype(np.int16)
        click_start = sample_rate + sample_rate // 2
        samples[click_start:click_start + 80] = (
            18000 * np.sin(2 * np.pi * 1400 * np.arange(80) / sample_rate)
        ).astype(np.int16)
        detector = TransientDetector(sample_rate, 1, 80, len(samples))
        detector.add(samples.tobytes())
        detector.finish()
        scores = detector.take(200)
        self.assertLess(max(scores[20:90]), 0.1)
        self.assertLess(max(scores[110:140]), 0.01)
        self.assertGreater(scores[150], 0.5)
        self.assertLess(max(scores[160:190]), 0.01)

    def test_chunk_boundaries_and_opposite_stereo_channels(self):
        sample_rate = 8000
        mono = np.zeros(4000, dtype=np.int16)
        mono[2400:2480] = (
            18000 * np.sin(2 * np.pi * 1500 * np.arange(80) / sample_rate)
        ).astype(np.int16)
        pcm = np.column_stack((mono, -mono)).astype(np.int16).tobytes()
        full = TransientDetector(sample_rate, 2, 160, len(mono))
        chunked = TransientDetector(sample_rate, 2, 160, len(mono))
        full.add(pcm)
        for offset in range(0, len(pcm), 137):
            chunked.add(pcm[offset:offset + 137])
        full.finish()
        chunked.finish()
        full_scores = full.take(25)
        self.assertEqual(full_scores, chunked.take(25))
        self.assertGreater(full_scores[15], 0.5)


class WaveformAccumulatorTests(unittest.TestCase):
    def test_accumulates_sample_extremes_across_partial_pcm_chunks(self):
        samples = np.array([0, 1000, -1000, 32767, -32768], dtype=np.int16)
        accumulator = WaveformAccumulator(5, 1, 1.0, max_bins=2)
        pcm = samples.tobytes()
        accumulator.add(pcm[:3])
        accumulator.add(pcm[3:])

        waveform = accumulator.finish()

        self.assertEqual(len(waveform), 2)
        self.assertAlmostEqual(waveform[0][0], -1000 / 32768)
        self.assertAlmostEqual(waveform[0][1], 1000 / 32768)
        self.assertEqual(waveform[1], (-1.0, 32767 / 32768))

    def test_combines_stereo_channels_per_sample(self):
        samples = np.array(
            [[-32768, 32767], [0, 0], [1000, -2000], [3000, -3000]],
            dtype=np.int16,
        )
        accumulator = WaveformAccumulator(4, 2, 1.0, max_bins=4)
        accumulator.add(samples.tobytes())

        self.assertEqual(accumulator.finish(), [
            (-1.0, 32767 / 32768),
            (0.0, 0.0),
            (-2000 / 32768, 1000 / 32768),
            (-3000 / 32768, 3000 / 32768),
        ])

    def test_limits_samples_to_video_duration(self):
        accumulator = WaveformAccumulator(4, 1, 0.5, max_bins=4)
        accumulator.add(np.array([100, 200, 300, 400], dtype=np.int16).tobytes())

        self.assertEqual(len(accumulator.finish()), 2)

    def test_completed_bins_are_available_before_decode_finishes(self):
        accumulator = WaveformAccumulator(4, 1, 1.0, max_bins=2)
        accumulator.add(np.array([100, -100], dtype=np.int16).tobytes())

        self.assertEqual(accumulator.take_ready_bins(), [(-100 / 32768, 100 / 32768)])
        accumulator.add(np.array([200], dtype=np.int16).tobytes())
        self.assertEqual(
            accumulator.take_ready_bins(final=True),
            [(200 / 32768, 200 / 32768)],
        )


class AudioOnlyDecodingTests(unittest.TestCase):
    def setUp(self):
        from qimview.video_player.audio_waveform_worker import decode_waveform
        self.decode_waveform = decode_waveform
        self.decoder = MagicMock()
        self.decoder.open.return_value = True
        self.decoder.hasAudio.return_value = True
        self.decoder.audioSampleRate.return_value = 4
        self.decoder.audioChannels.return_value = 1

    def test_decodes_audio_packets_and_publishes_progress(self):
        pcm = np.array([100, -100, 200, -200], dtype=np.int16).tobytes()
        self.decoder.nextAudioPacket.side_effect = [0, 0]
        self.decoder.readAudioData.side_effect = [pcm[:4], b'', pcm[4:]]
        progress = []
        with patch('qimview.video_player.video_frame.decode_lib.VideoDecoder',
                   return_value=self.decoder):
            waveform = self.decode_waveform(
                'video.mp4', 2, 1.0,
                lambda batch, scores, complete: progress.append((batch, scores, complete)),
            )
        self.assertEqual(
            waveform,
            [(100 / 32768, 100 / 32768), (-100 / 32768, -100 / 32768),
             (200 / 32768, 200 / 32768), (-200 / 32768, -200 / 32768)],
        )
        self.assertEqual([complete for _, _, complete in progress], [False, False, True])
        self.assertTrue(all(len(batch) == len(scores) for batch, scores, _ in progress))
        self.decoder.nextFrame.assert_not_called()
        self.decoder.open.assert_called_once_with('async:file:video.mp4', None, 2, 1, 'FRAME', True)

    def test_decode_error_after_progress_is_reported(self):
        self.decoder.nextAudioPacket.side_effect = [0, -5]
        self.decoder.readAudioData.side_effect = [
            np.array([100], dtype=np.int16).tobytes(), b'', b'',
        ]
        progress = []
        with patch('qimview.video_player.video_frame.decode_lib.VideoDecoder',
                   return_value=self.decoder):
            with self.assertRaisesRegex(RuntimeError, 'FFmpeg error -5'):
                self.decode_waveform(
                    'video.mp4', 0, 1.0,
                    lambda batch, scores, complete: progress.append((batch, scores, complete)),
                )
        self.assertEqual(len(progress), 1)
        self.assertFalse(progress[0][2])

    def test_audio_at_eof_is_included(self):
        pcm = np.array([100, -100], dtype=np.int16).tobytes()
        self.decoder.nextAudioPacket.return_value = 1
        self.decoder.readAudioData.side_effect = [pcm, b'']
        with patch('qimview.video_player.video_frame.decode_lib.VideoDecoder',
                   return_value=self.decoder):
            waveform = self.decode_waveform('video.mp4', 0, 1.0)
        self.assertEqual(waveform, [
            (100 / 32768, 100 / 32768),
            (-100 / 32768, -100 / 32768),
        ])

    def test_old_extension_reports_rebuild_requirement(self):
        del self.decoder.nextAudioPacket
        with patch('qimview.video_player.video_frame.decode_lib.VideoDecoder',
                   return_value=self.decoder):
            with self.assertRaisesRegex(RuntimeError, 'rebuilt decode_video_py'):
                self.decode_waveform('video.mp4', 0, 1.0)

    def test_worker_reports_error_in_protocol(self):
        from qimview.video_player.audio_waveform_worker import RESULT_PREFIX, main
        output = io.StringIO()
        with patch('sys.argv', ['worker', 'video.mp4', '0', '1']):
            with patch('qimview.video_player.audio_waveform_worker.decode_waveform',
                       side_effect=RuntimeError('decode failed')):
                with contextlib.redirect_stdout(output):
                    main()
        self.assertEqual(json.loads(output.getvalue()[len(RESULT_PREFIX):]),
                         {'error': 'decode failed'})


class AudioTimelineWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_player_controls_restore_height_after_hiding_waveform(self):
        from qimview.video_player.video_player_av import VideoPlayerAV

        player = VideoPlayerAV(use_decode_video_py=True, codec='cpu')
        try:
            player.resize(900, 500)
            player.show()
            player._audio_timeline.set_source('video.mp4', 0, 10.0, True)
            player._audio_timeline_button.show()
            self.app.processEvents()
            initial_height = player._controls_overlay.height()
            initial_bottom = player._controls_overlay.geometry().bottom()
            with patch.object(player._audio_timeline, '_start_worker'):
                for _ in range(2):
                    player._audio_timeline_button.setChecked(True)
                    self.app.processEvents()
                    self.assertGreater(player._controls_overlay.height(), initial_height)
                    self.assertEqual(player._controls_overlay.geometry().bottom(), initial_bottom)
                    player._audio_timeline_button.setChecked(False)
                    self.app.processEvents()
                    self.assertEqual(player._controls_overlay.height(), initial_height)
                    self.assertEqual(player._controls_overlay.geometry().bottom(), initial_bottom)
                player._audio_timeline_button.setChecked(True)
                player.set_video('other.mp4')
                self.app.processEvents()
                self.assertEqual(player._controls_overlay.height(), initial_height)
                self.assertEqual(player._controls_overlay.geometry().bottom(), initial_bottom)
        finally:
            player.close()

    def test_waveform_is_hidden_when_audio_is_unavailable(self):
        timeline = AudioTimelineWidget()
        timeline.set_source('video.mp4', 0, 10.0, False)
        timeline.set_timeline_visible(True)
        self.assertFalse(timeline.isVisible())

    def test_waveform_scrub_clamps_drag_and_ignores_other_buttons(self):
        timeline = AudioTimelineWidget()
        timeline.resize(320, 52)
        timeline.set_source('video.mp4', 0, 10.0, True)
        timeline.show()
        positions = []
        timeline.scrub_moved.connect(positions.append)
        QTest.mouseClick(timeline, QtCore.Qt.MouseButton.RightButton,
                         pos=timeline.rect().center())
        self.assertEqual(positions, [])
        QTest.mousePress(timeline, QtCore.Qt.MouseButton.LeftButton,
                         pos=timeline.rect().center())
        for x in (-20, timeline.width() + 20):
            point = QtCore.QPoint(x, timeline.height() // 2)
            event = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove, QtCore.QPointF(point),
                QtCore.QPointF(timeline.mapToGlobal(point)), QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier,
            )
            self.app.sendEvent(timeline, event)
        self.assertEqual(positions[-2:], [0.0, 10.0])
        QTest.mouseRelease(timeline, QtCore.Qt.MouseButton.LeftButton,
                           pos=timeline.rect().center())
        timeline.close()

    def test_waveform_widget_paints_loaded_data_and_playhead(self):
        timeline = AudioTimelineWidget()
        timeline.resize(320, 52)
        timeline.set_source('video.mp4', 0, 10.0, True)
        timeline.set_waveform([(-0.5, 0.5), (-1.0, 1.0)] * 20)
        timeline.set_position(5.0)
        timeline.show()
        self.app.processEvents()
        image = QtGui.QImage(timeline.size(), QtGui.QImage.Format.Format_ARGB32)
        image.fill(QtGui.QColor(0, 0, 0, 0))

        timeline.render(image)

        self.assertFalse(image.isNull())
        timeline.close()

    def test_waveform_scrubs_slider_and_shares_hover_preview(self):
        from qimview.video_player.video_player_av import VideoPlayerAV

        player = VideoPlayerAV(use_decode_video_py=True, codec='cpu')
        scheduler = MagicMock()
        timeline = player._audio_timeline
        slider = player.play_position_gui
        try:
            player.resize(900, 500)
            player.show()
            timeline.set_source('video.mp4', 0, 10.0, True)
            timeline.set_waveform([(-0.5, 0.5)] * 10)
            timeline.show()
            slider.set_preview_source('video.mp4')
            preview = slider._preview
            image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB32)
            image.fill(QtGui.QColor('red'))
            preview._cache[0.0] = (0.0, image)
            slider.setRange(0, 90000)
            self.app.processEvents()
            rect = timeline._timeline_rect()
            y = rect.center().y()

            with patch.object(player, '_scheduler', scheduler), \
                 patch.object(player, 'set_play_position') as seek:
                for playing in (True, False):
                    with self.subTest(playing=playing):
                        scheduler.reset_mock()
                        scheduler.is_running = playing
                        seek.reset_mock()
                        QTest.mousePress(timeline, QtCore.Qt.MouseButton.LeftButton,
                                         pos=QtCore.QPoint(rect.left(), y))
                        self.assertTrue(slider.isSliderDown())
                        scheduler.pause.assert_called_once()
                        seek.assert_not_called()
                        QTest.mouseMove(timeline, QtCore.QPoint(rect.right(), y))
                        self.assertEqual(slider.value(), slider.maximum())
                        self.assertAlmostEqual(timeline._position, 9.0)
                        self.assertIs(preview._anchor, timeline)
                        self.assertEqual(preview._position, 9.0)
                        self.assertFalse(preview._image.pixmap().isNull())
                        self.assertIs(preview._cache[0.0][1], image)
                        preview.hide_for(slider)
                        self.assertTrue(preview._popup.isVisible())
                        QTest.mouseRelease(timeline, QtCore.Qt.MouseButton.LeftButton,
                                           pos=QtCore.QPoint(rect.right(), y))
                        self.assertFalse(slider.isSliderDown())
                        seek.assert_called_once_with(fromGUI=True)
                        self.assertEqual(scheduler.play.call_count, int(playing))

                with patch.object(QtGui.QCursor, 'pos', return_value=timeline.mapToGlobal(
                        QtCore.QPoint(-10, -10))):
                    self.app.sendEvent(timeline, QtCore.QEvent(QtCore.QEvent.Type.Leave))
                self.assertFalse(preview._popup.isVisible())
                scheduler.reset_mock()
                scheduler.is_running = True
                seek.reset_mock()
                QTest.mousePress(timeline, QtCore.Qt.MouseButton.LeftButton,
                                 pos=QtCore.QPoint(rect.center().x(), y))
                timeline.hide()
                self.assertFalse(slider.isSliderDown())
                seek.assert_called_once_with(fromGUI=True)
                scheduler.play.assert_called_once()
        finally:
            player.close()

    def test_waveform_hover_refines_shared_cached_preview(self):
        from qimview.video_player.video_player_av import VideoPlayerAV

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'waveform-preview.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (32, 32))
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MJPEG video')
            for value in range(20):
                writer.write(np.full((32, 32, 3), value * 10, dtype=np.uint8))
            writer.release()
            player = VideoPlayerAV(use_decode_video_py=True, codec='cpu')
            slider = player.play_position_gui
            timeline = player._audio_timeline
            try:
                player.resize(900, 500)
                player.show()
                slider.setRange(0, 38000)
                slider.set_preview_source(path)
                timeline.set_source(path, 0, 4.0, True)
                timeline.set_waveform([(-0.5, 0.5)])
                timeline.show()
                self.app.processEvents()
                with patch('qimview.video_player.timeline_preview.VideoConfig.timeline_preview_count', 3):
                    slider.precompute_previews(3.8)
                preview = slider._preview
                for _ in range(200):
                    if len(preview._cache) == 3:
                        break
                    QTest.qWait(25)
                self.assertEqual(len(preview._cache), 3)
                rect = timeline._timeline_rect()
                point = QtCore.QPoint(rect.left() + (rect.width() - 1) * 3 // 10, rect.center().y())
                event = QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove, QtCore.QPointF(point),
                    QtCore.QPointF(timeline.mapToGlobal(point)), QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                )
                self.app.sendEvent(timeline, event)
                self.assertIs(preview._anchor, timeline)
                self.assertFalse(preview._image.pixmap().isNull())
                serial = preview._serial
                for _ in range(200):
                    if preview._exact_serial == serial:
                        break
                    QTest.qWait(25)
                self.assertEqual(preview._exact_serial, serial)
                pixel = preview._image.pixmap().toImage().pixelColor(16, 16)
                self.assertLess(abs(pixel.red() - 60), 10)
                self.assertEqual(slider.value(), 0)
            finally:
                player.close()

    def test_waveform_scrub_cancelled_when_video_changes(self):
        from qimview.video_player.video_player_av import VideoPlayerAV

        player = VideoPlayerAV(use_decode_video_py=True, codec='cpu')
        timeline = player._audio_timeline
        slider = player.play_position_gui
        try:
            player.resize(900, 500)
            player.show()
            timeline.set_source('video.mp4', 0, 10.0, True)
            timeline.set_waveform([(-0.5, 0.5)])
            timeline.show()
            slider.setRange(0, 90000)
            self.app.processEvents()
            with patch.object(player, 'set_play_position') as seek:
                QTest.mousePress(timeline, QtCore.Qt.MouseButton.LeftButton,
                                 pos=timeline._timeline_rect().center())
                self.assertTrue(slider.isSliderDown())
                player.set_video('other.mp4')
                self.assertFalse(slider.isSliderDown())
                self.assertFalse(timeline._dragging)
                seek.assert_not_called()
        finally:
            player.close()

    def test_waveform_playhead_is_visible_while_loading(self):
        timeline = AudioTimelineWidget()
        timeline.resize(320, 52)
        timeline.set_source('video.mp4', 0, 10.0, True)
        timeline.set_position(5.0)
        timeline.show()
        image = QtGui.QImage(timeline.size(), QtGui.QImage.Format.Format_ARGB32)
        image.fill(QtGui.QColor(0, 0, 0, 0))
        timeline.render(image)
        rect = timeline._timeline_rect()
        x = rect.left() + round((rect.width() - 1) / 2)
        self.assertGreater(image.pixelColor(x, rect.top()).red(), 100)
        timeline.close()

    def test_progressive_batches_remain_visible_while_loading(self):
        timeline = AudioTimelineWidget()
        timeline.resize(320, 52)
        timeline.set_source('video.mp4', 0, 10.0, True)
        timeline.show()
        timeline._loading = True

        timeline._apply_result({
            'waveform': [[-0.25, 0.25]],
            'transient': [0.8],
            'complete': False,
        })

        self.assertEqual(timeline._waveform, [(-0.25, 0.25)])
        self.assertEqual(timeline._transient, [0.8])
        self.assertTrue(timeline._loading)
        image = QtGui.QImage(timeline.size(), QtGui.QImage.Format.Format_ARGB32)
        timeline.render(image)
        self.assertFalse(image.isNull())

        timeline._apply_result({
            'waveform': [[-0.5, 0.5]],
            'transient': [0.2],
            'complete': True,
        })

        self.assertEqual(timeline._waveform, [(-0.25, 0.25), (-0.5, 0.5)])
        self.assertEqual(timeline._transient, [0.8, 0.2])
        self.assertFalse(timeline._loading)
        timeline.close()

    def test_transient_curve_is_rendered_over_waveform(self):
        timeline = AudioTimelineWidget()
        timeline.resize(320, 52)
        timeline.set_source('video.mp4', 0, 1.0, True)
        timeline._apply_result({
            'waveform': [[-0.1, 0.1]] * 60,
            'transient': [0.0] * 30 + [0.9] + [0.0] * 29,
            'complete': True,
        })
        timeline.show()
        self.app.processEvents()
        image = QtGui.QImage(timeline.size(), QtGui.QImage.Format.Format_ARGB32)
        image.fill(QtGui.QColor(0, 0, 0))
        timeline.render(image)
        orange_pixels = 0
        for y in range(5, 15):
            for x in range(150, 170):
                color = image.pixelColor(x, y)
                if color.red() > 200 and 130 < color.green() < 220 and color.blue() < 120:
                    orange_pixels += 1
        self.assertGreater(orange_pixels, 0)
        timeline.close()

    def test_misaligned_transient_batch_is_reported(self):
        timeline = AudioTimelineWidget()
        timeline.set_source('video.mp4', 0, 1.0, True)
        timeline._apply_result({
            'waveform': [[-0.5, 0.5]],
            'transient': [],
            'complete': False,
        })
        self.assertEqual(timeline.toolTip(), 'Invalid waveform data')
        self.assertIsNone(timeline._waveform)
        timeline.close()

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg executable unavailable')
    def test_waveform_process_loads_audio_without_blocking_ui(self):
        with tempfile.TemporaryDirectory() as directory:
            ffmpeg = shutil.which('ffmpeg')
            if ffmpeg is None:
                self.skipTest('FFmpeg executable unavailable')
            video_path = os.path.join(directory, 'video.avi')
            audio_path = os.path.join(directory, 'audio.wav')
            output_path = os.path.join(directory, 'with_audio.avi')
            writer = cv2.VideoWriter(
                video_path, getattr(cv2, 'VideoWriter_fourcc')(*'MJPG'), 10, (32, 32)
            )
            if not writer.isOpened():
                self.skipTest('OpenCV cannot create an MJPEG video')
            for value in range(10):
                writer.write(np.full((32, 32, 3), value * 16, dtype=np.uint8))
            writer.release()

            sample_rate = 48000
            samples = (
                np.sin(2 * math.pi * 440 * np.arange(sample_rate) / sample_rate)
                * 1000
            ).astype('<i2')
            samples[24000:24480] = (
                np.sin(2 * math.pi * 1400 * np.arange(480) / sample_rate)
                * 20000
            ).astype('<i2')
            stereo = np.column_stack((samples, samples))
            with wave.open(audio_path, 'wb') as audio:
                audio.setnchannels(2)
                audio.setsampwidth(2)
                audio.setframerate(sample_rate)
                audio.writeframes(stereo.tobytes())

            subprocess.run(
                [
                    ffmpeg, '-y', '-v', 'error',
                    '-i', video_path, '-i', audio_path,
                    '-map', '0:v:0', '-map', '1:a:0',
                    '-c:v', 'copy', '-c:a', 'pcm_s16le', '-shortest', output_path,
                ],
                check=True, capture_output=True,
            )

            timeline = AudioTimelineWidget()
            try:
                timeline.set_source(output_path, 0, 1.0, True)
                timeline.set_timeline_visible(True)
                self.assertTrue(timeline.isVisible())
                for _ in range(200):
                    self.app.processEvents()
                    if timeline._has_result or timeline._error:
                        break
                    QTest.qWait(25)
                waveform = timeline._waveform
                self.assertIsNotNone(waveform, timeline.toolTip())
                if waveform is None:
                    self.fail('Waveform worker returned no data')
                self.assertGreater(max(max(pair) for pair in waveform), 0.4)
                self.assertTrue(timeline._has_result, 'Waveform did not finish loading')
                self.assertEqual(len(timeline._transient), len(waveform))
                self.assertGreater(max(timeline._transient[28:33]), 0.4)
            finally:
                timeline.stop()
                timeline.close()
