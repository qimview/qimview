import unittest
from typing import cast
from unittest.mock import patch

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest

from qimview.image_viewers.multi_view import MultiView, ViewerType
from qimview.video_player.video_player_av import VideoPlayerAV
from qimview.video_player.video_player_base import VideoPlayerBase
from qimview.video_player.video_scheduler import VideoScheduler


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


if __name__ == "__main__":
    unittest.main()