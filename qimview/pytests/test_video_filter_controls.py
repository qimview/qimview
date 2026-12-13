import unittest
from typing import cast

from PySide6 import QtWidgets

from qimview.video_player.video_player_av import VideoPlayerAV
from qimview.video_player.video_player_base import VideoPlayerBase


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
            sliders.g_r_gui, sliders.g_b_gui, sliders.imdiff_factor_gui,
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


if __name__ == "__main__":
    unittest.main()