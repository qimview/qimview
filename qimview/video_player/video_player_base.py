from typing import Union, Generator, List, Optional, Iterator, NewType

from qimview.utils.qt_imports                          import QtWidgets, QtCore, QtGui
from qimview.image_viewers.qt_image_viewer             import QTImageViewer
from qimview.image_viewers.gl_image_viewer_shaders     import GLImageViewerShaders
from qimview.parameters.numeric_parameter              import NumericParameter
from qimview.parameters.numeric_parameter_gui          import NumericParameterGui
from qimview.image_viewers.image_filter_parameters     import ImageFilterParameters
from qimview.image_viewers.image_filter_parameters_gui import ImageFilterParametersGui
from qimview.image_viewers.image_viewer                import ImageViewer
from qimview.image_viewers.fullscreen_helper           import FullScreenHelper
from qimview.video_player.timeline_slider              import TimelineSlider

# Class that derives from ImageViewer
ImageViewerClass = NewType('ImageViewerClass', ImageViewer)

class VideoFilterControls(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self._grid = QtWidgets.QGridLayout(self)
        self._controls = []
        self._columns = 0
        self._comparison_control = None

    def add_control(self, add_slider, callback, comparison=False):
        control = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(control)
        layout.setContentsMargins(0, 0, 0, 0)
        add_slider(layout, callback)
        self._controls.append(control)
        if comparison:
            self._comparison_control = control
            control.hide()
        self._columns = 0
        self.set_available_width(self.width())

    def set_comparison_available(self, available):
        if self._comparison_control is not None:
            self._comparison_control.setVisible(available)

    def set_available_width(self, width):
        columns = 4 if width >= 640 else 2 if width >= 320 else 1
        if self._columns == columns:
            return
        self._columns = columns
        for index, control in enumerate(self._controls):
            self._grid.addWidget(control, index // columns, index % columns)
        self._grid.invalidate()
        self.updateGeometry()

    def resizeEvent(self, event):
        self.set_available_width(event.size().width())
        super().resizeEvent(event)

class VideoPlayerBase(QtWidgets.QWidget):
    _SLIDER_POPUP_STYLE = (
        "QMenu { background-color: rgba(16, 20, 26, 210); "
        "border: 1px solid rgba(255, 255, 255, 48); border-radius: 6px; }"
        "QLabel { color: #f5f7fa; background: transparent; }"
        "QSlider { background: transparent; }"
        "QSlider::groove:vertical { width: 4px; background: rgba(255, 255, 255, 72); "
        "border-radius: 2px; }"
        "QSlider::handle:vertical { height: 12px; margin: 0 -5px; border-radius: 6px; "
        "background: #f5f7fa; border: 1px solid #546171; }"
    )

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._vertical_layout = QtWidgets.QVBoxLayout()
        self.setLayout(self._vertical_layout)
        # self.viewer_class = QTImageViewer
        self.viewer_class = GLImageViewerShaders
        self.widget: Union[GLImageViewerShaders, QTImageViewer]
        self.widget = self.viewer_class() # event_recorder = self.event_recorder)
        self.widget.set_synchronization_callback(self.on_synchronize)
        # don't show the histogram
        self.widget.show_histogram = False
        self.widget._show_text = False
        self.setGeometry(0, 0, self.widget.width(), self.widget.height())

        self._filters_widget = self._add_filters()
        self.synchronize_filters : bool = True
        self._hor_layout = QtWidgets.QHBoxLayout()
        self._add_play_pause_button(       self._hor_layout)
        self._add_forward_button(          self._hor_layout)
        self._add_backward_button(         self._hor_layout)
        self._add_playback_speed_slider(   self._hor_layout)


        self._audio_mute_button = QtWidgets.QToolButton(self)
        self._audio_mute_button.setCheckable(True)
        self._audio_mute_button.setToolTip("Mute audio")
        self._audio_mute_button.setAccessibleName("Mute audio")
        self._audio_mute_button.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaVolume)
        )
        self._audio_mute_button.clicked.connect(self._toggle_audio_mute)
        self._audio_volume_menu = QtWidgets.QMenu(self._audio_mute_button)
        self._audio_volume_menu.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        self._audio_volume_menu.setStyleSheet(self._SLIDER_POPUP_STYLE)
        self._audio_mute_button.setMenu(self._audio_volume_menu)
        self._audio_mute_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        volume_widget = QtWidgets.QWidget(self._audio_volume_menu)
        volume_layout = QtWidgets.QVBoxLayout(volume_widget)
        self._audio_volume_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Vertical, volume_widget)
        self._audio_volume_slider.setRange(0, 100)
        self._audio_volume_slider.setValue(70)
        self._audio_volume_slider.setFixedHeight(120)
        self._audio_volume_slider.setToolTip("Audio volume")
        self._audio_volume_slider.setAccessibleName("Audio volume")
        self._audio_volume_slider.valueChanged.connect(self._set_audio_volume)
        volume_layout.addWidget(self._audio_volume_slider, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)
        volume_action = QtWidgets.QWidgetAction(self._audio_volume_menu)
        volume_action.setDefaultWidget(volume_widget)
        self._audio_volume_menu.addAction(volume_action)
        self._audio_mute_button.setVisible(False)
        self._hor_layout.addWidget(self._audio_mute_button)
        self.playback_speed_gui.setToolTip(
            "Audio is available at normal (1x) playback speed"
        )

        self._add_playback_position_slider(self._hor_layout)
        self._add_loop_button(             self._hor_layout)

        self._vertical_layout.addWidget(self._filters_widget)
        self._vertical_layout.addWidget(self.widget, stretch=1)
        self._vertical_layout.addLayout(self._hor_layout)
        self._swap_videos : bool = False

        # FullScreen helper features
        self._fullscreen      : FullScreenHelper = FullScreenHelper()

    def _toggle_audio_mute(self, muted: bool) -> None:
        self._audio_muted = muted
        self._audio_mute_button.setToolTip("Unmute audio" if muted else "Mute audio")
        icon = (
            QtWidgets.QStyle.StandardPixmap.SP_MediaVolumeMuted
            if muted
            else QtWidgets.QStyle.StandardPixmap.SP_MediaVolume
        )
        self._audio_mute_button.setIcon(self.style().standardIcon(icon))

    def _set_audio_volume(self, value):
        pass

    def _add_filters(self) -> QtWidgets.QWidget:
        self.filter_params = ImageFilterParameters()
        self.filter_params_gui = ImageFilterParametersGui(self.filter_params, name="TestViewer")

        filters_widget = VideoFilterControls()
        callback = self.update_image_intensity_event
        filters_widget.add_control(self.filter_params_gui.add_blackpoint, callback)
        filters_widget.add_control(self.filter_params_gui.add_whitepoint, callback)
        filters_widget.add_control(self.filter_params_gui.add_gamma, callback)
        if self.viewer_class is GLImageViewerShaders:
            filters_widget.add_control(self.filter_params_gui.add_sharpness, callback)
        filters_widget.add_control(self.filter_params_gui.add_g_r, callback)
        filters_widget.add_control(self.filter_params_gui.add_g_b, callback)
        if self.viewer_class is GLImageViewerShaders:
            filters_widget.add_control(self.filter_params_gui.add_interpolation, callback)
        filters_widget.add_control(self.filter_params_gui.add_imdiff_factor, callback, comparison=True)

        filters_widget.setVisible(False)

        return filters_widget

    def update_image_intensity_event(self):
        self.widget.filter_params.copy_from(self.filter_params)
        # print(f"parameters {self.filter_params}")
        self.on_synchronize(self.widget)
        self.widget.viewer_update()

    def _add_play_pause_button(self, hor_layout):
        self._button_play_pause = QtWidgets.QPushButton()
        self._icon_play = self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay)
        self._icon_pause = self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause)
        self._button_play_pause.setIcon(self._icon_play)
        hor_layout.addWidget(self._button_play_pause)

    @staticmethod
    def _make_whitebackground_icon(icon):
        pixmap = icon.pixmap(QtCore.QSize(28, 28))
        painter = QtGui.QPainter(pixmap)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(pixmap.rect(), QtCore.Qt.GlobalColor.white)
        painter.end()
        return QtGui.QIcon(pixmap)

    def _add_forward_button(self, hor_layout):
        self._button_forward = QtWidgets.QPushButton()
        self._icon_forward = self._make_whitebackground_icon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaSeekForward))
        self._button_forward.setIcon(self._icon_forward)
        hor_layout.addWidget(self._button_forward)

    def _add_backward_button(self, hor_layout):
        self._button_backward = QtWidgets.QPushButton()
        self._icon_backward = self._make_whitebackground_icon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaSeekBackward))
        self._button_backward.setIcon(self._icon_backward)
        hor_layout.addWidget(self._button_backward)

    def _add_loop_button(self, hor_layout):
        self._button_loop = QtWidgets.QPushButton()
        self._button_loop.setCheckable(True)
        self._button_loop.setChecked(True)
        self._button_loop.clicked.connect(self.loop_clicked)
        self._icon_loop = self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_BrowserReload)
        self._button_loop.setIcon(self._icon_loop)
        hor_layout.addWidget(self._button_loop)
        
    def _add_playback_speed_slider(self, hor_layout):
        # Playback speed slider
        self.playback_speed = NumericParameter()
        self.playback_speed.float_scale = 100
        self.playback_speed_gui = NumericParameterGui(name="x", param=self.playback_speed)
        self.playback_speed_gui.decimals = 1
        self.playback_speed_gui.set_pressed_callback(self.pause)
        self.playback_speed_gui.set_released_callback(self.reset_play)
        self.playback_speed_gui.set_valuechanged_callback(self.speed_value_changed)
        self.playback_speed_gui.create()
        self.playback_speed_gui.setTextFormat(lambda p: f"{pow(2,p.float):0.2f}")
        self.playback_speed_gui.setRange(-300, 300)
        self.playback_speed_gui.update()
        self.playback_speed_gui.updateText()
        self._playback_speed_button = QtWidgets.QToolButton(self)
        self._playback_speed_button.setFixedWidth(70)
        self._playback_speed_button.setText(f"{pow(2, self.playback_speed.float):0.2f}x")
        self._playback_speed_button.setToolTip("Playback speed")
        self._playback_speed_button.setAccessibleName("Playback speed")
        self._playback_speed_menu = QtWidgets.QMenu(self._playback_speed_button)
        self._playback_speed_menu.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        self._playback_speed_menu.setStyleSheet(self._SLIDER_POPUP_STYLE)
        self._playback_speed_button.setMenu(self._playback_speed_menu)
        self._playback_speed_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        speed_widget = QtWidgets.QWidget(self._playback_speed_menu)
        speed_layout = QtWidgets.QVBoxLayout(speed_widget)
        self.playback_speed_gui.setOrientation(QtCore.Qt.Orientation.Vertical)
        self.playback_speed_gui.setFixedHeight(120)
        self.playback_speed_gui.add_to_layout(speed_layout)
        speed_layout.setAlignment(self.playback_speed_gui.label, QtCore.Qt.AlignmentFlag.AlignHCenter)
        speed_layout.setAlignment(self.playback_speed_gui, QtCore.Qt.AlignmentFlag.AlignHCenter)
        speed_action = QtWidgets.QWidgetAction(self._playback_speed_menu)
        speed_action.setDefaultWidget(speed_widget)
        self._playback_speed_menu.addAction(speed_action)
        self.playback_speed_gui.valueChanged.connect(
            lambda: self._playback_speed_button.setText(f"{pow(2, self.playback_speed.float):0.2f}x")
        )
        hor_layout.addWidget(self._playback_speed_button)
        self.playback_speed_gui.setSingleStep(1)
        self.playback_speed_gui.setPageStep(10)
        self.playback_speed_gui.setTickInterval(100)
        self.playback_speed_gui.setTickPosition(QtWidgets.QSlider.TickPosition.TicksRight)

    def _add_playback_position_slider(self, hor_layout):
        # Position slider
        self._play_position = NumericParameter()
        self._play_position.float_scale = 10000 #  Higher scale to handle high FPS like 800
        self.play_position_gui = TimelineSlider(name="sec:", param=self._play_position)
        self.play_position_gui.decimals = 4
        self.play_position_gui.set_pressed_callback(self.pause)
        self.play_position_gui.set_released_callback(self.reset_play)
        # Disable video update while moving the slider, only update the label
        self.play_position_gui.tracking_textonly = True
        self.play_position_gui.set_valuechanged_callback(self.slider_value_changed)
        self.play_position_gui.create()
        self.play_position_gui.add_to_layout(hor_layout,5)

    def loop_clicked(self):
        pass # to override

    def on_synchronize(self, viewer : ImageViewerClass) -> None:
        pass

    def pause(self):
        pass # to override

    def reset_play(self):
        pass # to override

    def slider_value_changed(self):
        pass # to override

    def speed_value_changed(self):
        pass # to override

    def play_pause(self):
        pass # to override

    def set_play_position(self, recursive=True, fromGUI=False):
        pass # to override

    def update_position(self, precision=0.02, recursive=True, force=False) -> bool:
        pass # to override

    def swapVideos(self) -> None:
        self._swap_videos = not self._swap_videos

    def changeComparisonRef(self) -> None:
        pass # to override

    def setTimeShifts(self) -> None:
        pass # to override

    def getTimeShifts(self) -> list[float]:
        return []

    @property
    def vertical_layout(self):
        return self._vertical_layout

    @property
    def filters_widget(self):
        return self._filters_widget

    @property
    def frame_duration(self) -> float:
        return 0.1 # to override

    @property
    def play_position(self) -> float:
        return self.play_position_gui.param.float
    
    @play_position.setter
    def play_position(self, p:float):
        """
        Returns:
            float: The current position displayed by the slider
        """
        self.play_position_gui.param.float = p

    def closeEvent(self, event):
        # do stuff
        print("closing player")
        self.play_position_gui.stop_preview()
        self.pause()
        can_exit=True
        if can_exit:
            event.accept() # let the window close
        else:
            event.ignore()
