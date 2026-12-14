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
        self._add_loop_button(             self._hor_layout)
        self._add_playback_speed_slider(   self._hor_layout)
        self._add_playback_position_slider(self._hor_layout)
        self._vertical_layout.addWidget(self._filters_widget)
        self._vertical_layout.addWidget(self.widget, stretch=1)
        self._vertical_layout.addLayout(self._hor_layout)
        self._swap_videos : bool = False

        # FullScreen helper features
        self._fullscreen      : FullScreenHelper = FullScreenHelper()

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
        self.playback_speed_gui.add_to_layout(hor_layout,1)
        self.playback_speed_gui.setSingleStep(1)
        self.playback_speed_gui.setPageStep(10)
        self.playback_speed_gui.setTickInterval(100)
        self.playback_speed_gui.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)

    def _add_playback_position_slider(self, hor_layout):
        # Position slider
        self._play_position = NumericParameter()
        self._play_position.float_scale = 10000 #  Higher scale to handle high FPS like 800
        self.play_position_gui = NumericParameterGui(name="sec:", param=self._play_position)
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
        self.pause()
        can_exit=True
        if can_exit:
            event.accept() # let the window close
        else:
            event.ignore()
