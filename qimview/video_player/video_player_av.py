import os
import re
import sys
import numpy as np
from typing import TypeAlias

if os.name == 'nt' and os.path.isdir("c:\\ffmpeg\\bin"):
    os.add_dll_directory("c:\\ffmpeg\\bin")
    #os.add_dll_directory("C:\\Users\\karl\\GIT\\vcpkg\\packages\\ffmpeg_x64-windows-release\\bin")

from qimview.video_player.video_frame import FrameType

from qimview.utils.qt_imports                          import QtWidgets, QtCore, QtGui, QtMultimedia
from qimview.image_viewers.gl_image_viewer_shaders     import GLImageViewerShaders
from qimview.utils.viewer_image                        import ViewerImage, ImageFormat
from qimview.video_player.video_scheduler              import VideoScheduler
from qimview.video_player.video_player_base            import VideoPlayerBase, ImageViewerClass
from qimview.video_player.video_player_key_events      import VideoPlayerKeyEvents
from qimview.video_player.audio_timeline               import AudioTimelineWidget
from qimview.video_player.video_frame                  import VideoFrame

try:
    ffmpeg_path = os.path.join(os.environ.get('FFMPEG_ROOT', ''),'bin')
    if os.name == 'nt' and os.path.isdir(ffmpeg_path):
        os.add_dll_directory(ffmpeg_path)

    import decode_video_py as decode_lib
    has_decode_video_py = True
except Exception as e:
    print("Failed to load decode_video_py")
    has_decode_video_py = False
print(f"{has_decode_video_py=}")

from qimview.video_player.video_frame_provider_cpp import VideoFrameProviderCpp
from qimview.video_player.video_player_config      import VideoConfig
from qimview.video_player.test_video_frame_provider_cpp import get_best_device

try:
    import av
    from av import container
    has_av = True
    from qimview.video_player.video_frame_provider import VideoFrameProvider
except ImportError as e:
    print(f"{e}")
    VideoFrameProvider : TypeAlias = None
    has_av = False

VideoFrameProviderType : TypeAlias = VideoFrameProviderCpp | VideoFrameProvider 

# Class of different styles
class style():
    BLACK = '\033[30m'
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    UNDERLINE = '\033[4m'
    RESET = '\033[0m'

def print_error(mess:str) -> None:
    print(f"{style.RED}ERROR:{mess}{style.RESET}")

def print_warning(mess:str) -> None:
    print(f"{style.BLUE}WARNING:{mess}{style.RESET}")

def print_log(mess:str) -> None:
    print(f"{style.CYAN}LOG:{mess}{style.RESET}")

class AverageTime:
    def __init__(self):
        self._sum     : float = 0
        self._counter : int = 0
    def add_time(self,t):
        self._sum += t
        self._counter +=1
    def average(self):
        if self._counter>0:
            return self._sum/self._counter
        else:
            return -1


class VideoPlayerAV(VideoPlayerBase):

    def __init__(self, parent=None, 
                 use_decode_video_py : bool = has_decode_video_py, 
                 codec : str = 'auto') -> None:
        super().__init__(parent)
        self.event_recorder = None
        self._use_decode_video_py : bool = use_decode_video_py
        self._codec : str = codec
        self._audio_enabled = use_decode_video_py
        self._audio_available = False
        self._audio_sink = None
        self._audio_output_device = None
        self._audio_sink_checked = False
        self._audio_pending = b""
        self._audio_muted = False
        self._slow_playback_dialog : QtWidgets.QMessageBox | None = None
        self._audio_timer = QtCore.QTimer(self)
        self._audio_timer.setInterval(10)
        self._audio_timer.timeout.connect(self._pump_audio)
        self._audio_timeline = AudioTimelineWidget(self.widget)
        self._audio_timeline.scrub_started.connect(lambda: self.play_position_gui.setSliderDown(True))
        self._audio_timeline.scrub_moved.connect(self._seek_from_audio_timeline)
        self._audio_timeline.scrub_finished.connect(lambda: self.play_position_gui.setSliderDown(False))
        self._audio_timeline.hover_moved.connect(self._preview_audio_timeline)
        self._audio_timeline.hover_left.connect(
            lambda: self.play_position_gui._preview.hide_for(self._audio_timeline)
        )
        self._audio_timeline_button = QtWidgets.QToolButton(self)
        self._audio_timeline_button.setCheckable(True)
        self._audio_timeline_button.setText("Waveform")
        self._audio_timeline_button.setToolTip("Show audio waveform timeline")
        self._audio_timeline_button.setAccessibleName("Show audio waveform timeline")
        self._audio_timeline_button.toggled.connect(self._audio_timeline.set_timeline_visible)
        self._audio_timeline_button.hide()
        self.play_position_gui.valueChanged.connect(self._update_audio_timeline_position)

        # Key event class
        self._key_events   : VideoPlayerKeyEvents   = VideoPlayerKeyEvents(self)

        self.widget.add_help_tab('VideoPlayer keys',  self._key_events.markdown_help())
        self.widget.add_help_links(self._key_events.help_links())

        self._install_controls_overlay()

        # is show required here?
        self.show()
        self._im = None
        self._button_play_pause.clicked.connect(self.play_pause)
        self._button_backward.clicked.connect(self.play_backward)
        self._button_forward.clicked.connect(self.play_forward)
        self._button_backward.setToolTip("Play backward -10 seconds")
        self._button_forward.setToolTip("Play forward +10 seconds")

        self._container : container.InputContainer | None = None

        self._scheduler : VideoScheduler = VideoScheduler()
        self._start_video_time : float = 0
        self.loop_start_time  : float = 0
        self.loop_end_time    : float = -1 # -1 means end of video
        self._skipped : int = 0
        if use_decode_video_py:
            self._frame_provider : VideoFrameProviderType = VideoFrameProviderCpp(
                audio_enabled=self._audio_enabled
            )
        else:
            self._frame_provider : VideoFrameProviderType = VideoFrameProvider()
        self._displayed_pts : int = -1
        self._name : str = "video player"
        self._t1 : AverageTime = AverageTime()
        self._t2 : AverageTime = AverageTime()
        self._t3 : AverageTime = AverageTime()
        self._t4 : AverageTime = AverageTime()
        self._t5 : AverageTime = AverageTime()
        self._max_skip : int = 10

        self._filename            : str                 = "none"
        self._video_stream_number : int                 = 0
        self._basename            : str                 = "none"
        self._initialized         : bool                = False
        self._compare_players     : list[VideoPlayerAV] = []
        self._compare_idx         : int                 = 0 # index of the video to compare within the _compare_players list
        self._compare_timeshift   : list[float]         = [] # time shift for each comparing player
        self.widget.image_ref_name = f"Video {self._compare_idx+1}"

    def _install_controls_overlay(self) -> None:
        self.vertical_layout.removeWidget(self.filters_widget)
        self.vertical_layout.removeItem(self._hor_layout)
        self._hor_layout.setContentsMargins(0, 0, 0, 0)
        self._hor_layout.setSpacing(6)

        self._filter_controls_overlay = self.filters_widget
        self._filter_controls_overlay.setParent(self.widget)
        self._filter_controls_overlay.setObjectName("videoFilterControls")

        self._controls_overlay = QtWidgets.QFrame(self.widget)
        self._controls_overlay.setObjectName("videoPlaybackControls")
        self._center_playing = False
        self._center_hover = False
        self._center_play_pause = QtWidgets.QToolButton(self.widget)
        self._center_play_pause.setFixedSize(56, 56)
        self._center_play_pause.setIconSize(QtCore.QSize(28, 28))
        self._center_play_pause.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._center_play_pause.setStyleSheet(
            "QToolButton { background: rgba(16, 20, 26, 190); color: white; "
            "border: 1px solid rgba(255, 255, 255, 100); border-radius: 28px; }"
            "QToolButton:hover { background: rgba(16, 20, 26, 230); }"
        )
        self._center_icon_play = self._make_center_icon(self._icon_play)
        self._center_icon_pause = self._make_center_icon(self._icon_pause)
        self._icon_play = self._center_icon_play
        self._icon_pause = self._center_icon_pause
        self._button_play_pause.setIcon(self._icon_play)
        self._center_play_pause.clicked.connect(self.play_pause)
        self._center_play_pause.installEventFilter(self)
        self._update_center_play_pause()
        overlay_style = (
            "QWidget#videoFilterControls, QFrame#videoPlaybackControls {"
            "background-color: rgba(16, 20, 26, 210);"
            "color: #f5f7fa;"
            "border: 1px solid rgba(255, 255, 255, 48);"
            "border-radius: 6px;"
            "}"
            "QWidget#videoFilterControls QLabel, QWidget#videoFilterControls QCheckBox, "
            "QFrame#videoPlaybackControls QLabel {"
            "color: #f5f7fa; background: transparent; border: none;"
            "}"
            "QWidget#videoFilterControls QSlider, QFrame#videoPlaybackControls QSlider {"
            "background: transparent;"
            "}"
            "QWidget#videoFilterControls QSlider::groove:horizontal, "
            "QFrame#videoPlaybackControls QSlider::groove:horizontal {"
            "height: 4px; background: rgba(255, 255, 255, 72); border: none; "
            "border-radius: 2px;"
            "}"
            "QWidget#videoFilterControls QSlider::sub-page:horizontal, "
            "QFrame#videoPlaybackControls QSlider::sub-page:horizontal {"
            "background: #83c9ff; border-radius: 2px;"
            "}"
            "QWidget#videoFilterControls QSlider::handle:horizontal, "
            "QFrame#videoPlaybackControls QSlider::handle:horizontal {"
            "width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; "
            "background: #f5f7fa; border: 1px solid #546171;"
            "}"
            "QFrame#videoPlaybackControls QPushButton, "
            "QFrame#videoPlaybackControls QToolButton {"
            "color: #f5f7fa; background: rgba(255, 255, 255, 24); "
            "border: 1px solid rgba(255, 255, 255, 64); border-radius: 4px; "
            "min-width: 28px; min-height: 28px;"
            "}"
            "QFrame#videoPlaybackControls QPushButton:hover, "
            "QFrame#videoPlaybackControls QToolButton:hover {"
            "background: rgba(255, 255, 255, 48);"
            "}"
            "QFrame#videoPlaybackControls QToolButton:checked {"
            "background: rgba(131, 201, 255, 72);"
            "}"
        )
        self._filter_controls_overlay.setStyleSheet(overlay_style)
        self._controls_overlay.setStyleSheet(overlay_style)
        controls_layout = QtWidgets.QVBoxLayout(self._controls_overlay)
        controls_layout.setContentsMargins(8, 4, 8, 4)
        mute_index = self._hor_layout.indexOf(self._audio_mute_button)
        if mute_index >= 0:
            self._hor_layout.insertWidget(mute_index + 1, self._audio_timeline_button)
        controls_layout.addLayout(self._hor_layout)
        controls_layout.addWidget(self._audio_timeline)
        self._audio_timeline_button.toggled.connect(self._position_controls_overlay)

        self.widget.installEventFilter(self)
        for overlay in (self._filter_controls_overlay, self._controls_overlay):
            overlay.installEventFilter(self)
            for child in overlay.findChildren(QtWidgets.QWidget):
                child.installEventFilter(self)
        self._controls_overlay.show()
        self._position_controls_overlay()

    def _position_controls_overlay(self) -> None:
        margin = 8
        overlay_width = max(0, self.widget.width() - 2 * margin)
        self._filter_controls_overlay.set_available_width(overlay_width)
        filter_height = self._filter_controls_overlay.sizeHint().height()
        self._filter_controls_overlay.setGeometry(
            margin, margin, overlay_width, filter_height
        )

        overlay_height = self._controls_overlay.sizeHint().height()
        overlay_y = max(margin, self.widget.height() - overlay_height - margin)
        self._controls_overlay.setGeometry(
            margin, overlay_y, overlay_width, overlay_height
        )
        self._center_play_pause.move(
            (self.widget.width() - self._center_play_pause.width()) // 2,
            (self.widget.height() - self._center_play_pause.height()) // 2,
        )
        self._center_play_pause.raise_()
        self._filter_controls_overlay.raise_()
        self._controls_overlay.raise_()

    @staticmethod
    def _make_center_icon(icon):
        pixmap = icon.pixmap(QtCore.QSize(28, 28))
        painter = QtGui.QPainter(pixmap)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(pixmap.rect(), QtCore.Qt.GlobalColor.white)
        painter.end()
        return QtGui.QIcon(pixmap)

    def _update_center_play_pause(self) -> None:
        playing = self._center_playing
        self._center_play_pause.setIcon(self._center_icon_pause if playing else self._center_icon_play)
        label = "Pause" if playing else "Play"
        self._center_play_pause.setToolTip(label)
        self._center_play_pause.setAccessibleName(label)
        self._center_play_pause.setVisible(not playing or self._center_hover)

    def eventFilter(self, watched, event):
        if (watched is self.widget and event.type() == QtCore.QEvent.Type.KeyPress
                and self.widget.isWindow() and self.widget.isFullScreen()):
            self.widget.keyPressEvent(event)
            if not event.isAccepted():
                self.keyPressEvent(event)
            return True
        if watched is self.widget and event.type() == QtCore.QEvent.Type.Resize:
            self._position_controls_overlay()
        elif watched is self.widget and event.type() == QtCore.QEvent.Type.MouseMove and isinstance(event, QtGui.QMouseEvent):
            center = self.widget.rect().center()
            region = QtCore.QRect(center.x() - 60, center.y() - 60, 120, 120)
            self._center_hover = region.contains(event.position().toPoint())
            self._update_center_play_pause()
        elif watched is self.widget and event.type() == QtCore.QEvent.Type.Leave:
            self._center_hover = False
            self._update_center_play_pause()
        elif watched is self._center_play_pause and event.type() in (QtCore.QEvent.Type.Enter, QtCore.QEvent.Type.Leave):
            self._center_hover = event.type() == QtCore.QEvent.Type.Enter
            self._update_center_play_pause()
        if event.type() == QtCore.QEvent.Type.Enter and self.window().isActiveWindow():
            focused = QtWidgets.QApplication.focusWidget()
            if watched is self.widget or (focused is not self.widget and not self.widget.isAncestorOf(focused)):
                self.widget.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
        return super().eventFilter(watched, event)

    def set_audio_enabled(self, enabled: bool) -> None:
        self._audio_enabled = bool(enabled and self._use_decode_video_py)
        visible = self._audio_enabled and self._audio_available
        self._audio_mute_button.setVisible(visible)
        if not visible:
            self._audio_volume_menu.close()
        if self._use_decode_video_py:
            self._frame_provider.set_audio_enabled(self._audio_enabled)
        if not self._audio_enabled:
            self._stop_audio()

    def _ensure_audio_sink(self) -> bool:
        if self._audio_sink is not None:
            return True
        if self._audio_sink_checked or not self._audio_enabled or not self._audio_available:
            return False
        self._audio_sink_checked = True

        device = QtMultimedia.QMediaDevices.defaultAudioOutput()
        if device.isNull():
            print_warning("No default audio output device is available")
            return False

        audio_format = QtMultimedia.QAudioFormat()
        audio_format.setSampleRate(self._frame_provider.audio_sample_rate)
        audio_format.setChannelCount(self._frame_provider.audio_channels)
        audio_format.setSampleFormat(QtMultimedia.QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(audio_format):
            print_warning("The default audio device does not support decoded PCM format")
            return False

        self._audio_sink = QtMultimedia.QAudioSink(device, audio_format, self)
        self._audio_sink.setVolume(
            0.0 if self._audio_muted else self._audio_volume_slider.value() / 100
        )
        return True

    def _set_audio_volume(self, value: int) -> None:
        if self._audio_sink is not None:
            self._audio_sink.setVolume(0.0 if self._audio_muted else value / 100)

    def _toggle_audio_mute(self, muted: bool) -> None:
        super()._toggle_audio_mute(muted)
        if self._audio_sink is not None:
            self._audio_sink.setVolume(0.0 if muted else self._audio_volume_slider.value() / 100)

    def _start_audio(self) -> None:
        if not self._audio_enabled or abs(self._scheduler._playback_speed - 1.0) > 0.001:
            return
        if not self._ensure_audio_sink():
            return
        self._frame_provider.set_audio_position(max(0.0, self.play_position))
        self._audio_pending = b""
        if self._audio_sink.state() == QtMultimedia.QtAudio.State.StoppedState:
            self._audio_output_device = self._audio_sink.start()
        self._audio_timer.start()

    def _restart_audio_sink(self) -> None:
        should_restart = self._scheduler.is_running and self._audio_enabled
        if not should_restart:
            return
        self._stop_audio()
        QtCore.QTimer.singleShot(0, self._start_audio)

    def _stop_audio(self) -> None:
        self._audio_timer.stop()
        self._audio_pending = b""
        self._audio_output_device = None
        if (
            self._audio_sink is not None
            and self._audio_sink.state() != QtMultimedia.QtAudio.State.StoppedState
        ):
            self._audio_sink.stop()
        if self._audio_sink is not None:
            self._audio_sink.deleteLater()
            self._audio_sink = None
            self._audio_sink_checked = False

    def _pump_audio(self) -> None:
        if not self._audio_enabled or not self._scheduler.is_running or self._audio_sink is None:
            self._audio_timer.stop()
            return
        if self._audio_sink.state() == QtMultimedia.QtAudio.State.StoppedState:
            self._audio_output_device = self._audio_sink.start()
        if self._audio_output_device is None:
            return

        if self._audio_pending:
            written = self._audio_output_device.write(self._audio_pending)
            if written > 0:
                self._audio_pending = self._audio_pending[written:]
            return

        bytes_free = self._audio_sink.bytesFree()
        if bytes_free <= 0:
            return
        data = self._frame_provider.read_audio_data(min(bytes_free, 16 * 1024))
        if data:
            written = self._audio_output_device.write(data)
            self._audio_pending = data[written:] if written > 0 else data

    @property
    def scheduler(self) -> VideoScheduler:
        return self._scheduler

    @property
    def frame_provider(self) -> VideoFrameProviderType :
        return self._frame_provider

    @property
    def frame_duration(self) -> float:
        if self.frame_provider:
            return self.frame_provider.frame_duration
        else:
            return 0.1
    
    @property
    def guessed_gop_size(self) -> int:
        if self.frame_provider._guessed_gop_size > 0:
            return self.frame_provider._guessed_gop_size
        else:
            if self._frame_provider._framerate>0:
                return int(self._frame_provider._framerate+0.5)
            else:
                return int(self._container.get_codec_ctx().get().gop_size)

    def empty_compare(self):
        for player in self._compare_players:
            player.set_audio_enabled(True)
        self._compare_players = []
        self.filters_widget.set_comparison_available(False)
        self._position_controls_overlay()
        
    def compare(self, player):
        self._compare_players.append(player)
        self._compare_timeshift.append(0)
        player.set_audio_enabled(False)
        self.filters_widget.set_comparison_available(True)
        self._position_controls_overlay()
        print(f"{self._compare_players=} {self._compare_timeshift=}")

    def changeComparisonRef(self):
        nb_comparisons = len(self._compare_players)
        if nb_comparisons > 1:
            self._compare_idx = (self._compare_idx + 1) % nb_comparisons
            self.widget.image_ref_name = f"Video {self._compare_idx+1}"
            # print(f"{self._compare_idx=}")

    def on_synchronize(self, viewer : ImageViewerClass) -> None:
        # Synchronize other viewer to calling viewer
        for v in self._compare_players:
            if v.widget != viewer:
                 viewer.synchronize_data(v.widget)
                 if self.synchronize_filters:
                     v.widget.filter_params.copy_from(viewer.filter_params)
                 v.widget.viewer_update()

    def set_name(self, n:str):
        self._name = n

    def set_video(self, filename):
        """ Set input video filename and optionally stream number

        Args:
            filename (string): filename or filename:stream_number
        """
        self._cancel_audio_timeline_scrub()
        # Pause video if running
        self.pause()
        res = re.match(r'^(.*):(\d+)$', filename)
        if res:
            self._filename = res.group(1)
            self._video_stream_number = int(res.group(2))
            print(f"{self._video_stream_number=}")
        else:
            self._filename = filename
            self._video_stream_number = 0
        self.play_position_gui.set_preview_source(self._filename, self._video_stream_number)
        self._audio_timeline_button.setChecked(False)
        self._audio_timeline_button.hide()
        self._audio_timeline.set_source(
            self._filename, self._video_stream_number, 0.0, False
        )
        self._basename = os.path.basename(self._filename)
        self._audio_available = False
        self._audio_mute_button.hide()
        self._audio_volume_menu.close()

        self._initialized = False
        # Reset textures if used
        if self.viewer_class is GLImageViewerShaders:
            if self.widget.texture:     self.widget.texture.reset()
            if self.widget.texture_ref: self.widget.texture_ref.reset()

    def set_pause(self):
        """ Method called from scheduler """
        self._center_playing = False
        self._update_center_play_pause()
        self._frame_provider.playing = False
        if self._audio_enabled:
            self._stop_audio()
        if self.viewer_class is GLImageViewerShaders:
            self.widget.resetTextureBuffers()

    def pause(self):
        """ Method called from video player """
        self._was_active = self._scheduler.is_running
        self._scheduler.pause()
        self._stop_audio()
    
    def set_play(self):
        """ Method called from scheduler """
        self._center_playing = True
        self._update_center_play_pause()
        self._frame_provider.playing = True
        self._start_video_time = self._frame_provider.get_time()
        self._start_audio()
        print(f"set_play _start_video_time = {self._start_video_time:0.3f}")

    def reset_play(self):
        if self.play_position_gui.tracking_textonly:
            self.set_play_position(fromGUI=True)
        if self._was_active:
            self._scheduler.play()

    def start_decode(self):
        if not self._scheduler.is_running:
            self._scheduler.pause()
        players = [self]
        players.extend(self._compare_players)
        self._scheduler.set_players(players)
        timeshifts = [0]
        timeshifts.extend(self._compare_timeshift)
        self._scheduler.set_timeshifts(timeshifts)
        self._scheduler.start_decode(self._frame_provider.get_time())
        
    def loop_clicked(self):
        self._scheduler._loop = self._button_loop.isChecked()

    def play_pause(self):
        # If the number of players has changes, restart decode
        if len(self.scheduler._players) != len(self._compare_players)+1:
            self._button_play_pause.setIcon(self._icon_pause)
            self.start_decode()
        else:
            if self.scheduler.is_running:
                self.pause()
                self._button_play_pause.setIcon(self._icon_play)
            else:
                self._button_play_pause.setIcon(self._icon_pause)
                self._scheduler.play()

    def play_backward(self):
        self.play_position = max(0, self.play_position - 10)
        self.set_play_position(fromGUI=True, exact=False)
        self.update_position(force=True)

    def play_forward(self):
        self.play_position += 10
        self.set_play_position(fromGUI=True, exact=False)
        self.update_position(force=True)

    def slider_value_changed(self):
        self.set_play_position(fromGUI=True)

    def set_play_position(self, recursive=True, fromGUI=False, exact=True):
        """ Sets the play position based on the member play_position

        Args:
            recursive (bool, optional): _description_. Defaults to True.
            fromGUI (bool, optional): _description_. Defaults to False.
        """
        # print(f"{self._name} set_play_position {fromGUI=} {self.play_position=}")
        # Here, instead of resetting the frame_buffer, we want to use existing frames
        # as much as possible
        buffer = self._frame_provider.frame_buffer
        was_playing = self._frame_provider.playing
        if buffer:
            buffer.reset()
        self._frame_provider.set_time(self.play_position, exact=exact)
        self._start_video_time = self.play_position
        if buffer and was_playing:
            buffer.start_thread()
        if self._audio_enabled:
            self._frame_provider.set_audio_position(max(0.0, self.play_position))
            self._restart_audio_sink()
        for idx, p in enumerate(self._compare_players):
            p.play_position = self.play_position + self._compare_timeshift[idx]
            p.set_play_position(recursive=False, exact=exact)
            p.update_position(recursive=False, force=fromGUI)
        if recursive and self._scheduler.is_running:
            self._scheduler.reset_clock()
        self.display_frame(self._frame_provider.frame)
        
    def setTimeShifts(self) -> None:
        play_position = self.play_position
        for idx, p in enumerate(self._compare_players):
            self._compare_timeshift[idx] = p.play_position - play_position
            print_log(f"Setting time shift for player {idx} as {self._compare_timeshift[idx]}")

    def getTimeShifts(self) -> list[float]:
        return self._compare_timeshift

    def speed_value_changed(self):
        # print(f"{self._name} New speed value {self.playback_speed.float}")
        self._scheduler.set_playback_speed(pow(2,self.playback_speed.float))
        if abs(self._scheduler._playback_speed - 1.0) > 0.001:
            self._stop_audio()
        elif self._scheduler.is_running:
            self._start_audio()

    def offer_slower_playback(self):
        if self._slow_playback_dialog is not None:
            return
        slider = self.playback_speed_gui
        current = slider.value()
        target = max(slider.minimum(), current - int(self.playback_speed.float_scale))
        if target == current:
            return
        current_speed = pow(2, current / self.playback_speed.float_scale)
        target_speed = pow(2, target / self.playback_speed.float_scale)
        dialog = QtWidgets.QMessageBox(
            QtWidgets.QMessageBox.Icon.Warning,
            "Playback falling behind",
            f"Playback cannot keep up even when frames are skipped.\n\n"
            f"Reduce speed from {current_speed:.2f}x to {target_speed:.2f}x?",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            self,
        )
        if self._audio_enabled:
            dialog.setInformativeText("Audio is available only at normal (1x) speed.")
        dialog.setDefaultButton(QtWidgets.QMessageBox.StandardButton.No)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self._slow_playback_dialog = dialog

        def finish(result):
            self._slow_playback_dialog = None
            if result == QtWidgets.QMessageBox.StandardButton.Yes and slider.value() == current:
                slider.setValue(target)
                if self._scheduler.is_running:
                    self._scheduler.reset_clock()

        dialog.finished.connect(finish)
        dialog.open()

    def update_position(self, precision=0.1, recursive=True, force=False) -> bool:
        # print(f"{self._name} update_position({precision=}, {recursive=} {force=})")
        current_time = self._frame_provider.get_time()
        # print(f"{self._name} update_position({current_time=}, {self.play_position=})")
        if force or abs(self.play_position-current_time)>precision:
            # print(f"{self._name} update Gui {current_time=}")
            self.play_position = current_time
            # print(f"{self._name} {self.play_position=}")

            # Block signals to avoid calling changedValue signal
            # self.play_position_gui.blockSignals(True)
            self.play_position_gui.updateGui()
            # self.play_position_gui.blockSignals(False)
            if recursive:
                for p in self._compare_players:
                    p.update_position(recursive=False)
            return True
        return False

    def set_image_RGB(self, im : ViewerImage, im_name, force_new=False):
        if self._im is None or force_new or self._im.data.shape != im.data.shape:
            self._im = im
            self.widget.set_image_fast(self._im)
        else:
            if self._im.data.shape == im.data.shape:
                self._im._data = im.data
                self.widget.image_id += 1
        self._im.filename = f"{self._filename} : {self._frame_provider.get_frame_number()}"
        self.widget.image_name = im_name

    def set_image_YUV420(self, frame: FrameType, im_name: str, frame_str: str, use_PBO:bool):
        video_frame = VideoFrame(frame)
        # print(f" --- set_image_YUV420 for {self._name} with pos {frame.pts}")
        self._im = video_frame.toViewerImage()
        self._im.filename = self._filename + frame_str
        # Store video time in the image viewer to be used by plugins
        self.widget.video_time = self._frame_provider.get_time()
        use_crop = self._scheduler.is_running
        if len(self._compare_players)>0:
            # Use image from _compare_player as a ref?
            # print(f" *** comparing images ...{self._im.filename[-4:]} ...{self._compare_players[0]._im.filename[-4:]}")
            self.widget.set_image_fast(self._im,
                                    image_ref = self._compare_players[self._compare_idx]._im,
                                    texture_ref = self._compare_players[self._compare_idx].widget.texture,
                                    use_crop=use_crop,
                                    # PBO and image difference is not well synchronized
                                    use_PBO=use_PBO)
        else:
            self.widget.set_image_fast(self._im, use_crop=use_crop, use_PBO=use_PBO)
        self.widget.image_name = im_name + frame_str

    def set_image_data(self, np_array):
        self._im._data = np_array
        self.widget.image_id += 1

    def closeEvent(self, event):
        self._cancel_audio_timeline_scrub()
        self.play_position_gui.stop_preview()
        self._audio_timeline.stop()
        self._stop_audio()
        # Save event list
        if self.event_recorder is not None:
            self.event_recorder.save_screen(self.widget)
            self.event_recorder.save_events()
        event.accept()

    def set_synchronize(self, viewer):
        self.synchronize_viewer = viewer

    def display_frame_RGB(self, frame: FrameType):
        """ Convert YUV to RGB and display RGB frame """
        video_frame = VideoFrame(frame)
        im = video_frame.toViewerImage(rgb=True)
        im_name = f"frame_{frame.pts}"
        if im:
            if self._im is not None:
                self.set_image_data(im.data)
            else:
                self.set_image_RGB(im, im_name, force_new=self.viewer_class is GLImageViewerShaders)
        self.widget.viewer_update()

    def display_times(self):
        print(f"display_frame_RGB() 1. {self._t1.average()*1000:0.1f} ms")
        print(f"display_frame_RGB() 2. {self._t2.average()*1000:0.1f} ms")
        print(f"display_frame_RGB() 3. {self._t3.average()*1000:0.1f} ms")
        print(f"display_frame_RGB() 4. {self._t4.average()*1000:0.1f} ms")
        print(f"display_frame_RGB() 5. {self._t5.average()*1000:0.1f} ms")


    def display_frame_YUV420(self, frame: FrameType, is_running:bool):
        """ Display YUV frame, for OpenGL with shaders """
        frame_num = int(frame.pts/self._frame_provider._ticks_per_frame + 0.5)
        frame_str = ' :'+str(frame_num)
        # Use Pixel Buffer Object (2 buffers) if and only is the video is running
        self.set_image_YUV420(frame, self._basename, frame_str, use_PBO=is_running)
        if self.viewer_class == GLImageViewerShaders and self._im and self._im.crop is not None:
            # Apply crop on the right
            self.widget.set_crop(self._im.crop)
        else:
            self.widget.set_crop(np.array([0,0,1,1], dtype=np.float32))
        self.widget.viewer_update()

    def display_frame(self, frame=None, is_running:bool = False):
        if frame is None:
            frame = self._frame_provider._frame
        if frame is None:
            return
        self.widget._custom_text  = f"\ninput FPS     : {self._frame_provider._framerate:0.3f}"
        self.widget._custom_text += f"\ndispl/skip FPS: {self._scheduler._displayed_fps}/{self._scheduler._skipped_fps}"
        self.widget._custom_text += f"\nduration      :{self._frame_provider._duration:0.3f} sec."
        if self.viewer_class is GLImageViewerShaders:
            self.display_frame_YUV420(frame, is_running)
        else:
            self.display_frame_RGB(frame)

    def init_video_av(self):
        """ Initialize the container and frame generator """
        if not self._initialized:
            print_log("--- init_video_av()  {self._name}")
        else:
            print_log("--- init_video_av()  {self._name} video already intialized")
            return
        
        if self.scheduler.is_running:
            self.scheduler.pause()
        print_log(f"filename = {self._filename}")
        if self._container is not None:
            try:
                self._frame_provider.frame_buffer.reset()
            except Exception as e:
                print_log(f"Error resetting frame buffer: {e}")
            # del self._frame_provider.frame_buffer
            # del self._frame_provider._container
            if not self._use_decode_video_py:
                self._container.close()
            del self._container
            self._container = None
        if self._use_decode_video_py:
            if self._codec == 'auto':
                device_type = get_best_device(self._filename, nb_frames=4)
                if device_type == 'cpu': device_type = None
            else:
                device_type = self._codec if self._codec != 'cpu' else None
            self._container = decode_lib.VideoDecoder(VideoConfig.framebuffer_max_size + 2)
            # The ffmpeg 'async' protocol reads the file in a background thread, so that
            # I/O stalls (e.g. on network shares) do not block decoding.
            for filename in (f"async:file:{self._filename}", self._filename):
                self._container = decode_lib.VideoDecoder(VideoConfig.framebuffer_max_size + 2)
                if self._container.open(filename, device_type, self._video_stream_number,
                                        num_threads=VideoConfig.decoder_thread_count,
                                        thread_type=VideoConfig.decoder_thread_type,
                                        enable_audio=self._audio_enabled):
                    break
                print_warning(f"Failed to open {filename}")
        else:
            self._container = av.open(self._filename)
        self._frame_provider.set_input_container(self._container, self._video_stream_number)
        self._audio_available = (
            self._audio_enabled
            and self._use_decode_video_py
            and self._frame_provider.has_audio
        )
        self._audio_mute_button.setVisible(self._audio_available)
        self._audio_timeline.set_source(
            self._filename, self._video_stream_number,
            self._frame_provider._duration, self._audio_available,
        )
        self._audio_timeline_button.setVisible(self._audio_available)
        if not self._audio_available:
            self._audio_timeline_button.setChecked(False)
        self._audio_timeline.set_position(self.play_position)
        if self._audio_available:
            self._ensure_audio_sink()

        print_log(f"duration = {self._frame_provider._duration} seconds")
        slider_single_step = int(self._frame_provider._ticks_per_frame*
                                 self._frame_provider._time_base*
                                 self._play_position.float_scale+0.5)
        slider_page_step   = int(self._play_position.float_scale+0.5)
        self.play_position_gui.setSingleStep(slider_single_step)
        self.play_position_gui.setPageStep(slider_page_step)
        self._play_position.range = [0, int(self._frame_provider._end_time*
                                           self._play_position.float_scale)]
        print_log(f"range = {self._play_position.range}")
        self.play_position_gui.setRange(0, self._play_position.range[1])
        self.play_position_gui.precompute_previews(
            self._play_position.range[1] / self._play_position.float_scale
        )
        # Limit number of ticks to avoid too much clutter
        slider_tick_interval = max(10, int(self._play_position.range[1]/20))
        # Get ticks to match a number of seconds if possible
        if slider_tick_interval > self._play_position.float_scale:
            slider_tick_interval = slider_tick_interval - slider_tick_interval % self._play_position.float_scale
        self.play_position_gui.setTickInterval(slider_tick_interval)
        self.play_position_gui.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.play_position_gui.update()
        self.play_position_gui.changed()

        print_log(f"ticks_per_frame {self._frame_provider._ticks_per_frame}")
        self.yuv_array = np.empty((1), dtype=np.uint8)

        self.play_position_gui.setTextFormat(lambda p: f"{p.float:0.2f}/{int(p.float*self._frame_provider._framerate+0.5)}")

        self._initialized = True

    def _update_audio_timeline_position(self, _value=None):
        self._audio_timeline.set_position(self.play_position)

    def _seek_from_audio_timeline(self, position):
        slider = self.play_position_gui
        slider.setValue(round(position * slider.param.float_scale))

    def _preview_audio_timeline(self, position, global_x):
        slider = self.play_position_gui
        position = min(position, slider.maximum() / slider.param.float_scale)
        slider._preview.hover(position, global_x, self._audio_timeline)

    def _cancel_audio_timeline_scrub(self):
        if self._audio_timeline.cancel_scrub():
            blocker = QtCore.QSignalBlocker(self.play_position_gui)
            self.play_position_gui.setSliderDown(False)
            del blocker

    def init_and_display(self):
        if not self._initialized:
            self.init_video_av()
            self._frame_provider.set_time(0)
            self.update_position()
            self.display_frame()
        else:
            print(" --- video already initialized {self._name}")

    def keyPressEvent(self, event):
        self._key_events.key_press_event(event)

def main():
    import argparse
    # import ffmpeg
    # import pprint
    # import numpy for generating random data points
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input_video', nargs='+', help='video[:stream_number]')
    parser.add_argument('--pyav', action='store_true', help='Use pyav instead of ffmpeg bound with pybind11')
    parser.add_argument('--codec', '-c',  type=str, default='auto', help='Use codec (ex: cuda) hardware acceleration with ffmpeg bound library, auto: detect automatically, cpu: for cpu only decoder')
    parser.add_argument('--loop', nargs=2, type=float, help='Loop between 2 times in seconds (ex: --loop 1.5 4.0)')
    parser.add_argument('--maxcols', type=int, default=3, help='player layout maximum number of columns default:3')
    args = parser.parse_args()
    # _params = vars(args)
    print_log(args)

    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    # These 3 lines solve a flickering issue by allowing immediate repaint
    # of QOpenGLWidget objects (see https://forum.qt.io/topic/99824/qopenglwidget-immediate-opengl-repaint/3)
    format = QtGui.QSurfaceFormat.defaultFormat()
    # format.setSwapInterval(0)
    QtGui.QSurfaceFormat.setDefaultFormat(format)

    # The Qt gtk3 platform theme aborts on recent GNOME where the xsettings
    # schema no longer has the 'antialiasing' key; avoid it unless user chose one.
    os.environ.setdefault('QT_QPA_PLATFORMTHEME', 'generic')
    app = QtWidgets.QApplication()
    app.setApplicationDisplayName(f'ffmpeg on imview: {args.input_video}')
    app.setWindowIcon(QtGui.QIcon(app.style().standardIcon(QtWidgets.QStyle.SP_MediaPlay)))

    main_window = QtWidgets.QMainWindow()
    main_widget = QtWidgets.QWidget(main_window)
    main_window.setCentralWidget(main_widget)
    main_layout  = QtWidgets.QVBoxLayout()

    main_widget.setLayout(main_layout)
    players = []
    for input in args.input_video:
        if ':' in os.path.splitext(input)[1]:
            input_filename = os.path.splitext(input)[0]+os.path.splitext(input)[1].split(':')[0]
        else:
            input_filename = input
        if not os.path.isfile(input_filename):
            print_warning(f"Input file not found {input_filename}")
            continue
        if args.pyav:
            player = VideoPlayerAV(main_widget, use_decode_video_py=False, codec=args.codec)
        else:
            player = VideoPlayerAV(main_widget, codec=args.codec)
        if len(players)==0:
            player.loop_start_time = args.loop[0] if args.loop else 0
            player.loop_end_time   = args.loop[1] if args.loop else -1  
        player.set_video(input)
        players.append(player)
    if len(players) == 0:
        print_error("No valid input video found")
        sys.exit()

    video_layout = QtWidgets.QGridLayout()
    for n,p in enumerate(players):
        video_layout.addWidget(p, int(n/args.maxcols), n%args.maxcols)
    main_layout.addLayout(video_layout)

    # button_pauseplay = QtWidgets.QPushButton(">||")
    # main_layout.addWidget(button_pauseplay)
    # button_pauseplay.clicked.connect(lambda: pause_play(player1, player2))

    # sch = VideoScheduler(10)
    # for p in players:
    #     sch.add_player(p)

    # button_scheduler = QtWidgets.QPushButton("Scheduler")
    # main_layout.addWidget(button_scheduler)
    # button_scheduler.clicked.connect(sch.start_decode)

    for p in players:
        p.show()

    main_window.move(10,10)
    main_window.setMinimumHeight(100)
    main_window.setMinimumWidth(100)
    main_window.show()

    # First display compared videos
    for idx,p in enumerate(players):
        if idx>0:
            print_log(f" --- setting player {idx}")
            p.show()
            p.set_name(f'player{idx}')
            p.init_and_display()
            # First video is compare to all others
            players[0].compare(p)
    print_log(f" --- setting player {0}")
    players[0].show()
    players[0].set_name('player0')
    players[0].init_and_display()
    
    main_window.resize(800, 800)

    app.exec()
    # process(args.input_video, width, height)

if __name__ == '__main__':
    main()
