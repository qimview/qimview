import base64
import json
import logging
import sys

from qimview.utils.qt_imports import QtCore, QtGui, QtWidgets
from qimview.video_player.video_player_config import VideoConfig


logger = logging.getLogger(__name__)


class TimelinePreview(QtCore.QObject):
    _RESULT_PREFIX = 'QIMVIEW_TIMELINE_PREVIEW:'
    def __init__(self, slider):
        super().__init__(slider)
        self._slider = slider
        self._anchor = slider
        self._filename = None
        self._stream_index = 0
        self._process = None
        self._serial = 0
        self._pending = None
        self._inflight = False
        self._inflight_request = None
        self._cache = {}
        self._cache_positions = []
        self._exact_serial = None
        self._hovered = False
        self._position = 0.0
        self._global_x = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(700)
        self._timer.timeout.connect(self._request)
        self._idle_timer = QtCore.QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(5000)
        self._idle_timer.timeout.connect(self.stop)
        self._popup = QtWidgets.QFrame(
            slider, QtCore.Qt.WindowType.ToolTip | QtCore.Qt.WindowType.WindowTransparentForInput
        )
        self._popup.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._popup.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._popup.setStyleSheet(
            'QFrame { background: rgba(16, 20, 26, 230); color: white; '
            'border: 1px solid rgba(255, 255, 255, 48); border-radius: 6px; }'
            'QLabel { color: white; background: transparent; border: none; }'
        )
        layout = QtWidgets.QVBoxLayout(self._popup)
        layout.setContentsMargins(6, 6, 6, 6)
        self._image = QtWidgets.QLabel()
        self._image.setFixedSize(240, 136)
        self._image.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._time = QtWidgets.QLabel()
        self._time.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._image)
        layout.addWidget(self._time)
        slider.destroyed.connect(self.stop)

    @staticmethod
    def _time_text(position):
        seconds = max(0, int(position))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f'{hours:d}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:d}:{seconds:02d}'

    def set_source(self, filename, stream_index):
        self.stop()
        self._cache.clear()
        self._filename = filename
        self._stream_index = stream_index

    def precompute(self, end_position):
        count = VideoConfig.timeline_preview_count
        if not self._filename or end_position <= 0 or count == 0:
            return
        self._cache.clear()
        if count == 1:
            self._cache_positions = [end_position / 2]
        else:
            self._cache_positions = [
                end_position * i / (count - 1)
                for i in range(count)
            ]
        self._idle_timer.stop()
        self._start_process()
        self._send_pending()

    def hover(self, position, global_x, anchor=None):
        if not self._filename:
            return
        self._anchor = anchor if anchor is not None else self._slider
        changed = not self._hovered or position != self._position
        self._idle_timer.stop()
        self._hovered = True
        self._position = position
        self._global_x = global_x
        if changed:
            self._serial += 1
            self._exact_serial = None
            self._pending = None
            self._show_cached()
            self._timer.start()
        self._popup.adjustSize()
        self._popup.winId()
        popup_window = self._popup.windowHandle()
        parent_window = self._anchor.window().windowHandle()
        if popup_window is not None and popup_window.transientParent() is not parent_window:
            popup_window.setTransientParent(parent_window)
        self._move_popup()
        self._popup.show()

    def _show_cached(self):
        if not self._cache:
            self._image.clear()
            self._time.setText(self._time_text(self._position))
            return
        position = min(self._cache, key=lambda value: abs(value - self._position))
        timestamp, image = self._cache[position]
        self._image.setPixmap(QtGui.QPixmap.fromImage(image))
        self._time.setText(self._time_text(timestamp))

    def _move_popup(self):
        screen = QtGui.QGuiApplication.screenAt(self._anchor.mapToGlobal(self._anchor.rect().center()))
        if screen is None:
            screen = self._anchor.screen()
        point = self._anchor.mapToGlobal(QtCore.QPoint(0, 0))
        x = self._global_x - self._popup.width() // 2
        y = point.y() - self._popup.height() - 6
        if screen is not None:
            bounds = screen.availableGeometry()
            x = max(bounds.left(), min(x, bounds.right() - self._popup.width() + 1))
            if y < bounds.top():
                y = point.y() + self._anchor.height() + 6
            y = max(bounds.top(), min(y, bounds.bottom() - self._popup.height() + 1))
        self._popup.move(x, y)

    def _request(self):
        if not self._hovered or not self._filename:
            return
        self._pending = {'id': self._serial, 'position': self._position}
        self._start_process()
        self._send_pending()

    def _start_process(self):
        if self._process is None and self._filename:
            self._process = QtCore.QProcess(self)
            self._process.started.connect(self._send_pending)
            self._process.readyReadStandardOutput.connect(self._read_output)
            self._process.readyReadStandardError.connect(self._drain_errors)
            self._process.errorOccurred.connect(self._process_error)
            self._process.finished.connect(self._process_finished)
            self._process.start(sys.executable, [
                '-u', '-m', 'qimview.video_player.timeline_preview_worker',
                self._filename, str(self._stream_index),
            ])

    def _send_pending(self):
        if (self._process is None or self._inflight or
                self._process.state() != QtCore.QProcess.ProcessState.Running):
            return
        if self._pending is not None:
            request = self._pending
            self._pending = None
        elif self._cache_positions:
            position = self._cache_positions.pop(0)
            request = {'id': -1, 'position': position}
        else:
            if not self._hovered:
                self._idle_timer.start()
            return
        self._inflight = True
        self._inflight_request = request
        self._process.write((json.dumps(request) + '\n').encode('utf-8'))

    def _read_output(self):
        if self._process is None or self.sender() is not self._process:
            return
        while self._process.canReadLine():
            line = bytes(self._process.readLine().data()).decode('utf-8', errors='replace')
            index = line.find(self._RESULT_PREFIX)
            if index < 0:
                continue
            try:
                result = json.loads(line[index + len(self._RESULT_PREFIX):])
            except ValueError:
                logger.warning('Invalid timeline preview response: %s', line.rstrip())
                continue
            request = self._inflight_request
            self._inflight = False
            self._inflight_request = None
            if request is not None and result.get('id') == request['id']:
                if 'image' in result:
                    image = QtGui.QImage.fromData(base64.b64decode(result['image']))
                    if image.isNull():
                        logger.warning('Invalid timeline preview image at %s', request['position'])
                    elif request['id'] == -1:
                        self._cache[request['position']] = (result['timestamp'], image)
                        if self._hovered and self._exact_serial != self._serial:
                            self._show_cached()
                    elif self._hovered and result['id'] == self._serial:
                        self._image.setPixmap(QtGui.QPixmap.fromImage(image))
                        self._time.setText(self._time_text(result['timestamp']))
                        self._exact_serial = self._serial
                elif request['id'] == -1:
                    logger.warning('Timeline preview precomputation failed: %s', result.get('error'))
                    self._cache_positions.clear()
                elif self._hovered and result['id'] == self._serial:
                    logger.warning('Timeline preview failed: %s', result.get('error'))
                    if not self._cache:
                        self._image.setText('Preview unavailable')
            self._send_pending()

    def _drain_errors(self):
        if self._process is not None and self.sender() is self._process:
            self._process.readAllStandardError()

    def _process_error(self, error):
        process = self._process
        if process is None or self.sender() is not process:
            return
        if self._hovered and error == QtCore.QProcess.ProcessError.FailedToStart:
            self._image.setText('Preview unavailable')
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            logger.warning('Could not start timeline preview worker: %s', process.errorString())
            self._inflight = False
            self._inflight_request = None
            self._pending = None
            self._cache_positions.clear()
            process.deleteLater()
            self._process = None

    def _process_finished(self, *args):
        if self.sender() is not self._process:
            return
        logger.warning('Timeline preview worker exited unexpectedly')
        self._inflight = False
        self._inflight_request = None
        self._pending = None
        self._cache_positions.clear()
        if self._hovered:
            self._image.setText('Preview unavailable')
        if self._process is not None:
            self._process.deleteLater()
            self._process = None

    def hide(self):
        self._serial += 1
        self._hovered = False
        self._pending = None
        self._timer.stop()
        self._popup.hide()
        if self._process is not None and not self._cache_positions and not self._inflight:
            self._idle_timer.start()

    def hide_for(self, anchor):
        if self._anchor is anchor:
            self.hide()

    def stop(self):
        self.hide()
        self._idle_timer.stop()
        self._cache_positions.clear()
        if self._process is not None:
            process = self._process
            self._process = None
            if process.state() != QtCore.QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(500)
            process.deleteLater()
        self._inflight = False
        self._inflight_request = None