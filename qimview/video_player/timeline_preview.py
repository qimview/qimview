import base64
import json
import sys

from qimview.utils.qt_imports import QtCore, QtGui, QtWidgets


class TimelinePreview(QtCore.QObject):
    _RESULT_PREFIX = 'QIMVIEW_TIMELINE_PREVIEW:'

    def __init__(self, slider):
        super().__init__(slider)
        self._slider = slider
        self._filename = None
        self._stream_index = 0
        self._process = None
        self._serial = 0
        self._pending = None
        self._inflight = False
        self._hovered = False
        self._position = 0.0
        self._global_x = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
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
        self._filename = filename
        self._stream_index = stream_index

    def hover(self, position, global_x):
        if not self._filename:
            return
        self._serial += 1
        self._idle_timer.stop()
        self._hovered = True
        self._position = position
        self._global_x = global_x
        self._pending = None
        self._image.clear()
        self._time.setText(self._time_text(position))
        self._popup.adjustSize()
        self._popup.winId()
        popup_window = self._popup.windowHandle()
        parent_window = self._slider.window().windowHandle()
        if popup_window is not None and popup_window.transientParent() is not parent_window:
            popup_window.setTransientParent(parent_window)
        self._move_popup()
        self._popup.show()
        self._timer.start()

    def _move_popup(self):
        screen = QtGui.QGuiApplication.screenAt(self._slider.mapToGlobal(self._slider.rect().center()))
        if screen is None:
            screen = self._slider.screen()
        point = self._slider.mapToGlobal(QtCore.QPoint(0, 0))
        x = self._global_x - self._popup.width() // 2
        y = point.y() - self._popup.height() - 6
        if screen is not None:
            bounds = screen.availableGeometry()
            x = max(bounds.left(), min(x, bounds.right() - self._popup.width() + 1))
            if y < bounds.top():
                y = point.y() + self._slider.height() + 6
            y = max(bounds.top(), min(y, bounds.bottom() - self._popup.height() + 1))
        self._popup.move(x, y)

    def _request(self):
        if not self._hovered or not self._filename:
            return
        self._pending = {'id': self._serial, 'position': self._position}
        if self._process is None:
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
        else:
            self._send_pending()

    def _send_pending(self):
        if (self._process is None or self._inflight or self._pending is None or
                self._process.state() != QtCore.QProcess.ProcessState.Running):
            return
        self._inflight = True
        self._process.write((json.dumps(self._pending) + '\n').encode('utf-8'))
        self._pending = None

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
                continue
            self._inflight = False
            if self._hovered and result.get('id') == self._serial:
                if 'image' in result:
                    image = QtGui.QImage.fromData(base64.b64decode(result['image']))
                    if not image.isNull():
                        self._image.setPixmap(QtGui.QPixmap.fromImage(image))
                        self._time.setText(self._time_text(result['timestamp']))
                else:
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
            self._inflight = False
            self._pending = None
            process.deleteLater()
            self._process = None

    def _process_finished(self, *args):
        if self.sender() is not self._process:
            return
        self._inflight = False
        self._pending = None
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
        if self._process is not None:
            self._idle_timer.start()

    def stop(self):
        self.hide()
        self._idle_timer.stop()
        if self._process is not None:
            process = self._process
            self._process = None
            if process.state() != QtCore.QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(500)
            process.deleteLater()
        self._inflight = False