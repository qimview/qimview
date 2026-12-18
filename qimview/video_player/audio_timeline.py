import json
import math
import sys

from qimview.utils.qt_imports import QtCore, QtGui, QtWidgets
from qimview.video_player.audio_waveform_worker import RESULT_PREFIX


class AudioTimelineWidget(QtWidgets.QWidget):
    scrub_started = QtCore.Signal()
    scrub_moved = QtCore.Signal(float)
    scrub_finished = QtCore.Signal()
    hover_moved = QtCore.Signal(float, int)
    hover_left = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._filename = None
        self._stream_index = 0
        self._duration = 0.0
        self._expected_bins = 0
        self._available = False
        self._position = 0.0
        self._waveform = None
        self._transient = []
        self._error = None
        self._loading = False
        self._has_result = False
        self._process = None
        self._dragging = False
        self.setMouseTracking(True)
        self.setToolTip('Orange curve: transient strength, not a ball-hit probability')
        self.setMinimumHeight(48)
        self.setMaximumHeight(64)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.hide()

    def set_source(self, filename, stream_index, duration, available):
        self.stop()
        self._filename = filename if available else None
        self._stream_index = stream_index
        self._duration = max(0.0, float(duration))
        self._expected_bins = min(
            8000, max(1, math.ceil(self._duration * 60))
        ) if self._duration else 0
        self._available = bool(available and self._filename and self._duration > 0)
        self._waveform = None
        self._transient = []
        self._error = None
        self.setToolTip('Orange curve: transient strength, not a ball-hit probability')
        self._loading = False
        self._has_result = False
        if not self._available:
            self.setVisible(False)
        self.update()

    def set_position(self, position):
        self._position = max(0.0, float(position))
        self.update()

    def set_waveform(self, waveform):
        self._waveform = list(waveform)
        self._transient = []
        self._loading = False
        self._error = None
        self.update()

    def set_timeline_visible(self, visible):
        visible = bool(visible and self._available)
        self.setVisible(visible)
        if visible:
            self._start_worker()

    def cancel_scrub(self):
        was_dragging = self._dragging
        self._dragging = False
        return was_dragging

    def _timeline_rect(self):
        return self.rect().adjusted(8, 5, -8, -5)

    def _position_at(self, x):
        rect = self._timeline_rect()
        span = max(1, rect.width() - 1)
        fraction = max(0.0, min(1.0, (x - rect.left()) / span))
        return fraction * self._duration

    def _hover_at(self, event):
        self.hover_moved.emit(self._position_at(event.position().x()),
                              event.globalPosition().toPoint().x())

    def mousePressEvent(self, event):
        if self._available and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._dragging = True
            self.scrub_started.emit()
            self.scrub_moved.emit(self._position_at(event.position().x()))
            self._hover_at(event)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._available:
            position = self._position_at(event.position().x())
            if self._dragging:
                self.scrub_moved.emit(position)
            self._hover_at(event)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.scrub_moved.emit(self._position_at(event.position().x()))
            self._dragging = False
            self.scrub_finished.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        if not self.rect().contains(self.mapFromGlobal(QtGui.QCursor.pos())):
            self.hover_left.emit()
        super().leaveEvent(event)

    def hideEvent(self, event):
        self.hover_left.emit()
        if self.cancel_scrub():
            self.scrub_finished.emit()
        super().hideEvent(event)

    def stop(self):
        process = self._process
        self._process = None
        self._loading = False
        if process is not None:
            if process.state() != QtCore.QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(500)
            process.deleteLater()

    def _start_worker(self):
        filename = self._filename
        if not self._available or filename is None or self._waveform is not None or self._loading:
            return
        self._loading = True
        self._error = None
        self.setToolTip('Orange curve: transient strength, not a ball-hit probability')
        self._has_result = False
        process = QtCore.QProcess(self)
        self._process = process
        process.readyReadStandardOutput.connect(self._read_output)
        process.readyReadStandardError.connect(self._drain_errors)
        process.errorOccurred.connect(self._process_error)
        process.finished.connect(self._process_finished)
        process.start(sys.executable, [
            '-u', '-m', 'qimview.video_player.audio_waveform_worker',
            filename, str(self._stream_index), str(self._duration),
        ])
        self.update()

    def _read_output(self):
        process = self._process
        if process is None or self.sender() is not process:
            return
        while process.canReadLine():
            line = bytes(process.readLine().data()).decode('utf-8', errors='replace')
            index = line.find(RESULT_PREFIX)
            if index < 0:
                continue
            try:
                result = json.loads(line[index + len(RESULT_PREFIX):])
            except ValueError:
                self._set_error('Invalid waveform response')
                return
            if not isinstance(result, dict):
                self._set_error('Invalid waveform response')
                return
            self._apply_result(result)

    def _apply_result(self, result):
        if 'error' in result:
            self._set_error(str(result['error']))
            return
        try:
            waveform = [
                (float(minimum), float(maximum))
                for minimum, maximum in result['waveform']
            ]
            transient = [float(score) for score in result['transient']]
            if len(transient) != len(waveform) or any(
                not math.isfinite(score) or score < 0.0 or score > 1.0
                for score in transient
            ):
                raise ValueError('Invalid transient data')
            complete = result.get('complete') is True
            if not waveform and self._waveform is None and complete:
                raise ValueError('Empty waveform data')
        except (KeyError, TypeError, ValueError):
            self._set_error('Invalid waveform data')
            return

        if waveform:
            if self._waveform is None:
                self._waveform = []
            self._waveform.extend(waveform)
            self._transient.extend(transient)
        if complete:
            self._loading = False
            self._has_result = True
        self.update()

    def _drain_errors(self):
        process = self._process
        if process is not None and self.sender() is process:
            process.readAllStandardError()

    def _set_error(self, message):
        self._error = message or 'Audio waveform unavailable'
        self._loading = False
        self._has_result = True
        self.setToolTip(self._error)
        self.update()

    def _process_error(self, error):
        process = self._process
        if process is None or self.sender() is not process:
            return
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self._set_error('Could not start audio waveform decoder')
            self._process = None
            process.deleteLater()

    def _process_finished(self, *_args):
        process = self._process
        if process is None or self.sender() is not process:
            return
        if not self._has_result:
            self._set_error('Audio waveform decoder exited without a result')
        self._process = None
        process.deleteLater()

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        rect = self._timeline_rect()
        center_y = rect.center().y()
        center_line = QtGui.QPen(QtGui.QColor(255, 255, 255, 55))
        painter.setPen(center_line)
        painter.drawLine(rect.left(), center_y, rect.right(), center_y)

        if self._waveform is None:
            message = self._error or ('Loading waveform...' if self._loading else '')
            if message:
                painter.setPen(QtGui.QColor(220, 226, 234))
                painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, message)
            self._draw_playhead(painter, rect)
            return

        if self._error or self._loading:
            painter.setPen(QtGui.QColor(220, 226, 234, 180))
            painter.drawText(
                rect.adjusted(0, 0, -4, 0),
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignTop,
                'Waveform incomplete' if self._error else 'Loading...',
            )

        waveform_pen = QtGui.QPen(QtGui.QColor(131, 201, 255))
        painter.setPen(waveform_pen)
        amplitude = max(1, rect.height() // 2 - 2)
        width = max(1, rect.width())
        count = len(self._waveform)
        total_count = max(count, self._expected_bins)
        for x in range(width):
            first = x * total_count // width
            if first >= count:
                continue
            last = max(first + 1, (x + 1) * total_count // width)
            values = self._waveform[first:min(last, count)]
            if not values:
                continue
            low = min(value[0] for value in values)
            high = max(value[1] for value in values)
            y_top = center_y - round(max(0.0, high) * amplitude)
            y_bottom = center_y - round(min(0.0, low) * amplitude)
            painter.drawLine(rect.left() + x, y_top, rect.left() + x, y_bottom)

        if self._transient:
            path = QtGui.QPainterPath()
            started = False
            for x in range(width):
                first = x * total_count // width
                if first >= len(self._transient):
                    break
                last = max(first + 1, (x + 1) * total_count // width)
                score = max(self._transient[first:min(last, len(self._transient))])
                point = QtCore.QPointF(rect.left() + x, center_y - score * amplitude)
                if started:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
                    started = True
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 180, 90), 1.5))
            painter.drawPath(path)

        self._draw_playhead(painter, rect)

    def _draw_playhead(self, painter, rect):
        if self._duration > 0:
            position_x = rect.left() + round(
                min(1.0, self._position / self._duration) * max(0, rect.width() - 1)
            )
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 180)))
            painter.drawLine(position_x, rect.top(), position_x, rect.bottom())
