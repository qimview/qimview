from qimview.parameters.numeric_parameter_gui import NumericParameterGui
from qimview.utils.qt_imports import QtCore, QtGui, QtWidgets
from qimview.video_player.timeline_preview import TimelinePreview


class TimelineSlider(NumericParameterGui):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self._preview = TimelinePreview(self)

    def set_preview_source(self, filename, stream_index=0):
        self._preview.set_source(filename, stream_index)

    def stop_preview(self):
        self._preview.stop()

    def precompute_previews(self, end_position):
        self._preview.precompute(end_position)

    def _value_at_position(self, event):
        option = QtWidgets.QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        handle = style.subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_Slider, option,
            QtWidgets.QStyle.SubControl.SC_SliderHandle, self,
        )
        groove = style.subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_Slider, option,
            QtWidgets.QStyle.SubControl.SC_SliderGroove, self,
        )
        span = max(0, groove.width() - handle.width())
        position = round(event.position().x() - handle.width() / 2 - groove.x())
        value = QtWidgets.QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), max(0, min(span, position)), span,
            option.upsideDown,
        )
        return value, handle

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            value, handle = self._value_at_position(event)
            if not handle.contains(event.position().toPoint()):
                self.setValue(value)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        value, _ = self._value_at_position(event)
        self._preview.hover(value / self.param.float_scale, event.globalPosition().toPoint().x())

    def leaveEvent(self, event):
        if not self.rect().contains(self.mapFromGlobal(QtGui.QCursor.pos())):
            self._preview.hide_for(self)
        super().leaveEvent(event)

    def event(self, evt):
        if evt.type() == QtCore.QEvent.Type.Hide:
            self._preview.hide_for(self)
        return super().event(evt)