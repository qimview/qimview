from qimview.utils.qt_imports import QtWidgets, QtCore, QtGui
import argparse
import sys
import json

from qimview.tests_utils.event_recorder import EventRecorder
from qimview.tests_utils.event_player   import EventPlayer
from qimview.tests_utils.qtdump import *
from qimview.image_viewers.qt_image_viewer import QTImageViewer
from qimview.image_viewers.gl_image_viewer import GLImageViewer
from qimview.image_viewers.image_filter_parameters import ImageFilterParameters
from qimview.image_viewers.image_filter_parameters_gui import ImageFilterParametersGui

from qimview.image_readers import gb_image_reader
from qimview.image_readers.pdf_reader import pdf_page_count
from typing import Union
import os

# define a Qt window with an OpenGL widget inside it
# class TestWindow(QtGui.QMainWindow):
class ImView(QtWidgets.QMainWindow):
    def __init__(self, events, params: dict) -> None:
        super().__init__()

        record_file = params['record']
        if record_file is not None:
            self.event_recorder = EventRecorder(filename=record_file)
            self.event_recorder.register_widget(id(self), "TestWindow")
        else:
            self.event_recorder = None

        self.main_widget = QtWidgets.QWidget()
        vertical_layout = QtWidgets.QVBoxLayout()
        self.main_widget.setLayout(vertical_layout)

        self.widget: Union[GLImageViewer, QTImageViewer]

        if params['gl']:
            self.widget = GLImageViewer(event_recorder = self.event_recorder)
        else:
            self.widget = QTImageViewer(event_recorder = self.event_recorder)
        if params['timing']:
            self.widget.display_timing = True
        if record_file is not None:
            self.event_recorder.register_widget(id(self.widget), "widget")

        # if params['input_image'] is None:
        #     # Ask for input file
        #     filename =  QtWidgets.QFileDialog.getOpenFileName(caption="imview: Select input image")
        #     params['input_image'] = filename[0]
        # im = gb_image_reader.read(params['input_image'])
        # self.widget.set_image(im)
        # put the window at the screen position (100, 100)
        self.setGeometry(0, 0, self.widget.width(), self.widget.height())
        self.setCentralWidget(self.main_widget)

        self.filter_params = ImageFilterParameters()
        self.filter_params_gui = ImageFilterParametersGui(self.filter_params, name="TestViewer")
        self.filter_params_gui.set_event_recorder(self.event_recorder)
        self.input_image_filename = None
        self.image_area = QtWidgets.QWidget(self.main_widget)
        self.image_area_layout = QtWidgets.QGridLayout(self.image_area)
        self.image_area_layout.setContentsMargins(0, 0, 0, 0)
        self.image_area_layout.setSpacing(0)
        self.image_area_layout.addWidget(self.widget, 0, 0)

        self.pdf_page_control = QtWidgets.QWidget(self.image_area)
        pdf_page_layout = QtWidgets.QHBoxLayout(self.pdf_page_control)
        pdf_page_layout.setContentsMargins(0, 0, 0, 0)
        pdf_page_layout.addWidget(QtWidgets.QLabel("Page", self.pdf_page_control))
        self.pdf_page_spin = QtWidgets.QSpinBox(self.pdf_page_control)
        self.pdf_page_spin.setRange(1, 1)
        self.pdf_page_spin.setKeyboardTracking(False)
        self.pdf_page_spin.valueChanged.connect(self.select_pdf_page)
        pdf_page_layout.addWidget(self.pdf_page_spin)
        self.pdf_page_count_label = QtWidgets.QLabel("of 1", self.pdf_page_control)
        pdf_page_layout.addWidget(self.pdf_page_count_label)
        self.image_area_layout.addWidget(
            self.pdf_page_control, 0, 0,
            QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignRight,
        )
        self.pdf_page_control.raise_()
        self.pdf_page_control.hide()

        hor_layout = QtWidgets.QHBoxLayout()
        self.filter_params_gui.add_blackpoint(hor_layout, self.update_image_intensity_event)
        # white point adjustment
        self.filter_params_gui.add_whitepoint(hor_layout, self.update_image_intensity_event)
        # Gamma adjustment
        self.filter_params_gui.add_gamma(hor_layout, self.update_image_intensity_event)
        # G_R adjustment
        self.filter_params_gui.add_g_r(hor_layout, self.update_image_intensity_event)
        # G_B adjustment
        self.filter_params_gui.add_g_b(hor_layout, self.update_image_intensity_event)

        vertical_layout.addLayout(hor_layout)
        vertical_layout.addWidget(self.image_area)

        self.show()

        if events != None:
            event_list = events['events']
            # self.event_recorder.register_widget(self.id(), "TestWindow")
            # self.event_recorder.register_widget(self.widget.id(), "widget")
            event_player = EventPlayer()
            event_player.register_widget("TestWindow", self)
            event_player.register_widget("widget", self.widget)
            self.filter_params_gui.register_event_player(event_player)
            event_player.play_events(event_list=event_list)
    
    def set_image(self, params):
        if params['input_image'] is None:
            # Ask for input file
            filename =  QtWidgets.QFileDialog.getOpenFileName(caption="imview: Select input image")
            params['input_image'] = filename[0]
        self.input_image_filename = params['input_image']
        page = 0
        if os.path.splitext(self.input_image_filename)[1].lower() == ".pdf":
            try:
                page_count = pdf_page_count(self.input_image_filename)
            except RuntimeError as error:
                print(f"Failed to read PDF page count: {error}")
                self.pdf_page_control.hide()
            else:
                self.pdf_page_spin.blockSignals(True)
                self.pdf_page_spin.setRange(1, page_count)
                self.pdf_page_spin.setValue(1)
                self.pdf_page_spin.blockSignals(False)
                self.pdf_page_count_label.setText(f"of {page_count}")
                self.pdf_page_control.show()
        else:
            self.pdf_page_control.hide()
        im = gb_image_reader.read(self.input_image_filename, page=page)
        self.widget.set_image(im)
        self.widget.image_name = self.input_image_filename

        if params['ref'] is not None:
            im = gb_image_reader.read(params['ref'])
            print(f"im ref {im}")
            if im:
                self.widget.set_image_ref(im)

    def select_pdf_page(self, page_number):
        if self.input_image_filename is None:
            return
        page = page_number - 1
        image = gb_image_reader.read(self.input_image_filename, page=page)
        if image is not None:
            self.widget.set_image(image)
            self.widget.image_name = self.input_image_filename

    def update_image_intensity_event(self):
        self.widget.filter_params.copy_from(self.filter_params)
        # print(f"parameters {self.filter_params}")
        self.widget.viewer_update()

    def event(self, evt):
        if self.event_recorder is not None:
            if evt.type() in RESIZE_EVENTS:
                self.event_recorder.store_event(self, evt)
        return QtWidgets.QMainWindow.event(self, evt)

    def closeEvent(self, event):
        # Save event list
        if self.event_recorder is not None:
            self.event_recorder.save_screen(self.widget)
            self.event_recorder.save_events()
        event.accept()

def main():
    # import numpy for generating random data points
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input_image', nargs='?', help='input image (if not specified, will open file dialog)')
    parser.add_argument('-ref', default=None,  help='reference image')
    parser.add_argument('-p', '--play', help='events json file', default=None)
    parser.add_argument('-r', '--record', help='record events in given json file', default=None)
    parser.add_argument('--timing', action='store_true', help='display timings')
    parser.add_argument('--gl', action='store_true', help='use opengl viewer')
    args = parser.parse_args()
    _params = vars(args)
    print(f"record {_params['record']}")


    # create the Qt App and window
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    if sys.platform == 'darwin':
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        fmt = QtGui.QSurfaceFormat()
        fmt.setRenderableType(QtGui.QSurfaceFormat.RenderableType.OpenGL)
        fmt.setVersion(2, 1)
        fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
        fmt.setSwapBehavior(QtGui.QSurfaceFormat.SwapBehavior.DoubleBuffer)
        QtGui.QSurfaceFormat.setDefaultFormat(fmt)

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationDisplayName('imview ' + ' '.join(sys.argv[1:]))
    if _params['play'] is not None:
        with open(_params['play']) as json_file:
            events = json.load(json_file)
    else:
        events = None

    window = ImView(events, _params)
    window.set_image(_params)
    window.show()
    app.exec()

if __name__ == '__main__':
    main()
