
from qimview.utils.qt_imports import *
from qimview.parameters.numeric_parameter_gui import NumericParameterGui

class BooleanParameterGui(QtWidgets.QCheckBox):
    def __init__(self, name, param, callback, layout, parent_name=""):
        super().__init__(name)
        self.param = param
        self.callback = callback
        self.event_recorder = None
        self.widget_name = f"checkbox_{parent_name}_{name}"
        self.setChecked(bool(param.value))
        self.toggled.connect(self.changed)
        layout.addWidget(self)

    def changed(self, checked):
        self.param.value = int(checked)
        self.callback()

    def reset(self):
        self.setChecked(bool(self.param.default_value))

    def updateGui(self):
        self.setChecked(bool(self.param.value))

    def set_event_recorder(self, event_recorder):
        self.event_recorder = event_recorder
        if event_recorder is not None:
            event_recorder.register_widget(id(self), self.widget_name)

    def register_event_player(self, event_player):
        event_player.register_widget(self.widget_name, self)

    def event(self, event):
        if getattr(self, 'event_recorder', None) is not None and event.spontaneous():
            self.event_recorder.store_event(self, event)
        return super().event(event)

class ImageFilterParametersGui:
    def __init__(self, parameters, name=""):
        """
        :param parameters: instance of ImageFilterParameters
        """
        self.params    = parameters
        self.bl_gui    = None
        self.wl_gui    = None
        self.gamma_gui = None
        self.g_r_gui   = None
        self.g_b_gui   = None
        self.saturation_gui    = None
        self.sharpness_gui     = None
        self.interpolation_gui = None
        self.imdiff_factor_gui = None
        self.event_recorder    = None
        self.name              = name

    def set_event_recorder(self, evtrec):
        self.event_recorder = evtrec

    def add_blackpoint(self, layout, callback):
        self.bl_gui = NumericParameterGui("Black", self.params.black_level, callback, layout, self.name)
        self.bl_gui.set_event_recorder(self.event_recorder)

    def add_whitepoint(self, layout, callback):
        self.wl_gui = NumericParameterGui("White", self.params.white_level, callback, layout, self.name)
        self.wl_gui.set_event_recorder(self.event_recorder)

    def add_gamma(self, layout, callback):
        self.gamma_gui = NumericParameterGui("Gamma", self.params.gamma, callback, layout, self.name)
        self.gamma_gui.set_event_recorder(self.event_recorder)

    def add_g_r(self, layout, callback):
        self.g_r_gui = NumericParameterGui("G/R", self.params.g_r, callback, layout, self.name)
        self.g_r_gui.set_event_recorder(self.event_recorder)

    def add_g_b(self, layout, callback):
        self.g_b_gui = NumericParameterGui("G/B", self.params.g_b, callback, layout, self.name)
        self.g_b_gui.set_event_recorder(self.event_recorder)

    def add_saturation(self, layout, callback):
        self.saturation_gui = NumericParameterGui("Sat", self.params.saturation, callback, layout, self.name)
        self.saturation_gui.set_tooltip("Image Saturation")
        self.saturation_gui.set_event_recorder(self.event_recorder)

    def add_sharpness(self, layout, callback):
        self.sharpness_gui = NumericParameterGui("Sharp", self.params.sharpness, callback, layout, self.name)
        self.sharpness_gui.set_tooltip("Image sharpening strength")
        self.sharpness_gui.set_event_recorder(self.event_recorder)

    def add_interpolation(self, layout, callback):
        self.interpolation_gui = BooleanParameterGui("Smooth", self.params.interpolation, callback, layout, self.name)
        self.interpolation_gui.setToolTip("Use bilinear interpolation when enlarging the image")
        self.interpolation_gui.set_event_recorder(self.event_recorder)

    def add_imdiff_factor(self, layout, callback):
        self.imdiff_factor_gui = NumericParameterGui("Imdiff x", self.params.imdiff_factor, callback, layout, self.name)
        self.imdiff_factor_gui.set_tooltip("Image differences display factor")
        self.imdiff_factor_gui.set_event_recorder(self.event_recorder)

    def register_event_player(self, event_player):
        for v in vars(self):
            if 'gui' in v and self.__dict__[v]:
                self.__dict__[v].register_event_player(event_player)

    def reset_all(self):
        for v in vars(self):
            if 'gui' in v and self.__dict__[v]:
                self.__dict__[v].reset()

    def updateGui(self):
        # Call updateGui for all members that contain this method
        for v in vars(self):
          if ug := getattr(self.__dict__[v],'updateGui',False):
              if callable(ug):
                  ug()

