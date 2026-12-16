#
#
# started from https://cyrille.rossant.net/2d-graphics-rendering-tutorial-with-pyopengl/
#
#

import argparse
import sys
import glm
import OpenGL.GL as gl
from OpenGL.GL import shaders
import numpy as np
from dataclasses import dataclass, fields

from PySide6.QtOpenGL import QOpenGLBuffer

from qimview.utils.qt_imports   import QtWidgets, QtGui, QtCore
from qimview.utils.viewer_image import ImageFormat
from .gl_image_viewer_base      import GLImageViewerBase
from .gltexture                 import GLTexture
from .image_viewer              import trace_method, get_time

from .gl_shader_sources import (
    ShaderSources, ShaderFilterParams, GLSL_VERSION, OUT, IN, VERT_IN,
    DECLARE_GLOBAL_COLOUR, DECLARE_LOCAL_COLOUR, RETURN_COLOUR, TEXTURE, DECLARE_MODULO,
)

class SetShaderFilterParams:
    params: ShaderFilterParams

    def setLocations(self, program) -> None:
        """ Precompute shader parameters locations
        """
        _locations = {}
        for f in fields(ShaderFilterParams):
            _locations[f.name] = shaders.glGetUniformLocation(program, f.name)
        self._locations = _locations

    def SetShaderValues(self, _gl):
        for f in fields(ShaderFilterParams):
            _gl.glUniform1f( self._locations[f.name], getattr(self.params,f.name))

class GLImageViewerShaders(ShaderSources, GLImageViewerBase):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setAutoFillBackground(False)
        self.opengl_debug                                = False
        self.pMatrix                                     = np.identity(4, dtype=np.float32)
        self.mvMatrix                                    = np.identity(4, dtype=np.float32)
        self.program_RGB                                 = None
        self.program_YUV420                              = None
        self.program_YUV420_twotex                       = None
        self.program_YUV420_interlaced                   = None
        self.program_YUV420_interlaced_twotex            = None
        self.program_RAW                                 = None
        self.program_NV12_iosurface                      = None
        self.program_NV12_iosurface_twotex               = None
        self.program                                     = None
        self._vertex_buffer       : QOpenGLBuffer | None = None
        self._vertex_buffer_param                        = None
        self._transform_param                            = None
        # output crop [ width min, height min, width max, height max]
        self._output_crop                                = np.array([0., 0., 1., 1.], dtype=np.float32)
        self._shader_filter_params : SetShaderFilterParams = SetShaderFilterParams()

    def set_shaders(self):
        if self.program_RGB is None:
            vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
            fs = shaders.compileShader(self.fragmentShader_RGB, gl.GL_FRAGMENT_SHADER)
            try:
                self.program_RGB = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_RGB = {self.program_RGB} *****\n")
            except Exception as e:
                print(f'failed RGB shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass

        if self.program_YUV420 is None:
            vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
            fs = shaders.compileShader(self.fragmentShader_YUV420, gl.GL_FRAGMENT_SHADER)
            try:
                self.program_YUV420 = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_YUV420 = {self.program_YUV420} *****\n")
            except Exception as e:
                print(f'failed RGB shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass

        if self.program_YUV420_twotex is None:
            vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
            fs = shaders.compileShader(self.fragmentShader_YUV420_twotex, gl.GL_FRAGMENT_SHADER)
            try:
                self.program_YUV420_twotex = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_YUV420_twotex = {self.program_YUV420_twotex} *****\n")
            except Exception as e:
                print(f'failed RGB shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass


        if self.program_YUV420_interlaced is None:
            vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
            fs = shaders.compileShader(self.fragmentShader_YUV420_interlaced, gl.GL_FRAGMENT_SHADER)
            try:
                self.program_YUV420_interlaced = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_YUV420_interlaced = {self.program_YUV420_interlaced} *****\n")
            except Exception as e:
                print(f'failed RGB shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass

        if self.program_YUV420_interlaced_twotex is None:
            vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
            fs = shaders.compileShader(self.fragmentShader_YUV420_interlaced_twotex, gl.GL_FRAGMENT_SHADER)
            try:
                self.program_YUV420_interlaced_twotex = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_YUV420_interlaced_twotex = {self.program_YUV420_interlaced_twotex} *****\n")
            except Exception as e:
                print(f'failed RGB shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass

        if self.program_RAW is None:
            vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
            fs = shaders.compileShader(self.fragmentShader_RAW, gl.GL_FRAGMENT_SHADER)
            try:
                self.program_RAW = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_RAW = {self.program_RAW} *****\n")
            except Exception as e:
                print(f'failed RAW shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass

        if sys.platform == 'darwin' and self.program_NV12_iosurface is None:
            vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
            fs = shaders.compileShader(self.fragmentShader_NV12_iosurface, gl.GL_FRAGMENT_SHADER)
            try:
                self.program_NV12_iosurface = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_NV12_iosurface = {self.program_NV12_iosurface} *****\n")
            except Exception as e:
                print(f'failed NV12 IOSurface shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass

        self.print_log("compile NV12 IOSurface twotex shaders")
        if sys.platform == 'darwin' and self.program_NV12_iosurface_twotex is None:
            try:
                vs = shaders.compileShader(self.vertexShader, gl.GL_VERTEX_SHADER)
                fs = shaders.compileShader(self.fragmentShader_NV12_iosurface_twotex, gl.GL_FRAGMENT_SHADER)
            except Exception as e:
                print(f'failed NV12 IOSurface twotex shaders.compileShader() {e}')
            try:
                self.program_NV12_iosurface_twotex = shaders.compileProgram(vs, fs, validate=False)
                self.print_log(f"\n***** self.program_NV12_iosurface_twotex = {self.program_NV12_iosurface_twotex} *****\n")
            except Exception as e:
                print(f'failed NV12 IOSurface twotex shaders.compileProgram() {e}')
            try:
                shaders.glDeleteShader(vs)
                shaders.glDeleteShader(fs)
            except:
                pass
        self.print_log("set_shaders() done")

    def set_crop(self, crop):
        if not np.array_equal(crop,self._output_crop):
            self._output_crop = crop
            self.setBufferData()

    def setVerticesBufferData(self):
        try:
            x0, x1, y0, y1 = self.image_centered_position()
            # print(" x0, x1, y0, y1 {} {} {} {}".format(x0, x1, y0, y1))
        except Exception as e:
            print(" Failed image_centered_position() {}".format(e))
            x0, x1, y0, y1 = 0, 100, 0, 100
            # set background vertices
        new_vb_params = [x0,x1,y0,y1]
        if self._vertex_buffer_param != new_vb_params:
            backgroundVertices = [
                x0, y1, 0.0,
                x0, y0, 0.0,
                x1, y1, 0.0,
                x1, y1, 0.0,
                x0, y0, 0.0,
                x1, y0, 0.0]
            vertexData = np.array(backgroundVertices, np.float32)

            if self._vertex_buffer is not None:
                self._vertex_buffer.destroy()
            self._vertex_buffer = QOpenGLBuffer()
            self._vertex_buffer.create()
            self._vertex_buffer.bind()
            self._vertex_buffer.allocate(vertexData, 4 * len(vertexData))
            self._vertex_buffer_param = new_vb_params

    def setBufferData(self):
        # To crop the texture, we may want to change these values
        # For example, in video frames we may need to crop at the right
        # set background UV
        backgroundUV = [
            self._output_crop[0], self._output_crop[1],
            self._output_crop[0], self._output_crop[3],
            self._output_crop[2], self._output_crop[1],
            self._output_crop[2], self._output_crop[1],
            self._output_crop[0], self._output_crop[3],
            self._output_crop[2], self._output_crop[3],
            ]
        uvData = np.array(backgroundUV, np.float32)

        self.uvBuffer = QOpenGLBuffer()
        self.uvBuffer.create()
        self.uvBuffer.bind()
        self.uvBuffer.allocate(uvData, 4 * len(uvData))

    def setTexture(self, use_crop:bool=True, texture_ref : GLTexture = None, use_PBO:bool = False) -> bool:
        """ set opengl texture based on input numpy array image

        Args:
            use_crop (bool, optional): _description_. Defaults to True.
            texture_ref (GLTexture, optional): Texture of compared image, if not set, will be computed. Defaults to None.

        """
        texture_ok = super(GLImageViewerShaders, self).setTexture(use_crop, texture_ref, use_PBO=use_PBO)
        self.setVerticesBufferData()
        return texture_ok

    def resizeGL(self, width, height):
        """Called upon window resizing: reinitialize the viewport.
        """
        # print(f"resizeGL {width}x{height}")
        if self.trace_calls:
            t = trace_method(self.tab)
        self._width = width*self.devicePixelRatio()
        self._height = height*self.devicePixelRatio()
        self.setVerticesBufferData()
        self.update()

    def initializeGL(self):
        """
        Initialize OpenGL, VBOs, upload data on the GPU, etc.
        """
        print(f"initializeGL() {self.isValid()=}")
        if self._display_timing: self.start_timing()

        time1 = get_time()
        self.set_shaders()
        self.add_time('set_shaders', time1)

        self.setVerticesBufferData()
        self.setBufferData()
        if self._display_timing: self.print_timing()

    def viewer_update(self):
        self.update()

    def paintGL(self):
        self.paintAll(make_current=False)

    def bind_display_texture(self, gl_functions, target, texture):
        gl_functions.glBindTexture(target, texture)
        interpolate = bool(self.filter_params.interpolation.value)
        gl_functions.glTexParameteri(target, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR if interpolate else gl.GL_NEAREST)
        wrap = gl.GL_CLAMP_TO_EDGE if interpolate or target == gl.GL_TEXTURE_RECTANGLE else gl.GL_REPEAT
        gl_functions.glTexParameteri(target, gl.GL_TEXTURE_WRAP_S, wrap)
        gl_functions.glTexParameteri(target, gl.GL_TEXTURE_WRAP_T, wrap)

    def setShaderProgram(self, program: shaders.ShaderProgram, twotex: bool):
        if self.program != program:
            print(f" {gl.glGetString(gl.GL_RENDERER)=} {gl.glGetString(gl.GL_VENDOR)=} {gl.glGetString(gl.GL_VERSION)=}")
            self.program = program
            # Obtain uniforms and attributes
            self.aVert              = shaders.glGetAttribLocation(self.program, "vert")
            self.aUV                = shaders.glGetAttribLocation(self.program, "uV")
            self.uPMatrix           = shaders.glGetUniformLocation(self.program, 'pMatrix')
            self.uMVMatrix          = shaders.glGetUniformLocation(self.program, "mvMatrix")
            if self._image and self._image.channels in [ImageFormat.CH_YUV420,ImageFormat.CH_YUV422, ImageFormat.CH_VIDEOTOOLBOX]:
                self.uYTex = shaders.glGetUniformLocation(self.program, "YTex")
                self.texture_scale_location = shaders.glGetUniformLocation(self.program, "texture_scale")
                # self.uTexScale = shaders.glGetUniformLocation(self.program, "texture_scale")
                if self._image.channels in [ImageFormat.CH_YUV420, ImageFormat.CH_YUV422]:
                    if twotex:
                        self.uYTex2 = shaders.glGetUniformLocation(self.program, "YTex2")
                    if self.texture.interlaced_uv:
                        self.uUVTex = shaders.glGetUniformLocation(self.program, "UVTex")
                        if twotex:
                            self.uUVTex2 = shaders.glGetUniformLocation(self.program, "UVTex2")
                    else:
                        self.uUTex = shaders.glGetUniformLocation(self.program, "UTex")
                        self.uVTex = shaders.glGetUniformLocation(self.program, "VTex")
                        if twotex:
                            self.uUTex2 = shaders.glGetUniformLocation(self.program, "UTex2")
                            self.uVTex2 = shaders.glGetUniformLocation(self.program, "VTex2")
                    if twotex:
                        self.difference_scaling    = shaders.glGetUniformLocation(self.program, "difference_scaling")
                        self.texture_overlap_mode  = shaders.glGetUniformLocation(self.program, "overlap_mode")
                        self.texture_cursor_x      = shaders.glGetUniformLocation(self.program, "cursor_x")
                        self.texture_cursor_y      = shaders.glGetUniformLocation(self.program, "cursor_y")
                elif self._image.channels == ImageFormat.CH_VIDEOTOOLBOX:
                    self.uCbCrTex = shaders.glGetUniformLocation(self.program, "CbCrTex")
                    self.uResolution = shaders.glGetUniformLocation(self.program, "u_resolution")
                    self.uChannels = shaders.glGetUniformLocation(self.program, "channels")
                    if twotex:
                        self.uYTex2 = shaders.glGetUniformLocation(self.program, "YTex2")
                        self.uCbCrTex2 = shaders.glGetUniformLocation(self.program, "CbCrTex2")
                        self.uResolution2 = shaders.glGetUniformLocation(self.program, "u_resolution2")
                        self.difference_scaling    = shaders.glGetUniformLocation(self.program, "difference_scaling")
                        self.texture_overlap_mode  = shaders.glGetUniformLocation(self.program, "overlap_mode")
                        self.texture_cursor_x      = shaders.glGetUniformLocation(self.program, "cursor_x")
                        self.texture_cursor_y      = shaders.glGetUniformLocation(self.program, "cursor_y")
            else:
                self.uBackgroundTexture = shaders.glGetUniformLocation(self.program, "backgroundTexture")
            self.channels_location    = shaders.glGetUniformLocation(self.program, "channels")
            self._shader_filter_params.setLocations(program)

    def myPaintGL(self):
        """Paint the scene.
        """
        if not self.isValid():
            print("*** paintGL() widget not yet valid")
            self.create()
            return

        if self._image is None:
            print("paintGL() no image")
            return

        if not self._image.ioSurfaceMode() and self.texture is None or not self.isValid():
            print("paintGL() not ready")
            return

        # Asserts that avoid syntax highlighting errors
        assert self._image.ioSurfaceMode() or self.texture is not None

        self.opengl_error()
        if self._display_timing: self.start_timing()

        _gl = QtGui.QOpenGLContext.currentContext().functions()
        # _gl = gl
        _gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        _gl.glClear(gl.GL_COLOR_BUFFER_BIT)

        if self._image.ioSurfaceMode():
            twotex = self.texture_ref is not None and \
                (self._show_overlap or self._show_image_differences) and self.texture_ref.textureY is not None
        else:
            twotex = self.texture_ref is not None and (self.texture.interlaced_uv==self.texture_ref.interlaced_uv) and \
                (self._show_overlap or self._show_image_differences) and self.texture_ref.textureY is not None

        self._show_overlap_possible = twotex
        self._show_image_differences_possible = twotex

        # Default shader program
        program = self.program_RGB
        if self._image:
            if self._image.channels == ImageFormat.CH_VIDEOTOOLBOX:
                program = self.program_NV12_iosurface_twotex if twotex else self.program_NV12_iosurface
            else:
                if self._image.channels in ImageFormat.CH_RAWFORMATS():
                    program = self.program_RAW
                elif self._image.channels in [ImageFormat.CH_YUV420,ImageFormat.CH_YUV422] :
                    if self.texture.interlaced_uv:
                        program = self.program_YUV420_interlaced_twotex if twotex else self.program_YUV420_interlaced
                    else:
                        program = self.program_YUV420_twotex if twotex else self.program_YUV420

        # For IOSurface (CH_VIDEOTOOLBOX), CGLTexImageIOSurface2D always normalizes to [0,1]
        # regardless of bit depth, so apply_filters must treat max_value == max_type to
        # avoid a spurious ×64 scale-up for 10-bit content.  For all other paths the
        # precision-derived max_value is correct.
        if self._image.channels == ImageFormat.CH_VIDEOTOOLBOX:
            _max_type  = np.iinfo(self._image.dtype).max
            _max_value = _max_type  # pass-through: res/(max_value*1)*max_type == res
        else:
            _max_type  = np.iinfo(self._image.dtype).max
            _max_value = (1 << self._image.precision) - 1
        ref_shape = (self.texture_ref.height, self.texture_ref.width) if twotex else self._image.shape
        self._shader_filter_params.params = ShaderFilterParams(
            white_level = self.filter_params.white_level.float,
            black_level = self.filter_params.black_level.float,
            g_r_coeff   = self.filter_params.g_r.float,
            g_b_coeff   = self.filter_params.g_b.float,
            max_value   = _max_value,
            max_type    = _max_type,
            gamma       = self.filter_params.gamma.float,
            sharpness   = self.filter_params.sharpness.float,
            texel_width = 1.0 / self._image.shape[1],
            texel_height = 1.0 / self._image.shape[0],
            ref_texel_width = 1.0 / ref_shape[1],
            ref_texel_height = 1.0 / ref_shape[0])

        # Avoid calling each time glGet{Attrib,Uniform}Location()
        self.setShaderProgram(program, twotex)

        # use shader program
        self.print_log("self.program = {}".format(self.program))
        shaders.glUseProgram(self.program)

        # set uniforms
        gl.glUniformMatrix4fv(self.uPMatrix, 1, gl.GL_FALSE,  self.pMatrix)
        gl.glUniformMatrix4fv(self.uMVMatrix, 1, gl.GL_FALSE, self.mvMatrix)
        if self._image and self._image.channels in [ImageFormat.CH_YUV420, ImageFormat.CH_YUV422, ImageFormat.CH_VIDEOTOOLBOX]:
            _gl.glUniform1i(self.uYTex, 0)
            match self._image.dtype:
                case np.uint8:  texture_scale = 1
                # Normalize image to full intensity range
                case np.uint16: texture_scale = 1<<(16-self._image.precision)
                case _: texture_scale = 1
            if self._image.channels in [ImageFormat.CH_YUV420, ImageFormat.CH_YUV422]:
                if twotex:
                    _gl.glUniform1i(self.uYTex2, 1)
                if self.texture.interlaced_uv:
                    _gl.glUniform1i(self.uUVTex, 2)
                    if twotex:
                        _gl.glUniform1i(self.uUVTex2, 3)
                else:
                    _gl.glUniform1i(self.uUTex, 2)
                    _gl.glUniform1i(self.uVTex, 4)
                    if twotex:
                        _gl.glUniform1i(self.uUTex2, 3)
                        _gl.glUniform1i(self.uVTex2, 5)
                # print(f"-- texture_scale = {texture_scale}")
                if twotex:
                    _gl.glUniform1f( self.difference_scaling,    self.filter_params.imdiff_factor.float if self._show_image_differences else -1)
                    _gl.glUniform1i( self.texture_overlap_mode,  self._overlap_mode.value                                                      )
                    if self._show_overlap:
                        _gl.glUniform1f( self.texture_cursor_x, self.cursor_imx_ratio )
                        _gl.glUniform1f( self.texture_cursor_y, self.cursor_imy_ratio )
                    else:
                        _gl.glUniform1f( self.texture_cursor_x, 1 )
                        _gl.glUniform1f( self.texture_cursor_y, 1 )
            elif self._image.channels == ImageFormat.CH_VIDEOTOOLBOX:
                _gl.glUniform1i(self.uCbCrTex, 1)
                _gl.glUniform2f(self.uResolution, float(self._image.shape[1]), float(self._image.shape[0]))
                if twotex:
                    _gl.glUniform2f(self.uResolution2, float(self._image_ref.shape[1]), float(self._image_ref.shape[0]))
                    _gl.glUniform1i(self.uYTex2, 2)
                    _gl.glUniform1i(self.uCbCrTex2, 3)
                    _gl.glUniform1f( self.difference_scaling,    self.filter_params.imdiff_factor.float if self._show_image_differences else -1)
                    _gl.glUniform1i( self.texture_overlap_mode,  self._overlap_mode.value                                                      )
                    if self._show_overlap:
                        _gl.glUniform1f( self.texture_cursor_x, self.cursor_imx_ratio )
                        _gl.glUniform1f( self.texture_cursor_y, self.cursor_imy_ratio )
                    else:
                        _gl.glUniform1f( self.texture_cursor_x, 1 )
                        _gl.glUniform1f( self.texture_cursor_y, 1 )
                # CGLTexImageIOSurface2D normalizes to [0,1] for both 8-bit (÷255) and 10-bit P010
                # (÷65535), so texture_scale=1 keeps y/cbcr in the correct range for yuv2rgb.
                texture_scale = 1
            _gl.glUniform1f( self.texture_scale_location, texture_scale)
        else:
            _gl.glUniform1i(self.uBackgroundTexture, 0)

        _gl.glUniform1i( self.channels_location, self._image.channels.value)

        # set color transformation parameters
        self.print_log("levels {} {}".format(self.filter_params.black_level.value,
                                             self.filter_params.white_level.value))
        self._shader_filter_params.SetShaderValues(_gl)

        # set vertex and UV buffers
        # vert_buffers = VertexBuffers()
        # vert_buffers.vert_pos_buffer = vert_pos_buffer
        # vert_buffers.normal_buffer = normal_buffer
        # vert_buffers.tex_coord_buffer = tex_coord_buffer
        # vert_buffers.amount_of_vertices = int(len(index_array) / 3)

        # enable attribute arrays
        _gl.glEnableVertexAttribArray(self.aVert)
        _gl.glEnableVertexAttribArray(self.aUV)

        _gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vertex_buffer.bufferId())
        gl.glVertexAttribPointer(self.aVert, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        _gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.uvBuffer.bufferId())
        gl.glVertexAttribPointer(self.aUV, 2, gl.GL_FLOAT, gl.GL_FALSE, 0, None)

        # bind background texture
        # gl.glActiveTexture(gl.GL_TEXTURE0)
        _gl.glActiveTexture(gl.GL_TEXTURE0)
        if self._image and self._image.channels in [ImageFormat.CH_YUV420,ImageFormat.CH_YUV422,ImageFormat.CH_VIDEOTOOLBOX] and self.texture:
            if self._image.channels in [ImageFormat.CH_YUV420,ImageFormat.CH_YUV422] and self.texture:
                _gl.glActiveTexture(gl.GL_TEXTURE0)
                self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture.textureY)
                if twotex:
                    _gl.glActiveTexture(gl.GL_TEXTURE1)
                    self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture_ref.textureY)
                if self.texture.interlaced_uv:
                    _gl.glActiveTexture(gl.GL_TEXTURE2)
                    self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture.textureUV)
                    if twotex:
                        _gl.glActiveTexture(gl.GL_TEXTURE3)
                        self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture_ref.textureUV)
                else:
                    _gl.glActiveTexture(gl.GL_TEXTURE2)
                    self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture.textureU)
                    _gl.glActiveTexture(gl.GL_TEXTURE4)
                    self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture.textureV)
                    if twotex:
                        _gl.glActiveTexture(gl.GL_TEXTURE3)
                        self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture_ref.textureU)
                        _gl.glActiveTexture(gl.GL_TEXTURE5)
                        self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture_ref.textureV)
            elif self._image.channels == ImageFormat.CH_VIDEOTOOLBOX:
                _gl.glActiveTexture(gl.GL_TEXTURE0)
                self.bind_display_texture(_gl, gl.GL_TEXTURE_RECTANGLE, self.texture.textureY)
                _gl.glActiveTexture(gl.GL_TEXTURE1)
                self.bind_display_texture(_gl, gl.GL_TEXTURE_RECTANGLE, self.texture.textureCbCr)
                _gl.glEnable(gl.GL_TEXTURE_RECTANGLE)
                if twotex:
                    _gl.glActiveTexture(gl.GL_TEXTURE2)
                    self.bind_display_texture(_gl, gl.GL_TEXTURE_RECTANGLE, self.texture_ref.textureY)
                    _gl.glActiveTexture(gl.GL_TEXTURE3)
                    self.bind_display_texture(_gl, gl.GL_TEXTURE_RECTANGLE, self.texture_ref.textureCbCr)
                    _gl.glEnable(gl.GL_TEXTURE_RECTANGLE)
        else:
            if self.texture:
                self.bind_display_texture(_gl, gl.GL_TEXTURE_2D, self.texture.textureRGB)

        # draw
        _gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6)

        # disable attribute arrays
        _gl.glDisableVertexAttribArray(self.aVert)
        _gl.glDisableVertexAttribArray(self.aUV)

        shaders.glUseProgram(0)

        if self._display_timing: self.print_timing(force=True)

    def updateTransforms(self) -> float:
        return super().updateTransforms()

if __name__ == '__main__':
    from qimview.image_readers import gb_image_reader
    # import numpy for generating random data points
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input_image', help='input image')
    args = parser.parse_args()
    _params = vars(args)

    # define a Qt window with an OpenGL widget inside it
    # class TestWindow(QtGui.QMainWindow):
    class TestWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super(TestWindow, self).__init__()
            self.widget = GLImageViewerShaders(self)
            self.show()
        def load(self):
            im = gb_image_reader.read(_params['input_image'])
            self.widget.set_image(im)
            self.widget.image_name = _params['input_image']
            # put the window at the screen position (100, 100)
            self.setGeometry(0, 0, self.widget._width, self.widget._height)
            self.setCentralWidget(self.widget)

    # create the Qt App and window
    if sys.platform == 'darwin':
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        fmt = QtGui.QSurfaceFormat()
        fmt.setRenderableType(QtGui.QSurfaceFormat.RenderableType.OpenGL)
        fmt.setVersion(2, 1)
        fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
        fmt.setSwapBehavior(QtGui.QSurfaceFormat.SwapBehavior.DoubleBuffer)
        QtGui.QSurfaceFormat.setDefaultFormat(fmt)

    app = QtWidgets.QApplication(sys.argv)
    window = TestWindow()
    window.load()
    window.show()
    app.exec()