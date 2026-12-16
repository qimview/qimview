import sys
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
from OpenGL import GL as gl
from OpenGL.GL import shaders
from PySide6 import QtGui, QtWidgets

from qimview.image_viewers.gl_shader_sources import ShaderSources
from qimview.image_viewers.gl_image_viewer_shaders import GLImageViewerShaders
from qimview.image_viewers.gltexture import GLTexture
from qimview.image_viewers.image_filter_parameters import ImageFilterParameters
from qimview.image_viewers.image_filter_parameters_gui import ImageFilterParametersGui
from qimview.utils.viewer_image import ImageFormat, ViewerImage


def render_shader(fragment, image, strength, reference=None, difference=False, cursor=1.0,
                  interpolation=False, output_size=None):
    height, width = image.shape
    output_width, output_height = output_size or (width, height)
    viewer = SimpleNamespace(filter_params=ImageFilterParameters())
    viewer.filter_params.interpolation.value = int(interpolation)
    vertex = """
        #version 330 core
        out vec2 UV;
        void main() {
            vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
            UV = pos;
            gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
        }
    """
    program = shaders.compileProgram(
        shaders.compileShader(vertex, gl.GL_VERTEX_SHADER),
        shaders.compileShader(fragment, gl.GL_FRAGMENT_SHADER),
        validate=False,
    )
    gl.glUseProgram(program)
    vao = gl.glGenVertexArrays(1)
    gl.glBindVertexArray(vao)
    textures = []

    def texture(data, unit):
        data = np.ascontiguousarray(data, dtype=np.float32)
        tex = gl.glGenTextures(1)
        textures.append(tex)
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        GLImageViewerShaders.bind_display_texture(viewer, gl, gl.GL_TEXTURE_2D, tex)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA32F, data.shape[1], data.shape[0],
                        0, gl.GL_RGBA, gl.GL_FLOAT, data)

    def rgba(values):
        return np.repeat(values[:, :, None], 4, axis=2)

    def uniform(name, value):
        location = gl.glGetUniformLocation(program, name)
        if isinstance(value, int):
            gl.glUniform1i(location, value)
        else:
            gl.glUniform1f(location, value)

    texture(rgba(image), 0)
    texture(rgba(np.full_like(image, 0.5)), 1)
    ref = image if reference is None else reference
    texture(rgba(ref), 2)
    for name, value in {
        "backgroundTexture": 0, "YTex": 0, "UTex": 1, "VTex": 1, "UVTex": 1,
        "YTex2": 2, "UTex2": 1, "VTex2": 1, "UVTex2": 1,
        "sharpness": float(strength), "texel_width": 1.0 / width,
        "texel_height": 1.0 / height, "ref_texel_width": 1.0 / ref.shape[1],
        "ref_texel_height": 1.0 / ref.shape[0], "texture_scale": 1.0,
        "max_value": 1.0, "max_type": 1.0, "black_level": 0.0,
        "white_level": 1.0, "g_r_coeff": 1.0, "g_b_coeff": 1.0, "gamma": 1.0,
        "difference_scaling": 1.0 if difference else -1.0,
        "overlap_mode": 0, "cursor_x": float(cursor), "cursor_y": float(cursor),
    }.items():
        uniform(name, value)

    output = gl.glGenTextures(1)
    gl.glActiveTexture(gl.GL_TEXTURE3)
    gl.glBindTexture(gl.GL_TEXTURE_2D, output)
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA32F, output_width, output_height, 0,
                    gl.GL_RGBA, gl.GL_FLOAT, None)
    framebuffer = gl.glGenFramebuffers(1)
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, framebuffer)
    gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0,
                              gl.GL_TEXTURE_2D, output, 0)
    assert gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE
    gl.glViewport(0, 0, output_width, output_height)
    gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
    result = np.empty((output_height, output_width, 4), dtype=np.float32)
    gl.glReadPixels(0, 0, output_width, output_height, gl.GL_RGBA, gl.GL_FLOAT, result)
    gl.glDeleteFramebuffers(1, np.array([framebuffer], dtype=np.uint32))
    gl.glDeleteTextures(np.array(textures + [output], dtype=np.uint32))
    gl.glDeleteVertexArrays(1, np.array([vao], dtype=np.uint32))
    gl.glDeleteProgram(program)
    return result[:, :, :3]


class YUVTextureTests(unittest.TestCase):
    def test_partial_chroma_uploads(self):
        for channels, chroma_height, expected in (
            (ImageFormat.CH_YUV420, 4, (1, 3)),
            (ImageFormat.CH_YUV422, 8, (2, 6)),
        ):
            for use_pbo in (False, True):
                with self.subTest(channels=channels, use_pbo=use_pbo):
                    image = ViewerImage(np.zeros((8, 8), dtype=np.uint8), channels=channels, precision=8)
                    image.u = np.zeros((chroma_height, 4), dtype=np.uint8)
                    image.v = np.zeros((chroma_height, 4), dtype=np.uint8)
                    texture = GLTexture(None)
                    texture.width, texture.height = 8, 8
                    texture.textureY, texture.textureU, texture.textureV = 1, 2, 3
                    with patch.object(texture, 'check_buffers'), \
                         patch.object(texture, 'texSubImage') as direct_upload, \
                         patch.object(texture, 'bufferTexSubImage') as buffered_upload:
                        texture.create_texture_gl(image, h_min=2, h_max=6, use_PBO=use_pbo)
                    calls = buffered_upload.call_args_list if use_pbo else direct_upload.call_args_list
                    offset = 2 if use_pbo else 0
                    uploads = [(call.args[-1], call.args[2 + offset], call.args[3 + offset])
                               for call in calls]
                    prefix = 'B' if use_pbo else ''
                    self.assertEqual(uploads, [(prefix + 'Y', 2, 6),
                                               (prefix + 'U', *expected),
                                               (prefix + 'V', *expected)])

    def test_planar_sampler_locations(self):
        for channels in (ImageFormat.CH_YUV420, ImageFormat.CH_YUV422):
            for twotex in (False, True):
                with self.subTest(channels=channels, twotex=twotex):
                    image = SimpleNamespace(channels=channels)
                    viewer = SimpleNamespace(program=None, _image=image,
                        texture=SimpleNamespace(interlaced_uv=False),
                        _shader_filter_params=SimpleNamespace(setLocations=lambda program: None))
                    with patch('qimview.image_viewers.gl_image_viewer_shaders.gl.glGetString', return_value=b'test'), \
                         patch('qimview.image_viewers.gl_image_viewer_shaders.shaders.glGetAttribLocation', return_value=0), \
                         patch('qimview.image_viewers.gl_image_viewer_shaders.shaders.glGetUniformLocation',
                               return_value=0) as get_uniform:
                        GLImageViewerShaders.setShaderProgram(cast(GLImageViewerShaders, viewer),
                                                              cast(shaders.ShaderProgram, 1), twotex)
                    uniforms = [call.args[1] for call in get_uniform.call_args_list]
                    self.assertIn('UTex', uniforms)
                    self.assertIn('VTex', uniforms)
                    if twotex:
                        for name in ('YTex2', 'UTex2', 'VTex2', 'difference_scaling', 'overlap_mode'):
                            self.assertIn(name, uniforms)

    def test_yuv422_widget_frame_updates(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        viewer = GLImageViewerShaders()
        self.addCleanup(viewer.close)
        viewer.show_histogram = False
        viewer.show_cursor = False
        viewer.show_text = False
        viewer.resize(128, 128)
        viewer.show()
        app.processEvents()
        if not viewer.isValid():
            self.skipTest('OpenGL widget unavailable')

        for u, v, dominant in ((128, 128, None), (40, 200, 0), (210, 40, 2)):
            image = ViewerImage(np.full((32, 32), 128, dtype=np.uint8),
                                channels=ImageFormat.CH_YUV422, precision=8)
            image.u = np.full((32, 16), u, dtype=np.uint8)
            image.v = np.full((32, 16), v, dtype=np.uint8)
            viewer.set_image_fast(image, use_crop=False, use_PBO=False)
            app.processEvents()
            rendered = viewer.grabFramebuffer()
            for y in (32, 96):
                color = rendered.pixelColor(64, y)
                rgb = (color.red(), color.green(), color.blue())
                if dominant is None:
                    self.assertLess(max(rgb) - min(rgb), 5)
                    self.assertGreater(min(rgb), 100)
                else:
                    self.assertGreater(rgb[dominant], 200)
                    self.assertLess(rgb[2 - dominant], 30)


class ShaderSharpenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform == "darwin":
            raise unittest.SkipTest("These rendering tests require GLSL 3.30")
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        surface_format = QtGui.QSurfaceFormat()
        surface_format.setVersion(3, 3)
        surface_format.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        cls.context = QtGui.QOpenGLContext()
        cls.context.setFormat(surface_format)
        if not cls.context.create():
            raise unittest.SkipTest("OpenGL context unavailable")
        cls.surface = QtGui.QOffscreenSurface()
        cls.surface.setFormat(cls.context.format())
        cls.surface.create()
        if not cls.surface.isValid() or not cls.context.makeCurrent(cls.surface):
            raise unittest.SkipTest("OpenGL offscreen surface unavailable")

    @classmethod
    def tearDownClass(cls):
        cls.context.doneCurrent()

    def test_sharpen_source_pixels(self):
        fragments = (ShaderSources.fragmentShader_RGB, ShaderSources.fragmentShader_YUV420,
                     ShaderSources.fragmentShader_YUV420_interlaced)
        image = np.array([[0.2, 0.3, 0.4], [0.3, 0.6, 0.4], [0.4, 0.4, 0.5]], dtype=np.float32)
        padded = np.pad(image, 1, mode="edge")
        neighbors = (padded[1:-1, :-2] + padded[1:-1, 2:] + padded[:-2, 1:-1] + padded[2:, 1:-1]) / 4
        for fragment in fragments:
            with self.subTest(fragment=fragments.index(fragment)):
                baseline = render_shader(fragment, image, 0.0)
                actual = render_shader(fragment, image, 0.5)
                scale = 1.0 if fragment == ShaderSources.fragmentShader_RGB else 1.1643
                expected_baseline = image if scale == 1.0 else scale * (image - 0.0625)
                np.testing.assert_allclose(baseline, np.repeat(expected_baseline[:, :, None], 3, axis=2), atol=1e-5)
                expected_delta = 0.5 * (image - neighbors) * scale
                np.testing.assert_allclose(actual - baseline, np.repeat(expected_delta[:, :, None], 3, axis=2), atol=1e-5)
                flat = np.full((3, 3), 0.4, dtype=np.float32)
                np.testing.assert_allclose(render_shader(fragment, flat, 2.0), render_shader(fragment, flat, 0.0), atol=1e-6)

    def test_interpolation_only_changes_magnification(self):
        fragments = (ShaderSources.fragmentShader_RGB, ShaderSources.fragmentShader_YUV420,
                     ShaderSources.fragmentShader_YUV420_interlaced)
        image = np.array([[0.2, 0.8], [0.2, 0.8]], dtype=np.float32)
        for fragment in fragments:
            with self.subTest(fragment=fragments.index(fragment)):
                nearest = render_shader(fragment, image, 0.0, output_size=(4, 4))
                smooth = render_shader(fragment, image, 0.0, interpolation=True, output_size=(4, 4))
                scale = 1.0 if fragment == ShaderSources.fragmentShader_RGB else 1.1643
                offset = 0.0 if scale == 1.0 else 0.0625
                np.testing.assert_allclose(nearest[1, :, 0], (np.array([0.2, 0.2, 0.8, 0.8]) - offset) * scale, atol=1e-5)
                np.testing.assert_allclose(smooth[1, :, 0], (np.array([0.2, 0.35, 0.65, 0.8]) - offset) * scale, atol=1e-5)
                large_image = np.tile(np.array([0.2, 0.3, 0.7, 0.8], dtype=np.float32), (4, 1))
                reduced = render_shader(fragment, large_image, 0.0, output_size=(2, 2))
                smooth_reduced = render_shader(fragment, large_image, 0.0, interpolation=True, output_size=(2, 2))
                np.testing.assert_allclose(smooth_reduced, reduced, atol=1e-6)

    def test_interpolation_rebinds_shared_textures(self):
        viewer = SimpleNamespace(filter_params=ImageFilterParameters())
        for target in (gl.GL_TEXTURE_2D, gl.GL_TEXTURE_RECTANGLE):
            with self.subTest(target=target):
                texture = gl.glGenTextures(1)
                gl.glBindTexture(target, texture)
                gl.glTexParameteri(target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
                for enabled in (0, 1, 0):
                    viewer.filter_params.interpolation.value = enabled
                    GLImageViewerShaders.bind_display_texture(viewer, gl, target, texture)
                    expected = gl.GL_LINEAR if enabled else gl.GL_NEAREST
                    self.assertEqual(gl.glGetTexParameteriv(target, gl.GL_TEXTURE_MAG_FILTER), expected)
                    self.assertEqual(gl.glGetTexParameteriv(target, gl.GL_TEXTURE_MIN_FILTER), gl.GL_NEAREST)
                    wrap = gl.GL_CLAMP_TO_EDGE if enabled or target == gl.GL_TEXTURE_RECTANGLE else gl.GL_REPEAT
                    self.assertEqual(gl.glGetTexParameteriv(target, gl.GL_TEXTURE_WRAP_S), wrap)
                    self.assertEqual(gl.glGetTexParameteriv(target, gl.GL_TEXTURE_WRAP_T), wrap)
                gl.glDeleteTextures(np.array([texture], dtype=np.uint32))

    def test_comparison_sharpens_sources_but_not_differences(self):
        fragments = (ShaderSources.fragmentShader_YUV420_twotex,
                     ShaderSources.fragmentShader_YUV420_interlaced_twotex)
        image = np.full((3, 3), 0.4, dtype=np.float32)
        image[1, 1] = 0.6
        reference = np.full((3, 3), 0.4, dtype=np.float32)
        reference[1, 1] = 0.5
        for fragment in fragments:
            with self.subTest(fragment=fragments.index(fragment)):
                baseline = render_shader(fragment, image, 0.0, reference)
                sharpened = render_shader(fragment, image, 1.0, reference)
                self.assertGreater(sharpened[1, 1, 0], baseline[1, 1, 0])
                baseline_ref = render_shader(fragment, image, 0.0, reference, cursor=0.0)
                sharpened_ref = render_shader(fragment, image, 1.0, reference, cursor=0.0)
                self.assertGreater(sharpened_ref[1, 1, 0], baseline_ref[1, 1, 0])
                baseline_diff = render_shader(fragment, image, 0.0, reference, difference=True)
                sharpened_diff = render_shader(fragment, image, 1.0, reference, difference=True)
                np.testing.assert_allclose(sharpened_diff, baseline_diff, atol=1e-6)

                larger_ref = np.full((5, 5), 0.2, dtype=np.float32)
                larger_ref[1:4, 1:4] = 0.45
                larger_ref[2, 2] = 0.55
                baseline_ref = render_shader(fragment, image, 0.0, larger_ref, cursor=0.0)
                sharpened_ref = render_shader(fragment, image, 1.0, larger_ref, cursor=0.0)
                self.assertAlmostEqual(sharpened_ref[1, 1, 0] - baseline_ref[1, 1, 0], 0.1 * 1.1643, places=5)

    def test_sharpness_control_and_reset(self):
        params = ImageFilterParameters()
        target = ImageFilterParameters()
        gui = ImageFilterParametersGui(params)
        layout = QtWidgets.QHBoxLayout()
        changes = []
        gui.add_sharpness(layout, lambda: changes.append(params.sharpness.float))
        self.assertEqual(params.sharpness.float, 0.0)
        gui.sharpness_gui.setValue(75)
        target.copy_from(params)
        self.assertEqual(changes, [0.75])
        self.assertEqual(target.sharpness.float, 0.75)
        gui.reset_all()
        self.assertEqual(params.sharpness.float, 0.0)


if __name__ == "__main__":
    unittest.main()