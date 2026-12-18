import base64
import json
import sys

import cv2
import numpy as np

from qimview.video_player.video_frame import decode_lib


RESULT_PREFIX = 'QIMVIEW_TIMELINE_PREVIEW:'


class PreviewDecoder:
    def __init__(self, filename, stream_index):
        self.decoder = decode_lib.VideoDecoder(2)
        if not self.decoder.open(filename, None, stream_index, 1, 'FRAME', False):
            raise RuntimeError('Could not open video for preview')
        self.time_base = float(self.decoder.getStream().time_base)
        if self.time_base <= 0:
            raise RuntimeError('Invalid video time base')

    def decode(self, position):
        timestamp = max(0, int(position / self.time_base))
        if not self.decoder.seek(timestamp) or self.decoder.nextFrame() != 0:
            raise RuntimeError('Could not decode preview frame')
        frame = self.decoder.getFrame()
        while frame.pts * self.time_base < position - self.time_base * 1e-6:
            if self.decoder.nextFrame() != 0:
                raise RuntimeError('Could not decode preview frame at requested position')
            frame = self.decoder.getFrame()
        pixel_format = frame.getFormat()
        formats = decode_lib.AVPixelFormat
        if pixel_format in (formats.AV_PIX_FMT_YUV420P, formats.AV_PIX_FMT_YUVJ420P,
                            formats.AV_PIX_FMT_YUV422P, formats.AV_PIX_FMT_YUVJ422P,
                            formats.AV_PIX_FMT_NV12):
            dtype, precision = np.uint8, 8
        elif pixel_format in (formats.AV_PIX_FMT_YUV420P10LE, formats.AV_PIX_FMT_YUV422P10LE):
            dtype, precision = np.uint16, 10
        elif pixel_format == formats.AV_PIX_FMT_P010LE:
            dtype, precision = np.uint16, 16
        else:
            raise RuntimeError('Unsupported preview pixel format')
        height, width = frame.getShape()
        scale = min(1.0, 240 / width, 136 / height)
        preview_width = max(2, int(width * scale) // 2 * 2)
        preview_height = max(2, int(height * scale) // 2 * 2)

        def plane_data(index, plane_height):
            stride = frame.getLinesize(index) // np.dtype(dtype).itemsize
            data = frame.getData(index, plane_height, stride)
            return np.frombuffer(data, dtype=dtype).reshape(plane_height, stride)

        def resize_plane(plane, size):
            result = cv2.resize(plane, size, interpolation=cv2.INTER_AREA)
            if result.dtype != np.uint8:
                result = cv2.convertScaleAbs(result, alpha=255 / ((1 << precision) - 1))
            return result

        luma = resize_plane(plane_data(0, height)[:, :width], (preview_width, preview_height))
        chroma_size = (preview_width // 2, preview_height // 2)
        chroma_width = (width + 1) // 2
        if pixel_format in (formats.AV_PIX_FMT_NV12, formats.AV_PIX_FMT_P010LE):
            chroma_height = (height + 1) // 2
            chroma = plane_data(1, chroma_height)[:, :chroma_width * 2]
            chroma = chroma.reshape(chroma_height, chroma_width, 2)
            chroma = resize_plane(chroma, chroma_size)
            rgb = cv2.cvtColorTwoPlane(luma, chroma, cv2.COLOR_YUV2RGB_NV12)
        else:
            is_422 = pixel_format in (formats.AV_PIX_FMT_YUV422P, formats.AV_PIX_FMT_YUVJ422P,
                                      formats.AV_PIX_FMT_YUV422P10LE)
            chroma_height = height if is_422 else (height + 1) // 2
            channel_u = resize_plane(plane_data(1, chroma_height)[:, :chroma_width], chroma_size)
            channel_v = resize_plane(plane_data(2, chroma_height)[:, :chroma_width], chroma_size)
            yuv = np.concatenate((luma.ravel(), channel_u.ravel(), channel_v.ravel()))
            rgb = cv2.cvtColor(yuv.reshape(preview_height * 3 // 2, preview_width), cv2.COLOR_YUV2RGB_I420)
        ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError('Could not encode preview image')
        return frame.pts * self.time_base, encoded.tobytes()


def main():
    decoder = None
    error = None
    try:
        decoder = PreviewDecoder(sys.argv[1], int(sys.argv[2]))
    except Exception as exc:
        error = str(exc)
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            if decoder is None:
                raise RuntimeError(error or 'Could not open video for preview')
            timestamp, image = decoder.decode(request['position'])
            result = {'id': request['id'], 'timestamp': timestamp,
                      'image': base64.b64encode(image).decode('ascii')}
        except Exception as exc:
            result = {'id': request.get('id', -1), 'error': str(exc)}
        print(RESULT_PREFIX + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()