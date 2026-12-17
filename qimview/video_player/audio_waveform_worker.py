import json
import math
import sys

import numpy as np

from qimview.video_player.audio_transient import TransientDetector


RESULT_PREFIX = 'QIMVIEW_AUDIO_WAVEFORM:'


class WaveformAccumulator:
    def __init__(self, sample_rate, channels, duration, max_bins=8000):
        if sample_rate <= 0 or channels <= 0 or duration <= 0 or max_bins <= 0:
            raise ValueError('Invalid audio waveform parameters')
        self._channels = channels
        self._frame_bytes = channels * np.dtype(np.int16).itemsize
        self._max_samples = max(1, math.ceil(sample_rate * duration))
        target_bins = min(max_bins, max(1, math.ceil(duration * 60)))
        self._samples_per_bin = max(1, math.ceil(self._max_samples / target_bins))
        self._batch_bins = max(1, math.ceil(target_bins / 160))
        self._samples_seen = 0
        self._emitted_bins = 0
        self._pending_bytes = b''
        self._pending_min = np.empty(0, dtype=np.int16)
        self._pending_max = np.empty(0, dtype=np.int16)
        self._minimums = []
        self._maximums = []

    @property
    def remaining_samples(self):
        return self._max_samples - self._samples_seen

    @property
    def samples_per_bin(self):
        return self._samples_per_bin

    def add(self, data):
        if not data or self.remaining_samples <= 0:
            return
        raw = self._pending_bytes + bytes(data)
        complete_bytes = len(raw) - len(raw) % self._frame_bytes
        self._pending_bytes = raw[complete_bytes:]
        if complete_bytes == 0:
            return

        samples = np.frombuffer(raw[:complete_bytes], dtype=np.int16).reshape(-1, self._channels)
        samples = samples[:self.remaining_samples]
        self._samples_seen += samples.shape[0]
        lows = np.min(samples, axis=1)
        highs = np.max(samples, axis=1)

        lows = np.concatenate((self._pending_min, lows))
        highs = np.concatenate((self._pending_max, highs))
        complete_samples = (lows.size // self._samples_per_bin) * self._samples_per_bin
        if complete_samples:
            self._minimums.extend(
                np.min(lows[:complete_samples].reshape(-1, self._samples_per_bin), axis=1).tolist()
            )
            self._maximums.extend(
                np.max(highs[:complete_samples].reshape(-1, self._samples_per_bin), axis=1).tolist()
            )
        self._pending_min = lows[complete_samples:]
        self._pending_max = highs[complete_samples:]

    def take_ready_bins(self, final=False):
        if final and self._pending_min.size:
            self._minimums.append(int(np.min(self._pending_min)))
            self._maximums.append(int(np.max(self._pending_max)))
            self._pending_min = np.empty(0, dtype=np.int16)
            self._pending_max = np.empty(0, dtype=np.int16)

        available = len(self._minimums) - self._emitted_bins
        if not final and available < self._batch_bins:
            return []
        minimums = self._minimums[self._emitted_bins:]
        maximums = self._maximums[self._emitted_bins:]
        self._emitted_bins = len(self._minimums)
        return [
            (minimum / 32768.0, maximum / 32768.0)
            for minimum, maximum in zip(minimums, maximums)
        ]

    def finish(self):
        if self._pending_min.size:
            self._minimums.append(int(np.min(self._pending_min)))
            self._maximums.append(int(np.max(self._pending_max)))
            self._pending_min = np.empty(0, dtype=np.int16)
            self._pending_max = np.empty(0, dtype=np.int16)
        if not self._minimums:
            raise RuntimeError('No audio samples were decoded')
        return [
            (minimum / 32768.0, maximum / 32768.0)
            for minimum, maximum in zip(self._minimums, self._maximums)
        ]


def decode_waveform(filename, stream_index, duration, on_progress=None):
    from qimview.video_player.video_frame import decode_lib

    decoder = None
    for input_name in (f'async:file:{filename}', filename):
        candidate = decode_lib.VideoDecoder(2)
        if candidate.open(input_name, None, stream_index, 1, 'FRAME', True):
            decoder = candidate
            break
    if decoder is None:
        raise RuntimeError('Could not open video for audio waveform')
    if not decoder.hasAudio():
        raise RuntimeError('Video has no audio stream')
    if not hasattr(decoder, 'nextAudioPacket'):
        raise RuntimeError('Audio waveform requires a rebuilt decode_video_py extension')

    sample_rate = decoder.audioSampleRate()
    channels = decoder.audioChannels()
    accumulator = WaveformAccumulator(sample_rate, channels, duration)
    detector = TransientDetector(
        sample_rate, channels, accumulator.samples_per_bin, accumulator.remaining_samples
    )
    decoder.setAudioPosition(0.0)
    while accumulator.remaining_samples > 0:
        result = decoder.nextAudioPacket()
        while True:
            data = decoder.readAudioData(64 * 1024)
            if not data:
                break
            accumulator.add(data)
            detector.add(data)
            batch = accumulator.take_ready_bins()
            if batch and on_progress is not None:
                on_progress(batch, detector.take(len(batch)), False)
            if accumulator.remaining_samples <= 0:
                break
        if result < 0:
            raise RuntimeError(f'Could not decode audio waveform (FFmpeg error {result})')
        if result > 0:
            break
    waveform = accumulator.finish()
    detector.finish()
    remaining = accumulator.take_ready_bins(final=True)
    if on_progress is not None:
        on_progress(remaining, detector.take(len(remaining)), True)
    return waveform


def main():
    filename, stream_index, duration = sys.argv[1:]

    def report_progress(waveform, transient, complete):
        print(RESULT_PREFIX + json.dumps(
            {'waveform': waveform, 'transient': transient, 'complete': complete},
            separators=(',', ':')
        ), flush=True)

    try:
        decode_waveform(
            filename, int(stream_index), float(duration), on_progress=report_progress
        )
    except Exception as exc:
        print(RESULT_PREFIX + json.dumps({'error': str(exc)}), flush=True)


if __name__ == '__main__':
    main()
