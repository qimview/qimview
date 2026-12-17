import math

import numpy as np


class TransientDetector:
    """Estimate per-bin transient strength from high-frequency spectral changes."""

    def __init__(self, sample_rate, channels, samples_per_bin, max_samples):
        if sample_rate <= 0 or channels <= 0 or samples_per_bin <= 0 or max_samples <= 0:
            raise ValueError('Invalid transient detector parameters')
        self._channels = channels
        self._samples_per_bin = samples_per_bin
        self._remaining = max_samples
        self._frame_bytes = channels * np.dtype(np.int16).itemsize
        self._pending_bytes = b''
        self._pending = np.empty((0, channels), dtype=np.int16)
        self._window_size = max(2, round(sample_rate * 0.01))
        self._window = np.hanning(self._window_size + 2)[1:-1]
        self._energy_scale = self._window_size * float(np.sum(self._window ** 2)) / 2
        self._frequency_mask = np.fft.rfftfreq(
            self._window_size, 1.0 / sample_rate
        ) >= min(200.0, sample_rate * 0.2)
        self._previous_spectrum = None
        self._background_level = 0.0
        self._scores = []
        self._emitted = 0

    def add(self, data):
        raw = self._pending_bytes + bytes(data)
        complete_bytes = len(raw) - len(raw) % self._frame_bytes
        self._pending_bytes = raw[complete_bytes:]
        if not complete_bytes or self._remaining <= 0:
            return
        samples = np.frombuffer(raw[:complete_bytes], dtype=np.int16).reshape(-1, self._channels)
        samples = samples[:self._remaining]
        self._remaining -= len(samples)
        self._pending = np.concatenate((self._pending, samples))
        count = len(self._pending) // self._samples_per_bin
        for index in range(count):
            start = index * self._samples_per_bin
            self._scores.append(self._score_bin(self._pending[start:start + self._samples_per_bin]))
        self._pending = self._pending[count * self._samples_per_bin:]

    def finish(self):
        if len(self._pending):
            self._scores.append(self._score_bin(self._pending))
            self._pending = np.empty((0, self._channels), dtype=np.int16)

    def take(self, count):
        end = self._emitted + count
        if end > len(self._scores):
            raise RuntimeError('Transient data is not aligned with the waveform')
        result = self._scores[self._emitted:end]
        self._emitted = end
        return result

    def _score_bin(self, samples):
        highest = 0.0
        for start in range(0, len(samples), self._window_size):
            frame = samples[start:start + self._window_size]
            padded = np.zeros((self._window_size, self._channels), dtype=np.float64)
            padded[:len(frame)] = frame
            spectrum = np.abs(np.fft.rfft(padded * self._window[:, None], axis=0))
            spectrum = spectrum[self._frequency_mask]
            if not spectrum.size:
                continue
            energy_by_channel = np.sum(spectrum * spectrum, axis=0)
            spectrum = spectrum[:, int(np.argmax(energy_by_channel))]
            energy = math.sqrt(
                float(np.sum(spectrum * spectrum)) / self._energy_scale
            ) / 32768.0
            previous = self._previous_spectrum
            flux = (1.0 if energy > 0 else 0.0) if previous is None else float(
                np.linalg.norm(np.maximum(spectrum - previous, 0.0)) /
                (np.linalg.norm(spectrum) + 1e-12)
            )
            rise = max(0.0, energy - 1.5 * self._background_level) / (energy + 0.002)
            strength = flux * rise * energy / (energy + 0.005)
            highest = max(highest, min(1.0, strength))
            self._background_level = 0.98 * self._background_level + 0.02 * energy
            self._previous_spectrum = spectrum
        return highest
