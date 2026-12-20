"""Acoustic stereo drum player. Wave data loaded once, not on the camera loop."""

import math
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1] / "assets" / "kit"
KEYS = ("KICK", "SNARE", "CYMBAL")


def load(rate):
    out = {}
    for key in KEYS:
        arr = []
        for i in range(6):
            with wave.open(str(KIT / f"{key.lower()}_{i}.wav"), "rb") as f:
                assert (f.getnchannels(), f.getsampwidth()) == (2, 2)
                hz = f.getframerate()
                y = (
                    np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
                    .reshape(-1, 2)
                    .astype(np.float32)
                    / 32768
                )
            if rate != hz:
                import cv2

                # Bandlimited source at the kit rate. Resample once at output-device startup.
                y = cv2.resize(
                    y.reshape(1, len(y), 2),
                    (round(len(y) * rate / hz), 1),
                    interpolation=cv2.INTER_CUBIC if rate > hz else cv2.INTER_AREA,
                )[0]
            arr.append(np.ascontiguousarray(y))
        out[key] = arr
    return out


def dynamics(prev, t0, tap, now):
    # One calibration span per ~0.2 s is a medium strike. Smooth sensitivity across 15-60 fps.
    if prev is None or not (0 < now - t0 <= 0.18):
        return 0.68
    dt = max(now - t0, 0.012)
    speed = max(getattr(tap, "speed", 0.0), max(0.0, float(tap.meter) - float(prev)) / dt)
    amount = min(1.0, max(0.0, (speed - 1.7) / 10.0))
    return round(0.30 + 0.70 * amount**0.75, 3)


def limit(x):
    # Linear in the typical range, smooth protection on simultaneous peaks.
    if len(x) and (x.max() > 0.81 or x.min() < -0.81):
        np.copyto(
            x, np.sign(x) * (0.81 + 0.18 * np.tanh((np.abs(x) - 0.81) / 0.18)), where=np.abs(x) > 0.81
        )
    return x


# Shape just the leading edge, keeping the original room sound and decay.
# The kick's beater and upper bass, snare crack and cymbal sheen occupy
# separate ranges so that the kit is also readable on small mono speakers.
_ATTACK = {
    "KICK": (
        (0, 85, 140, 210, 300, 700, 2200, 3600, 8000, 16000),
        (-0.75, -0.40, 3.8, 2.1, 1.1, 0.1, 3.0, 4.3, 0.5, 0),
    ),
    "SNARE": (
        (0, 110, 190, 410, 920, 1600, 2500, 5100, 11000),
        (-3.0, -2.0, -0.3, 0.3, 1.8, 2.5, 2.0, -0.5, -1.0),
    ),
    "CYMBAL": (
        (0, 540, 1500, 2600, 3900, 5900, 9000, 16000),
        (-2.0, -0.8, -1.0, -0.4, 0.35, 1.6, 1.9, 0.6),
    ),
}


def _prepare_pairs(sounds, rate):
    # Precompute once off the audio thread. The dry onset and stereo timing
    # are preserved; there is no lookahead or time offset between the hands.
    result = {}
    for name, waves in sounds.items():
        length = min(round(0.28 * rate), min(map(len, waves)))
        count = 1 << (length + max(256, round(rate * 0.04)) - 1).bit_length()
        freq = np.fft.rfftfreq(count, 1 / rate)
        response = 10.0 ** (np.interp(freq, *_ATTACK[name]) / 20.0) - 1.0
        t = np.arange(length) / rate
        env = np.cos(np.pi * 0.5 * t / 0.28) ** 2
        snap = 1.0 + {"KICK": 0.09, "SNARE": 0.13, "CYMBAL": 0.24}[name] * np.exp(-t / 0.054)
        for wave_data in waves:
            shaped = wave_data.copy()
            head = wave_data[:length]
            spectrum = np.fft.rfft(head, n=count, axis=0)
            add = np.fft.irfft(spectrum * response[:, None], n=count, axis=0)[:length]
            shaped[:length] = head + env[:, None] * ((head + add) * snap[:, None] - head)
            shaped[0] = head[0]
            result[id(wave_data)] = shaped
    return result


def _stroke_db(velocity):
    # Estimate relative level for each take including the recorded difference
    # (~3.4 dB) between the two sample layers, plus the live velocity gain.
    v = max(0.0, min(1.0, float(velocity)))
    return 20 * math.log10(0.54 + 0.70 * v) - 3.4 if v < 0.625 else 20 * math.log10(0.76 + 0.28 * v)


class Drums:
    def __init__(self, volume=0.8, offline_rate=None):
        self.stream = self.folder = None
        self.pending = deque(maxlen=32)
        self.voices = []
        self.round_robin = {(k, i): 0 for k in KEYS for i in [0, 1]}
        self.volume = volume
        self.gain_db = dict.fromkeys(KEYS, 0)
        self.balance = True
        self.peak = 0.0
        self.lock = threading.RLock()
        self.offline = bool(offline_rate)
        self.rate = offline_rate or 44100
        self.sounds = None
        if self.offline:
            self._load_bank()
            return
        try:
            import sounddevice as sd

            device = sd.query_devices(kind="output")
            self.rate = int(device["default_samplerate"])
            self._load_bank()
            self.stream = sd.OutputStream(
                samplerate=self.rate,
                dtype="float32",
                channels=min(2, int(device["max_output_channels"])),
                latency="low",
                callback=self._callback,
            )
            self.stream.start()
            return
        except Exception as exc:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            print("Audio output", exc)
        if sys.platform == "win32":
            try:
                self.rate = 44100
                self._load_bank()
                self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
                self.last_play = 0.0
                self.slot = 0
            except OSError as exc:
                print("Windows audio", exc)

    def _load_bank(self):
        self.sounds = load(self.rate)
        self.pair_sounds = _prepare_pairs(self.sounds, self.rate)

    def _paired(self, notes, voices):
        levels = [_stroke_db(v) for name, v in notes]
        strongest = max(levels)
        quietest = min(levels)
        names = [n for n, v in notes]
        paired = []
        for index, ((n, _), (wave_data, gain)) in enumerate(zip(notes, voices)):
            repeats = names.count(n)
            y = self.pair_sounds[id(wave_data)]
            # Pull a soft partner forward partway, leaving the accent intact.
            level = levels[index]
            db = min(3.9, 0.52 * (strongest - level)) - min(0.85, 0.12 * (level - quietest))
            db += {"KICK": -0.4, "SNARE": 0.2, "CYMBAL": 1.5}[n]
            if repeats > 1:
                # Adjacent takes of the same drum are highly correlated in
                # the bass. Pan apart and reserve headroom when doubling.
                rank = names[:index].count(n)
                pan = 0.36 * (2 * rank / (repeats - 1) - 1)
                db -= (2.1 if n == "CYMBAL" else 3.6) * math.log2(repeats)
            else:
                # Keep lows near center and anchor the other instruments on
                # the matching side of the stage; mono still carries both hits.
                pan = (2 * index / max(1, len(notes) - 1) - 1) * (0.14 if n == "KICK" else 0.28)
            # Symmetric gains retain the centered component in a mono sum.
            stereo = np.empty_like(y)
            np.multiply(y[:, 0], 1.0 - pan, out=stereo[:, 0])
            np.multiply(y[:, 1], 1.0 + pan, out=stereo[:, 1])
            paired.append((stereo, gain * 10.0 ** (db / 20.0)))
        return paired

    def choose(self, name, velocity):
        v = max(0.0, min(1.0, float(velocity)))
        layer = int(v >= 0.625)
        i = self.round_robin[name, layer]
        self.round_robin[name, layer] = (i + 1) % 3
        sample = self.sounds[name][layer * 3 + i]
        gain = 0.54 + 0.70 * v if not layer else 0.76 + 0.28 * v
        return sample, gain

    def _callback(self, outdata, frames, time_info, status):
        while self.pending:
            self.voices.extend(self.pending.popleft())
        outdata.fill(0.0)
        if len(self.voices) > 48:
            self.voices = self.voices[-48:]
        live = []
        for s, gain in self.voices:
            n = min(len(s), frames)
            if outdata.shape[1] == 2:
                outdata[:n] += s[:n] * gain
            else:
                outdata[:n, 0] += (s[:n, 0] + s[:n, 1]) * (gain * 0.5)
            if len(s) > frames:
                live.append((s[frames:], gain))
        self.voices = live
        outdata *= self.volume
        limit(outdata)
        self.peak = max(
            self.peak * math.exp(-frames / (self.rate * 0.16)), float(np.abs(outdata).max())
        )

    def play(self, name):
        self.play_many([name])

    def play_many(self, names, velocities=None):
        if not names or not (self.offline or self.stream is not None or self.folder is not None):
            return
        with self.lock:
            notes = list(zip(names, velocities if velocities is not None else [0.82] * len(names)))
            if not notes:
                return
            voices = [self.choose(n, v) for n, v in notes]
            if self.balance and len(voices) > 1:
                voices = self._paired(notes, voices)
            voices = [
                (s, g * 10.0 ** (self.gain_db[n] / 20.0)) for (n, _), (s, g) in zip(notes, voices)
            ]
            if self.stream is not None or self.offline:
                self.pending.append(voices)
                return
            import winsound

            now = time.monotonic()
            elapsed = int((now - self.last_play) * self.rate)
            self.voices = [(s[elapsed:], g) for s, g in self.voices if len(s) > elapsed]
            self.voices = (self.voices + voices)[-32:]
            mix = np.zeros((max(len(s) for s, _ in self.voices), 2), dtype=np.float32)
            for s, g in self.voices:
                mix[: len(s)] += s * g
            self.slot ^= 1
            name = f"{self.folder.name}/mix{self.slot}.wav"
            try:
                with wave.open(name, "wb") as f:
                    f.setparams((2, 2, self.rate, 0, "NONE", ""))
                    f.writeframes((limit(mix * self.volume) * 32767).astype("<i2").tobytes())
                winsound.PlaySound(
                    name, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
                )
                self.last_play = time.monotonic()
            except (OSError, RuntimeError) as exc:
                print("Windows playback", exc)
                self.close()

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            if self.folder is not None:
                import winsound

                try:
                    winsound.PlaySound(None, 0)
                except (OSError, RuntimeError):
                    pass
                self.folder.cleanup()
                self.folder = None
