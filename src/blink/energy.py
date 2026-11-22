"""Measure NVIDIA board energy across scored frames, including detector skips.

NVML reports board energy in mJ and power in mW. Values include the board's
idle draw. Polling does not increase the physical sensor's update rate.
"""
from __future__ import annotations

import ctypes
import math
import os
import threading
import time
import uuid
from contextlib import suppress

SCOPE = 'gpu_board'
PERIOD_S = 0.1
MIN_POWER_WINDOW_S = 1.0  # nvmlDeviceGetPowerUsage can average over a second.


def _positive(value):
    return value is not None and math.isfinite(value) and value > 0


def savings_percent(baseline_j_per_frame, candidate_j_per_frame):
    if not _positive(baseline_j_per_frame) or not _positive(candidate_j_per_frame):
        return None
    return 100.0 * (baseline_j_per_frame - candidate_j_per_frame) / baseline_j_per_frame


def integrate_power(samples, *, max_gap_s):
    """Integrate boundary-inclusive (monotonic seconds, watts) observations."""
    if len(samples) < 2:
        return None
    joules = 0.0
    for (t0, w0), (t1, w1) in zip(samples, samples[1:]):
        if not all(w is not None and math.isfinite(w) and w >= 0 for w in (w0, w1)):
            return None
        gap = t1 - t0
        if not math.isfinite(gap) or not 0 < gap <= max_gap_s:
            return None
        joules += gap * (w0 + w1) / 2
    return joules


def cuda_device_uuid(detector):
    """Use the CUDA logical device itself. CUDA and NVML indices can differ."""
    cuda = detector.torch.cuda
    device = str(detector.device)
    logical = int(device.split(':')[1]) if ':' in device else cuda.current_device()
    props = cuda.get_device_properties(logical)
    value = getattr(props, 'uuid', None)
    if value is None:
        # Older torch versions omit UUID. The CUDA driver resolves visible
        # ordinals with the same device mapping as the CUDA runtime.
        driver = ctypes.CDLL('libcuda.so.1')
        handle = ctypes.c_int()
        buffer = (ctypes.c_ubyte * 16)()
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(handle), logical):
            raise RuntimeError('CUDA device identity unavailable')
        if driver.cuDeviceGetUuid_v2(ctypes.byref(buffer), handle):
            raise RuntimeError('CUDA device UUID unavailable')
        value = uuid.UUID(bytes=bytes(buffer))
    if isinstance(value, bytes):
        value = uuid.UUID(bytes=value) if len(value) == 16 else value.decode()
    value = str(value)
    if value.startswith('MIG-'):
        return value
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    partition = 'MIG ' in getattr(props, 'name', '') or (
        logical < len(visible) and visible[logical].strip().startswith('MIG-'))
    prefix = 'MIG-' if partition else 'GPU-'
    return prefix + str(uuid.UUID(value.removeprefix('GPU-')))


class _NvmlBoard:
    def __init__(self, api, handle, device_uuid):
        self.api = api
        self.handle = handle
        self.uuid = device_uuid

    def counter(self):
        try:
            return self.api.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        except self.api.NVMLError:
            return None

    def watts(self):
        try:
            milliwatts = self.api.nvmlDeviceGetPowerUsage(self.handle)
        except self.api.NVMLError:
            return None
        return milliwatts / 1000.0 if 0 <= milliwatts < 2**32 - 1 else None

    def foreign_compute_pids(self):
        # Check at interval boundaries. Even empty lists cannot prove the GPU
        # was exclusively used throughout the interval.
        try:
            processes = self.api.nvmlDeviceGetComputeRunningProcesses(self.handle)
        except self.api.NVMLError:
            return None
        return sorted({p.pid for p in processes if p.pid != os.getpid()})

    def close(self):
        with suppress(self.api.NVMLError):
            self.api.nvmlShutdown()


def _read(call):
    try:
        return call()
    except (RuntimeError, OSError, ValueError, AttributeError):
        return None


def _read_counter(board):
    value = _read(board.counter)
    # NVML counts unsigned millijoules. It reserves the all-ones value for
    # unavailable readings. Keep invalid values out of the JSON journal.
    return value if value is not None and 0 <= value < 2**64 - 1 else None


class EnergyMeter:
    def __init__(self, board=None, reason=None, *, period_s=PERIOD_S, clock=time.monotonic):
        if not 0 < period_s <= threading.TIMEOUT_MAX:
            raise ValueError('energy sampling period must be positive and within the timer range')
        self.board = board
        self.reason = reason
        self.period_s = period_s
        self.clock = clock
        self.latest_power_w = None
        self._thread = None
        self._stop = threading.Event()
        self._active = False

    @classmethod
    def for_detector(cls, detector):
        if str(detector.device).split(':')[0] != 'cuda':
            return cls(reason='detector is not on CUDA')
        try:
            import pynvml as api
        except ImportError:
            return cls(reason='nvidia-ml-py is unavailable')
        try:
            api.nvmlInit()
        except api.NVMLError as exc:
            return cls(reason=f'NVML initialization failed: {exc}')
        try:
            device_uuid = cuda_device_uuid(detector)
            if device_uuid.startswith('MIG-'):
                raise RuntimeError('MIG partitions have no separately attributable board energy')
            handle = api.nvmlDeviceGetHandleByUUID(device_uuid)
            actual = api.nvmlDeviceGetUUID(handle)
            actual = actual.decode() if isinstance(actual, bytes) else actual
            if actual.lower() != device_uuid.lower():
                raise RuntimeError('CUDA and NVML device identities differ')
            return cls(_NvmlBoard(api, handle, actual))
        except (api.NVMLError, OSError, RuntimeError, AttributeError, ValueError) as exc:
            with suppress(api.NVMLError):
                api.nvmlShutdown()
            return cls(reason=f'board identity unavailable: {exc}')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._finish_sampling()
        if self.board is not None:
            self.board.close()

    def _finish_sampling(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None

    def _read_power(self):
        watts = _read(self.board.watts)
        self.latest_power_w = watts if watts is not None and math.isfinite(watts) and watts >= 0 else None
        return (self.clock(), self.latest_power_w)

    def _sample(self):
        while not self._stop.wait(self.period_s):
            self._samples.append(self._read_power())

    def start(self):
        if self._active:
            raise ValueError('energy interval already active')
        self._active = True
        self._samples = []
        self.latest_power_w = None
        self._counter = None
        self._other_before = None
        if self.board is not None:
            self._other_before = _read(self.board.foreign_compute_pids)
            self._samples.append(self._read_power())
            # Keep counter measurements available even on devices without
            # power reads. Start the optional sampler once per sequence.
            if self._samples[0][1] is not None:
                self._stop.clear()
                self._thread = threading.Thread(target=self._sample, daemon=True)
                self._thread.start()
            self._counter = _read_counter(self.board)
        self._start = self.clock()

    def stop(self, *, sequence, frames):
        if not self._active:
            raise ValueError('no active energy interval')
        end = self.clock()
        self._active = False
        counter_end = None
        last = None
        if self.board is not None:
            if self._counter is not None:
                counter_end = _read_counter(self.board)
            last = self._read_power()
        self._finish_sampling()
        others = None if self.board is None else _read(self.board.foreign_compute_pids)
        method = None
        joules = None
        reason = self.reason
        power_samples = []
        process_check = 'unknown'
        if last is not None:
            power_samples = [self._samples[0],
                             *(row for row in self._samples[1:] if self._start < row[0] < end),
                             last]
            if self._counter is not None and counter_end is not None:
                method = 'nvml_counter'
                if counter_end > self._counter:
                    joules = (counter_end - self._counter) / 1000.0
                else:
                    reason = 'missing, reset or unresolved energy counter'
            else:
                method = 'nvml_sampled_power'
                if end - self._start < MIN_POWER_WINDOW_S or len(power_samples) < 3:
                    reason = 'insufficient sampled-power coverage'
                else:
                    # Clip the boundary samples to the common workload interval.
                    # The raw readings before/after the boundaries are also saved.
                    power_j = _integrate_window(power_samples, self._start, end, self.period_s)
                    if _positive(power_j):
                        joules = power_j
                    else:
                        reason = 'missing or insufficiently covered power samples'
            if self._other_before or others:
                process_check = 'foreign_process_observed'
                reason, joules = 'another CUDA compute process was observed on the board', None
            elif self._other_before is not None and others is not None:
                process_check = 'no_foreign_process_observed'
        if frames <= 0 or end <= self._start:
            reason, joules = 'empty scored interval', None
        return {
            'sequence': sequence, 'frames': frames, 'status': 'measured' if joules is not None else 'unavailable',
            'scope': SCOPE, 'method': method, 'reason': reason,
            'device_uuid': self.board.uuid if self.board is not None else None,
            'start_monotonic_s': self._start, 'end_monotonic_s': end,
            'counter_start_mj': self._counter, 'counter_end_mj': counter_end,
            'sample_period_s': self.period_s, 'power_samples_monotonic_s_w': power_samples,
            'other_compute_pids_start': self._other_before, 'other_compute_pids_end': others,
            'process_check': process_check,
            'joules': joules,
        }


def _integrate_window(samples, start, end, period):
    # Reject large gaps before interpolation, including gaps at the boundaries.
    first, second = samples[:2]
    penultimate, last = samples[-2:]
    max_gap = 3 * period
    if integrate_power(samples, max_gap_s=max_gap) is None:
        return None
    if not (first[0] <= start <= second[0] and penultimate[0] <= end <= last[0]):
        return None

    def interpolate(t, left, right):
        weight = (t - left[0]) / (right[0] - left[0])
        return (t, left[1] + weight * (right[1] - left[1]))

    clipped = [interpolate(start, first, second),
               *(row for row in samples[1:-1] if start < row[0] < end),
               interpolate(end, penultimate, last)]
    return integrate_power(clipped, max_gap_s=max_gap)


def summarize_energy(intervals):
    """A partial set of measured sequences cannot estimate energy for a whole run."""
    intervals = list(intervals)
    frames = sum(r['frames'] for r in intervals)
    reasons = sorted({r['reason'] or 'unavailable' for r in intervals if r['status'] != 'measured'})
    identities = {r['device_uuid'] for r in intervals}
    methods = {r['method'] for r in intervals}
    checks = {r.get('process_check', 'unknown') for r in intervals}
    process_check = 'unknown'
    if 'foreign_process_observed' in checks:
        process_check = 'foreign_process_observed'
    elif checks == {'no_foreign_process_observed'}:
        process_check = 'no_foreign_process_observed'
    if len(identities) > 1 or len(methods) > 1:
        reasons.append('inconsistent telemetry across sequences')
    if not frames:
        reasons.append('no scored frames')
    joules = None if reasons else sum(r['joules'] for r in intervals)
    return {
        'status': 'measured' if joules is not None else 'unavailable', 'scope': SCOPE,
        'reason': ', '.join(reasons) or None, 'frames': frames,
        'method': next(iter(methods)) if len(methods) == 1 else None,
        'device_uuid': next(iter(identities)) if len(identities) == 1 else None,
        'process_check': process_check,
        'joules': joules, 'joules_per_frame': joules / frames if joules is not None else None,
        'intervals': intervals,
    }
