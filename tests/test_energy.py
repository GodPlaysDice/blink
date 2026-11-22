import json
import sys
from types import SimpleNamespace

import pytest

from blink.energy import EnergyMeter, cuda_device_uuid, integrate_power, savings_percent, summarize_energy


class Board:
    uuid = 'GPU-11111111-2222-3333-4444-555555555555'

    def __init__(self, counters=(1000, 101000), watts=None, others=()):
        self.counters = iter(counters)
        self.power = watts
        self.others = list(others)
        self.closed = False

    def counter(self):
        return next(self.counters)

    def watts(self):
        return self.power

    def foreign_compute_pids(self):
        return self.others

    def close(self):
        self.closed = True


def get_interval(board, frames=100):
    clock = [10.0]
    with EnergyMeter(board, clock=lambda: clock[0]) as meter:
        meter.start()
        clock[0] += 2.0
        return meter.stop(sequence='a', frames=frames)


def test_counter_covers_all_input_frames_and_preserves_raw_readings():
    board = Board()
    row = get_interval(board)
    energy = summarize_energy([row])
    assert board.closed
    assert (row['counter_start_mj'], row['counter_end_mj']) == (1000, 101000)
    assert (energy['joules'], energy['joules_per_frame']) == (100, 1)
    assert energy['device_uuid'] == board.uuid
    assert energy['scope'] == 'gpu_board'
    assert energy['method'] == 'nvml_counter'
    assert energy['process_check'] == 'no_foreign_process_observed'
    assert json.loads(json.dumps(energy))['status'] == 'measured'


@pytest.mark.parametrize('end', [500, 1000, None])
def test_counter_reset_no_change_or_missing_fails(end):
    row = get_interval(Board((1000, end)))
    assert row['status'] == 'unavailable'
    assert row['joules'] is None
    assert summarize_energy([row])['joules_per_frame'] is None


@pytest.mark.parametrize('invalid', [float('inf'), float('nan'), -1, 2**64 - 1])
@pytest.mark.parametrize('position', [0, 1])
def test_invalid_counter_is_json_safe(invalid, position):
    counters = [1000, 5000]
    counters[position] = invalid
    row = get_interval(Board(counters))
    assert row['status'] == 'unavailable'
    assert row['counter_start_mj' if position == 0 else 'counter_end_mj'] is None
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize('invalid', [-1, 0, float('nan'), float('inf')])
def test_invalid_sample_period_rejected(invalid):
    with pytest.raises(ValueError, match='sampling period'):
        EnergyMeter(period_s=invalid)


def test_unknown_process_visibility_keeps_board_measurement_explicit():
    board = Board()
    board.foreign_compute_pids = iter(([], None)).__next__
    row = get_interval(board)
    assert row['status'] == 'measured'
    assert row['process_check'] == 'unknown'
    assert summarize_energy([get_interval(Board()), row])['process_check'] == 'unknown'


def test_unavailable_cpu_or_foreign_process_disables_savings():
    shared = get_interval(Board(others=[123]))
    assert shared['joules'] is None
    assert shared['other_compute_pids_end'] == [123]
    assert summarize_energy([shared])['process_check'] == 'foreign_process_observed'
    with EnergyMeter.for_detector(SimpleNamespace(device='cpu')) as meter:
        meter.start()
        cpu = meter.stop(sequence='b', frames=75)
    energy = summarize_energy([get_interval(Board()), cpu])
    assert energy['frames'] == 175
    assert energy['status'] == 'unavailable'
    assert energy['joules'] is None
    assert savings_percent(1, energy['joules_per_frame']) is None
    assert savings_percent(1, 0.75) == pytest.approx(25)
    assert savings_percent(1, 1.25) == pytest.approx(-25)
    assert savings_percent(0, 1) is None


def test_integrate_irregular_times_and_reject_invalid_samples():
    assert integrate_power([(0, 50), (.3, 50), (2, 50)], max_gap_s=2) == pytest.approx(100)
    assert integrate_power([(0, 40), (1, 60), (1.5, 40)], max_gap_s=1) == pytest.approx(75)
    assert integrate_power([(0, 0), (1, 60)], max_gap_s=1) == pytest.approx(30)
    for samples in ([(0, 2)], [(0, 50), (.9, None)], [(0, 50), (.9, float('nan'))],
                    [(0, 50), (2, 50)], [(1, 50), (1, 50)]):
        assert integrate_power(samples, max_gap_s=1) is None


@pytest.mark.parametrize('counters', [(None,), (1200, None)])
def test_sampled_fallback_includes_boundaries_and_all_frames(monkeypatch, counters):
    monkeypatch.setattr(EnergyMeter, '_sample', lambda self: None)
    clock = [20.0]
    with EnergyMeter(Board(counters, watts=50), clock=lambda: clock[0]) as meter:
        meter.start()
        # Drive the same sampling path deterministically on a manual clock.
        for step in range(1, 20):
            clock[0] = 20 + step * 0.1
            meter._samples.append(meter._read_power())
        clock[0] = 22.0
        row = meter.stop(sequence='a', frames=100)
    result = summarize_energy([row])
    assert result['method'] == 'nvml_sampled_power'
    assert result['joules'] == pytest.approx(100)
    assert result['joules_per_frame'] == pytest.approx(1.0)
    assert len(row['power_samples_monotonic_s_w']) == 21


def test_counter_reset_precedes_sampled_fallback(monkeypatch):
    monkeypatch.setattr(EnergyMeter, '_sample', lambda self: None)
    clock = [0.0]
    with EnergyMeter(Board((1000, 10), watts=50), clock=lambda: clock[0]) as meter:
        meter.start()
        for step in range(1, 20):
            clock[0] = step * 0.1
            meter._samples.append(meter._read_power())
        clock[0] = 2.0
        row = meter.stop(sequence='a', frames=20)
    assert row['joules'] is None
    assert 'counter' in row['reason']


def test_sparse_or_short_power_fallback_unavailable():
    assert get_interval(Board((None,), watts=50))['joules'] is None
    clock = [10.0]
    with EnergyMeter(Board((None,), watts=50), clock=lambda: clock[0]) as meter:
        meter.start()
        clock[0] = 10.1
        meter._samples.append(meter._read_power())
        clock[0] = 10.2
        assert meter.stop(sequence='a', frames=5)['status'] == 'unavailable'


def test_remapped_cuda_device_is_resolved_by_uuid(monkeypatch):
    selected = Board.uuid
    looked_up = []
    cuda = SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda device:
                           SimpleNamespace(uuid=selected.removeprefix('GPU-')))
    class ApiError(Exception):
        pass

    def unsupported(handle):
        raise ApiError()

    def shutdown():
        raise ApiError('driver is unavailable during cleanup')

    fake = SimpleNamespace(nvmlInit=lambda: None, nvmlShutdown=shutdown, NVMLError=ApiError,
                           nvmlDeviceGetHandleByUUID=lambda name: looked_up.append(name) or name,
                           nvmlDeviceGetUUID=lambda handle: handle.encode(),
                           nvmlDeviceGetTotalEnergyConsumption=unsupported,
                           nvmlDeviceGetPowerUsage=unsupported, nvmlDeviceGetComputeRunningProcesses=unsupported)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,0')
    monkeypatch.setitem(sys.modules, 'pynvml', fake)
    detector = SimpleNamespace(device='cuda', torch=SimpleNamespace(cuda=cuda))
    with EnergyMeter.for_detector(detector) as meter:
        assert meter.board.uuid == selected
        fake.nvmlDeviceGetPowerUsage = lambda handle: 2**32 - 1
        assert meter.board.watts() is None
        fake.nvmlDeviceGetPowerUsage = lambda handle: 35000
        assert meter.board.watts() == 35
        fake.nvmlDeviceGetPowerUsage = unsupported
        meter.start()
        row = meter.stop(sequence='x', frames=2)
        assert row['status'] == 'unavailable'
        assert row['other_compute_pids_start'] is None
    assert looked_up == [selected]

    fake.nvmlDeviceGetHandleByUUID = unsupported
    with EnergyMeter.for_detector(detector) as meter:
        assert meter.board is None
        assert 'identity unavailable' in meter.reason

def test_mig_identity_available_without_board_attribution(monkeypatch):
    uid = '11111111-2222-3333-4444-555555555555'
    cuda = SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda index:
                           SimpleNamespace(uuid=uid, name='NVIDIA A100 MIG 1g.5gb'))
    detector = SimpleNamespace(device='cuda', torch=SimpleNamespace(cuda=cuda))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    assert cuda_device_uuid(detector) == f'MIG-{uid}'
    class ApiError(Exception):
        pass

    monkeypatch.setitem(sys.modules, 'pynvml', SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None, NVMLError=ApiError))
    with EnergyMeter.for_detector(detector) as meter:
        assert meter.board is None
        assert 'MIG' in meter.reason


def test_runner_counts_detector_skips_in_energy_denominator(tmp_path):
    from blink.detectors import ToyDetector
    from blink.policies import Policy
    from blink.runner import run_dataset
    from blink.synthetic import generate

    data = generate(tmp_path / 'data', frames=12, size=100)
    with EnergyMeter(Board((2000, 122000))) as fixture_meter:
        result = run_dataset(data, tmp_path / 'out', ToyDetector(),
                             Policy('fixed', interval=4), energy_meter=fixture_meter)
    assert 0 < result['detector_calls'] < 12
    assert result['energy']['joules'] == 120
    assert result['energy']['frames'] == 12
    assert result['energy']['joules_per_frame'] == 10
