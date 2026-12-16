"""Detector adapters with explicit CPU wall and completed CUDA timing."""
from __future__ import annotations
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import partial
import hashlib
import io
from pathlib import Path
import sys
from time import perf_counter
from urllib.parse import urlparse
import cv2
import numpy as np
from .data import COCO_TO_VISDRONE, COCO_PILOT_CLASSES, VISDRONE_CLASSES, sha256
from .types import Box, Detection


@dataclass
class DetectorTiming:
    preprocess_ms: float = 0.0
    h2d_ms: float = 0.0
    detector_cuda_ms: float = 0.0
    detector_wall_ms: float = 0.0
    post_ms: float = 0.0
    detect_call_ms: float = 0.0
    gpu_input_conversion_ms: float = 0.0
    upload_bytes: int = 0


class ToyDetector:
    """Computer vision from frame pixels, NEVER annotations. Not a neural benchmark."""
    name = 'toy-colors'
    supported_classes = (4, 9)
    device = 'cpu'
    weights_description = 'synthetic green/cyan segmentation (no learned weights)'
    checkpoint_hash = 'none'

    def warmup(self, frame: np.ndarray, repetitions: int = 1) -> None:
        for _ in range(repetitions):
            self.detect(frame)

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], DetectorTiming]:
        st = perf_counter()
        candidates = []
        for label, lower, upper in [
            (4, (0, 180, 0), (80, 255, 80)),
            (9, (180, 180, 0), (255, 255, 80)),
        ]:
            mask = cv2.inRange(frame, np.array(lower, np.uint8), np.array(upper, np.uint8))
            n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                x, y, w, h, area = [int(v) for v in stats[i]]
                if area >= 16 and w > 1 and h > 1:
                    candidates.append(Detection(Box(x, y, x + w, y + h), label, 1.0))
        elapsed = (perf_counter() - st) * 1000
        return candidates, DetectorTiming(detector_wall_ms=elapsed, detect_call_ms=elapsed)


def _builtin_weight_digest(torch, weights) -> str:
    filename = Path(urlparse(weights.url).path).name
    weight_path = Path(torch.hub.get_dir()) / 'checkpoints' / filename
    # Verify previously cached weights too. TorchVision only checks the
    # published digest prefix while downloading a new file.
    prefix = Path(filename).stem.rsplit('-', 1)[-1]
    if not 8 <= len(prefix) <= 64 or any(c not in '0123456789abcdef' for c in prefix):
        raise ValueError(f'The selected weights have no published hash in {filename}')
    if not weight_path.is_file():
        # Torch Hub prints its download notice to stdout, reserved for CLI JSON.
        with redirect_stdout(sys.stderr):
            torch.hub.load_state_dict_from_url(weights.url, check_hash=True,
                                               map_location='cpu', weights_only=True)
    digest = sha256(weight_path)
    if not digest.startswith(prefix):
        raise ValueError(f'Weight file failed SHA-256 verification: {weight_path}')
    return digest


class TorchvisionDetector:
    """TorchVision COCO pilot or explicit VisDrone 10-class matching checkpoint.

    Default weights are COCO. We map only five unambiguous overlapping
    categories; output quality must NEVER be described as official 10-class AP.
    """
    def __init__(self, device: str = 'auto', architecture: str = 'mobile320',
                 checkpoint: str | None = None, score_threshold: float = 0.40,
                 precision: str = 'fp32', *, checkpoint_sha256: str | None = None,
                 upload_dtype: str = 'fp32', backbone_mode: str = 'eager'):
        import torch
        self.torch = torch
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but PyTorch cannot access an NVIDIA GPU; '
                               'check driver / compatible wheels: https://pytorch.org/get-started/locally/')
        if precision not in {'fp32', 'amp'}:
            raise ValueError('precision must be fp32 or amp')
        if precision == 'amp' and self.device != 'cuda':
            raise ValueError('AMP mode requires CUDA in this controlled experiment')
        if upload_dtype not in ('fp32', 'uint8') or backbone_mode not in ('eager', 'compiled'):
            raise ValueError('Expected fp32/uint8 upload and eager/compiled backbone')
        if self.device != 'cuda' and (upload_dtype == 'uint8' or backbone_mode == 'compiled'):
            raise ValueError('uint8 upload and backbone compilation require CUDA in this experiment')
        self.precision = precision
        self.upload_dtype = upload_dtype
        self.backbone_mode = backbone_mode
        self.architecture = architecture
        if not 0 <= score_threshold <= 1:
            raise ValueError('score_threshold must be between zero and one')
        self.threshold = score_threshold
        self.name = f'torchvision-{architecture}'
        if architecture == 'mobile320':
            from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn as builder
            from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as W
        elif architecture == 'resnet50fpnv2':
            from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2 as builder
            from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as W
        else:
            raise ValueError('architecture must be mobile320 or resnet50fpnv2')
        if checkpoint is None:
            if checkpoint_sha256 is not None:
                raise ValueError('A pinned checkpoint SHA-256 requires a custom checkpoint')
            weights = W.COCO_V1
            self.checkpoint_hash = _builtin_weight_digest(torch, weights)
            self.model = builder(weights=weights, progress=True)
            self.weights_description = f'{weights.name}: COCO; 5-class restricted pilot'
            self.supported_classes = COCO_PILOT_CLASSES
            self.label_map = dict(COCO_TO_VISDRONE)
        else:
            ckpt_path = Path(checkpoint)
            if not ckpt_path.exists():
                raise FileNotFoundError(ckpt_path)
            # The recorded digest must identify the exact bytes deserialized,
            # even when a training job publishes a new checkpoint at this path.
            with io.BytesIO(ckpt_path.read_bytes()) as snapshot:
                self.checkpoint_hash = hashlib.sha256(snapshot.getbuffer()).hexdigest()
                if checkpoint_sha256 is not None and self.checkpoint_hash != checkpoint_sha256:
                    raise ValueError('Detector checkpoint differs from pinned SHA-256')
                try:
                    state = torch.load(snapshot, map_location='cpu', weights_only=True)
                except Exception as exc:
                    raise RuntimeError('Expected a trusted TorchVision-compatible state_dict. '
                                       'Do not use an unreviewed pickle checkpoint.') from exc
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            if isinstance(state, dict) and 'model' in state and isinstance(state['model'], dict):
                state = state['model']
            self.model = builder(weights=None, weights_backbone=None, num_classes=11)
            self.model.load_state_dict(state, strict=True)
            self.weights_description = 'user-supplied VisDrone 10-class checkpoint; provenance unverified'
            self.supported_classes = tuple(VISDRONE_CLASSES)
            self.label_map = {v: v for v in VISDRONE_CLASSES}
        if self.threshold <= self.model.roi_heads.score_thresh:
            # TorchVision uses strict greater-than before NMS. The previous
            # representable value preserves equality without flooding NMS.
            dtype = np.float16 if self.precision == 'amp' else np.float32
            self.model.roi_heads.score_thresh = float(np.nextafter(dtype(self.threshold), dtype(-np.inf)))
        self.model.to(self.device).eval()
        if backbone_mode == 'compiled':
            self.model.backbone = torch.compile(self.model.backbone)
        self.peak_memory_bytes = 0

    def warmup(self, frame: np.ndarray, repetitions: int = 2) -> None:
        for _ in range(repetitions):
            self.detect(frame)

    def reset_peak_memory(self) -> None:
        self.peak_memory_bytes = 0
        if self.device == 'cuda':
            self.torch.cuda.reset_peak_memory_stats()

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], DetectorTiming]:
        convert = self._convert_input if self.upload_dtype == 'uint8' else None
        return self._detect(frame, self._preprocess, self._to_device, self._forward, self._postprocess,
                            convert=convert)

    def profiled_detect(self, profiler):
        """Bind diagnostic ranges once for the sequence being traced."""
        from .instrumentation import bind_stage

        transfer = self._to_device
        if self.device == 'cuda':
            transfer = bind_stage(profiler, 'blink.detector.h2d', transfer)
        convert = None
        if self.upload_dtype == 'uint8':
            convert = bind_stage(profiler, 'blink.detector.input_conversion', self._convert_input)
        return partial(self._detect,
                       preprocess=bind_stage(profiler, 'blink.detector.preprocess', self._preprocess),
                       transfer=transfer,
                       forward=bind_stage(profiler, 'blink.detector.forward', self._forward),
                       postprocess=bind_stage(profiler, 'blink.detector.post', self._postprocess),
                       convert=convert)

    def _preprocess(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        return tensor if self.upload_dtype == 'uint8' else tensor.float() / 255.0

    def _to_device(self, tensor):
        tensor = tensor.to(self.device, non_blocking=False)
        if self.device == 'cuda':
            self.torch.cuda.synchronize()  # complete H2D before timing inference
        return tensor

    def _convert_input(self, tensor):
        converted = tensor.float() / 255.0
        self.torch.cuda.synchronize()
        return converted

    def _forward(self, tensor):
        torch = self.torch
        with torch.inference_mode():
            if self.device == 'cuda':
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
            with torch.autocast(device_type='cuda', enabled=self.precision == 'amp'):
                output = self.model([tensor])[0]
            if self.device == 'cuda':
                end.record()
                torch.cuda.synchronize()
                cuda_ms = float(start.elapsed_time(end))
            else:
                cuda_ms = 0.0
        return output, cuda_ms

    def _postprocess(self, output, frame):
        boxes = output['boxes'].detach().cpu().numpy()
        labels = output['labels'].detach().cpu().numpy()
        scores = output['scores'].detach().cpu().numpy()
        detections = []
        for box, label, score in zip(boxes, labels, scores):
            c = self.label_map.get(int(label))
            if c is None or float(score) < self.threshold:
                continue
            try:
                b = Box(*[float(v) for v in box])
            except ValueError:
                continue
            if (b := b.clipped(frame.shape[1], frame.shape[0])) is not None:
                detections.append(Detection(b, c, float(score)))
        return detections

    def _detect(self, frame, preprocess, transfer, forward, postprocess, *, convert=None):
        started = perf_counter()
        tensor = preprocess(frame)
        upload_bytes = tensor.numel() * tensor.element_size() if self.device == 'cuda' else 0
        prepared = perf_counter()
        tensor = transfer(tensor)
        transferred = perf_counter()
        if convert is not None:
            tensor = convert(tensor)
        forward_start = perf_counter() if convert is not None else transferred
        output, cuda_ms = forward(tensor)
        inferred = perf_counter()
        detections = postprocess(output, frame)
        converted = perf_counter()
        if self.device == 'cuda':
            self.peak_memory_bytes = max(self.peak_memory_bytes,
                                         int(self.torch.cuda.max_memory_allocated()))
        timing = DetectorTiming(preprocess_ms=(prepared - started) * 1000,
                                h2d_ms=(transferred - prepared) * 1000,
                                detector_cuda_ms=cuda_ms,
                                detector_wall_ms=(inferred - forward_start) * 1000,
                                post_ms=(converted - inferred) * 1000,
                                detect_call_ms=(perf_counter() - started) * 1000,
                                gpu_input_conversion_ms=(forward_start - transferred) * 1000,
                                upload_bytes=upload_bytes)
        return detections, timing
