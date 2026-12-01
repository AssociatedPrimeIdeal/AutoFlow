"""Inference for the Dataset7020 segmentation and background-phase checkpoint."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes
import torch
from torch import nn
from torch.nn import functional as F

from ...task_control import TaskCancelled, check_cancelled, current_cancellation_token, task_scope

_MODEL_PATH = (
    "ryy/CMR4DFlow2026/Segdata/scripts/nnunet/4D/experiments/"
    "unet_corr_noprior_group_20261116/runs/epochs_1000_label_skeleton_only/models/"
    "Dataset7020_Aorta_4DTemporalFT/EpochExperimentTrainer__nnUNetPlansCorrNoPriorGroupIso1mm__3d_fullres/"
    "fold_all/checkpoint_final.pth"
)
_POWERS = tuple((a, b, order - a - b) for order in range(4)
                for a in range(order, -1, -1) for b in range(order - a, -1, -1))


def checkpoint_path():
    override = os.environ.get("AUTOFLOW_JOINT_CHECKPOINT")
    root = Path("//10.19.138.43/HuLab-ShareFolder2" if os.name == "nt" else "/nas-data2")
    path = Path(override).expanduser() if override else root / _MODEL_PATH
    for required in (path, path.parent.parent / "plans.json", path.parent.parent / "dataset.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Joint model file is unavailable: {required}. Set AUTOFLOW_JOINT_CHECKPOINT to the checkpoint path.")
    return path


class _CubicBasis:
    def __init__(self, axes):
        d, h, w = axes
        self.left = torch.stack([d ** a for a, _, _ in _POWERS], dim=1)
        self.right = torch.stack([(h[:, None] ** b * w[None, :] ** c).flatten() for _, b, c in _POWERS])
        self.shape = (len(d), len(h), len(w))

    @classmethod
    def unit_grid(cls, shape, device, dtype=torch.float32):
        return cls([torch.linspace(-1, 1, n, device=device, dtype=dtype) for n in shape])

    def slabs(self):
        plane = self.shape[1] * self.shape[2]
        for start in range(0, self.shape[0], 8):
            stop = min(start + 8, self.shape[0])
            block = (self.left[start:stop, :, None] * self.right[None]).permute(0, 2, 1)
            yield slice(start * plane, stop * plane), block.reshape(-1, 20)

    def evaluate(self, coefficients):
        return ((coefficients[:, None, :] * self.left) @ self.right).reshape(3, *self.shape)


class _LinkedNetwork(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder = base.encoder
        self.decoder = base.decoder
        channels = base.encoder.output_channels[0]
        self.static_head = nn.Conv3d(channels, 1, 1)
        self.correction_fusion = nn.Conv3d(3, channels, 1)
        self.feature_engine = None

    def features(self, data):
        skips = self.encoder(data)
        feature = skips[-1]
        for level, (up, stage) in enumerate(zip(self.decoder.transpconvs, self.decoder.stages)):
            feature = stage(torch.cat((up(feature), skips[-level - 2]), dim=1))
        return feature

    def _head(self, layer, data):
        if self.feature_engine is None or self.feature_engine.output_dtype != torch.float32:
            return layer(data)
        # Match the FP32 benchmark for these 1x1x1 heads without changing the
        # process-wide cuDNN TF32 setting for other inference threads.
        return torch.ops.aten._convolution(
            data, layer.weight, layer.bias, layer.stride, layer.padding, layer.dilation,
            False, (0, 0, 0), layer.groups, torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic, torch.backends.cudnn.enabled, False,
        )

    def forward(self, data, calibration, support, basis):
        feature = self.features(data) if self.feature_engine is None else self.feature_engine(data)
        logits = self._head(self.static_head, feature).float()
        with torch.autocast(data.device.type, enabled=False):
            mean, scale, mag_mean, mag_scale = calibration
            observed = data[0, 4:7].float() * scale + mean
            magnitude = (data[0, 1].float() * mag_scale + mag_mean).clamp_min(0)
            valid = support & (magnitude > magnitude.amax() * .04)
            flat = valid.flatten()
            count = flat.sum().clamp_min(1)
            log_weight = F.logsigmoid(logits.flatten()).masked_fill(~flat, torch.finfo(torch.float32).min)
            weights = (log_weight - log_weight.logsumexp(0)).exp() * flat * count
            gram = torch.eye(20, dtype=torch.float64, device=data.device) * 1e-6
            rhs = torch.zeros((20, 3), dtype=torch.float64, device=data.device)
            values = observed.reshape(3, -1)
            for index, polynomial in basis.slabs():
                weighted = polynomial * weights[index, None]
                gram += (polynomial.T @ weighted).double() / count
                rhs += (weighted.T @ values[:, index].T).double() / count
            coefficients = torch.linalg.solve(gram, rhs).T.float()
            corrected = ((observed - basis.evaluate(coefficients)) / scale.clamp_min(1e-6)) * support
        feature = feature + self._head(self.correction_fusion, corrected[None].to(feature.dtype))
        return self._head(self.decoder.seg_layers[-1], feature)[0], coefficients


def _sampling_grid(source, target, device, nearest_axis=None):
    coords = []
    for i, (old, new) in enumerate(zip(source, target)):
        pos = (torch.arange(new, dtype=torch.float64, device=device) + .5) * old / new
        pos = pos.floor() if i == nearest_axis else pos - .5
        coords.append((pos.clamp(0, old - 1) * (2 / old) + 1 / old - 1).float())
    return torch.stack(torch.meshgrid(*coords, indexing="ij")[::-1], dim=-1)[None]


class _Encoding:
    """Prepare the same case-normalized features as the checkpoint's clean input path."""

    def __init__(self, phase, magnitude, spacing, transpose, plan_spacing, patch, device):
        from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis

        self.device = device
        self.patch = patch
        self.transpose = tuple(transpose)
        self.inverse = tuple(np.argsort(transpose))
        self.full_shape = tuple(phase.shape[i] for i in transpose)
        self.frames = phase.shape[3]
        # Canonical LR/AP/FH -> model physical HF/AP/RL, stored as RL/AP/HF arrays.
        magnitude = magnitude[::-1, :, ::-1].transpose(*transpose, 3)
        phase = phase[::-1, :, ::-1].transpose(*transpose, 3, 4)
        support = binary_fill_holes(np.any(magnitude != 0, axis=3))
        occupied = np.nonzero(support)
        if not occupied[0].size:
            raise ValueError("Joint inference requires nonzero magnitude support")
        self.crop = tuple(slice(a.min(), a.max() + 1) for a in occupied)
        support = support[self.crop]
        native_shape = self.native_shape = tuple(support.shape)
        spacing = np.asarray(spacing)[list(transpose)]
        self.shape = tuple(np.maximum(1, np.round(np.array(native_shape) * spacing / plan_spacing)).astype(int))
        separate, axis = determine_do_sep_z_and_axis(None, spacing, plan_spacing, 3)
        nearest = int(np.asarray(axis).ravel()[0]) if separate else None
        grid = _sampling_grid(native_shape, self.shape, device, nearest)
        support_tensor = torch.from_numpy(np.ascontiguousarray(support)).to(device)
        model_support = F.grid_sample(support_tensor[None, None].float(), grid, mode="nearest",
                                      padding_mode="border", align_corners=False)[0, 0].bool()
        self.model_support = model_support
        self.padded = tuple(max(n, p) for n, p in zip(self.shape, patch))
        self.left = tuple((m - n) // 2 for m, n in zip(self.padded, self.shape))
        self.unpad = tuple(slice(lo, lo + n) for lo, n in zip(self.left, self.shape))
        self.support = torch.zeros(self.padded, dtype=torch.bool, device=device)
        self.support[self.unpad] = model_support

        mean = torch.zeros((6, *native_shape), dtype=torch.float64, device=device)
        m2 = torch.zeros_like(mean)
        self.compact = np.empty((self.frames, 4, *native_shape), dtype=np.float16)
        self.scales = []
        for frame in range(self.frames):
            check_cancelled()
            p = np.ascontiguousarray(phase[(*self.crop, frame, slice(None))].transpose(3, 0, 1, 2)[::-1])
            p[[0, 2]] *= -1
            m = np.ascontiguousarray(magnitude[(*self.crop, frame)])
            if not np.isfinite(p).all() or not np.isfinite(m).all():
                raise ValueError("Nonfinite phase or magnitude in joint model input")
            scale = max(float(m.max()), 1e-12)
            self.scales.append(scale)
            self.compact[frame, :3] = p
            self.compact[frame, 3] = m / scale
            values = self._values(torch.from_numpy(p).to(device), torch.from_numpy(m).to(device))
            delta = values - mean
            mean += delta / (frame + 1)
            m2 += delta * (values - mean)
        variance = m2 / self.frames
        order = (0, 0, 1, 1, 2, 3, 4, 5, 2, 3, 4, 5)
        use_std = {0, 2, 8, 9, 10, 11}
        stats = []
        for channel, i in enumerate(order):
            value = variance[i].clamp_min(0).sqrt() if channel in use_std else mean[i]
            value = value.float()
            stats.append(torch.stack((value.mean(), value.std(correction=0).clamp_min(1e-8).reciprocal())))
        for i in (2, 3, 4, 0, 1):
            voxels = mean[i][support_tensor]
            average = voxels.mean()
            var = (variance[i][support_tensor] + (voxels - average).square()).mean()
            stats.append(torch.stack((average, var.sqrt().clamp_min(1e-8).reciprocal())).float())
        self.stats = torch.stack(stats)
        del mean, m2, variance

        mean = torch.zeros((6, *native_shape), dtype=torch.float32, device=device)
        m2 = torch.zeros_like(mean)
        for frame in range(self.frames):
            check_cancelled()
            values = self._decoded_frame(frame)
            delta = values - mean
            mean += delta / (frame + 1)
            m2 += delta * (values - mean)
        std = (m2 / self.frames).clamp_min(0).sqrt()
        static = torch.stack([(std if channel in use_std else mean)[i] for channel, i in enumerate(order)])
        self.grid = grid
        self.valid = support_tensor
        static_resampled = self._resample(self._normalize(static, self.stats[:12]))
        self.calibration = (self.stats[4:7, 0, None, None, None], self.stats[4:7, 1, None, None, None].reciprocal(),
                            self.stats[1, 0], self.stats[1, 1].reciprocal())
        self.last_frame = None
        self.input = torch.zeros((37, *self.padded), device=device)
        self.input[(slice(12), *self.unpad)] = static_resampled

    @staticmethod
    def _values(phase, magnitude):
        speed = torch.linalg.vector_norm(phase, dim=0)
        return torch.cat((magnitude[None], (magnitude * speed)[None], phase, speed[None]))

    def _decoded_frame(self, frame):
        raw = torch.from_numpy(self.compact[frame]).to(self.device, dtype=torch.float32)
        return self._values(raw[:3], raw[3] * self.scales[frame])

    @staticmethod
    def _normalize(values, stats):
        return (values - stats[:, 0, None, None, None]) * stats[:, 1, None, None, None]

    def _resample(self, values):
        return F.grid_sample(values[None], self.grid, padding_mode="border", align_corners=False)[0]

    def frame(self, frame):
        # The resampled five-phase window already lives in the input buffer.
        # Slide disjoint slots in order so no second full-volume cache is needed.
        temporal = self.input[(slice(12, None), *self.unpad)]
        start_slot = 0
        if self.last_frame is not None and frame == (self.last_frame + 1) % self.frames:
            for start in range(0, 20, 5):
                temporal[start:start + 5].copy_(temporal[start + 5:start + 10])
            start_slot = 4
        for slot in range(start_slot, 5):
            curr = (frame + slot - 2) % self.frames
            values = self._decoded_frame(curr)[[2, 3, 4, 0, 1]]
            normalized = self._normalize(values, self.stats[12:]) * self.valid
            temporal[5 * slot:5 * slot + 5].copy_(self._resample(normalized))
        self.last_frame = frame
        return self.input

    def native_probabilities(self, scores):
        scores = scores[(slice(None), *self.unpad)]
        if tuple(scores.shape[1:]) != self.native_shape:
            scores = F.interpolate(scores[None], size=self.native_shape, mode="trilinear", align_corners=False)[0]
        output = scores.new_zeros((scores.shape[0], *self.full_shape))
        output[0] = 1
        output[(slice(None), *self.crop)] = scores.softmax(0)
        return output

    def native_labels(self, prediction):
        return prediction.cpu().numpy().transpose(*self.inverse)[::-1, :, ::-1]


class _CorrectionFit:
    """Keep only the geometry needed to fit one full-cycle field on the first device."""
    def __init__(self, encoding, patch_basis, windows):
        self.device = encoding.device
        self.frames = encoding.frames
        self.shape = encoding.shape
        self.full_shape = encoding.full_shape
        self.native_shape = encoding.native_shape
        self.padded = encoding.padded
        self.crop = encoding.crop
        self.unpad = encoding.unpad
        self.inverse = encoding.inverse
        self.model_support = encoding.model_support
        self.patch_basis = patch_basis
        self.bounds = [bounds for _, bounds in windows]

    def field(self, totals):
        merged = torch.zeros((3, *self.padded), device=self.device)
        votes = torch.zeros(self.padded, device=self.device)
        for bounds, total in zip(self.bounds, totals):
            merged[(slice(None), *bounds)] += self.patch_basis.evaluate(total / self.frames)
            votes[bounds] += 1
        y = (merged[(slice(None), *self.unpad)] / votes[self.unpad]).reshape(3, -1)
        gram = torch.zeros((20, 20), device=self.device, dtype=torch.float64)
        rhs = torch.zeros((20, 3), device=self.device, dtype=torch.float64)
        keep = self.model_support.flatten()
        for index, polynomial in _CubicBasis.unit_grid(self.shape, self.device, torch.float64).slabs():
            selected = keep[index]
            mat = polynomial[selected]
            gram += mat.T @ mat
            rhs += mat.T @ y[:, index][:, selected].T.double()
        coefficients = np.linalg.lstsq(gram.cpu().numpy(), rhs.cpu().numpy(), rcond=1e-12)[0].T
        if not np.isfinite(coefficients).all():
            raise ValueError("Joint checkpoint produced a nonfinite background phase field")
        axes = []
        for size, crop, n, target in zip(self.full_shape, self.crop, self.native_shape, self.shape):
            grid = (torch.arange(size, device=self.device, dtype=torch.float64) - crop.start + .5) * target / n - .5
            axes.append(2 * grid.clamp(0, target - 1) / max(target - 1, 1) - 1)
        field = _CubicBasis(axes).evaluate(torch.as_tensor(coefficients, device=self.device)).float().cpu().numpy()
        canonical = field[[2, 1, 0]].transpose(1, 2, 3, 0).transpose(*self.inverse, 3)[::-1, :, ::-1]
        canonical[..., 0] *= -1
        canonical[..., 2] *= -1
        return np.ascontiguousarray(canonical[..., None, :]), coefficients.tolist()


def _devices(selection):
    from .devices import parse_device_spec
    value = parse_device_spec(selection)
    if value == "cpu":
        return [torch.device("cpu")]
    if not torch.cuda.is_available():
        raise RuntimeError("The joint model requires a CUDA GPU. An explicit CPU device can be used for validation.")
    available = list(range(torch.cuda.device_count()))
    if value == "auto":
        return [torch.device("cuda", max(available, key=lambda i: torch.cuda.mem_get_info(i)[0]))]
    selected = [int(i) for i in value[5:].split(",")]
    if any(i not in available for i in selected):
        raise ValueError(f"Selected CUDA GPU is unavailable. Available indices: {available}")
    return [torch.device("cuda", i) for i in selected]


@torch.inference_mode()
def _finish_predictions(parts, segment, correct, check):
    """Combine contiguous phase shards in acquisition order, fitting each field once."""
    labels = parts[0][0] if len(parts) == 1 else None
    if segment and len(parts) > 1:
        labels = np.concatenate([part[0] for part in parts], axis=3)
    fields = {}
    for name in correct:
        fit = parts[0][4][name]
        total = None
        for part in parts:
            # The tensor contains only 3 x 20 coefficients per window and phase.
            for frame in part[1][name].to(fit.device).unbind(0):
                check()
                if total is None:
                    total = frame.clone()
                else:
                    total.add_(frame)
        fields[name] = fit.field(total)
    return labels, fields, parts[0][2], parts[0][3]


def predict_joint(encodings, spacing, *, segment, correct, exclude=None, device="auto", engine="tensorrt-fp16", progress=None):
    """Split output phases across explicitly selected GPUs, retaining full temporal context."""
    frames = next(iter(encodings.values()))[0].shape[3]
    if engine not in ("pytorch", "tensorrt-fp16", "tensorrt-fp32"):
        raise ValueError(f"Unknown joint inference engine: {engine}")
    devices = _devices(device)[:frames]
    if engine.startswith("tensorrt-") and any(d.type != "cuda" for d in devices):
        raise ValueError("TensorRT requires a CUDA device. Select a GPU or the PyTorch engine.")
    if progress is not None:
        names = ", ".join(str(selected) for selected in devices)
        progress({"stage": "joint_devices", "message": f"Joint model: {frames} phases on {names}"})
    if len(devices) == 1:
        part = _predict_frames(encodings, spacing, segment, correct, exclude, devices[0],
                               range(frames), progress, check_cancelled, engine)
        result = _finish_predictions([part], segment, correct, check_cancelled)
        del part
        if devices[0].type == "cuda":
            # Outputs are on the host. Return unused torch blocks so CuPy can
            # allocate its velocity grids later in this same GUI process.
            torch.cuda.empty_cache()
        return result
    # PyTorch loads the CUDA linear algebra backend on its first solve.
    # Initialize it on the caller thread before concurrent window fits.
    for selected in devices:
        with torch.cuda.device(selected):
            identity = torch.eye(1, dtype=torch.float64, device=selected)
            torch.linalg.solve(identity, identity)
    token = current_cancellation_token()
    stopped = Event()
    lock = Lock()
    completed = 0

    def check():
        check_cancelled()
        if stopped.is_set():
            raise TaskCancelled("Joint inference interrupted")

    def update(event):
        nonlocal completed
        if progress is None:
            return
        with lock:
            if event["stage"] == "joint_predict":
                completed += 1
                event = dict(event, current=completed, total=frames * len(encodings))
            progress(event)

    def worker(index):
        first = frames * index // len(devices)
        last = frames * (index + 1) // len(devices)
        with task_scope(token), torch.cuda.device(devices[index]):
            return _predict_frames(encodings, spacing, segment, correct, exclude,
                                   devices[index], range(first, last), update, check, engine)

    parts = [None] * len(devices)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = {pool.submit(worker, i): i for i in range(len(devices))}
        try:
            for future in as_completed(futures):
                parts[futures[future]] = future.result()
        finally:
            stopped.set()
    result = _finish_predictions(parts, segment, correct, check_cancelled)
    del parts, futures, future
    torch.cuda.empty_cache()
    return result


@torch.inference_mode()
def _predict_frames(encodings, spacing, segment, correct, exclude, device, frame_range, progress, check, engine):
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian, compute_steps_for_sliding_window
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    path = checkpoint_path()
    plans = json.loads((path.parent.parent / "plans.json").read_text(encoding="utf-8"))
    dataset = json.loads((path.parent.parent / "dataset.json").read_text(encoding="utf-8"))
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if state.get("current_epoch") != 1000 or state.get("fit_weight_policy", {}).get("mode") != "signal_mean_one":
        raise ValueError("Expected the final epoch-1000 Dataset7020 joint checkpoint")
    plan = plans["configurations"][state["init_args"]["configuration"]]
    architecture = plan["architecture"]
    model = _LinkedNetwork(get_network_from_plans(
        architecture["network_class_name"], architecture["arch_kwargs"],
        architecture["_kw_requires_import"], 37, 30, allow_init=False, deep_supervision=False,
    ))
    model.load_state_dict(state["network_weights"], strict=True)
    del state
    model.eval()
    patch = tuple(plan["patch_size"])
    if engine.startswith("tensorrt-"):
        from .joint_tensorrt import load_feature_engine
        model.feature_engine = load_feature_engine(model, path, plans, patch, device, progress, check,
                                                 precision=engine.removeprefix("tensorrt-"))
        # The compiled engine owns the encoder and decoder trunk on the GPU.
        for head in (model.static_head, model.correction_fusion, model.decoder.seg_layers[-1]):
            head.to(device)
    else:
        model.to(device)
    patch_basis = _CubicBasis.unit_grid(patch, device)
    gaussian = compute_gaussian(patch, sigma_scale=1 / 8, value_scaling_factor=10, device=device).float()
    cases = {}
    for name, (phase, magnitude) in encodings.items():
        check()
        if progress is not None:
            progress({"stage": "joint_features", "message": f"Preparing {name.upper()} model features"})
        cases[name] = _Encoding(phase, magnitude, spacing, plans["transpose_forward"],
                                np.asarray(plan["spacing"]), patch, device)
    fit_supports = {}
    windows = {}
    normalizers = {}
    for name, item in cases.items():
        locations = product(*compute_steps_for_sliding_window(item.padded, patch, 0.5))
        windows[name] = [(origin, tuple(slice(i, i + p) for i, p in zip(origin, patch))) for origin in locations]
        if segment:
            counts = torch.zeros(item.padded, device=device)
            for _, bounds in windows[name]:
                counts[bounds] += gaussian
            normalizers[name] = counts
        support = item.support
        if exclude is not None and name in correct:
            vessel = exclude[::-1, :, ::-1].transpose(*item.transpose)[item.crop]
            native = torch.as_tensor(np.ascontiguousarray(vessel), device=device, dtype=torch.float32)
            model_excluded = F.grid_sample(native[None, None], item.grid, mode="nearest",
                                           padding_mode="border", align_corners=False)[0, 0].bool()
            support = support.clone()
            support[item.unpad] &= ~model_excluded
            if not support.any():
                raise ValueError(f"Vessel exclusion leaves no {name.upper()} support for background correction")
        fit_supports[name] = support
    coefficient_frames = {
        name: torch.empty((len(frame_range), len(windows[name]), 3, len(_POWERS)),
                          device=device, dtype=torch.float32)
        for name in correct
    }
    first = next(iter(cases.values()))
    labels = np.empty((*next(iter(encodings.values()))[0].shape[:3], len(frame_range)), dtype=np.uint8) if segment else None
    for local_frame, frame in enumerate(frame_range):
        probability = None
        for name, item in cases.items():
            check()
            if progress is not None:
                progress({"stage": "joint_predict", "current": frame + 1, "total": item.frames,
                          "message": f"{name.upper()} model inference, phase {frame + 1}/{item.frames}"})
            image = item.frame(frame)
            scores = torch.zeros((30, *item.padded), device=device) if segment else None
            for window_index, (_, bounds) in enumerate(windows[name]):
                check()
                with torch.autocast(device.type, enabled=device.type == "cuda" and engine != "tensorrt-fp32"):
                    prediction, coefficients = model(image[(slice(None), *bounds)][None], item.calibration,
                                                     fit_supports[name][bounds], patch_basis)
                if not torch.isfinite(coefficients).all():
                    raise ValueError(f"{name.upper()} produced nonfinite correction coefficients")
                if name in correct:
                    coefficient_frames[name][local_frame, window_index].copy_(coefficients)
                if segment:
                    scores[(slice(None), *bounds)].addcmul_(prediction, gaussian)
                del prediction, coefficients
            if segment:
                scores.div_(normalizers[name])
                native = item.native_probabilities(scores)
                if not torch.isfinite(native).all():
                    raise ValueError(f"{name.upper()} produced nonfinite segmentation probabilities")
                probability = native if probability is None else probability.add_(native)
                del scores, native
        if segment:
            labels[..., local_frame] = first.native_labels(probability.argmax(0).to(torch.uint8))
    fits = {}
    if frame_range[0] == 0:
        fits = {name: _CorrectionFit(cases[name], patch_basis, windows[name]) for name in correct}
    return labels, coefficient_frames, dataset["labels"], str(path), fits

