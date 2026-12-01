"""Fixed-window TensorRT FP16 and FP32 backbones for the Dataset7020 joint model."""

from functools import lru_cache
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
from threading import Lock

import torch
from torch import nn


_EXPORT_LOCK = Lock()


class _FeatureExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.features(image)


@lru_cache(maxsize=8)
def _checkpoint_digest(path, size, mtime_ns, ctime_ns):
    # Stat fields invalidate the in-process digest when the checkpoint is replaced.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build(trt, logger, model, patch, output_dtype, check):
    import onnx

    # Dataset7020 is fully convolutional. Trace a smaller stride-compatible
    # volume on CPU, then fix only the spatial dimensions at the engine boundary.
    # This avoids materializing a full FP32 window and its activations for export.
    example = torch.zeros(1, 37, 32, 64, 32)
    exported = io.BytesIO()
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    # The legacy ONNX exporter has process-global state. Mixed GPU models may
    # miss different cache entries concurrently.
    with _EXPORT_LOCK:
        check()
        torch.onnx.export(_FeatureExport(model).eval(), example, exported, input_names=["image"],
                          output_names=["features"], opset_version=17, **options)
    graph = onnx.load_model_from_string(exported.getvalue())
    for tensor in (graph.graph.input[0], graph.graph.output[0]):
        for dim, size in zip(tensor.type.tensor_type.shape.dim[2:], patch):
            dim.dim_value = int(size)
    check()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    parser.set_flag(trt.OnnxParserFlag.NATIVE_INSTANCENORM)
    if not parser.parse(graph.SerializeToString()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT could not parse the joint backbone: " + " ".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 * 1024 ** 3)
    if output_dtype == trt.float16:
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)
    network.get_output(0).dtype = output_dtype
    plan = builder.build_serialized_network(network, config)
    check()
    if plan is None:
        raise RuntimeError("TensorRT could not build the requested backbone on the selected GPU.")
    return bytes(plan)


def _matches_bindings(engine, trt, patch, channels, output_dtype):
    return (engine is not None and engine.num_io_tensors == 2
            and {engine.get_tensor_name(i) for i in range(2)} == {"image", "features"}
            and tuple(engine.get_tensor_shape("image")) == (1, 37, *patch)
            and tuple(engine.get_tensor_shape("features")) == (1, channels, *patch)
            and engine.get_tensor_dtype("image") == trt.float32
            and engine.get_tensor_dtype("features") == output_dtype)


class _FeatureEngine:
    def __init__(self, logger, runtime, engine, device, output_dtype):
        self.logger = logger
        self.runtime = runtime
        self.engine = engine
        self.device = device
        self.output_dtype = output_dtype
        self.output_shape = tuple(engine.get_tensor_shape("features"))
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT could not allocate an execution context on the selected GPU.")

    def __call__(self, image):
        # The parent calls once per fixed sliding window, on one worker per GPU.
        image = image.contiguous()
        features = torch.empty(self.output_shape, device=self.device, dtype=self.output_dtype)
        stream = torch.cuda.current_stream(self.device)
        if not (self.context.set_tensor_address("image", image.data_ptr())
                and self.context.set_tensor_address("features", features.data_ptr())
                and self.context.execute_async_v3(stream.cuda_stream)):
            raise RuntimeError("TensorRT joint backbone execution failed.")
        return features


def load_feature_engine(model, checkpoint, plans, patch, device, progress, check, *, precision):
    try:
        import tensorrt as trt
        from filelock import FileLock, Timeout
        from platformdirs import user_cache_path
    except (ImportError, OSError) as exc:
        raise RuntimeError("TensorRT inference requires the optional TensorRT runtime. "
                           "Install the AutoFlow tensorrt extra for the CUDA environment, "
                           "or select PyTorch.") from exc
    if trt.__version__.split(".")[0] != "10":
        raise RuntimeError(f"Joint TensorRT inference requires TensorRT 10.x, found {trt.__version__}.")
    output_dtype = {"fp16": trt.float16, "fp32": trt.float32}[precision]
    stat = checkpoint.stat()
    fingerprint = _checkpoint_digest(checkpoint.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    props = torch.cuda.get_device_properties(device)
    # Bump the format when the exported graph, bindings or build policy changes.
    identity = (1, fingerprint, plans, patch, props.name, props.major, props.minor,
                props.multi_processor_count, str(trt.__version__), str(torch.__version__), torch.version.cuda,
                platform.system(), platform.machine())
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    override = os.environ.get("AUTOFLOW_TRT_CACHE_DIR")
    directory = Path(override).expanduser() if override else user_cache_path("AutoFlow") / "tensorrt"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / f"joint-{precision}-{key}.engine"
    lock = FileLock(str(path) + ".lock")
    with torch.cuda.device(device):
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        # Identical GPUs share the plan on disk. Each worker owns a CUDA context
        # for inference; concurrent processes publish one complete plan atomically.
        while True:
            check()
            try:
                lock.acquire(timeout=.5)
                break
            except Timeout:
                continue
        try:
            engine = runtime.deserialize_cuda_engine(path.read_bytes()) if path.is_file() else None
            channels = model.encoder.output_channels[0]
            if not _matches_bindings(engine, trt, patch, channels, output_dtype):
                if progress:
                    progress({"stage": "joint_engine", "message": f"Building TensorRT {precision.upper()} engine for {props.name}"})
                try:
                    serialized = _build(trt, logger, model, patch, output_dtype, check)
                except ImportError as exc:
                    raise RuntimeError("Building a TensorRT engine requires ONNX. Install the AutoFlow tensorrt extra.") from exc
                engine = runtime.deserialize_cuda_engine(serialized)
                if not _matches_bindings(engine, trt, patch, channels, output_dtype):
                    raise RuntimeError("The newly built TensorRT engine does not match the joint checkpoint bindings.")
                with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as tmp:
                    temporary = Path(tmp.name)
                try:
                    temporary.write_bytes(serialized)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            elif progress:
                progress({"stage": "joint_engine", "message": f"Using cached TensorRT {precision.upper()} engine for {props.name}"})
        finally:
            lock.release()
        check()
        return _FeatureEngine(logger, runtime, engine, device,
                              torch.float16 if output_dtype == trt.float16 else torch.float32)
