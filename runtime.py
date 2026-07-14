import os
import warnings
from typing import Optional

from env_utils import env_bool as _env_bool, env_int as _env_int


def apply_ascend_env_defaults() -> None:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("ASCEND_LAUNCH_BLOCKING", os.getenv("ASCEND_LAUNCH_BLOCKING", "0"))
    cuda_vis = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if "npu" in str(cuda_vis).lower():
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)


def apply_torch_load_patch(enable: bool) -> None:
    if not enable:
        return

    import torch
    import torch.serialization

    original_torch_load = torch.load
    original_serialization_load = torch.serialization.load

    def _safe_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    def _safe_serialization_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_serialization_load(*args, **kwargs)

    torch.load = _safe_torch_load
    torch.serialization.load = _safe_serialization_load


def apply_ultralytics_npu_patch(logger) -> None:
    """Patch ultralytics select_device for NPU, without importing torch_npu.

    Uses _NPU_DETECTED env var (set by detect_device) to avoid importing
    torch_npu, which would trigger aclInit() and conflict with ONNX CANN provider.
    """
    try:
        import torch
        import ultralytics.utils.torch_utils as tu
    except Exception:
        return

    original = getattr(tu, "select_device", None)
    if original is None:
        return

    def _select_device(device="", batch=0, newline=False, verbose=True):
        try:
            d = "" if device is None else str(device)
        except Exception:
            d = ""
        dl = d.strip().lower()
        if os.getenv("_NPU_DETECTED") == "1":
            if dl.startswith("npu"):
                if ":" in dl:
                    return torch.device(dl)
                return torch.device("npu:0")
            if dl in {"", "none", "cpu"} and os.getenv("ULTRALYTICS_FORCE_CPU", "").strip().lower() not in {"1", "true", "yes", "y", "on"}:
                return torch.device("npu:0")
        return original(device=device, batch=batch, newline=newline, verbose=verbose)

    tu.select_device = _select_device

    try:
        import ultralytics.engine.predictor as predictor_mod
        if hasattr(predictor_mod, "select_device"):
            predictor_mod.select_device = _select_device
    except Exception:
        pass

    try:
        import ultralytics.engine.model as model_mod
        if hasattr(model_mod, "select_device"):
            model_mod.select_device = _select_device
    except Exception:
        pass

    try:
        logger.info("✅ 已应用 Ultralytics NPU device patch")
    except Exception:
        pass


def register_ultralytics_safe_globals(logger) -> None:
    import torch
    import torch.nn as nn
    import pkgutil
    import inspect
    import importlib

    if not hasattr(torch.serialization, "add_safe_globals"):
        return

    safe_classes = set(
        [
            nn.Module,
            nn.ModuleList,
            nn.Sequential,
            nn.Conv2d,
            nn.BatchNorm2d,
            nn.SiLU,
            nn.LeakyReLU,
            nn.ReLU,
            nn.Upsample,
            nn.MaxPool2d,
            nn.AvgPool2d,
            nn.AdaptiveAvgPool2d,
            nn.Linear,
            nn.Dropout,
            nn.Softmax,
            nn.Sigmoid,
            nn.Tanh,
            nn.Flatten,
            nn.Unflatten,
            nn.Identity,
        ]
    )

    try:
        import ultralytics.nn
    except Exception:
        return

    modules_to_scan = [ultralytics.nn]
    if hasattr(ultralytics.nn, "__path__"):
        for _, modname, _ in pkgutil.walk_packages(ultralytics.nn.__path__, ultralytics.nn.__name__ + "."):
            try:
                mod = importlib.import_module(modname)
                modules_to_scan.append(mod)
            except Exception:
                pass

    for mod in modules_to_scan:
        for _, obj in inspect.getmembers(mod):
            if inspect.isclass(obj):
                safe_classes.add(obj)

    torch.serialization.add_safe_globals(list(safe_classes))
    logger.info(f"🛡️  Auto-registered {len(safe_classes)} safe classes for torch.load")


def register_mmengine_safe_globals(logger) -> None:
    import torch

    if not hasattr(torch.serialization, "add_safe_globals"):
        return

    safe_classes = []
    try:
        from mmengine.logging.history_buffer import HistoryBuffer

        safe_classes.append(HistoryBuffer)
    except Exception:
        pass

    try:
        from mmengine.logging.message_hub import MessageHub

        safe_classes.append(MessageHub)
    except Exception:
        pass

    if not safe_classes:
        return

    torch.serialization.add_safe_globals(list(dict.fromkeys(safe_classes)))
    logger.info(f"🛡️  Added {len(safe_classes)} mmengine safe globals for torch.load")


def register_numpy_safe_globals(logger) -> None:
    import torch

    if not hasattr(torch.serialization, "add_safe_globals"):
        return

    safe_items = []
    try:
        import numpy as np
        from numpy.core.multiarray import _reconstruct, scalar

        safe_items.extend([_reconstruct, scalar, np.ndarray, np.dtype])

        try:
            import numpy.dtypes as np_dtypes
            import inspect

            for name, obj in inspect.getmembers(np_dtypes):
                if name.endswith("DType") and inspect.isclass(obj):
                    safe_items.append(obj)
        except Exception:
            pass
    except Exception:
        return

    torch.serialization.add_safe_globals(list(dict.fromkeys(safe_items)))
    logger.info(f"🛡️  Added {len(safe_items)} numpy safe globals for torch.load")


def register_python_builtin_safe_globals(logger) -> None:
    import torch
    import builtins

    if not hasattr(torch.serialization, "add_safe_globals"):
        return

    safe_items = [builtins.getattr]
    torch.serialization.add_safe_globals(safe_items)
    logger.info(f"🛡️  Added {len(safe_items)} python builtins safe globals for torch.load")


def apply_npu_nms_cpu_fallback(enable: bool, logger) -> None:
    if not enable:
        return

    try:
        import torch
        import torchvision
    except Exception:
        return

    original_nms = torchvision.ops.nms
    original_batched_nms = getattr(torchvision.ops, "batched_nms", None)

    def _npu_safe_nms(boxes, scores, iou_threshold):
        if boxes.device.type == "npu":
            return original_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
        return original_nms(boxes, scores, iou_threshold)

    torchvision.ops.nms = _npu_safe_nms

    try:
        import importlib

        mmcv_nms_module = importlib.import_module("mmcv.ops.nms")

        original_mmcv_nms = mmcv_nms_module.nms
        ext_module = getattr(mmcv_nms_module, "ext_module", None)
        original_mmcv_batched_nms = getattr(mmcv_nms_module, "batched_nms", None)

        if original_mmcv_batched_nms is not None:
            def _mmcv_npu_safe_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
                if getattr(boxes, "device", None) is not None and boxes.device.type == "npu":
                    if original_batched_nms is None:
                        cpu_boxes = boxes.cpu()
                        cpu_scores = scores.cpu()
                        cpu_idxs = idxs.cpu() if getattr(idxs, "device", None) is not None else idxs
                        dets_cpu, keep_cpu = original_mmcv_batched_nms(
                            cpu_boxes,
                            cpu_scores,
                            cpu_idxs,
                            nms_cfg,
                            class_agnostic=class_agnostic,
                        )
                        return dets_cpu.to(boxes.device), keep_cpu.to(boxes.device)

                    cpu_boxes = boxes.cpu()
                    cpu_scores = scores.cpu()
                    cpu_idxs = idxs.cpu() if getattr(idxs, "device", None) is not None else idxs
                    iou_thr = float(nms_cfg.get("iou_threshold", 0.5)) if isinstance(nms_cfg, dict) else float(nms_cfg)
                    keep_cpu = original_batched_nms(cpu_boxes, cpu_scores, cpu_idxs, iou_thr)
                    if isinstance(nms_cfg, dict) and "max_num" in nms_cfg and int(nms_cfg["max_num"]) > 0:
                        keep_cpu = keep_cpu[: int(nms_cfg["max_num"])]
                    dets_cpu = torch.cat([cpu_boxes[keep_cpu], cpu_scores[keep_cpu].unsqueeze(1)], dim=1)
                    return dets_cpu.to(boxes.device), keep_cpu.to(boxes.device)
                return original_mmcv_batched_nms(
                    boxes,
                    scores,
                    idxs,
                    nms_cfg,
                    class_agnostic=class_agnostic,
                )

            mmcv_nms_module.batched_nms = _mmcv_npu_safe_batched_nms

        def _mmcv_npu_safe_nms(
            boxes,
            scores,
            iou_threshold,
            offset=0,
            score_threshold=0,
            max_num=-1,
        ):
            if getattr(boxes, "device", None) is not None and boxes.device.type == "npu":
                cpu_boxes = boxes.cpu()
                cpu_scores = scores.cpu()

                if score_threshold and score_threshold > 0:
                    valid_mask = cpu_scores > score_threshold
                    cpu_boxes = cpu_boxes[valid_mask]
                    cpu_scores = cpu_scores[valid_mask]
                    original_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
                else:
                    original_indices = torch.arange(cpu_scores.shape[0])

                if cpu_boxes.numel() == 0:
                    empty_dets = torch.empty((0, 5), dtype=boxes.dtype, device=boxes.device)
                    empty_keep = torch.empty((0,), dtype=torch.long, device=boxes.device)
                    return empty_dets, empty_keep

                keep_cpu = original_nms(cpu_boxes, cpu_scores, iou_threshold)
                if max_num is not None and max_num > 0:
                    keep_cpu = keep_cpu[:max_num]

                dets_cpu = torch.cat([cpu_boxes[keep_cpu], cpu_scores[keep_cpu].unsqueeze(1)], dim=1)
                keep_cpu = original_indices[keep_cpu]
                return dets_cpu.to(boxes.device), keep_cpu.to(boxes.device)

            return original_mmcv_nms(
                boxes,
                scores,
                iou_threshold,
                offset=offset,
                score_threshold=score_threshold,
                max_num=max_num,
            )

        mmcv_nms_module.nms = _mmcv_npu_safe_nms
        if hasattr(importlib.import_module("mmcv.ops"), "nms"):
            mmcv_ops = importlib.import_module("mmcv.ops")
            mmcv_ops.nms = mmcv_nms_module.nms
            if hasattr(mmcv_ops, "batched_nms") and original_mmcv_batched_nms is not None:
                mmcv_ops.batched_nms = mmcv_nms_module.batched_nms

        if ext_module is not None and hasattr(ext_module, "nms"):
            original_ext_nms = ext_module.nms

            def _ext_npu_safe_nms(*args, **kwargs):
                if len(args) >= 3:
                    boxes = args[0]
                    scores = args[1]
                    iou_threshold = args[2]
                    if getattr(boxes, "device", None) is not None and boxes.device.type == "npu":
                        keep = original_nms(boxes.cpu(), scores.cpu(), float(iou_threshold))
                        return keep.to(boxes.device)
                return original_ext_nms(*args, **kwargs)

            ext_module.nms = _ext_npu_safe_nms
    except Exception:
        pass

    logger.info("✅ 已应用 NPU NMS CPU fallback (torchvision/mmcv)")


def get_best_cuda_device() -> Optional[str]:
    import torch
    if not torch.cuda.is_available():
        return None
    try:
        best = 0
        best_free = -1
        for idx in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(idx)
            if free > best_free:
                best_free = free
                best = idx
        return f"cuda:{best}"
    except Exception:
        return "cuda:0"


def _parse_npu_smi_usage(raw: str):
    import re

    out = []
    for line in raw.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        inner = s.strip("|").strip()
        if not inner:
            continue
        first = inner.split("|", 1)[0].strip()
        if not first or not first[0].isdigit():
            continue
        npu_id_str = first.split()[0]
        if not npu_id_str.isdigit():
            continue
        matches = re.findall(r"(\d+)\s*/\s*(\d+)", s)
        if not matches:
            continue
        used_str, total_str = matches[-1]
        try:
            npu_id = int(npu_id_str)
            used = int(used_str)
            total = int(total_str)
            if total > 0:
                out.append((npu_id, used, total))
        except Exception:
            continue
    return out


def get_best_npu_device(
    logger,
    min_free_mb: int = 4096,
    prefer_lowest_usage: bool = True,
) -> Optional[int]:
    import subprocess

    candidates = []
    for cmd in (["npu-smi", "info"], ["/usr/local/bin/npu-smi", "info"]):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            raw = (p.stdout or "") + "\n" + (p.stderr or "")
            candidates = _parse_npu_smi_usage(raw)
            if candidates:
                break
        except Exception:
            continue

    if not candidates:
        return None

    viable = []
    for npu_id, used, total in candidates:
        free = total - used
        if free >= min_free_mb:
            viable.append((npu_id, free, used, total))
    if not viable:
        return None

    if prefer_lowest_usage:
        viable.sort(key=lambda x: (x[2], -x[1], x[0]))
    else:
        viable.sort(key=lambda x: (-x[1], x[2], x[0]))

    best_id, best_free, best_used, best_total = viable[0]
    logger.info(
        "Selected NPU device=%s free_mb=%s used_mb=%s total_mb=%s min_free_mb=%s",
        best_id,
        best_free,
        best_used,
        best_total,
        min_free_mb,
    )
    return best_id


def detect_device(device_preference, logger) -> str:
    warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

    for pref in device_preference:
        p = pref.strip().lower()
        if p.startswith("npu"):
            try:
                requested_npu_id = None
                if ":" in p:
                    try:
                        requested_npu_id = int(p.split(":", 1)[1])
                    except Exception:
                        requested_npu_id = None

                env_requested = os.getenv("NPU_DEVICE_ID") or os.getenv("NPU_DEVICE")
                if env_requested is not None and str(env_requested).strip():
                    try:
                        requested_npu_id = int(str(env_requested).strip())
                    except Exception:
                        requested_npu_id = requested_npu_id

                npu_mode = (os.getenv("NPU_DEVICE_MODE") or "map").strip().lower()
                auto_select = _env_bool("NPU_AUTO_SELECT", True)
                force_select = _env_bool("NPU_AUTO_SELECT_FORCE", False)
                if requested_npu_id is not None:
                    if npu_mode == "direct":
                        os.environ["NPU_THREAD_DEVICE_INDEX"] = str(requested_npu_id)
                        logger.info("Selected NPU device=%s (manual, direct)", requested_npu_id)
                    else:
                        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(requested_npu_id)
                        os.environ["NPU_THREAD_DEVICE_INDEX"] = "0"
                        logger.info(
                            "Selected NPU device=%s (manual, map) ASCEND_RT_VISIBLE_DEVICES=%s",
                            requested_npu_id,
                            os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                        )
                elif auto_select and (os.getenv("ASCEND_RT_VISIBLE_DEVICES") is None or force_select):
                    best = get_best_npu_device(
                        logger,
                        min_free_mb=_env_int("NPU_AUTO_SELECT_MIN_FREE_MB", 4096),
                        prefer_lowest_usage=_env_bool("NPU_AUTO_SELECT_PREFER_LOWEST_USAGE", True),
                    )
                    if best is not None:
                        if npu_mode == "direct":
                            os.environ["NPU_THREAD_DEVICE_INDEX"] = str(best)
                        else:
                            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(best)
                            os.environ["NPU_THREAD_DEVICE_INDEX"] = "0"

                # 不提前 import torch_npu！
                # torch_npu 的 import 会调用 aclInit()，
                # 之后 ONNX CANN provider 再调 aclInit() 会报 ACL_ERROR_REPEAT_INITIALIZE
                # NPU 可用性通过 npu-smi 确认，aclInit 交给模型加载阶段触发
                # 如果同时有 ONNX 和 PT 模型，ONNX 先加载（CANN provider 调 aclInit），
                # PT 后加载（torch_npu 检测到已初始化会跳过）
                if os.getenv("ASCEND_RT_VISIBLE_DEVICES") or os.getenv("NPU_THREAD_DEVICE_INDEX"):
                    os.environ["_NPU_DETECTED"] = "1"
                    if npu_mode == "direct" and os.getenv("NPU_THREAD_DEVICE_INDEX"):
                        idx = os.getenv("NPU_THREAD_DEVICE_INDEX")
                        logger.info("Using logical device npu:%s (direct)", idx)
                        return f"npu:{idx}"
                    logger.info(
                        "Using logical device npu:0 (ASCEND_RT_VISIBLE_DEVICES=%s)",
                        os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                    )
                    return "npu:0"
            except Exception:
                pass
        if p.startswith("cuda"):
            cuda_dev = get_best_cuda_device()
            if cuda_dev:
                return cuda_dev
        if p == "cpu":
            return "cpu"

    # 最终回退：检查 CUDA
    try:
        import torch
        if torch.cuda.is_available():
            return get_best_cuda_device() or "cuda:0"
    except Exception:
        pass
    return "cpu"


def get_npu_memory_ratio(device: str = "npu:0") -> float:
    """Get real NPU memory usage ratio (0.0-1.0) for the specified device.

    Resolves the physical NPU index from ASCEND_RT_VISIBLE_DEVICES (map mode)
    or NPU_THREAD_DEVICE_INDEX (direct mode), then queries npu-smi for actual
    memory usage. Returns 0.0 if unable to determine.
    """
    import subprocess

    asc_visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if asc_visible and asc_visible.strip().isdigit():
        dev_idx = int(asc_visible.strip())
    else:
        thread_idx = os.getenv("NPU_THREAD_DEVICE_INDEX")
        if thread_idx and thread_idx.strip().isdigit():
            dev_idx = int(thread_idx.strip())
        elif ":" in device:
            try:
                dev_idx = int(device.split(":", 1)[1])
            except Exception:
                dev_idx = 0
        else:
            dev_idx = 0

    for cmd in (["npu-smi", "info"], ["/usr/local/bin/npu-smi", "info"]):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            raw = (p.stdout or "") + "\n" + (p.stderr or "")
            candidates = _parse_npu_smi_usage(raw)
            for npu_id, used, total in candidates:
                if npu_id == dev_idx and total > 0:
                    return used / total
        except Exception:
            continue
    return 0.0
