import os
import sys
from pathlib import Path
from typing import Optional

import torch

from env_utils import env_bool as _env_bool


def ensure_yolov5_repo(weights_path: str) -> str:
    os.environ.setdefault("YOLOV5_ALLOW_DETECT_ALIAS", "1")
    repo = os.environ.get("YOLOV5_REPO")
    if repo and os.path.exists(repo):
        return repo

    offline_candidates = (
        "/workspace/yolov5-master",
        "/workspace/yolov5",
        "/data/yolov5-master",
        "/data/yolov5",
        "/opt/yolov5-master",
        "/opt/yolov5",
    )
    for p in offline_candidates:
        if os.path.isdir(p):
            return p

    hub_dir = torch.hub.get_dir()
    candidates = [
        os.path.join(hub_dir, "ultralytics_yolov5_master"),
        os.path.join(hub_dir, "ultralytics_yolov5_main"),
        os.path.join(hub_dir, "yolov5_master"),
        os.path.join(hub_dir, "yolov5_main"),
    ]
    for p in candidates:
        if os.path.isdir(p):
            return p

    if _env_bool("YOLOV5_ALLOW_HUB_DOWNLOAD", False):
        force_reload = _env_bool("YOLOV5_FORCE_RELOAD", False)
        try:
            torch.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=weights_path,
                trust_repo=True,
                force_reload=force_reload,
            )
        except Exception:
            pass

    for p in candidates:
        if os.path.isdir(p):
            return p

    raise RuntimeError("yolov5 repo not available. Set YOLOV5_REPO or set YOLOV5_ALLOW_HUB_DOWNLOAD=1.")


def load_yolov5_from_repo(repo: str, weights_path: str, device: str):
    for k in list(sys.modules.keys()):
        if k == "models" or k.startswith("models."):
            sys.modules.pop(k, None)

    if repo not in sys.path:
        sys.path.insert(0, repo)

    try:
        import utils.torch_utils as y5_tu
        orig_sd = getattr(y5_tu, "select_device", None)
        if orig_sd is not None:
            def _patched_select_device(*args, **kwargs):
                dev = kwargs.get("device", args[0] if args else "")
                d = str(dev).strip().lower()
                if d.startswith("npu"):
                    idx = 0
                    if ":" in d:
                        try:
                            idx = int(d.split(":", 1)[1])
                        except Exception:
                            idx = 0
                    try:
                        import torch_npu  # noqa: F401
                    except Exception:
                        return orig_sd(*args, **kwargs)
                    if hasattr(torch, "npu") and torch.npu.is_available():
                        try:
                            torch.npu.set_device(idx)
                        except Exception:
                            pass
                        return torch.device(f"npu:{idx}")
                return orig_sd(*args, **kwargs)

            y5_tu.select_device = _patched_select_device
    except Exception:
        pass

    try:
        from models.common import Conv
    except Exception as e:
        raise RuntimeError(f"invalid yolov5 repo (models/common.py not importable): {repo}, err={e}")

    if not hasattr(Conv, "fuseforward") and hasattr(Conv, "forward_fuse"):
        setattr(Conv, "fuseforward", Conv.forward_fuse)
    if not hasattr(Conv, "forward_fuse") and hasattr(Conv, "fuseforward"):
        setattr(Conv, "forward_fuse", Conv.fuseforward)

    allow_alias = _env_bool("YOLOV5_ALLOW_DETECT_ALIAS", False)
    if allow_alias:
        try:
            import models.yolo as myolo

            if hasattr(myolo, "Detect"):
                for n in ("DetectYolov5", "DetectYolov5_60", "DetectYolov5_61", "DetectYolov5_62"):
                    if not hasattr(myolo, n):
                        setattr(myolo, n, myolo.Detect)
        except Exception:
            pass

    try:
        from models.experimental import attempt_load
    except Exception as e:
        raise RuntimeError(f"invalid yolov5 repo (models/experimental.py not importable): {repo}, err={e}")

    try:
        model = attempt_load(weights_path, device=device or "cpu")
    except AttributeError as e:
        msg = str(e)
        if "Can't get attribute 'DetectYolov5_" in msg and not allow_alias:
            raise RuntimeError(
                "missing DetectYolov5_* class in yolov5 repo. Set YOLOV5_REPO to the training repo, or set YOLOV5_ALLOW_DETECT_ALIAS=1."
            )
        raise

    try:
        from models.common import AutoShape

        model = AutoShape(model)
    except Exception:
        if hasattr(model, "autoshape"):
            try:
                model = model.autoshape()
            except Exception:
                pass
    return model
