import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Set

from env_utils import env_bool as _env_bool, env_int as _env_int


def _env_float(key: str, default: float) -> float:
    v = os.getenv(key)
    if v is None or not str(v).strip():
        return default
    return float(v)


def _env_str(key: str, default: str) -> str:
    v = os.getenv(key)
    if v is None:
        return default
    return v


def _env_csv_set(key: str) -> Optional[Set[str]]:
    v = os.getenv(key)
    if v is None:
        return None
    v = v.strip()
    if not v:
        return None
    return {x.strip() for x in v.split(",") if x.strip()}


def load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    load_dotenv()


@dataclass(frozen=True)
class Settings:
    log_level: str
    log_file_path: str

    models_config: Path
    model_root: Optional[Path]
    device_preference: Tuple[str, ...]

    default_conf: float
    default_iou: float

    batch_size: int
    max_inflight_batches: int
    predict_timeout_s: int

    cpu_gpu_max_workers: int
    npu_max_workers: int

    enable_warmup: bool
    enable_npu_nms_cpu_fallback: bool
    allow_unsafe_torch_load: bool

    max_models: int
    model_ids: Optional[Set[str]]

    max_request_images: int


def get_settings() -> Settings:
    load_dotenv_if_available()

    base_dir = Path(__file__).resolve().parent
    models_config = Path(_env_str("MODELS_CONFIG", str(base_dir / "modelfile"))).expanduser()
    model_root_raw = os.getenv("MODEL_ROOT")
    model_root = Path(model_root_raw).expanduser() if model_root_raw else None

    device_pref = _env_str("DEVICE_PREFERENCE", "npu,cuda,cpu")
    device_preference = tuple(x.strip() for x in device_pref.split(",") if x.strip())

    return Settings(
        log_level=_env_str("LOG_LEVEL", "INFO"),
        log_file_path=_env_str("LOG_FILE_PATH", "./service.log"),
        models_config=models_config,
        model_root=model_root,
        device_preference=device_preference,
        default_conf=_env_float("CONF_THRES", 0.45),
        default_iou=_env_float("IOU_THRES", 0.45),
        batch_size=_env_int("BATCH_SIZE", 1),
        max_inflight_batches=_env_int("MAX_INFLIGHT_BATCHES", 1),
        predict_timeout_s=_env_int("PREDICT_TIMEOUT_S", 300),
        cpu_gpu_max_workers=_env_int("CPU_GPU_MAX_WORKERS", 2),
        npu_max_workers=_env_int("NPU_MAX_WORKERS", 1),
        enable_warmup=_env_bool("ENABLE_WARMUP", False),
        enable_npu_nms_cpu_fallback=_env_bool("ENABLE_NPU_NMS_CPU_FALLBACK", True),
        allow_unsafe_torch_load=_env_bool("ALLOW_UNSAFE_TORCH_LOAD", True),
        max_models=_env_int("MAX_MODELS", 0),
        model_ids=_env_csv_set("MODEL_IDS"),
        max_request_images=_env_int("MAX_REQUEST_IMAGES", 50),
    )
