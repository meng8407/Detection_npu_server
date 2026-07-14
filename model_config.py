from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml


@dataclass
class ModelSpec:
    model_id: str
    backend: str
    source: str
    weights_path: Path
    input_size: Optional[Tuple[int, int]]
    conf: float
    iou: float
    labels: Optional[List[str]]
    class_map: Dict[str, str]


def _as_list(v: Any) -> Optional[List[str]]:
    if v is None:
        return None
    if isinstance(v, (list, tuple, set)):
        lst = [str(x) for x in v if str(x)]
        return lst or None
    return None


def _resolve_path(raw: str, yaml_dir: Path, model_root: Optional[Path]) -> Path:
    p = Path(raw)
    if p.is_absolute():
        if p.exists():
            return p
        if model_root is not None:
            parts = [x.lower() for x in p.parts]
            for marker in ("modelfile", "model_file", "model_files"):
                if marker in parts:
                    idx = parts.index(marker)
                    rel = Path(*p.parts[idx + 1 :])
                    candidate = (model_root / rel)
                    if candidate.exists():
                        return candidate
            candidate = model_root / p.name
            if candidate.exists():
                return candidate
        return p

    candidate = (yaml_dir / p)
    if candidate.exists():
        return candidate
    if model_root is not None:
        candidate2 = model_root / p
        if candidate2.exists():
            return candidate2
    return candidate


def _load_one_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_model_entry(
    m: Dict[str, Any],
    yaml_dir: Path,
    model_root: Optional[Path],
    default_conf: float,
    default_iou: float,
    model_ids: Optional[Set[str]],
) -> Optional[ModelSpec]:
    model_id = str(m.get("model_id") or "").strip()
    if not model_id:
        return None
    if model_ids is not None and model_id not in model_ids:
        return None

    backend = str(m.get("backend") or "").strip()
    source = str(m.get("source") or "").strip()
    weights_raw = m.get("weights_path")
    if not weights_raw:
        return None

    weights_path = _resolve_path(str(weights_raw), yaml_dir=yaml_dir, model_root=model_root)
    input_size = m.get("input_size")
    imgsz = None
    if isinstance(input_size, (list, tuple)) and len(input_size) == 2:
        imgsz = (int(input_size[0]), int(input_size[1]))

    thresholds = m.get("default_thresholds") or {}
    conf = float(thresholds.get("score", default_conf))
    iou = float(thresholds.get("iou", default_iou))

    labels = _as_list(m.get("labels"))
    class_map = m.get("class_map") or {}
    class_map = {str(k): str(v) for k, v in class_map.items()}

    return ModelSpec(
        model_id=model_id,
        backend=backend,
        source=source,
        weights_path=weights_path,
        input_size=imgsz,
        conf=conf,
        iou=iou,
        labels=labels,
        class_map=class_map,
    )


def load_models_config(
    models_config: Path,
    *,
    model_root: Optional[Path],
    default_conf: float,
    default_iou: float,
    model_ids: Optional[Set[str]],
    max_models: int,
) -> List[ModelSpec]:
    paths: List[Path] = []
    if models_config.is_dir():
        paths = sorted(models_config.rglob("*.yaml"))
    else:
        paths = [models_config]

    specs: List[ModelSpec] = []
    loaded = 0
    for cfg_path in paths:
        cfg = _load_one_yaml(cfg_path)
        models = cfg.get("models") or []
        yaml_dir = cfg_path.parent

        for m in models:
            if max_models > 0 and loaded >= max_models:
                return specs
            spec = _parse_model_entry(m, yaml_dir, model_root, default_conf, default_iou, model_ids)
            if spec:
                specs.append(spec)
                loaded += 1

    return specs


def load_models_by_province(
    models_config: Path,
    *,
    model_root: Optional[Path],
    default_conf: float,
    default_iou: float,
    model_ids: Optional[Set[str]],
    max_models: int,
) -> Dict[str, List[ModelSpec]]:
    """Scan directory for all *.yaml files, group models by 'source' field.

    Returns {province_name: [ModelSpec, ...]}.
    If models_config is a single file, returns {"default": [ModelSpec, ...]}.
    """
    if not models_config.is_dir():
        specs = load_models_config(
            models_config,
            model_root=model_root,
            default_conf=default_conf,
            default_iou=default_iou,
            model_ids=model_ids,
            max_models=max_models,
        )
        return {"default": specs} if specs else {}

    paths = sorted(models_config.rglob("*.yaml"))

    result: Dict[str, List[ModelSpec]] = {}
    loaded = 0
    for cfg_path in paths:
        cfg = _load_one_yaml(cfg_path)
        models = cfg.get("models") or []
        yaml_dir = cfg_path.parent

        for m in models:
            if max_models > 0 and loaded >= max_models:
                return result
            spec = _parse_model_entry(m, yaml_dir, model_root, default_conf, default_iou, model_ids)
            if spec:
                province = spec.source if spec.source else "default"
                if province not in result:
                    result[province] = []
                result[province].append(spec)
                loaded += 1

    return result
