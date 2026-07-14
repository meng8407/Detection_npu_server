from typing import Dict, List

import numpy as np

from model_config import load_models_config
from env_utils import env_int as _env_int


class ModelManager:
    def __init__(self, settings, logger):
        self.settings = settings
        self.logger = logger
        self.models: List[Dict] = []
        self.models_by_province: Dict[str, List[Dict]] = {}
        self.failed_models: List[str] = []

    def load(self, device: str) -> None:
        from model_config import load_models_config

        self.models = []
        self.models_by_province = {}
        self.failed_models = []

        specs = load_models_config(
            self.settings.models_config,
            model_root=self.settings.model_root,
            default_conf=self.settings.default_conf,
            default_iou=self.settings.default_iou,
            model_ids=self.settings.model_ids,
            max_models=self.settings.max_models,
        )

        self.logger.info(f"从配置加载模型: {self.settings.models_config}，共 {len(specs)} 个")

        # 关键：mmdet(ONNX) 模型必须在 yolo(pt) 模型之前加载
        # 原因：ONNX CANN provider 和 torch_npu 都会调用 aclInit()，而 aclInit() 只能调一次
        # 先让 CANN provider 调 aclInit()，之后 torch_npu import 时检测到已初始化会跳过
        # 如果反过来：torch_npu 先调 aclInit()，CANN provider 再调会报 ACL_ERROR_REPEAT_INITIALIZE
        specs_sorted = sorted(
            specs,
            key=lambda s: 0
            if str(s.backend or "").strip().lower().startswith(("mmdet", "yolo_onnx"))
            else 1,
        )

        for spec in specs_sorted:
            backend = str(spec.backend or "").strip().lower()
            is_yolov5 = backend.startswith("yolov5")
            is_mmdet = backend.startswith("mmdet")
            is_yolo_onnx = backend.startswith("yolo_onnx")
            is_ultralytics_yolo = backend.startswith("yolo") and (not is_yolov5) and (not is_yolo_onnx)
            if not (is_yolov5 or is_ultralytics_yolo or is_mmdet or is_yolo_onnx):
                self.failed_models.append(spec.model_id)
                self.logger.error(f"不支持的 backend: {spec.backend} (model_id={spec.model_id})")
                continue

            if not spec.weights_path.exists():
                self.failed_models.append(spec.model_id)
                self.logger.error(f"模型权重文件不存在: {spec.weights_path} (model_id={spec.model_id})")
                continue

            try:
                self.logger.info(f"Loading: {spec.model_id} ({spec.weights_path}) backend={spec.backend}")
                extra = {}
                if is_mmdet:
                    # 加载 MMDet ONNX 模型
                    import onnxruntime as ort

                    # 解析实际 NPU 设备 ID
                    npu_device_id = 0
                    if device.startswith("npu:") and device[4:].isdigit():
                        npu_device_id = int(device[4:])

                    # 配置 ONNX Runtime providers
                    providers = []
                    cann_options = {
                        "device_id": npu_device_id,
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "npu_mem_limit": _env_int("CANN_NPU_MEM_LIMIT_GB", 30) * 1024 * 1024 * 1024,
                        "op_select_impl_mode": "high_performance"
                    }

                    if "CANNExecutionProvider" in ort.get_available_providers():
                        if device.startswith("npu"):
                            providers.append(("CANNExecutionProvider", cann_options))
                    providers.append("CPUExecutionProvider")

                    # 创建会话
                    try:
                        sess = ort.InferenceSession(str(spec.weights_path), providers=providers)
                    except Exception as e:
                        self.logger.warning(f"Failed to load with CANN. Falling back to CPU. Error: {e}")
                        sess = ort.InferenceSession(str(spec.weights_path), providers=["CPUExecutionProvider"])

                    active_providers = sess.get_providers()
                    self.logger.info(f"Activated Providers: {active_providers}")

                    # 获取输入信息
                    inputs = sess.get_inputs()
                    if not inputs:
                        raise RuntimeError("no inputs in onnx model")

                    inp = None
                    for x in inputs:
                        shp = x.shape
                        if isinstance(shp, (list, tuple)) and len(shp) == 4:
                            inp = x
                            break
                    if inp is None:
                        inp = inputs[0]

                    input_name = inp.name
                    input_shape = inp.shape

                    # 解析 input_shape
                    # ONNX 模型的输入尺寸以模型自身定义为准，不使用 YAML 配置覆盖
                    # 只有当模型输入维度是动态的（非整数）时，才用 spec.input_size 兜底
                    parsed = []
                    for dim in input_shape:
                        if isinstance(dim, (int, np.integer)):
                            parsed.append(int(dim))
                        else:
                            parsed.append(None)
                    n = parsed[0] if len(parsed) > 0 else 1
                    c = parsed[1] if len(parsed) > 1 else 3
                    h = parsed[2] if len(parsed) > 2 else None
                    w = parsed[3] if len(parsed) > 3 else None

                    if n is None or n != 1:
                        n = 1
                    if c is None:
                        c = 3
                    if h is None or w is None:
                        if spec.input_size:
                            h, w = spec.input_size
                        else:
                            h, w = 640, 640
                    input_shape = (n, c, h, w)

                    # 从 labels 提取所有原始标签作为 mmdet_classes
                    mmdet_classes = list(spec.labels) if spec.labels else []

                    model = sess
                    backend_mode = "mmdet"
                    extra = {
                        "input_name": input_name,
                        "input_shape": input_shape,
                        "mmdet_classes": mmdet_classes,
                    }
                elif is_yolo_onnx:
                    import onnxruntime as ort

                    npu_device_id = 0
                    if device.startswith("npu:") and device[4:].isdigit():
                        npu_device_id = int(device[4:])

                    providers = []
                    cann_options = {
                        "device_id": npu_device_id,
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "npu_mem_limit": _env_int("CANN_NPU_MEM_LIMIT_GB", 30) * 1024 * 1024 * 1024,
                        "op_select_impl_mode": "high_performance",
                    }

                    if "CANNExecutionProvider" in ort.get_available_providers():
                        if device.startswith("npu"):
                            providers.append(("CANNExecutionProvider", cann_options))
                    providers.append("CPUExecutionProvider")

                    try:
                        sess = ort.InferenceSession(str(spec.weights_path), providers=providers)
                    except Exception as e:
                        self.logger.warning(f"Failed to load with CANN. Falling back to CPU. Error: {e}")
                        sess = ort.InferenceSession(str(spec.weights_path), providers=["CPUExecutionProvider"])

                    active_providers = sess.get_providers()
                    self.logger.info(f"Activated Providers: {active_providers}")

                    inputs = sess.get_inputs()
                    if not inputs:
                        raise RuntimeError("no inputs in onnx model")

                    inp = None
                    for x in inputs:
                        shp = x.shape
                        if isinstance(shp, (list, tuple)) and len(shp) == 4:
                            inp = x
                            break
                    if inp is None:
                        inp = inputs[0]

                    input_name = inp.name
                    input_shape = inp.shape

                    parsed = []
                    for dim in input_shape:
                        if isinstance(dim, (int, np.integer)):
                            parsed.append(int(dim))
                        else:
                            parsed.append(None)
                    n = parsed[0] if len(parsed) > 0 else 1
                    c = parsed[1] if len(parsed) > 1 else 3
                    h = parsed[2] if len(parsed) > 2 else None
                    w = parsed[3] if len(parsed) > 3 else None

                    if n is None or n != 1:
                        n = 1
                    if c is None:
                        c = 3

                    input_shape = (n, c, h, w)
                    yolo_classes = list(spec.labels) if spec.labels else []

                    model = sess
                    backend_mode = "yolo_onnx"
                    extra = {
                        "input_name": input_name,
                        "input_shape": input_shape,
                        "yolo_classes": yolo_classes,
                        "input_size_fallback": spec.input_size,
                    }
                elif is_yolov5:
                    from yolov5_compat import ensure_yolov5_repo, load_yolov5_from_repo
                    repo = ensure_yolov5_repo(str(spec.weights_path))
                    model = load_yolov5_from_repo(repo, str(spec.weights_path), device=device)
                    try:
                        model.conf = float(spec.conf)
                    except Exception:
                        pass
                    try:
                        model.iou = float(spec.iou)
                    except Exception:
                        pass
                    backend_mode = "yolov5"
                    extra = {}
                else:
                    from ultralytics import YOLO
                    model = YOLO(str(spec.weights_path))
                    backend_mode = "ultralytics"
                    extra = {}

                if self.settings.enable_warmup:
                    try:
                        # 默认预热尺寸
                        warm_h, warm_w = (640, 640)
                        
                        if backend_mode == "yolo_onnx":
                            # yolo_onnx: 使用模型实际的输入尺寸
                            shp = extra.get("input_shape")
                            if isinstance(shp, (list, tuple)) and len(shp) == 4 and isinstance(shp[2], int) and isinstance(shp[3], int):
                                warm_h, warm_w = int(shp[2]), int(shp[3])
                            elif spec.input_size:
                                warm_h, warm_w = spec.input_size
                        elif backend_mode == "mmdet":
                            # mmdet: 使用模型实际的输入尺寸
                            shp = extra.get("input_shape")
                            if isinstance(shp, (list, tuple)) and len(shp) == 4 and isinstance(shp[2], int) and isinstance(shp[3], int):
                                warm_h, warm_w = int(shp[2]), int(shp[3])
                            elif spec.input_size:
                                warm_h, warm_w = spec.input_size
                        elif backend_mode == "yolov5":
                            # yolov5: 使用配置文件中的 input_size
                            if spec.input_size:
                                warm_h, warm_w = spec.input_size
                        else:
                            # ultralytics: 如果是 ONNX 格式，使用默认尺寸 640x640
                            # PT 格式可以使用配置文件中的 input_size
                            is_onnx_format = False
                            try:
                                # 尝试检测模型格式
                                if hasattr(model, "predictor"):
                                    predictor = model.predictor
                                    if hasattr(predictor, "model"):
                                        backend = getattr(predictor.model, "backend", None)
                                        if backend == "onnx":
                                            is_onnx_format = True
                                            # 尝试获取 ONNX 模型的实际输入尺寸
                                            if hasattr(predictor.model, "session"):
                                                inputs = predictor.model.session.get_inputs()
                                                if inputs and len(inputs) > 0:
                                                    inp_shape = inputs[0].shape
                                                    if len(inp_shape) >= 4:
                                                        h = inp_shape[2]
                                                        w = inp_shape[3]
                                                        if isinstance(h, int) and isinstance(w, int):
                                                            warm_h, warm_w = h, w
                                                            self.logger.info(f"Warmup {spec.model_id}: using ONNX model input size {warm_h}x{warm_w}")
                            except Exception as e:
                                self.logger.warning(f"Warmup {spec.model_id}: failed to detect model format, using default 640x640")
                                is_onnx_format = False
                            
                            if not is_onnx_format and spec.input_size:
                                # PT 模型可以使用配置文件中的 input_size
                                warm_h, warm_w = spec.input_size

                        dummy_img = np.zeros((int(warm_h), int(warm_w), 3), dtype=np.uint8)

                        if backend_mode == "yolov5":
                            size = int(max(spec.input_size or (640, 640)))
                            model([dummy_img], size=size)
                        elif backend_mode == "mmdet":
                            # MMDet ONNX 预热
                            from inference import _preprocess_mmdet_onnx
                            x, _ = _preprocess_mmdet_onnx(
                                dummy_img,
                                input_shape=extra["input_shape"],
                                bgr_to_rgb=True,
                                mean=(123.675, 116.28, 103.53),
                                std=(58.395, 57.12, 57.375),
                                keep_ratio=True,
                            )
                            _ = model.run(None, {extra["input_name"]: x})
                        elif backend_mode == "yolo_onnx":
                            from inference import _preprocess_yolo_onnx
                            x, _ = _preprocess_yolo_onnx(
                                dummy_img,
                                input_shape=extra["input_shape"],
                                input_size_fallback=extra.get("input_size_fallback"),
                                keep_ratio=True,
                            )
                            _ = model.run(None, {extra["input_name"]: x})
                        else:
                            # ultralytics 模型预热
                            # 注意：如果模型是 ONNX 格式，输入尺寸是固定的，不能通过 imgsz 改变
                            # 只有 PT 格式的模型才支持动态 imgsz
                            # 因此预热时不使用 imgsz 参数，让模型自己决定输入尺寸
                            kwargs = {
                                "verbose": False,
                                "iou": spec.iou,
                                "conf": spec.conf,
                            }
                            # 检查模型是否是 ONNX 格式
                            model_type = getattr(model, "task", None)
                            is_onnx_backend = hasattr(model, "predictor") and hasattr(model.predictor, "model")
                            if is_onnx_backend:
                                try:
                                    backend = getattr(model.predictor.model, "backend", None)
                                    if backend == "onnx":
                                        # ONNX 模型不使用 imgsz 参数，使用模型固定的输入尺寸
                                        self.logger.info(f"Warmup ONNX model {spec.model_id} without imgsz override")
                                    else:
                                        # PT 模型可以使用 imgsz 参数
                                        if spec.input_size:
                                            kwargs["imgsz"] = list(spec.input_size)
                                except Exception:
                                    # 无法判断模型类型，安全地使用默认尺寸
                                    self.logger.warning(f"Warmup {spec.model_id}: using default 640x640 (model type unknown)")
                            else:
                                # PT 模型可以使用 imgsz 参数
                                if spec.input_size:
                                    kwargs["imgsz"] = list(spec.input_size)
                            model(dummy_img, **kwargs)
                    except Exception as e:
                        self.logger.warning(f"Warmup failed for {spec.model_id}: {e}")

                self.models.append(
                    {
                        "model": model,
                        "name": spec.model_id,
                        "source": spec.source,
                        "path": str(spec.weights_path),
                        "input_size": spec.input_size,
                        "conf_thres": spec.conf,
                        "iou_thres": spec.iou,
                        "labels": spec.labels,
                        "class_map": spec.class_map,
                        "backend_mode": backend_mode,
                        **extra,
                    }
                )
                province = str(spec.source or "").strip() or "default"
                self.models_by_province.setdefault(province, []).append(self.models[-1])
                self.logger.info(
                    "MODEL_READY model=%s backend=%s input_size=%s conf=%.3f iou=%.3f labels=%s class_map_keys=%s",
                    spec.model_id,
                    backend_mode,
                    spec.input_size,
                    spec.conf,
                    spec.iou,
                    spec.labels,
                    sorted(spec.class_map.keys()) if spec.class_map else None,
                )
            except Exception as e:
                self.failed_models.append(spec.model_id)
                self.logger.exception(f"模型 {spec.model_id} 加载失败")

        self.logger.info(
            "PROVINCE_MODELS provinces=%s",
            {k: len(v) for k, v in self.models_by_province.items()},
        )
