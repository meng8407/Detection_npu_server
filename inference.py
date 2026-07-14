import base64
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from schemas import BoxInfo, ImageItem, ImageResult


@dataclass(frozen=True)
class ResizeMeta:
    input_hw: Tuple[int, int]
    ratio: float
    pad_xy: Tuple[int, int]

logger = logging.getLogger("om_server")


def _release_npu_cache() -> None:
    """推理结束后释放 NPU 显存缓存池中的空闲显存。

    torch_npu 的显存缓存分配器不会主动归还空闲显存，
    需要手动调用 empty_cache() 触发释放。
    对 ONNX(CANN) 推理无影响，仅作用于 torch_npu 侧。
    """
    try:
        import torch
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.empty_cache()
    except Exception:
        pass


def _preview_detections(items: List[Dict[str, Any]], limit: int = 5) -> str:
    if not items:
        return "[]"
    parts = []
    for item in items[:limit]:
        label = item.get("label", "?")
        score = float(item.get("score", 0.0))
        box = item.get("box", [])
        parts.append(f"{label}@{score:.4f}:{box}")
    if len(items) > limit:
        parts.append(f"... total={len(items)}")
    return "[" + "; ".join(parts) + "]"


def _log_infer_stage(
    stage: str,
    model_name: str,
    backend_mode: str,
    image_index: int,
    items: List[Dict[str, Any]],
) -> None:
    logger.info(
        "%s backend=%s model=%s image_idx=%s count=%s details=%s",
        stage,
        backend_mode,
        model_name,
        image_index,
        len(items),
        _preview_detections(items),
    )


def decode_base64_image(base64_str: str) -> Optional[np.ndarray]:
    try:
        if "," in base64_str[:100]:
            base64_str = base64_str.split(",", 1)[1]
        img_data = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return img
    except Exception:
        return None


def _letterbox(im_bgr: np.ndarray, dst_hw: Tuple[int, int], pad_value: int = 114) -> Tuple[np.ndarray, ResizeMeta]:
    oh, ow = im_bgr.shape[:2]
    dh, dw = int(dst_hw[0]), int(dst_hw[1])
    r = min(dw / ow, dh / oh)
    nh, nw = int(round(oh * r)), int(round(ow * r))
    resized = cv2.resize(im_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = int(round((dh - nh) / 2 - 0.1))
    bottom = int(round((dh - nh) / 2 + 0.1))
    left = int(round((dw - nw) / 2 - 0.1))
    right = int(round((dw - nw) / 2 + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value))
    return out, ResizeMeta(input_hw=(dh, dw), ratio=r, pad_xy=(left, top))


def _normalize(im: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    x = im.astype(np.float32)
    m = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    return (x - m) / s


def _preprocess_mmdet_onnx(
    image_bgr: np.ndarray,
    input_shape: Tuple[int, int, int, int],
    bgr_to_rgb: bool = True,
    mean: Tuple[float, float, float] = (123.675, 116.28, 103.53),
    std: Tuple[float, float, float] = (58.395, 57.12, 57.375),
    keep_ratio: bool = True,
) -> Tuple[np.ndarray, ResizeMeta]:
    _, c, h, w = input_shape
    if c != 3:
        raise ValueError(f"Only support 3-channel input, got C={c}")
    if keep_ratio:
        resized, meta = _letterbox(image_bgr, (h, w))
    else:
        resized = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        meta = ResizeMeta(input_hw=(h, w), ratio=w / image_bgr.shape[1], pad_xy=(0, 0))

    if bgr_to_rgb:
        resized = resized[:, :, ::-1]

    norm = _normalize(resized, mean=mean, std=std)
    chw = np.transpose(norm, (2, 0, 1))
    nchw = np.expand_dims(chw, 0)
    return np.ascontiguousarray(nchw), meta


def _round_up(x: int, d: int) -> int:
    if d <= 0:
        return x
    return int(((x + d - 1) // d) * d)


def _select_yolo_onnx_input_hw(
    input_shape: Tuple[int, int, Optional[int], Optional[int]],
    orig_hw: Tuple[int, int],
    input_size_fallback: Optional[Tuple[int, int]],
) -> Tuple[int, int]:
    _, _, h, w = input_shape
    if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
        return int(h), int(w)
    oh, ow = orig_hw
    if oh > 0 and ow > 0:
        return _round_up(int(oh), 32), _round_up(int(ow), 32)
    if input_size_fallback:
        return int(input_size_fallback[0]), int(input_size_fallback[1])
    return 640, 640


def _preprocess_yolo_onnx(
    image_bgr: np.ndarray,
    input_shape: Tuple[int, int, Optional[int], Optional[int]],
    input_size_fallback: Optional[Tuple[int, int]],
    keep_ratio: bool = True,
) -> Tuple[np.ndarray, ResizeMeta]:
    # 确保输入是单张图片 (H, W, C)
    if image_bgr.ndim != 3:
        raise ValueError(f"Expected single image with shape (H, W, C), got shape {image_bgr.shape}")
    
    dst_hw = _select_yolo_onnx_input_hw(input_shape, orig_hw=image_bgr.shape[:2], input_size_fallback=input_size_fallback)
    if keep_ratio:
        resized, meta = _letterbox(image_bgr, dst_hw)
    else:
        resized = cv2.resize(image_bgr, (dst_hw[1], dst_hw[0]), interpolation=cv2.INTER_LINEAR)
        meta = ResizeMeta(input_hw=dst_hw, ratio=dst_hw[1] / image_bgr.shape[1], pad_xy=(0, 0))

    resized = resized[:, :, ::-1]
    x = resized.astype(np.float32) / 255.0
    chw = np.transpose(x, (2, 0, 1))
    nchw = np.expand_dims(chw, 0)  # 添加 batch 维度，确保 batch_size=1
    
    # 验证输出形状
    assert nchw.shape[0] == 1, f"Batch size must be 1, got {nchw.shape[0]}"
    
    return np.ascontiguousarray(nchw), meta


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _decode_yolov5_onnx_outputs(outputs: List[np.ndarray], conf: float, iou: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    outs = [np.array(o) for o in outputs]
    cand = None
    for o in outs:
        if o.ndim == 3 and o.shape[0] == 1 and o.shape[2] >= 6:
            cand = o[0]
            break
        if o.ndim == 2 and o.shape[1] >= 6:
            cand = o
            break
    if cand is None:
        raise RuntimeError("Unsupported YOLO ONNX outputs format, check model outputs structure.")

    p = cand.reshape(-1, cand.shape[-1]).astype(np.float32)
    xywh = p[:, 0:4]
    obj = p[:, 4]
    cls_scores = p[:, 5:]

    if obj.size and (float(obj.max()) > 1.5 or float(obj.min()) < -0.5):
        obj = _sigmoid(obj)
    if cls_scores.size and (float(cls_scores.max()) > 1.5 or float(cls_scores.min()) < -0.5):
        cls_scores = _sigmoid(cls_scores)

    cls_id = cls_scores.argmax(axis=1).astype(np.int64)
    cls_conf = cls_scores.max(axis=1).astype(np.float32)
    scores = obj.astype(np.float32) * cls_conf

    keep = scores >= float(conf)
    if not np.any(keep):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    xywh = xywh[keep]
    scores = scores[keep]
    cls_id = cls_id[keep]

    x = xywh[:, 0]
    y = xywh[:, 1]
    w = xywh[:, 2]
    h = xywh[:, 3]
    boxes = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1).astype(np.float32)

    keep_idx = _nms_xyxy(boxes, scores, float(iou))
    return boxes[keep_idx], scores[keep_idx], cls_id[keep_idx]


def _scale_boxes_back_xyxy(boxes: np.ndarray, meta: ResizeMeta, orig_hw: Tuple[int, int]) -> np.ndarray:
    left, top = meta.pad_xy
    r = meta.ratio
    b = boxes.astype(np.float32).copy()
    b[:, 0] = (b[:, 0] - left) / r
    b[:, 1] = (b[:, 1] - top) / r
    b[:, 2] = (b[:, 2] - left) / r
    b[:, 3] = (b[:, 3] - top) / r
    oh, ow = orig_hw
    b[:, 0] = np.clip(b[:, 0], 0, ow - 1)
    b[:, 2] = np.clip(b[:, 2], 0, ow - 1)
    b[:, 1] = np.clip(b[:, 1], 0, oh - 1)
    b[:, 3] = np.clip(b[:, 3], 0, oh - 1)
    return b


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.int64)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_thres)[0]
        order = order[inds + 1]
    return np.array(keep, dtype=np.int64)


def _decode_mmdet_onnx_outputs(outputs: List[np.ndarray], conf: float, iou: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    outs = [np.array(o) for o in outputs]
    if len(outs) == 2:
        a, b = outs[0], outs[1]
        if a.ndim >= 2 and a.shape[-1] >= 5 and b.ndim >= 1 and b.shape[-1] == a.shape[-2]:
            dets = a.reshape(-1, a.shape[-1])
            labels = b.reshape(-1).astype(np.int64)
            boxes = dets[:, 0:4].astype(np.float32)
            scores = dets[:, 4].astype(np.float32)
            keep = scores >= conf
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            keep_idx = _nms_xyxy(boxes, scores, iou)
            return boxes[keep_idx], scores[keep_idx], labels[keep_idx]

    if len(outs) >= 1:
        o = outs[0]
        if o.ndim == 3 and o.shape[0] == 1:
            o = o[0]
        o2 = o.reshape(-1, o.shape[-1]) if o.ndim >= 2 else o.reshape(-1, 1)
        if o2.shape[1] >= 6:
            boxes = o2[:, 0:4].astype(np.float32)
            scores = o2[:, 4].astype(np.float32)
            labels = o2[:, 5].astype(np.int64)
            keep = scores >= conf
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            keep_idx = _nms_xyxy(boxes, scores, iou)
            return boxes[keep_idx], scores[keep_idx], labels[keep_idx]

    raise RuntimeError("Unsupported ONNX outputs format, check model outputs structure.")


def run_yolo_inference(m_dict: Dict[str, Any], images_bgr: List[np.ndarray], device: str) -> List[Dict[str, Any]]:
    """YOLO 系列模型推理函数（ultralytics/yolov5）"""
    model = m_dict["model"]
    model_name = m_dict["name"]
    imgsz = m_dict.get("input_size")
    conf_thres = float(m_dict.get("conf_thres"))
    iou_thres = float(m_dict.get("iou_thres"))
    labels = m_dict.get("labels")
    # 把 labels 转成 Set 来提高查询速度
    if labels and isinstance(labels, list):
        labels = set(labels)
    class_map = m_dict.get("class_map") or {}
    backend_mode = m_dict.get("backend_mode", "ultralytics")

    total_images = len(images_bgr)
    logger.info("YOLO_INFER_START model=%s backend=%s total_images=%s", model_name, backend_mode, total_images)

    results: List[Dict] = []
    try:
        if backend_mode == "yolov5":
            batch_rgb = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in images_bgr]
            size = int(max(imgsz or (640, 640)))
            try:
                res = model(batch_rgb, size=size)
            except TypeError as e:
                if "unexpected keyword argument 'size'" in str(e):
                    res = model(batch_rgb)
                else:
                    raise

            names = getattr(getattr(model, "module", None), "names", None) or getattr(model, "names", None) or {}
            for image_index, det in enumerate(getattr(res, "pred", [])):
                boxes = []
                confs = []
                class_names = []
                raw_items = []
                mapped_items = []
                if det is not None and len(det) > 0:
                    for x1, y1, x2, y2, conf, cls in det.tolist():
                        orig = names.get(int(cls), str(int(cls)))
                        raw_items.append(
                            {"label": orig, "score": float(conf), "box": [float(x1), float(y1), float(x2), float(y2)]}
                        )
                        if labels and orig not in labels:
                            continue
                        if class_map:
                            mapped = class_map.get(orig)
                            if mapped is None:
                                continue
                        else:
                            mapped = orig
                        boxes.append([float(x1), float(y1), float(x2), float(y2)])
                        confs.append(float(conf))
                        class_names.append(mapped)
                        mapped_items.append(
                            {"label": mapped, "score": float(conf), "box": [float(x1), float(y1), float(x2), float(y2)]}
                        )

                _log_infer_stage("RAW_DETECTIONS", model_name, backend_mode, image_index, raw_items)
                _log_infer_stage("MAPPED_DETECTIONS", model_name, backend_mode, image_index, mapped_items)

                results.append(
                    {
                        "model_name": model_name,
                        "boxes": boxes,
                        "confs": confs,
                        "class_names": class_names,
                        "error_msg": None,
                    }
                )
        else:
            # ultralytics 模型：逐张处理，避免 batch_size 不匹配问题
            names = model.names
            for image_index, img_bgr in enumerate(images_bgr):
                logger.info(
                    "YOLO_INFER_RUNNING model=%s image_idx=%s/%s shape=%s",
                    model_name, image_index + 1, total_images, img_bgr.shape
                )

                raw_items = []
                boxes = []
                confs = []
                class_names = []

                try:
                    # 逐张推理
                    # 重要：显式指定设备，确保使用 NPU
                    infer_kwargs = {
                        "conf": conf_thres,
                        "iou": iou_thres,
                        "verbose": False,
                    }
                    if imgsz:
                        infer_kwargs["imgsz"] = list(imgsz)
                    
                    # 如果设备是 NPU，显式指定
                    if device.startswith("npu"):
                        infer_kwargs["device"] = device
                    
                    single_result = model(img_bgr, **infer_kwargs)

                    r = single_result[0] if isinstance(single_result, list) else single_result

                    if r.boxes and len(r.boxes) > 0:
                        boxes_np = r.boxes.xyxy.cpu().numpy()
                        confs_np = r.boxes.conf.cpu().numpy()
                        clss_np = r.boxes.cls.cpu().numpy().astype(int)

                        for b, c, cls_id in zip(boxes_np, confs_np, clss_np):
                            orig = names[int(cls_id)]
                            raw_items.append({"label": orig, "score": float(c), "box": b.tolist()})
                            if labels and orig not in labels:
                                continue
                            if class_map:
                                mapped = class_map.get(orig)
                                if mapped is None:
                                    continue
                            else:
                                mapped = orig
                            boxes.append(b.tolist())
                            confs.append(float(c))
                            class_names.append(mapped)

                    del single_result

                except Exception as img_err:
                    logger.warning("YOLO_INFER_ERROR model=%s image_idx=%s error=%s", model_name, image_index, img_err)
                    results.append(
                        {
                            "model_name": model_name,
                            "boxes": [],
                            "confs": [],
                            "class_names": [],
                            "error_msg": str(img_err),
                        }
                    )
                    continue

                mapped_items = [
                    {"label": label, "score": score, "box": box}
                    for label, score, box in zip(class_names, confs, boxes)
                ]
                _log_infer_stage("RAW_DETECTIONS", model_name, backend_mode, image_index, raw_items)
                _log_infer_stage("MAPPED_DETECTIONS", model_name, backend_mode, image_index, mapped_items)

                results.append(
                    {
                        "model_name": model_name,
                        "boxes": boxes,
                        "confs": confs,
                        "class_names": class_names,
                        "error_msg": None,
                    }
                )

        logger.info("YOLO_INFER_COMPLETE model=%s total_images=%s", model_name, total_images)
        return results
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)}"
        logger.exception("MODEL_INFERENCE_ERROR model=%s backend=%s error=%s", model_name, backend_mode, err)
        for _ in images_bgr:
            results.append(
                {
                    "model_name": model_name,
                    "boxes": [],
                    "confs": [],
                    "class_names": [],
                    "error_msg": err,
                }
            )
        return results


def run_yolo_onnx_inference(m_dict: Dict[str, Any], images_bgr: List[np.ndarray], device: str) -> List[Dict[str, Any]]:
    ort_session = m_dict["model"]
    model_name = m_dict["name"]
    conf_thres = float(m_dict.get("conf_thres"))
    iou_thres = float(m_dict.get("iou_thres"))
    labels = m_dict.get("labels")
    if labels and isinstance(labels, list):
        labels = set(labels)
    class_map = m_dict.get("class_map") or {}
    yolo_classes = m_dict.get("yolo_classes", []) or []
    input_name = m_dict.get("input_name")
    input_shape = m_dict.get("input_shape")
    input_size_fallback = m_dict.get("input_size_fallback")
    backend_mode = m_dict.get("backend_mode", "yolo_onnx")

    total_images = len(images_bgr)
    logger.info("YOLO_ONNX_INFER_START model=%s total_images=%s input_shape=%s", model_name, total_images, input_shape)

    results: List[Dict] = []
    try:
        for image_index, img_bgr in enumerate(images_bgr):
            logger.info(
                "YOLO_ONNX_PREPROCESS_START model=%s image_idx=%s/%s shape=%s",
                model_name, image_index + 1, total_images, img_bgr.shape
            )

            dets_boxes = []
            dets_confs = []
            dets_names = []
            raw_items = []
            mapped_items = []

            x, meta = _preprocess_yolo_onnx(
                img_bgr,
                input_shape=input_shape,
                input_size_fallback=input_size_fallback,
                keep_ratio=True,
            )

            logger.info(
                "YOLO_ONNX_INFER_RUNNING model=%s image_idx=%s/%s input_shape=%s",
                model_name, image_index + 1, total_images, x.shape
            )

            outputs = ort_session.run(None, {input_name: x})

            logger.info(
                "YOLO_ONNX_INFER_DONE model=%s image_idx=%s/%s num_outputs=%s",
                model_name, image_index + 1, total_images, len(outputs)
            )

            boxes, scores, cls_ids = _decode_yolov5_onnx_outputs(outputs, conf=conf_thres, iou=iou_thres)
            boxes = _scale_boxes_back_xyxy(boxes, meta, orig_hw=img_bgr.shape[:2])

            for cls_id, box, sc in zip(cls_ids, boxes, scores):
                cls_id_int = int(cls_id)
                if yolo_classes and 0 <= cls_id_int < len(yolo_classes):
                    orig = yolo_classes[cls_id_int]
                else:
                    orig = str(cls_id_int)

                raw_items.append(
                    {"label": orig, "score": float(sc), "box": [float(x) for x in box]}
                )

                if labels and orig not in labels:
                    continue
                if class_map:
                    mapped = class_map.get(orig)
                    if mapped is None:
                        continue
                else:
                    mapped = orig

                dets_boxes.append([float(x) for x in box])
                dets_confs.append(float(sc))
                dets_names.append(mapped)
                mapped_items.append({"label": mapped, "score": float(sc), "box": [float(x) for x in box]})

            _log_infer_stage("RAW_DETECTIONS", model_name, backend_mode, image_index, raw_items)
            _log_infer_stage("MAPPED_DETECTIONS", model_name, backend_mode, image_index, mapped_items)

            results.append(
                {
                    "model_name": model_name,
                    "boxes": dets_boxes,
                    "confs": dets_confs,
                    "class_names": dets_names,
                    "error_msg": None,
                }
            )
        logger.info("YOLO_ONNX_INFER_COMPLETE model=%s total_images=%s", model_name, total_images)
        return results
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)}"
        logger.exception("MODEL_INFERENCE_ERROR model=%s backend=%s error=%s", model_name, backend_mode, err)
        for _ in images_bgr:
            results.append(
                {
                    "model_name": model_name,
                    "boxes": [],
                    "confs": [],
                    "class_names": [],
                    "error_msg": err,
                }
            )
        return results


def run_mmdet_onnx_inference(m_dict: Dict[str, Any], images_bgr: List[np.ndarray], device: str) -> List[Dict[str, Any]]:
    """MMDetection ONNX 模型推理函数"""
    ort_session = m_dict["model"]
    model_name = m_dict["name"]
    conf_thres = float(m_dict.get("conf_thres"))
    iou_thres = float(m_dict.get("iou_thres"))
    class_map = m_dict.get("class_map") or {}
    mmdet_classes = m_dict.get("mmdet_classes", [])
    input_name = m_dict.get("input_name")
    input_shape = m_dict.get("input_shape")
    backend_mode = m_dict.get("backend_mode", "mmdet")

    results: List[Dict] = []
    try:
        for image_index, img_bgr in enumerate(images_bgr):
            dets_boxes = []
            dets_confs = []
            dets_names = []
            raw_items = []
            mapped_items = []

            logger.info("MMDET_INFER_START model=%s image_idx=%s shape=%s", model_name, image_index, img_bgr.shape)

            # 预处理
            x, meta = _preprocess_mmdet_onnx(
                img_bgr,
                input_shape=input_shape,
                bgr_to_rgb=True,
                mean=(123.675, 116.28, 103.53),
                std=(58.395, 57.12, 57.375),
                keep_ratio=True,
            )

            # ONNX 推理
            outputs = ort_session.run(None, {input_name: x})

            logger.info(
                "MMDET_INFER_OUTPUT model=%s image_idx=%s num_outputs=%s shapes=%s",
                model_name,
                image_index,
                len(outputs),
                [(o.shape, str(o.dtype)) for o in outputs],
            )

            # 解码输出
            boxes, scores, label_indices = _decode_mmdet_onnx_outputs(outputs, conf=conf_thres, iou=iou_thres)

            # 坐标映射回原图
            boxes = _scale_boxes_back_xyxy(boxes, meta, orig_hw=img_bgr.shape[:2])

            # 处理标签映射
            for lab_idx, box, sc in zip(label_indices, boxes, scores):
                lab_idx_int = int(lab_idx)
                if mmdet_classes and 0 <= lab_idx_int < len(mmdet_classes):
                    orig = mmdet_classes[lab_idx_int]
                else:
                    orig = str(lab_idx_int)

                raw_items.append(
                    {"label": orig, "score": float(sc), "box": [float(x) for x in box]}
                )

                # 过滤：只有在 class_map 中的标签才输出
                if orig not in class_map:
                    continue

                mapped = class_map[orig]
                dets_boxes.append([float(x) for x in box])
                dets_confs.append(float(sc))
                dets_names.append(mapped)
                mapped_items.append({"label": mapped, "score": float(sc), "box": [float(x) for x in box]})

            _log_infer_stage("RAW_DETECTIONS", model_name, backend_mode, image_index, raw_items)
            _log_infer_stage("MAPPED_DETECTIONS", model_name, backend_mode, image_index, mapped_items)

            results.append(
                {
                    "model_name": model_name,
                    "boxes": dets_boxes,
                    "confs": dets_confs,
                    "class_names": dets_names,
                    "error_msg": None,
                }
            )
        return results
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)}"
        logger.exception("MODEL_INFERENCE_ERROR model=%s backend=%s error=%s", model_name, backend_mode, err)
        for _ in images_bgr:
            results.append(
                {
                    "model_name": model_name,
                    "boxes": [],
                    "confs": [],
                    "class_names": [],
                    "error_msg": err,
                }
            )
        return results


def run_model_batch_inference(m_dict: Dict[str, Any], images_bgr: List[np.ndarray], device: str) -> List[Dict[str, Any]]:
    """批量推理入口函数，根据 backend_mode 分发到不同推理函数"""
    backend_mode = m_dict.get("backend_mode", "ultralytics")
    if backend_mode == "mmdet":
        return run_mmdet_onnx_inference(m_dict, images_bgr, device)
    if backend_mode == "yolo_onnx":
        return run_yolo_onnx_inference(m_dict, images_bgr, device)
    else:
        return run_yolo_inference(m_dict, images_bgr, device)


def process_batch_pipeline(img_items: List[ImageItem], models: List[Dict[str, Any]], device: str) -> List[ImageResult]:
    decoded_pairs: List[Tuple[ImageItem, Optional[np.ndarray]]] = []
    for img_item in img_items:
        img_bgr = decode_base64_image(img_item.metadata_base64)
        decoded_pairs.append((img_item, img_bgr))

    valid_indices = [idx for idx, (_, img) in enumerate(decoded_pairs) if img is not None]
    valid_images = [img for _, img in decoded_pairs if img is not None]

    if valid_images:
        logger.info(
            "BATCH_START total_images=%s valid_images=%s models=%s device=%s",
            len(img_items), len(valid_images), len(models), device,
        )
        per_image_results: Dict[int, List[Dict[str, Any]]] = {idx: [] for idx in valid_indices}
        for m in models:
            batch_results = run_model_batch_inference(m, valid_images, device)
            for local_idx, res in enumerate(batch_results):
                global_idx = valid_indices[local_idx]
                per_image_results[global_idx].append(res)
    else:
        logger.warning("BATCH_DECODE_FAILED total_images=%s", len(img_items))
        per_image_results = {}

    results: List[ImageResult] = []
    for original_idx, (img_item, img_bgr) in enumerate(decoded_pairs):
        if img_bgr is None:
            results.append(
                ImageResult(
                    image_path=img_item.image_path,
                    metadata_md5=img_item.metadata_md5,
                    predictions=[],
                    boxes_info=[],
                    error_msg="Image decode failed",
                )
            )
            continue

        res_list = per_image_results.get(original_idx, [])
        predictions = []
        pred_set = set()
        boxes_info = []

        for res in res_list:
            if res.get("error_msg"):
                boxes_info.append(
                    BoxInfo(
                        model_path=res["model_name"],
                        boxes=[],
                        confidences=[],
                        class_names=[],
                        error_msg=res["error_msg"],
                    )
                )
                continue

            for cn in res["class_names"]:
                if cn not in pred_set:
                    pred_set.add(cn)
                    predictions.append(cn)

            boxes_info.append(
                BoxInfo(
                    model_path=res["model_name"],
                    boxes=res["boxes"],
                    confidences=res["confs"],
                    class_names=res["class_names"],
                    error_msg=None,
                )
            )

        logger.info(
            "IMAGE_RESULT image_idx=%s image_path=%s predictions=%s model_result_count=%s",
            original_idx,
            img_item.image_path,
            predictions,
            len(boxes_info),
        )
        results.append(
            ImageResult(
                image_path=img_item.image_path,
                metadata_md5=img_item.metadata_md5,
                predictions=predictions,
                boxes_info=boxes_info,
            )
        )

    return results
