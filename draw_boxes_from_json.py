from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2

r"""
python .\draw_boxes_from_json.py --json .\response.json --out-dir .\visualized
"""
def _load_payloads(json_arg: str) -> List[Any]:
    p = Path(json_arg)
    if p.exists() and p.is_dir():
        files = sorted(p.glob("response*.json"))
    elif any(ch in json_arg for ch in ["*", "?", "["]):
        files = sorted(Path().glob(json_arg))
    else:
        files = [Path(json_arg)]

    payloads: List[Any] = []
    for f in files:
        if not f.exists() or not f.is_file():
            continue
        payloads.append(json.loads(f.read_text(encoding="utf-8")))
    return payloads
def _color_from_text(s: str) -> Tuple[int, int, int]:
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    b = 64 + (h & 0x7F)
    g = 64 + ((h >> 8) & 0x7F)
    r = 64 + ((h >> 16) & 0x7F)
    return int(b), int(g), int(r)


def _ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _iter_images(payload: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("images"), list):
        for x in payload["images"]:
            if isinstance(x, dict):
                yield x
        return

    if isinstance(payload, dict) and isinstance(payload.get("batches"), list):
        for b in payload["batches"]:
            if not isinstance(b, dict):
                continue
            for x in b.get("images") or []:
                if isinstance(x, dict):
                    yield x
        return

    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        for x in payload["results"]:
            if isinstance(x, dict):
                yield x
        return

    raise ValueError("Unsupported JSON format: missing images/batches.images")


def _draw_one_image(
    img_path: Path,
    *,
    boxes_info: List[Dict[str, Any]],
    out_path: Path,
    max_boxes: int,
) -> bool:
    img = cv2.imread(str(img_path))
    if img is None:
        return False

    total = 0
    for bi in boxes_info:
        model_path = str(bi.get("model_path") or "")
        color = _color_from_text(model_path)

        class_names = bi.get("class_names") or []
        confidences = bi.get("confidences") or []
        boxes = bi.get("boxes") or []
        n = min(len(class_names), len(confidences), len(boxes))

        for i in range(n):
            if max_boxes > 0 and total >= max_boxes:
                break
            box = boxes[i]
            if not isinstance(box, list) or len(box) < 4:
                continue
            x1, y1, x2, y2 = box[:4]
            x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            cn = str(class_names[i])
            try:
                conf = float(confidences[i])
                conf_str = f"{conf:.4f}"
            except Exception:
                conf_str = str(confidences[i])
            label = f"{cn} {conf_str}"
            cv2.putText(
                img,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
            total += 1

        if max_boxes > 0 and total >= max_boxes:
            break

    _ensure_parent(out_path)
    cv2.imwrite(str(out_path), img)
    return True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=str, default="response.json")
    parser.add_argument("--out-dir", type=str, default="visualized")
    parser.add_argument("--max-boxes", type=int, default=0)
    parser.add_argument("--image-root", type=str, default="")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    image_root = Path(args.image_root).resolve() if args.image_root else None

    payloads = _load_payloads(args.json)
    if not payloads:
        raise FileNotFoundError(f"No json files found: {args.json}")

    total = 0
    ok = 0
    skipped_no_path = 0
    skipped_not_found = 0
    skipped_imread_failed = 0
    for payload in payloads:
        for item in _iter_images(payload):
            local = item.get("local_file_path")
            image_path = str(item.get("image_path") or "")

            if local:
                img_path = Path(local)
            elif image_root is not None and image_path:
                img_path = image_root / image_path
            else:
                skipped_no_path += 1
                continue

            if not img_path.exists():
                skipped_not_found += 1
                continue

            boxes_info = item.get("boxes_info") or []
            if not isinstance(boxes_info, list):
                boxes_info = []

            out_path = out_dir / image_path
            total += 1
            if _draw_one_image(
                img_path, boxes_info=boxes_info, out_path=out_path, max_boxes=args.max_boxes
            ):
                ok += 1
            else:
                skipped_imread_failed += 1

    print(
        f"total={total} ok={ok} skipped_no_path={skipped_no_path} "
        f"skipped_not_found={skipped_not_found} skipped_imread_failed={skipped_imread_failed} "
        f"out_dir={out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
