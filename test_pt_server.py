import base64
import json
import hashlib
import os
import sys
import time
import glob
from pathlib import Path
from urllib.parse import urlparse

import requests


def _base_url_from_url(url: str) -> str:
    try:
        p = urlparse(url)
        if p.scheme and p.netloc:
            return f"{p.scheme}://{p.netloc}"
    except Exception:
        pass
    return str(url).strip().rstrip("/")


def _fetch_provinces(base_url: str, timeout_s: float = 3.0):
    try:
        u = f"{str(base_url).rstrip('/')}/provinces"
        resp = requests.get(u, timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        provinces = data.get("provinces")
        if isinstance(provinces, dict):
            return sorted([str(k) for k in provinces.keys() if str(k).strip()])
        if isinstance(provinces, list):
            return sorted([str(x) for x in provinces if str(x).strip()])
    except Exception:
        pass
    return []


def _default_base_urls():
    ports_raw = os.getenv("GATEWAY_PORTS", "").strip()
    if ports_raw:
        ports = [x.strip() for x in ports_raw.split(",") if x.strip()]
    else:
        ports = [os.getenv("GATEWAY_PORT", "8005")]
    return [f"http://127.0.0.1:{p}" for p in ports]


def _default_test_urls():
    """默认测试 URL：按 /provinces 探测所有省份并逐个访问"""
    province = os.getenv("TEST_PROVINCE", "hunan")
    urls = []
    for base in _default_base_urls():
        provinces = _fetch_provinces(base)
        if not provinces:
            provinces = [province]
        for p in provinces:
            urls.append(f"{str(base).rstrip('/')}/predict/{p}")
    return sorted(list(dict.fromkeys(urls)))


def _safe_port_from_url(url: str) -> str:
    try:
        p = urlparse(url)
        if p.port is not None:
            return str(p.port)
    except Exception:
        pass
    return "unknown"


def _province_from_url(url: str) -> str:
    """从 URL 中提取省份名，如 /predict/hunan -> hunan"""
    try:
        p = urlparse(url)
        parts = p.path.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "predict":
            return parts[1]
    except Exception:
        pass
    return "unknown"


def test_inference(input_path, url=None, out_json_path=None):
    """
    测试推理接口，支持单张图片或文件夹批量测试
    :param input_path: 图片路径或包含图片的文件夹路径
    :param url: 服务端预测接口 URL（含省份路由，如 http://127.0.0.1:8001/predict/hunan）
    """
    if url is None:
        gateway_port = os.getenv("GATEWAY_PORT", "8001")
        province = os.getenv("TEST_PROVINCE", "hunan")
        url = os.getenv("TEST_URL", f"http://127.0.0.1:{gateway_port}/predict/{province}")
    if out_json_path is None:
        port = _safe_port_from_url(str(url))
        province = _province_from_url(str(url))
        out_json_path = Path(f"response_{province}_{port}.json").resolve()

    image_files = []

    # 1. 确定待处理的图片列表
    if os.path.isdir(input_path):
        exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        for ext in exts:
            image_files.extend(glob.glob(os.path.join(input_path, ext)))
            image_files.extend(glob.glob(os.path.join(input_path, ext.upper())))
        image_files = sorted(list(set(image_files)))
        print(f"[INFO] Found {len(image_files)} images in directory: {input_path}")
    elif os.path.isfile(input_path):
        image_files = [input_path]
    else:
        print(f"[ERROR] Input path {input_path} not found.")
        return

    if not image_files:
        print("[WARN] No images found to process.")
        return

    input_dir = input_path if os.path.isdir(input_path) else None

    batch_size = int(os.getenv("TEST_BATCH_SIZE", "10"))

    print(f"[INFO] Reading and sending {len(image_files)} images (client batch={batch_size})...")
    print(f"[INFO] Target URL: {url}")

    def chunked(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i:i+n]

    all_responses = []
    all_image_records = []
    total_infer_start = time.time()
    total_images_sent = 0
    total_batch_latencies = []
    for batch_idx, batch_files in enumerate(chunked(image_files, batch_size), start=1):
        images_payload = []
        batch_records = []
        total_read_start = time.time()
        for img_path in batch_files:
            try:
                display_path = (
                    os.path.relpath(img_path, input_dir) if input_dir else os.path.basename(img_path)
                )
                with open(img_path, "rb") as f:
                    img_bytes = f.read()
                    b64_str = base64.b64encode(img_bytes).decode('utf-8')
                md5 = hashlib.md5(img_bytes).hexdigest()
                images_payload.append(
                    {
                        "image_path": display_path,
                        "metadata_md5": md5,
                        "metadata_base64": b64_str,
                    }
                )
                batch_records.append(
                    {
                        "batch_idx": batch_idx,
                        "image_path": display_path,
                        "local_file_path": str(Path(img_path).resolve()),
                        "metadata_md5": md5,
                        "sent": True,
                    }
                )
            except Exception as e:
                print(f"[WARN] Failed to read {img_path}: {e}")
                display_path = (
                    os.path.relpath(img_path, input_dir) if input_dir else os.path.basename(img_path)
                )
                batch_records.append(
                    {
                        "batch_idx": batch_idx,
                        "image_path": display_path,
                        "local_file_path": str(Path(img_path).resolve()),
                        "metadata_md5": None,
                        "sent": False,
                        "error_msg": f"client_read_failed: {e}",
                    }
                )

        if not images_payload:
            print(f"[WARN] Batch {batch_idx}: no valid images, skipped request.")
            batch_result = {
                "batch_idx": batch_idx,
                "url": url,
                "status": "skipped",
                "summary": {
                    "total_images": len(batch_records),
                    "sent_images": 0,
                    "received_results": 0,
                },
                "images": [
                    {
                        **r,
                        "predictions": [],
                        "boxes_info": [],
                        "server_error_msg": None,
                        "missing_in_response": True if r.get("sent") else False,
                    }
                    for r in batch_records
                ],
            }
            all_image_records.extend(batch_result["images"])
            continue

        payload = {"images": images_payload}
        print(f"[INFO] Batch {batch_idx}: {len(images_payload)} images (Read: {(time.time() - total_read_start)*1000:.1f} ms) -> {url}")

        st = time.time()
        try:
            resp = requests.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            et = time.time()
            total_latency = (et-st)*1000
            total_batch_latencies.append(total_latency)
            total_images_sent += len(images_payload)
            print(f"[OK] Batch {batch_idx}: {total_latency:.1f} ms. Status: {resp.status_code}")

            if data.get('status') == 'completed':
                print(f"Total Images Sent: {len(images_payload)}")
                print(f"Valid Processed: {data['valid_image_count']}")
                print(f"Total Models Loaded: {data['total_models']}")
                print(f"Server Processing Time: {data['processing_time']*1000:.1f} ms")
                print(f"Average Latency per Image: {total_latency/len(images_payload):.1f} ms")
                for res in data.get('results', []):
                    if res.get('error_msg'):
                        print(f"[ERROR] Error processing {res['image_path']}: {res['error_msg']}")
                        continue
                    predictions = res.get('predictions', [])
                    print(f"[IMG] {res['image_path']} -> {predictions if predictions else 'No objects detected'}")

                    boxes_info = res.get("boxes_info") or []
                    if not boxes_info:
                        continue

                    for bi in boxes_info:
                        model_path = bi.get("model_path", "")
                        model_name = Path(model_path).name if model_path else ""
                        err = bi.get("error_msg")
                        if err:
                            print(f"  [MODEL] {model_name} -> ERROR: {err}")
                            continue

                        class_names = bi.get("class_names") or []
                        confidences = bi.get("confidences") or []
                        boxes = bi.get("boxes") or []
                        n = min(len(class_names), len(confidences), len(boxes))
                        print(f"  [MODEL] {model_name} dets={n}")

                        for i in range(n):
                            cn = class_names[i]
                            conf = confidences[i]
                            box = boxes[i]
                            try:
                                conf_str = f"{float(conf):.4f}"
                            except Exception:
                                conf_str = str(conf)
                            print(f"    - class={cn} conf={conf_str} box={box}")
            else:
                print("[WARN] Status not completed:", data.get("status"))

            results_by_image = {
                (x.get("image_path") or ""): x for x in (data.get("results") or [])
            }
            images_out = []
            for r in batch_records:
                base = {
                    "batch_idx": r.get("batch_idx"),
                    "image_path": r.get("image_path"),
                    "local_file_path": r.get("local_file_path"),
                    "metadata_md5": r.get("metadata_md5"),
                    "sent": r.get("sent"),
                    "error_msg": r.get("error_msg"),
                }
                if not r.get("sent"):
                    images_out.append(
                        {
                            **base,
                            "predictions": [],
                            "boxes_info": [],
                            "server_error_msg": None,
                            "missing_in_response": False,
                        }
                    )
                    continue

                srv = results_by_image.get(r.get("image_path") or "")
                if not srv:
                    images_out.append(
                        {
                            **base,
                            "predictions": [],
                            "boxes_info": [],
                            "server_error_msg": None,
                            "missing_in_response": True,
                        }
                    )
                    continue

                images_out.append(
                    {
                        **base,
                        "predictions": srv.get("predictions") or [],
                        "boxes_info": srv.get("boxes_info") or [],
                        "server_error_msg": srv.get("error_msg"),
                        "missing_in_response": False,
                    }
                )

            batch_result = {
                "batch_idx": batch_idx,
                "url": url,
                "http_status": resp.status_code,
                "client_latency_ms": total_latency,
                "response_status": data.get("status"),
                "summary": {
                    "total_images": len(batch_records),
                    "sent_images": len(images_payload),
                    "received_results": len(data.get("results") or []),
                    "valid_image_count": data.get("valid_image_count"),
                    "total_models": data.get("total_models"),
                    "processing_time_ms": (data.get("processing_time") or 0) * 1000,
                },
                "images": images_out,
            }

            all_responses.append(batch_result)
            all_image_records.extend(images_out)
        except requests.exceptions.ConnectionError:
            print(f"[ERROR] Connection refused. Is the server running at {url}?")
            break
        except Exception as e:
            print(f"[ERROR] Request failed: {e}")
            if 'resp' in locals():
                print("Server Response:", resp.text[:500])
            break

    if all_image_records:
        total_elapsed = time.time() - total_infer_start
        province = _province_from_url(str(url))
        print(f"\n{'='*60}")
        print(f"[SUMMARY] URL: {url}")
        print(f"[SUMMARY] Province: {province}")
        print(f"[SUMMARY] Total Images: {total_images_sent}")
        print(f"[SUMMARY] Total Batches: {len(total_batch_latencies)}")
        print(f"[SUMMARY] Total Time: {total_elapsed:.2f} s")
        if total_images_sent > 0:
            print(f"[SUMMARY] Avg Latency per Image: {total_elapsed/total_images_sent*1000:.1f} ms")
        if total_batch_latencies:
            print(f"[SUMMARY] Avg Latency per Batch: {sum(total_batch_latencies)/len(total_batch_latencies):.1f} ms")
            print(f"[SUMMARY] Min Batch Latency: {min(total_batch_latencies):.1f} ms")
            print(f"[SUMMARY] Max Batch Latency: {max(total_batch_latencies):.1f} ms")
        print(f"{'='*60}")

        out = {
            "url": url,
            "province": province,
            "input_path": str(Path(input_path).resolve()),
            "total_images": len(image_files),
            "images": all_image_records,
            "batches": all_responses,
        }
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n[INFO] Full response saved to '{out_json_path}'")


if __name__ == "__main__":
    default_dir = Path(__file__).resolve().parent / "sc_modelfile" / "validation"
    input_target = os.getenv("TEST_INPUT", str(default_dir))
    urls = None

    if len(sys.argv) > 1:
        input_target = sys.argv[1]
    if len(sys.argv) > 2:
        urls = [x.strip() for x in sys.argv[2].split(",") if x.strip()]
    elif not os.path.exists(input_target):
        if os.path.exists("./1.jpg"):
            input_target = "./1.jpg"
        else:
            print(f"[INFO] Default folder '{input_target}' not found. Using current directory.")
            input_target = "."

    if urls is None:
        env_urls = os.getenv("TEST_URLS", "").strip()
        if env_urls:
            urls = [x.strip() for x in env_urls.split(",") if x.strip()]
        else:
            url1 = os.getenv("TEST_URL", "").strip()
            if url1:
                urls = [url1]
            else:
                urls = _default_test_urls()

    expanded_urls = []
    for u in urls:
        base = _base_url_from_url(str(u))
        provinces = _fetch_provinces(base)
        if provinces:
            for p in provinces:
                expanded_urls.append(f"{str(base).rstrip('/')}/predict/{p}")
        else:
            expanded_urls.append(str(u))
    urls = sorted(list(dict.fromkeys(expanded_urls)))

    print(f"[INFO] Target URLs: {len(urls)}")
    for u in urls:
        print(f"\n====================\nTEST_URL={u}\n====================")
        test_inference(input_target, url=u)
