"""
算法服务上线前一键测试脚本（sc_imgcls_server）

覆盖范围：
- 功能性：/health、/predict（单图/批量/异常输入）
- 结果结构与字段：响应字段、每张图结果、每个模型 boxes_info
- 性能：延迟分位数与吞吐
- 并发吞吐：多线程并发压测与错误率
- 可靠性：可选长时间运行（按秒）

输出：
- 终端打印
- 生成 txt 报告（默认：prelaunch_test_report.txt）
"""

from __future__ import annotations

import base64
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import requests


def _env_str(key: str, default: str) -> str:
    v = os.getenv(key)
    if v is None:
        return default
    v = str(v).strip()
    return v if v else default


def _env_int(key: str, default: int) -> int:
    v = os.getenv(key)
    if v is None or not str(v).strip():
        return default
    return int(v)


def _env_float(key: str, default: float) -> float:
    v = os.getenv(key)
    if v is None or not str(v).strip():
        return default
    return float(v)


def _env_csv_ints(key: str, default: Sequence[int]) -> List[int]:
    raw = os.getenv(key)
    if raw is None or not str(raw).strip():
        return list(default)
    out: List[int] = []
    for x in str(raw).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    return out or list(default)


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    if p <= 0:
        return float(sorted(values)[0])
    if p >= 100:
        return float(sorted(values)[-1])
    arr = sorted(float(x) for x in values)
    k = (len(arr) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(arr) - 1)
    if f == c:
        return float(arr[f])
    d0 = arr[f] * (c - k)
    d1 = arr[c] * (k - f)
    return float(d0 + d1)


class DualWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")

    def __enter__(self) -> "DualWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._f.flush()
        finally:
            self._f.close()

    def write_line(self, s: str = "") -> None:
        sys.stdout.write(s + "\n")
        sys.stdout.flush()
        self._f.write(s + "\n")
        self._f.flush()


@dataclass
class TestResult:
    name: str
    status: str
    message: str
    elapsed_s: float


class TestRunner:
    def __init__(self, w: DualWriter) -> None:
        self.w = w
        self.results: List[TestResult] = []

    def run(self, name: str, func: Callable[[], None]) -> None:
        self.w.write_line("")
        self.w.write_line("=" * 80)
        self.w.write_line(f"TEST: {name}")
        self.w.write_line("=" * 80)
        st = time.time()
        try:
            func()
            elapsed = time.time() - st
            self.results.append(TestResult(name=name, status="PASS", message="", elapsed_s=elapsed))
            self.w.write_line(f"PASS: {name} ({elapsed:.3f}s)")
        except AssertionError as e:
            elapsed = time.time() - st
            msg = str(e) or "assertion failed"
            self.results.append(TestResult(name=name, status="FAIL", message=msg, elapsed_s=elapsed))
            self.w.write_line(f"FAIL: {name} ({elapsed:.3f}s) - {msg}")
        except Exception as e:
            elapsed = time.time() - st
            msg = f"{type(e).__name__}: {e}"
            self.results.append(TestResult(name=name, status="ERROR", message=msg, elapsed_s=elapsed))
            self.w.write_line(f"ERROR: {name} ({elapsed:.3f}s) - {msg}")

    def summary(self) -> None:
        passed = sum(1 for r in self.results if r.status == "PASS")
        failed = sum(1 for r in self.results if r.status != "PASS")
        self.w.write_line("")
        self.w.write_line("=" * 80)
        self.w.write_line(f"TEST SUMMARY: {passed} passed, {failed} failed")
        self.w.write_line("=" * 80)
        for r in self.results:
            line = f"- {r.status:<5} {r.name} ({r.elapsed_s:.3f}s)"
            if r.message:
                line += f" - {r.message}"
            self.w.write_line(line)


def _encode_image_b64(path: Path) -> Tuple[str, str]:
    b = path.read_bytes()
    md5 = hashlib.md5(b).hexdigest()
    return base64.b64encode(b).decode("utf-8"), md5


def _iter_images(dir_path: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    out: List[Path] = []
    for p in dir_path.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() in exts:
            out.append(p)
    out.sort(key=lambda x: x.name)
    return out


def _build_payload(image_paths: Sequence[Path], *, use_real_md5: bool = True) -> Dict[str, Any]:
    images: List[Dict[str, Any]] = []
    for p in image_paths:
        b64, md5 = _encode_image_b64(p)
        images.append(
            {
                "image_path": p.name,
                "metadata_md5": md5 if use_real_md5 else "test",
                "metadata_base64": b64,
            }
        )
    return {"images": images}


def _assert_has_keys(obj: Dict[str, Any], keys: Sequence[str]) -> None:
    for k in keys:
        assert k in obj, f"missing key: {k}"


def _assert_predict_response_shape(data: Dict[str, Any]) -> None:
    _assert_has_keys(
        data,
        ("status", "results", "total_models", "processing_time", "valid_image_count", "final_batch_size"),
    )
    assert data["status"] == "completed", f"unexpected status={data.get('status')}"
    assert isinstance(data["results"], list), "results must be list"
    assert isinstance(data["total_models"], int), "total_models must be int"
    assert isinstance(data["processing_time"], (int, float)), "processing_time must be number"
    assert isinstance(data["valid_image_count"], int), "valid_image_count must be int"
    assert isinstance(data["final_batch_size"], int), "final_batch_size must be int"


def _assert_one_image_result_shape(item: Dict[str, Any], *, expected_total_models: Optional[int]) -> None:
    _assert_has_keys(item, ("image_path", "metadata_md5", "predictions", "boxes_info"))
    assert isinstance(item["predictions"], list), "predictions must be list"
    assert isinstance(item["boxes_info"], list), "boxes_info must be list"
    if expected_total_models is not None and item.get("error_msg") is None:
        assert len(item["boxes_info"]) == expected_total_models, (
            f"boxes_info count mismatch: {len(item['boxes_info'])} != {expected_total_models}"
        )
    preds = item.get("predictions") or []
    assert len(preds) == len(set(preds)), "predictions must be de-duplicated"

    for bi in item.get("boxes_info") or []:
        _assert_has_keys(bi, ("model_path", "boxes", "confidences", "class_names"))
        assert isinstance(bi["boxes"], list), "boxes must be list"
        assert isinstance(bi["confidences"], list), "confidences must be list"
        assert isinstance(bi["class_names"], list), "class_names must be list"
        n = min(len(bi["boxes"]), len(bi["confidences"]), len(bi["class_names"]))
        assert n == len(bi["boxes"]) == len(bi["confidences"]) == len(bi["class_names"]), "boxes/conf/class length mismatch"


def _http_get_json(url: str, *, timeout_s: float) -> Tuple[int, Dict[str, Any]]:
    r = requests.get(url, timeout=timeout_s)
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, {}


def _http_post_json(url: str, payload: Dict[str, Any], *, timeout_s: float) -> Tuple[int, Dict[str, Any], str]:
    r = requests.post(url, json=payload, timeout=timeout_s)
    text = ""
    try:
        text = r.text
    except Exception:
        text = ""
    try:
        return r.status_code, r.json(), text
    except Exception:
        return r.status_code, {}, text


def main() -> int:
    base_url = _env_str("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    predict_url = f"{base_url}/predict"
    health_url = f"{base_url}/health"

    test_img_dir = Path(_env_str("TEST_IMG_DIR", "./modelfile/henan/validation")).expanduser().resolve()
    report_path = Path(_env_str("TEST_REPORT_PATH", "./prelaunch_test_report.txt")).expanduser().resolve()

    n_single = _env_int("TEST_SINGLE_IMAGES", 1)
    n_batch = _env_int("TEST_BATCH_IMAGES", 10)
    latency_rounds = _env_int("TEST_LATENCY_ROUNDS", 20)
    latency_timeout_s = _env_float("TEST_LATENCY_TIMEOUT_S", 180.0)
    concurrency_levels = _env_csv_ints("TEST_CONCURRENCY_LEVELS", default=(1, 5, 10, 20,30,50))
    conc_rounds_per_thread = _env_int("TEST_CONCURRENCY_ROUNDS_PER_THREAD", 3)
    conc_timeout_s = _env_float("TEST_CONCURRENCY_TIMEOUT_S", 300.0)
    long_run_seconds = _env_int("TEST_LONG_RUN_SECONDS", 1)
    long_run_interval_s = _env_float("TEST_LONG_RUN_INTERVAL_S", 1.0)

    with DualWriter(report_path) as w:
        runner = TestRunner(w)

        def _log_env() -> None:
            w.write_line(f"BASE_URL={base_url}")
            w.write_line(f"TEST_IMG_DIR={test_img_dir}")
            w.write_line(f"REPORT={report_path}")
            w.write_line(f"single_images={n_single} batch_images={n_batch}")
            w.write_line(f"latency_rounds={latency_rounds} concurrency_levels={concurrency_levels}")
            if long_run_seconds > 0:
                w.write_line(f"long_run_seconds={long_run_seconds} interval={long_run_interval_s}")

        runner.run("ENV 基本信息", _log_env)

        imgs_all = _iter_images(test_img_dir) if test_img_dir.exists() else []
        if not imgs_all:
            w.write_line(f"ERROR: No images found in {test_img_dir}")
            return 2

        imgs_single = imgs_all[: max(1, n_single)]
        imgs_batch = imgs_all[: max(1, min(n_batch, len(imgs_all)))]

        def t11_health_ok() -> None:
            code, data = _http_get_json(health_url, timeout_s=10)
            assert code == 200, f"health status_code={code}"
            _assert_has_keys(data, ("status", "models_loaded", "models_failed", "gpu_state", "memory_ratio"))
            assert data["status"] == "healthy", f"health status={data.get('status')}"
            assert isinstance(data["models_loaded"], int), "models_loaded must be int"
            assert data["models_loaded"] >= 0, "models_loaded must be >= 0"

        runner.run("T1.1 /health 正常", t11_health_ok)

        def t12_predict_single() -> None:
            payload = _build_payload(imgs_single)
            code, data, body = _http_post_json(predict_url, payload, timeout_s=60)
            assert code == 200, f"predict status_code={code} body={body[:200]}"
            _assert_predict_response_shape(data)
            assert len(data["results"]) == len(imgs_single), "results length mismatch"
            for it in data["results"]:
                _assert_one_image_result_shape(it, expected_total_models=data["total_models"])

        runner.run("T1.2 /predict 单图/少量图", t12_predict_single)

        def t12_predict_batch() -> None:
            payload = _build_payload(imgs_batch)
            code, data, body = _http_post_json(predict_url, payload, timeout_s=180)
            assert code == 200, f"predict status_code={code} body={body[:200]}"
            _assert_predict_response_shape(data)
            assert len(data["results"]) == len(imgs_batch), "results length mismatch"
            for it in data["results"]:
                _assert_one_image_result_shape(it, expected_total_models=data["total_models"])

        runner.run("T1.2 /predict 批量推理", t12_predict_batch)

        def t13_empty_images_400() -> None:
            code, data, body = _http_post_json(predict_url, {"images": []}, timeout_s=10)
            assert code == 400, f"expected 400, got {code} body={body[:200]} json={data}"

        runner.run("T1.3 /predict 空图片列表 400", t13_empty_images_400)

        def t13_invalid_base64_tolerant() -> None:
            valid_b64, valid_md5 = _encode_image_b64(imgs_single[0])
            payload = {
                "images": [
                    {"image_path": "valid", "metadata_md5": valid_md5, "metadata_base64": valid_b64},
                    {"image_path": "invalid", "metadata_md5": "x", "metadata_base64": "not_image!!!"},
                ]
            }
            code, data, body = _http_post_json(predict_url, payload, timeout_s=120)
            assert code == 200, f"predict status_code={code} body={body[:200]}"
            _assert_predict_response_shape(data)
            results = data.get("results") or []
            assert len(results) == 2, f"expected 2 results, got {len(results)}"
            by_path = {x.get("image_path"): x for x in results}
            assert "valid" in by_path and "invalid" in by_path, "missing image result"
            assert by_path["invalid"].get("error_msg"), "invalid image should have error_msg"
            _assert_one_image_result_shape(by_path["valid"], expected_total_models=data["total_models"])

        runner.run("T1.3 /predict 无效Base64 容错", t13_invalid_base64_tolerant)

        def t14_response_fields_strict() -> None:
            payload = _build_payload(imgs_single)
            code, data, body = _http_post_json(predict_url, payload, timeout_s=60)
            assert code == 200, f"predict status_code={code} body={body[:200]}"
            _assert_predict_response_shape(data)
            for it in data["results"]:
                _assert_has_keys(it, ("image_path", "metadata_md5", "predictions", "boxes_info"))
                assert "error_msg" in it, "missing key: error_msg"

        runner.run("T1.4 结果结构与字段", t14_response_fields_strict)

        def t21_latency_stats() -> None:
            payload = _build_payload(imgs_batch)
            latencies: List[float] = []
            server_times: List[float] = []
            for _ in range(max(1, latency_rounds)):
                st = time.time()
                code, data, body = _http_post_json(predict_url, payload, timeout_s=float(latency_timeout_s))
                elapsed = time.time() - st
                assert code == 200, f"predict status_code={code} body={body[:200]}"
                _assert_predict_response_shape(data)
                latencies.append(float(elapsed))
                server_times.append(float(data.get("processing_time") or 0.0))

            w.write_line(
                "LATENCY "
                f"batch_images={len(imgs_batch)} rounds={len(latencies)} "
                f"mean={sum(latencies)/len(latencies):.3f}s "
                f"p50={_percentile(latencies, 50):.3f}s "
                f"p95={_percentile(latencies, 95):.3f}s "
                f"p99={_percentile(latencies, 99):.3f}s "
                f"server_mean={sum(server_times)/len(server_times):.3f}s"
            )
            mean = sum(latencies) / len(latencies)
            if mean > 0:
                w.write_line(f"THROUGHPUT mean_images_per_s={len(imgs_batch)/mean:.2f}")

        runner.run("T2.1 延迟统计", t21_latency_stats)

        def _concurrency_once(n_concurrent: int, rounds_per_thread: int) -> Tuple[float, int, int, List[float]]:
            payload = _build_payload(imgs_single)
            latencies: List[float] = []
            errors = 0

            def _one_worker() -> Tuple[int, List[float]]:
                local_lat: List[float] = []
                local_err = 0
                for _ in range(rounds_per_thread):
                    st = time.time()
                    try:
                        code, data, _ = _http_post_json(predict_url, payload, timeout_s=float(conc_timeout_s))
                        local_lat.append(time.time() - st)
                        if code != 200:
                            local_err += 1
                        else:
                            _assert_predict_response_shape(data)
                    except Exception:
                        local_lat.append(time.time() - st)
                        local_err += 1
                return local_err, local_lat

            total_req = n_concurrent * rounds_per_thread
            st_all = time.time()
            with ThreadPoolExecutor(max_workers=n_concurrent) as pool:
                futs = [pool.submit(_one_worker) for _ in range(n_concurrent)]
                for f in as_completed(futs):
                    e, lats = f.result()
                    errors += int(e)
                    latencies.extend(lats)
            elapsed = time.time() - st_all
            return elapsed, total_req, errors, latencies

        def t22_concurrency() -> None:
            for c in concurrency_levels:
                if c <= 0:
                    continue
                elapsed, total_req, errors, latencies = _concurrency_once(c, max(1, conc_rounds_per_thread))
                qps = total_req / elapsed if elapsed > 0 else 0.0
                w.write_line(
                    "CONCURRENCY "
                    f"concurrent={c} total_req={total_req} elapsed={elapsed:.2f}s qps={qps:.2f} "
                    f"errors={errors} err_rate={errors/total_req:.2%} "
                    f"p50={_percentile(latencies, 50):.3f}s p95={_percentile(latencies, 95):.3f}s"
                )
                assert errors == 0, f"concurrency={c} errors={errors}/{total_req}"

        runner.run("T2.2 并发吞吐", t22_concurrency)

        def t31_reliability_short_run() -> None:
            if long_run_seconds <= 0:
                w.write_line("SKIP: TEST_LONG_RUN_SECONDS <= 0")
                return

            payload = _build_payload(imgs_single)
            end_ts = time.time() + float(long_run_seconds)
            total = 0
            errors = 0
            latencies: List[float] = []

            while time.time() < end_ts:
                st = time.time()
                try:
                    code, data, _ = _http_post_json(predict_url, payload, timeout_s=float(conc_timeout_s))
                    latencies.append(time.time() - st)
                    total += 1
                    if code != 200:
                        errors += 1
                    else:
                        _assert_predict_response_shape(data)
                except Exception:
                    latencies.append(time.time() - st)
                    total += 1
                    errors += 1
                time.sleep(max(0.0, float(long_run_interval_s)))

            w.write_line(
                "LONG_RUN "
                f"seconds={long_run_seconds} total={total} errors={errors} err_rate={errors/max(1,total):.2%} "
                f"mean={sum(latencies)/max(1,len(latencies)):.3f}s p95={_percentile(latencies,95):.3f}s"
            )
            assert errors == 0, f"long run errors={errors}/{total}"

        runner.run("T3.3 长稳测试(可选)", t31_reliability_short_run)

        runner.summary()
        w.write_line("")
        w.write_line(f"REPORT_SAVED: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
