import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException


from inference import process_batch_pipeline
from logging_setup import setup_logging
from model_manager import ModelManager
from runtime import (
    apply_ascend_env_defaults,
    apply_ultralytics_npu_patch,
    apply_npu_nms_cpu_fallback,
    apply_torch_load_patch,
    detect_device,
    get_npu_memory_ratio,
    register_mmengine_safe_globals,
    register_numpy_safe_globals,
    register_python_builtin_safe_globals,
    register_ultralytics_safe_globals,
)
from schemas import HealthResponse, PredictRequest, PredictResponse
from settings import get_settings


def _thread_specific_npu_setup() -> None:
    try:
        import torch
        if hasattr(torch, "npu") and torch.npu.is_available():
            import os
            idx_raw = os.getenv("NPU_THREAD_DEVICE_INDEX", "0")
            try:
                idx = int(str(idx_raw).strip())
            except Exception:
                idx = 0
            torch.npu.set_device(idx)
    except Exception:
        pass


class InferenceService:
    def __init__(self):
        self.settings = get_settings()
        self.logger = setup_logging(self.settings.log_level, self.settings.log_file_path)

        apply_ascend_env_defaults()
        apply_torch_load_patch(self.settings.allow_unsafe_torch_load)

        register_ultralytics_safe_globals(self.logger)
        register_mmengine_safe_globals(self.logger)
        register_numpy_safe_globals(self.logger)
        register_python_builtin_safe_globals(self.logger)

        self.device = detect_device(self.settings.device_preference, self.logger)
        self.logger.info(f"使用计算设备: {self.device}")

        if self.device.startswith("npu"):
            apply_npu_nms_cpu_fallback(self.settings.enable_npu_nms_cpu_fallback, self.logger)
            apply_ultralytics_npu_patch(self.logger)

        max_workers = self.settings.cpu_gpu_max_workers
        if self.device.startswith("npu"):
            max_workers = self.settings.npu_max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers, initializer=_thread_specific_npu_setup)

        self.model_manager = ModelManager(self.settings, self.logger)
        self.model_manager.load(self.device)

        self.is_ready = True

    def close(self) -> None:
        try:
            self.executor.shutdown(wait=True)
        except Exception:
            pass


service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = InferenceService()
    yield
    service.close()


app = FastAPI(lifespan=lifespan, title="YOLO Inference Service")


@app.post("/predict/{province}", response_model=PredictResponse)
async def predict(province: str, req: PredictRequest):
    if service is None or not service.is_ready:
        raise HTTPException(status_code=503, detail="Service not ready")

    province_models = service.model_manager.models_by_province.get(province)
    if not province_models:
        raise HTTPException(
            status_code=404,
            detail=f"Province '{province}' not found. Available: {list(service.model_manager.models_by_province.keys())}",
        )

    if not req.images:
        raise HTTPException(status_code=400, detail="Empty image list")

    if len(req.images) > service.settings.max_request_images:
        raise HTTPException(
            status_code=413,
            detail=f"Too many images: {len(req.images)}, max={service.settings.max_request_images}",
        )

    start_time = time.time()
    total_images = len(req.images)

    sem = asyncio.Semaphore(max(1, service.settings.max_inflight_batches))

    async def run_one_batch(batch_slice):
        await sem.acquire()
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                service.executor,
                process_batch_pipeline,
                batch_slice,
                province_models,
                service.device,
            )
        finally:
            sem.release()

    batch_tasks = []
    for i in range(0, total_images, service.settings.batch_size):
        batch_slice = req.images[i : i + service.settings.batch_size]
        batch_tasks.append(asyncio.create_task(run_one_batch(batch_slice)))

    timeout_s = service.settings.predict_timeout_s
    if timeout_s <= 0:
        all_batch_results = await asyncio.gather(*batch_tasks)
    else:
        done, pending = await asyncio.wait(batch_tasks, timeout=timeout_s)
        if pending:
            raise HTTPException(status_code=504, detail=f"Predict timeout after {timeout_s}s")
        all_batch_results = [t.result() for t in batch_tasks if t in done]

    all_results = []
    valid_count = 0
    for batch_res in all_batch_results:
        for res in batch_res:
            all_results.append(res)
            if not res.error_msg:
                valid_count += 1

    try:
        import torch
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.empty_cache()
    except Exception:
        pass

    total_time = time.time() - start_time
    return PredictResponse(
        status="completed",
        results=all_results,
        total_models=len(province_models),
        processing_time=total_time,
        valid_image_count=valid_count,
        final_batch_size=service.settings.batch_size,
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    if service is None or not service.is_ready:
        raise HTTPException(status_code=503, detail="Initializing")

    memory_ratio = 0.0
    gpu_state = "NORMAL"
    if service.device.startswith("npu"):
        memory_ratio = get_npu_memory_ratio(service.device)
        if memory_ratio > 0.95:
            gpu_state = "OVERLOAD"

    return HealthResponse(
        status="healthy",
        models_loaded=len(service.model_manager.models),
        models_failed=len(service.model_manager.failed_models),
        gpu_state=gpu_state,
        memory_ratio=round(memory_ratio, 4),
    )


@app.get("/provinces")
async def list_provinces():
    if service is None or not service.is_ready:
        raise HTTPException(status_code=503, detail="Service not ready")
    return {
        "provinces": {
            p: len(models) for p, models in service.model_manager.models_by_province.items()
        }
    }
