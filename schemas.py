from typing import List, Optional

from pydantic import BaseModel, Field


class ImageItem(BaseModel):
    image_path: str = Field(..., description="图片唯一标识路径")
    metadata_md5: str = Field(..., description="图片MD5校验值")
    metadata_base64: str = Field(..., description="Base64编码的图片数据")


class PredictRequest(BaseModel):
    images: List[ImageItem]


class BoxInfo(BaseModel):
    model_path: str
    boxes: List[List[float]]
    confidences: List[float]
    class_names: List[str]
    error_msg: Optional[str] = None


class ImageResult(BaseModel):
    image_path: str
    metadata_md5: str
    predictions: List[str]
    boxes_info: List[BoxInfo]
    error_msg: Optional[str] = None


class PredictResponse(BaseModel):
    status: str
    results: List[ImageResult]
    total_models: int
    processing_time: float
    valid_image_count: int
    final_batch_size: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: int
    models_failed: int
    gpu_state: str
    memory_ratio: float

