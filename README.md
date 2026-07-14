# sc_imgcls_server

面向视觉场景的推理服务（FastAPI），支持按“省份（province）”路由加载/管理多套模型，并对昇腾 NPU（CANN/torch-npu）环境做了兼容处理。

## 功能特性

- 多省份路由：`/predict/{province}`，province 来自各模型配置里的 `source`
- 多后端加载
  - `backend=yolo`：Ultralytics YOLO（`.pt`）
  - `backend=yolov5`：YOLOv5（`.pt`，支持从本地 repo 加载）
  - `backend=mmdet`：ONNXRuntime（优先 CANNExecutionProvider，失败回退 CPU）
  - `backend=yolo_onnx`：YOLO ONNX（优先 CANNExecutionProvider，失败回退 CPU）
- NPU 兼容性增强
  - 规避 `aclInit()` 重复初始化冲突（ONNX CANN provider 与 torch_npu 的初始化顺序问题）
  - 可选 NMS CPU fallback（降低 torchvision NMS 在 NPU 上不支持/异常时的风险）
- 统一请求格式：base64 图像输入，返回每张图的多模型结果与框信息

## 目录结构

```
sc_imgcls_server/
  om_server.py               # 入口：启动 uvicorn + FastAPI
  service.py                 # FastAPI 路由与并发/线程池管理
  inference.py               # 解码、预处理、后处理、NMS
  model_config.py            # 解析 *.yaml -> ModelSpec
  model_manager.py           # 加载模型（pt/onnx），按省份分组
  settings.py                # 环境变量配置（支持 .env）
  schemas.py                 # 请求/响应 Pydantic schema
  runtime.py                 # NPU/Ultralytics/torch.load 兼容补丁
  test_pt_server.py          # 测试客户端（请求 /provinces 与 /predict）
  docker-compose.yml         # NPU 容器启动示例
  start.sh                   # 容器内启动脚本（默认 MODELS_CONFIG=./sc_modelfile）
  sc_modelfile/              # 省份模型目录（默认被 .gitignore 忽略，不随代码提交）
```

## 快速开始（本机/CPU 或 CUDA）

1) 安装依赖

```bash
pip install -r requirements.txt
```

2) 准备模型配置目录

默认从 `.env` 读取 `MODELS_CONFIG=./sc_modelfile`。你需要在本地准备该目录（该目录通常不提交到 Git）：

```
sc_modelfile/
  anhui/
    models.yaml
    xxx.pt
  hunan/
    models.yaml
    xxx.onnx
```

3) 启动服务

```bash
python om_server.py --models-config ./sc_modelfile --host 0.0.0.0 --port 8005
```

4) 健康检查
- `GET http://127.0.0.1:8005/health`

- `GET http://127.0.0.1:8005/provinces`
5) 调用推理

```bash
python test_pt_server.py
```

也可以用最小 Python 请求示例（单图）：

```python
import base64
import hashlib
import requests

img_path = "demo.jpg"
with open(img_path, "rb") as f:
    b = f.read()

payload = {
    "images": [
        {
            "image_path": img_path,
            "metadata_md5": hashlib.md5(b).hexdigest(),
            "metadata_base64": base64.b64encode(b).decode("utf-8"),
        }
    ]
}

resp = requests.post("http://127.0.0.1:8005/predict/anhui", json=payload, timeout=60)
print(resp.status_code)
print(resp.json())
```

## 配置说明（.env）

项目根目录提供了 `.env` 示例，包含以下关键项：

- `MODELS_CONFIG`：模型配置（支持目录或单个 yaml 文件）
- `DEVICE_PREFERENCE`：设备偏好顺序（例如 `npu,cuda,cpu`）
- `BATCH_SIZE` / `MAX_INFLIGHT_BATCHES`：服务端批处理与并发
- `CONF_THRES` / `IOU_THRES`：默认阈值（可被 yaml 覆盖）
- `ENABLE_WARMUP`：启动时对模型预热
- `ENABLE_NPU_NMS_CPU_FALLBACK`：NPU NMS 兼容开关

## models.yaml 格式

每个省份目录下可以放一个或多个 `*.yaml`（会递归扫描）。每个 yaml 的 `models` 列表中定义模型：

```yaml
models:
  - model_id: "021_tdhj_xxsgwpyh_ttj"
    backend: "yolo"
    source: "anhui"
    weights_path: "./021_tdhj_xxsgwpyh_ttj/021_tdhj_xxsgwpyh_ttj.pt"
    input_size: [640, 640]
    default_thresholds:
      score: 0.65
      iou: 0.45
    labels: ["person", "car"]
    class_map:
      person: "person"
      car: "vehicle"
```

字段要点：

- `source`：省份名（对应路由 `/predict/{province}` 的 `{province}`）
- `backend`：`yolo` / `yolov5` / `mmdet` / `yolo_onnx`
- `weights_path`：权重路径（支持相对路径与绝对路径）
- `labels` / `class_map`：可选的类别白名单与映射

## Docker / NPU 运行

仓库提供 `docker-compose.yml` 与 `start.sh` 示例，用于在昇腾环境中启动服务：

```bash
docker compose up -d
```

容器内默认：

- `MODELS_CONFIG=./sc_modelfile`
- 服务端口：`8005`

建议通过 volume 将实际的 `sc_modelfile/`（模型权重与 yaml）挂载到容器内 `/workspace/sc_modelfile`。

## Git 提交说明

出于仓库体积与敏感资源考虑，默认 `.gitignore` 会忽略 `sc_modelfile/*/`（各省份模型目录）。如需提交某些配置文件，可在 `.gitignore` 中对 `models.yaml` 做反向规则保留。 
