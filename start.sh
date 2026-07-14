#!/bin/sh
# ==========================================
# NPU 推理服务启动脚本（4 个独立服务）
# 每个进程加载 sc_modelfile 下所有 yaml，通过 /predict/{province} 路由
# ==========================================

cd "$(dirname "$0")" || exit 1

export PYTHONUNBUFFERED=1
export LOG_TO_STDOUT=${LOG_TO_STDOUT:-1}
export MODELS_CONFIG=./sc_modelfile
export GATEWAY_PORT=${GATEWAY_PORT:-8005}

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    . /usr/local/Ascend/ascend-toolkit/set_env.sh
    echo "✅ Sourced ascend-toolkit/set_env.sh"
elif [ -f /usr/local/Ascend/driver/bin/setenv.bash ]; then
    . /usr/local/Ascend/driver/bin/setenv.bash
    echo "✅ Sourced driver/bin/setenv.bash"
else
    echo "⚠️ Warning: No Ascend env script found!"
fi

export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/lib:/usr/lib:$LD_LIBRARY_PATH
export ASCEND_OPP_PATH=/usr/local/Ascend/ascend-toolkit/latest/opp

echo "🔍 Checking NPU visibility..."
npu-smi info || echo "❌ npu-smi command failed or not found"

BASE_DIR="$(pwd)"
MODEL_DIR="${BASE_DIR}/sc_modelfile"

echo "📁 Model config directory: ${MODEL_DIR}"

wait_health() {
    port="$1"
    timeout_s="${2:-240}"
    start_ts="$(date +%s 2>/dev/null || echo 0)"
    while :; do
        CHECK_PORT="${port}" python - <<'PY'
import json
import os
import sys
import urllib.request

port = os.environ.get("CHECK_PORT", "").strip()
url = f"http://127.0.0.1:{port}/health"
try:
    with urllib.request.urlopen(url, timeout=2) as r:
        data = json.loads(r.read().decode("utf-8", errors="ignore") or "{}")
    if str(data.get("status")) == "healthy":
        sys.exit(0)
except Exception:
    pass
sys.exit(1)
PY
        ok=$?
        if [ "$ok" -eq 0 ]; then
            echo "✅ /health ready on port ${port}"
            return 0
        fi

        now_ts="$(date +%s 2>/dev/null || echo 0)"
        if [ "$start_ts" -ne 0 ] && [ "$now_ts" -ne 0 ]; then
            elapsed=$((now_ts - start_ts))
            if [ "$elapsed" -ge "$timeout_s" ]; then
                echo "⚠️ /health timeout on port ${port} after ${timeout_s}s"
                return 1
            fi
        fi
        sleep 2
    done
}

# 启动 4 个独立服务，每个加载 sc_modelfile 下所有 yaml
echo "🚀 Starting service on port 8005..."
python om_server.py --models-config "${MODEL_DIR}" --host 0.0.0.0 --port 8005 &
echo "   pid=$! port=8005"



echo ""
echo "✅ Service started."
echo "   API: http://127.0.0.1:8005/predict/{province}"
echo "   Health: http://127.0.0.1:8005/health"
echo "   Provinces: http://127.0.0.1:8005/provinces"
echo ""

# 等待服务初始化
echo "⏳ Waiting for /health to become ready..."
wait_health 8005 300 || true
echo "✅ Wait complete."

# 执行测试脚本
if [ -f "test_pt_server.py" ]; then
    echo "🧪 Running test client: test_pt_server.py"
    python -u test_pt_server.py
    echo "✅ Test completed."
else
    echo "⚠️ Warning: test_pt_server.py not found, skipping test."
fi

# 捕获信号，优雅关闭
cleanup() {
    echo ""
    echo "🛑 Shutting down all services..."
    killall om_server.py 2>/dev/null || true
    wait 2>/dev/null
    echo "✅ All services stopped."
}
trap cleanup INT TERM

wait
