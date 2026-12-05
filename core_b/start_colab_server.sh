#!/usr/bin/env bash
# Colab Test Günü Başlatıcısı: GPU işçisi (:8001) + Ürün Sunucusu (:8000) + cloudflared tüneli
# Kullanım:
#   bash core_b/start_colab_server.sh b-v
#   bash core_b/start_colab_server.sh b-p

set -euo pipefail

MODE="${1:-b-p}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${HACK_ENV_PREFIX:-/opt/p3dmm}"
LOG_DIR="${REPO_ROOT}/.cache/logs"
mkdir -p "$LOG_DIR"

echo "[1/3] Plan B GPU işçisi (:8001, mod=${MODE}) başlatılıyor..."
PRELOAD_FLAG=""
if [[ "$MODE" == "b-v" ]]; then
  PRELOAD_FLAG="--preload"
fi
micromamba run -p "$ENV_PREFIX" python -m core_b.worker \
  --host 127.0.0.1 --port 8001 --mode "$MODE" $PRELOAD_FLAG \
  --flame-dir "${REPO_ROOT}/assets/flame" \
  > "${LOG_DIR}/worker.log" 2>&1 &
WORKER_PID=$!

# İşçi hazır olana kadar bekle (ön yüklemede ~60 sn sürebilir)
for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8001/health >/dev/null 2>&1; then
    echo "      GPU işçisi hazır: $(curl -fsS http://127.0.0.1:8001/health)"
    break
  fi
  sleep 1
done

echo "[2/3] Ürün sunucusu (:8000, FastAPI + web/dist) başlatılıyor..."
PYTHONPATH="$REPO_ROOT" python3 -m product.server \
  --host 0.0.0.0 --port 8000 --core "$MODE" \
  --tex-size 2048 \
  --worker-url "http://127.0.0.1:8001" \
  --flame-dir "${REPO_ROOT}/assets/flame" \
  > "${LOG_DIR}/server.log" 2>&1 &
SERVER_PID=$!

for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo "      Ürün sunucusu hazır: $(curl -fsS http://127.0.0.1:8000/api/health)"
    break
  fi
  sleep 1
done

echo "[3/3] cloudflared tüneli başlatılıyor..."
if ! command -v cloudflared >/dev/null 2>&1; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

trap 'kill "$WORKER_PID" "$SERVER_PID" 2>/dev/null || true' EXIT
echo "================================================================"
echo "Aşağıdaki https://*.trycloudflare.com adresini laptop tarayıcısında açın:"
echo "================================================================"
cloudflared tunnel --url http://127.0.0.1:8000
