#!/usr/bin/env bash
# Bulut (Kaggle / Colab) Test Günü Başlatıcısı:
#   GPU İşçisi (:8001, sıcak B-V) + Ürün Sunucusu (:8000, FastAPI + web/dist) + cloudflared tüneli
# Kullanım:
#   bash core_b/start_colab_server.sh b-v
#   bash core_b/start_colab_server.sh b-p

set -uo pipefail

MODE="${1:-b-v}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${HACK_ENV_PREFIX:-/opt/p3dmm}"
PY_BIN="${ENV_PREFIX}/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
  PY_BIN="$(command -v python3)"
fi
LOG_DIR="${REPO_ROOT}/.cache/logs"
mkdir -p "$LOG_DIR"

echo "================================================================"
echo "[Başlatıcı] REPO=${REPO_ROOT} | MODE=${MODE} | PY=${PY_BIN}"
echo "================================================================"

# [0/3] Web arayüzü (web/dist): önce npm ile güncel derlemeyi dene, olmazsa dataset yedeğinden kopyala
NEED_WEB=0
if [[ ! -f "${REPO_ROOT}/web/dist/index.html" ]]; then
  NEED_WEB=1
elif [[ "${REPO_ROOT}/web/src/main.js" -nt "${REPO_ROOT}/web/dist/index.html" ]]; then
  NEED_WEB=1
fi

if [[ "$NEED_WEB" -eq 1 ]]; then
  BUILD_OK=0
  if command -v npm >/dev/null 2>&1; then
    echo "[0/3] Güncel web arayüzü derleniyor (Node: $(node -v 2>/dev/null || echo '?'))..."
    if (cd "${REPO_ROOT}/web" && ([[ -d node_modules ]] || npm install --no-audit --no-fund) && npm run build) > "${LOG_DIR}/web_build.log" 2>&1; then
      BUILD_OK=1
      echo "      web/dist başarıyla derlendi."
    else
      echo "      [UYARI] npm build başarısız oldu (eski Node olabilir), yedek web_dist kopyalanıyor..."
      tail -n 10 "${LOG_DIR}/web_build.log" || true
    fi
  fi
  if [[ "$BUILD_OK" -eq 0 ]]; then
    if [[ -n "${HACK_DRIVE_ROOT:-}" && -f "${HACK_DRIVE_ROOT}/web_dist/dist/index.html" ]]; then
      rm -rf "${REPO_ROOT}/web/dist" && cp -r "${HACK_DRIVE_ROOT}/web_dist/dist" "${REPO_ROOT}/web/dist"
      echo "      web/dist yedekten kopyalandı (${HACK_DRIVE_ROOT}/web_dist/dist)."
    elif [[ -n "${HACK_DRIVE_ROOT:-}" && -f "${HACK_DRIVE_ROOT}/web_dist/index.html" ]]; then
      rm -rf "${REPO_ROOT}/web/dist" && cp -r "${HACK_DRIVE_ROOT}/web_dist" "${REPO_ROOT}/web/dist"
      echo "      web/dist yedekten kopyalandı (${HACK_DRIVE_ROOT}/web_dist)."
    else
      echo "      [UYARI] web/dist bulunamadı — API yine de çalışacaktır."
    fi
  fi
fi

# Eski kalan süreçleri temizle
pkill -f "core_b.worker" 2>/dev/null || true
pkill -f "product.server" 2>/dev/null || true
sleep 1

echo "[1/3] Plan B GPU işçisi (:8001, mod=${MODE}) başlatılıyor (ön yükleme ~30 sn)..."
PRELOAD_FLAG=""
if [[ "$MODE" == "b-v" ]]; then
  PRELOAD_FLAG="--preload"
fi
PYTHONPATH="$REPO_ROOT" "$PY_BIN" -u -m core_b.worker \
  --host 127.0.0.1 --port 8001 --mode "$MODE" $PRELOAD_FLAG \
  --flame-dir "${REPO_ROOT}/assets/flame" \
  > "${LOG_DIR}/worker.log" 2>&1 &
WORKER_PID=$!

WORKER_OK=0
for _ in $(seq 1 120); do
  if ! kill -0 "$WORKER_PID" 2>/dev/null; then
    echo "[HATA] GPU işçisi erken kapandı! worker.log:"
    tail -n 40 "${LOG_DIR}/worker.log" || true
    exit 1
  fi
  if curl -fsS http://127.0.0.1:8001/health >/dev/null 2>&1; then
    echo "      GPU işçisi hazır: $(curl -fsS http://127.0.0.1:8001/health)"
    WORKER_OK=1
    break
  fi
  sleep 1
done
if [[ "$WORKER_OK" -ne 1 ]]; then
  echo "[HATA] GPU işçisi 120 sn içinde yanıt vermedi! worker.log:"
  tail -n 40 "${LOG_DIR}/worker.log" || true
  exit 1
fi

echo "[2/3] Ürün sunucusu (:8000, FastAPI + web/dist) başlatılıyor..."
PYTHONPATH="$REPO_ROOT" "$PY_BIN" -u -m product.server \
  --host 0.0.0.0 --port 8000 --core "$MODE" \
  --tex-size 2048 \
  --worker-url "http://127.0.0.1:8001" \
  --flame-dir "${REPO_ROOT}/assets/flame" \
  > "${LOG_DIR}/server.log" 2>&1 &
SERVER_PID=$!

SERVER_OK=0
for _ in $(seq 1 45); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[HATA] Ürün sunucusu erken kapandı! server.log:"
    tail -n 40 "${LOG_DIR}/server.log" || true
    exit 1
  fi
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo "      Ürün sunucusu hazır: $(curl -fsS http://127.0.0.1:8000/api/health)"
    SERVER_OK=1
    break
  fi
  sleep 1
done
if [[ "$SERVER_OK" -ne 1 ]]; then
  echo "[HATA] Ürün sunucusu 45 sn içinde yanıt vermedi! server.log:"
  tail -n 40 "${LOG_DIR}/server.log" || true
  exit 1
fi

echo "[3/3] cloudflared tüneli (--protocol http2) başlatılıyor..."
CF_BIN="$(command -v cloudflared 2>/dev/null || echo /tmp/cloudflared)"
if [[ ! -x "$CF_BIN" ]]; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o "$CF_BIN"
  chmod +x "$CF_BIN"
fi

pkill -f "cloudflared tunnel" 2>/dev/null || true
rm -f "${LOG_DIR}/cloudflared.log"
"$CF_BIN" tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8000 \
  > "${LOG_DIR}/cloudflared.log" 2>&1 &
CF_PID=$!

trap 'kill "$CF_PID" "$WORKER_PID" "$SERVER_PID" 2>/dev/null || true' EXIT

TUNNEL_URL=""
for _ in $(seq 1 30); do
  TUNNEL_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "${LOG_DIR}/cloudflared.log" 2>/dev/null | head -n 1 || true)"
  if [[ -n "$TUNNEL_URL" ]]; then
    break
  fi
  sleep 1
done

if [[ -n "$TUNNEL_URL" ]]; then
  echo "================================================================"
  echo "✅ CANLI UYGULAMA HAZIR! LAPTOP TARAYICISINDA BU ADRESİ AÇ:"
  echo "   ${TUNNEL_URL}"
  echo "================================================================"
  echo "${TUNNEL_URL}" > /tmp/planb_tunnel_url.txt
else
  echo "[UYARI] Cloudflare URL alınamadı! cloudflared.log:"
  tail -n 30 "${LOG_DIR}/cloudflared.log" || true
  exit 1
fi

# Tünel açık kaldığı sürece bekle (sunucu canlı istek loglarını akıt)
tail -f "${LOG_DIR}/server.log" "${LOG_DIR}/worker.log" &
TAIL_PID=$!
wait "$CF_PID"
kill "$TAIL_PID" 2>/dev/null || true
