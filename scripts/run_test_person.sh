#!/usr/bin/env bash
# Test günü tek komut üretici (`ortak_sozlesme.md` §5):
# Kullanım:
#   bash scripts/run_test_person.sh data/kisi_01 kisi1 http://127.0.0.1:8000

set -euo pipefail

IN_DIR="${1:?Kullanım: run_test_person.sh <foto_klasoru> <kisi_etiketi> [sunucu_url]}"
TAG="${2:-kisi1}"
SERVER_URL="${3:-http://127.0.0.1:8000}"
OUT_DIR="out/deliverables/${TAG}"
mkdir -p "$OUT_DIR"

pick_file() {
  for cand in "$@"; do
    for ext in jpg jpeg png heic JPG JPEG PNG HEIC; do
      if [[ -f "${IN_DIR}/${cand}.${ext}" ]]; then
        echo "${IN_DIR}/${cand}.${ext}"
        return 0
      fi
    done
  done
  return 1
}

FRONT="$(pick_file on front 00_on 90)"
R45="$(pick_file sag45 right45 r45 01_sag45 135)"
L45="$(pick_file sol45 left45 l45 02_sol45 45)"
R90="$(pick_file sag90 right90 r90 03_sag90 180 || true)"
L90="$(pick_file sol90 left90 l90 04_sol90 0 || true)"
VID=""
for vext in mp4 mov MP4 MOV; do
  if [[ -f "${IN_DIR}/video.${vext}" ]]; then
    VID="${IN_DIR}/video.${vext}"
    break
  fi
done

CURL_ARGS=(-F "front=@${FRONT}" -F "right45=@${R45}" -F "left45=@${L45}")
[[ -n "$R90" ]] && CURL_ARGS+=(-F "right90=@${R90}")
[[ -n "$L90" ]] && CURL_ARGS+=(-F "left90=@${L90}")
[[ -n "$VID" ]] && CURL_ARGS+=(-F "video=@${VID}")

echo "[${TAG}] Yükleniyor -> ${SERVER_URL}/api/reconstruct"
JOB_ID="$(curl -fsS -X POST "${SERVER_URL}/api/reconstruct" "${CURL_ARGS[@]}" | python3 -c "import json,sys; print(json.load(sys.stdin)['job_id'])")"
echo "[${TAG}] job_id=${JOB_ID}"

while true; do
  STATUS_JSON="$(curl -fsS "${SERVER_URL}/api/jobs/${JOB_ID}")"
  STATUS="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d['status'])" "$STATUS_JSON")"
  STAGE="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('stage',''))" "$STATUS_JSON")"
  ELAPSED="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('elapsed_s',0))" "$STATUS_JSON")"
  echo "  [${TAG}] status=${STATUS} stage=${STAGE} elapsed=${ELAPSED}s"
  if [[ "$STATUS" == "done" ]]; then
    break
  elif [[ "$STATUS" == "error" ]]; then
    echo "[HATA] ${STATUS_JSON}" >&2
    exit 1
  fi
  sleep 1
done

curl -fsS "${SERVER_URL}/api/jobs/${JOB_ID}/model.glb" -o "${OUT_DIR}/${TAG}_before.glb"
cat > "${OUT_DIR}/${TAG}_changes.json" <<EOF
{
  "version": 1,
  "model": "${TAG}_before.glb",
  "units": {"length": "mm", "angle": "deg"},
  "changes": [],
  "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF

ls -lh "${OUT_DIR}/${TAG}_before.glb" "${OUT_DIR}/${TAG}_changes.json"
echo "[${TAG}] TAMAMLANDI."
