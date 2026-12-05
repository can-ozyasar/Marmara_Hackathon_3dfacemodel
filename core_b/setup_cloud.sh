#!/usr/bin/env bash
# Plan B Birleşik Bulut Kurulum Betiği (Colab A100/L4/T4 + Kaggle T4 x2)
# Kullanım:
#   bash core_b/setup_cloud.sh                    # B-P (Pixel3DMM) kurulumu + smoke test
#   bash core_b/setup_cloud.sh --with-bv          # B-P + B-V (VGGTFace) eklentisi
#   bash core_b/setup_cloud.sh --pack             # /opt/p3dmm ortamını Drive'a paketle
#   bash core_b/setup_cloud.sh --restore          # Drive'daki env_p3dmm.tgz'den hızlı geri aç (<10 dk)
#
# Ortam değişkenleri (isteğe bağlı):
#   HACK_DRIVE_ROOT   (varsayılan: /content/drive/MyDrive/hack veya /kaggle/input/hack-assets)
#   HACK_WORK_ROOT    (varsayılan: /content/p3dmm_work veya /kaggle/working/p3dmm_work)
#   HACK_ENV_PREFIX   (varsayılan: /opt/p3dmm)

set -euo pipefail

WITH_BV=0
DO_PACK=0
DO_RESTORE=0
SKIP_SMOKE=0

for arg in "$@"; do
  case "$arg" in
    --with-bv) WITH_BV=1 ;;
    --pack) DO_PACK=1 ;;
    --restore) DO_RESTORE=1 ;;
    --skip-smoke) SKIP_SMOKE=1 ;;
    *)
      echo "[HATA] Bilinmeyen argüman: $arg" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${HACK_ENV_PREFIX:-/opt/p3dmm}"

# Platform tespiti (Colab vs Kaggle vs genel Linux)
if [[ -d "/kaggle/working" ]]; then
  PLATFORM="kaggle"
  DEFAULT_DRIVE="/kaggle/input/hack-assets"
  DEFAULT_WORK="/kaggle/working/p3dmm_work"
elif [[ -d "/content" ]]; then
  PLATFORM="colab"
  DEFAULT_DRIVE="/content/drive/MyDrive/hack"
  DEFAULT_WORK="/content/p3dmm_work"
else
  PLATFORM="linux"
  DEFAULT_DRIVE="${REPO_ROOT}/.cache/hack"
  DEFAULT_WORK="${REPO_ROOT}/.cache/p3dmm_work"
fi

DRIVE_ROOT="${HACK_DRIVE_ROOT:-$DEFAULT_DRIVE}"
WORK_ROOT="${HACK_WORK_ROOT:-$DEFAULT_WORK}"
WEIGHTS_DIR="${DRIVE_ROOT}/weights"
THIRD_PARTY="${REPO_ROOT}/third_party"

mkdir -p "$WORK_ROOT/preprocessed" "$WORK_ROOT/tracking_output" "$THIRD_PARTY"

# Önbellekler Drive'da kalıcı (ağırlıklar bir kez iner); çalışma çıktıları hızlı yerel diskte
if [[ -d "$DRIVE_ROOT" && -w "$DRIVE_ROOT" ]]; then
  mkdir -p "${WEIGHTS_DIR}/torch" "${WEIGHTS_DIR}/hf" "${WEIGHTS_DIR}/flame" "${WEIGHTS_DIR}/p3dmm"
  export TORCH_HOME="${WEIGHTS_DIR}/torch"
  export HF_HOME="${WEIGHTS_DIR}/hf"
else
  mkdir -p "${WORK_ROOT}/cache/torch" "${WORK_ROOT}/cache/hf"
  export TORCH_HOME="${WORK_ROOT}/cache/torch"
  export HF_HOME="${WORK_ROOT}/cache/hf"
fi

# T4 (sm_75), A100 (sm_80), L4/3090 (sm_86/89+PTX) tek derlemede kapsanır
export TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX"
export FORCE_CUDA=1
export MAX_JOBS="${MAX_JOBS:-4}"

echo "================================================================"
echo "[Plan B Setup] Platform   : ${PLATFORM}"
echo "[Plan B Setup] Repo       : ${REPO_ROOT}"
echo "[Plan B Setup] Env Prefix : ${ENV_PREFIX}"
echo "[Plan B Setup] Drive/Data : ${DRIVE_ROOT}"
echo "[Plan B Setup] Work Root  : ${WORK_ROOT}"
echo "[Plan B Setup] TORCH_HOME : ${TORCH_HOME}"
echo "[Plan B Setup] HF_HOME    : ${HF_HOME}"
echo "================================================================"

install_micromamba() {
  if ! command -v micromamba >/dev/null 2>&1; then
    echo "[1/7] micromamba kuruluyor..."
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local bin/micromamba
  else
    echo "[1/7] micromamba zaten kurulu: $(command -v micromamba)"
  fi
}

restore_env_archive() {
  local archive="${DRIVE_ROOT}/env_p3dmm.tgz"
  if [[ ! -f "$archive" ]]; then
    echo "[HATA] Geri açılacak arşiv bulunamadı: ${archive}" >&2
    exit 1
  fi
  echo "[Restore] ${archive} -> /opt açılıyor..."
  rm -rf "$ENV_PREFIX"
  mkdir -p /opt
  tar -xzf "$archive" -C /opt
  echo "[Restore] Tamamlandı."
}

create_base_env() {
  if [[ -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "[2/7] Mevcut ortam kullanılıyor: ${ENV_PREFIX} (GCC 11 doğrulaması yapılıyor...)"
    micromamba install -y -p "$ENV_PREFIX" -c conda-forge "gcc_linux-64=11.*" "gxx_linux-64=11.*" || true
    return
  fi
  echo "[2/7] Python 3.9 + CUDA 11.8 + GCC 11 araç zinciri kuruluyor..."
  micromamba create -y -p "$ENV_PREFIX" \
    -c nvidia/label/cuda-11.8.0 -c conda-forge \
    python=3.9 \
    cuda-nvcc cuda-cudart-dev libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-cccl \
    "gcc_linux-64=11.*" "gxx_linux-64=11.*" ninja cmake git ffmpeg
  micromamba clean -a -y || true
}

install_bp_stack() {
  echo "[3/7] PyTorch (cu118), PyTorch3D ve nvdiffrast kuruluyor..."
  export CUDA_HOME="${ENV_PREFIX}"
  export PATH="${ENV_PREFIX}/bin:${PATH}"

  # CUDA 11.8 nvcc yalnız GCC <= 11 destekler; conda GCC 11 derleyicisini sabitle
  if [[ -x "${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-gcc" ]]; then
    export CC="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
    export NVCC_PREPEND_FLAGS="-ccbin ${CXX}"
  fi

  # PyTorch zaten kuruluysa atla
  if ! micromamba run -p "$ENV_PREFIX" python -c "import torch; assert '11.8' in (torch.version.cuda or '')" >/dev/null 2>&1; then
    micromamba run -p "$ENV_PREFIX" pip install --no-cache-dir \
      torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
      --index-url https://download.pytorch.org/whl/cu118
  fi

  micromamba run -p "$ENV_PREFIX" pip install --no-cache-dir \
    fvcore iopath cython wheel setuptools packaging

  if ! micromamba run -p "$ENV_PREFIX" python -c "import pytorch3d" >/dev/null 2>&1; then
    local pyt_ver
    pyt_ver="$(micromamba run -p "$ENV_PREFIX" python -c "import sys,torch; print(f'py3{sys.version_info.minor}_cu{torch.version.cuda.replace(\".\",\"\")}_pyt{torch.__version__.split(\"+\")[0].replace(\".\",\"\")}')")"
    echo "[PyTorch3D] Önceden derlenmiş wheel deneniyor (${pyt_ver})..."
    if ! micromamba run -p "$ENV_PREFIX" pip install --no-index --no-cache-dir pytorch3d \
      -f "https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/${pyt_ver}/download.html"; then
      echo "[PyTorch3D] Hazır wheel bulunamadı; GCC 11 + CUDA 11.8 ile kaynaktan derleniyor..."
      micromamba run -p "$ENV_PREFIX" pip install --no-build-isolation --no-cache-dir \
        "git+https://github.com/facebookresearch/pytorch3d.git@stable"
    fi
  fi

  if ! micromamba run -p "$ENV_PREFIX" python -c "import nvdiffrast.torch" >/dev/null 2>&1; then
    micromamba run -p "$ENV_PREFIX" pip install --no-build-isolation --no-cache-dir \
      "git+https://github.com/NVlabs/nvdiffrast.git"
  fi

  echo "[4/7] Pixel3DMM klonlanıyor ve SSH tuzakları yamalanıyor..."
  local p3_dir="${THIRD_PARTY}/pixel3dmm"
  if [[ ! -d "$p3_dir/.git" ]]; then
    git clone https://github.com/SimonGiebenhain/pixel3dmm.git "$p3_dir"
  fi
  echo "[Pixel3DMM] Commit: $(git -C "$p3_dir" rev-parse HEAD)"

  # Bilinen tuzak (§3.3): install_preprocessing_pipeline.sh içindeki SSH git URL'lerini HTTPS yap
  if [[ -f "${p3_dir}/install_preprocessing_pipeline.sh" ]]; then
    sed -i 's|git@github.com:|https://github.com/|g' "${p3_dir}/install_preprocessing_pipeline.sh"
  fi

  if [[ -f "${p3_dir}/requirements.txt" ]]; then
    micromamba run -p "$ENV_PREFIX" pip install --no-cache-dir -r "${p3_dir}/requirements.txt"
  fi
  micromamba run -p "$ENV_PREFIX" pip install --no-cache-dir -e "$p3_dir"

  # Plan B worker ve ortak yardımcılar için temel paketler
  micromamba run -p "$ENV_PREFIX" pip install --no-cache-dir \
    fastapi "uvicorn[standard]" python-multipart pillow pillow-heif \
    "numpy<2" "opencv-python-headless<4.12" "opencv-contrib-python<4.12" \
    scipy trimesh mediapipe pytest gdown

  echo "[5/7] ~/.config/pixel3dmm/.env yapılandırılıyor..."
  mkdir -p "${HOME}/.config/pixel3dmm"
  cat > "${HOME}/.config/pixel3dmm/.env" <<EOF
PIXEL3DMM_CODE_BASE=${p3_dir}
PIXEL3DMM_PREPROCESSED_DATA=${WORK_ROOT}/preprocessed
PIXEL3DMM_TRACKING_OUTPUT=${WORK_ROOT}/tracking_output
EOF

  # Yedek ağırlık ve FLAME dosyalarını bağla (varsa)
  link_weights_if_present "$p3_dir"
}

link_weights_if_present() {
  local p3_dir="$1"
  local mica_data="${p3_dir}/src/pixel3dmm/preprocessing/MICA/data"
  mkdir -p "${p3_dir}/pretrained_weights" "${mica_data}/FLAME2020/FLAME_masks" "${REPO_ROOT}/assets/flame"

  # Pixel3DMM pretrained ağırlıkları: önce Drive yedeği, yoksa Hugging Face (alexnasa/pixel3dmm — gdown kotası yok!)
  for ckpt in uv.ckpt normals.ckpt; do
    local dst="${p3_dir}/pretrained_weights/${ckpt}"
    if [[ -f "${WEIGHTS_DIR}/p3dmm/${ckpt}" && ! -e "$dst" ]]; then
      ln -sf "${WEIGHTS_DIR}/p3dmm/${ckpt}" "$dst"
      echo "[Link] ${ckpt} -> pretrained_weights/"
    elif [[ ! -e "$dst" ]]; then
      echo "[Download] alexnasa/pixel3dmm ${ckpt} indiriliyor..."
      micromamba run -p "$ENV_PREFIX" python -c "
from huggingface_hub import hf_hub_download
import shutil
p = hf_hub_download(repo_id='alexnasa/pixel3dmm', filename='${ckpt}')
shutil.copy2(p, '${dst}')
print('İndirildi:', '${dst}')
" || true
    fi
  done

  # FLAME dosyaları (hem assets/flame hem Pixel3DMM/MICA yollarına bağla)
  if [[ -d "${WEIGHTS_DIR}/flame" ]]; then
    for f in "${WEIGHTS_DIR}/flame"/*; do
      [[ -e "$f" ]] || continue
      local base
      base="$(basename "$f")"
      ln -sfn "$f" "${REPO_ROOT}/assets/flame/${base}"
      if [[ "$base" == "FLAME_masks.pkl" ]]; then
        ln -sfn "$f" "${mica_data}/FLAME2020/FLAME_masks/FLAME_masks.pkl"
      elif [[ "$base" == "FLAME2020" && -d "$f" ]]; then
        for sub in "$f"/*; do
          [[ -e "$sub" ]] && ln -sfn "$sub" "${mica_data}/FLAME2020/$(basename "$sub")"
        done
      elif [[ "$base" == "FLAME2023" && -d "$f" ]]; then
        mkdir -p "${mica_data}/FLAME2023"
        for sub in "$f"/*; do
          [[ -e "$sub" ]] && ln -sfn "$sub" "${mica_data}/FLAME2023/$(basename "$sub")"
        done
      fi
    done
    echo "[Link] FLAME dosyaları ${WEIGHTS_DIR}/flame kaynağından bağlandı."
  else
    echo "[UYARI] ${WEIGHTS_DIR}/flame bulunamadı. FLAME dosyalarını Drive'a koyup tekrar bağlayın."
  fi
}

install_bv_stack() {
  echo "[6/7] B-V (VGGTFace) eklentisi kuruluyor..."
  local vf_dir="${THIRD_PARTY}/vggtface"
  if [[ ! -d "$vf_dir/.git" ]]; then
    git clone https://github.com/grignarder/vggtface.git "$vf_dir"
  fi
  echo "[VGGTFace] Commit: $(git -C "$vf_dir" rev-parse HEAD)"

  # pyfacer (facer)
  if ! micromamba run -p "$ENV_PREFIX" python -c "import facer" >/dev/null 2>&1; then
    micromamba run -p "$ENV_PREFIX" pip install --no-cache-dir \
      "git+https://github.com/FacePerceiver/facer.git"
  fi

  micromamba run -p "$ENV_PREFIX" pip install --no-cache-dir \
    "pycolmap==3.10.0" largesteps open3d scikit-learn pandas trimesh matplotlib tqdm huggingface_hub \
    "numpy<2"

  # Python 3.9 uyumu: facer içinde PEP 604 (`Tensor | None`) kullanan dosyalara future annotations ekle
  micromamba run -p "$ENV_PREFIX" python - <<'PY'
import pathlib, site
for sp in site.getsitepackages():
    fdir = pathlib.Path(sp) / "facer"
    if not fdir.is_dir():
        continue
    for pyf in fdir.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8", errors="ignore")
        if "from __future__ import annotations" not in txt:
            pyf.write_text("from __future__ import annotations\n" + txt, encoding="utf-8")
    print("[Patch] facer Python 3.9 annotations eklendi:", fdir)
PY

  # VGGT-1B ağırlığı (~5 GB): önce Drive yedeği, yoksa Hugging Face'ten doğrudan buluta indir
  mkdir -p "${vf_dir}/pretrained_weights"
  local vggt_dst="${vf_dir}/pretrained_weights/vggt_weights.pt"
  local vggt_drive="${WEIGHTS_DIR}/vggt_weights.pt"
  if [[ -f "$vggt_drive" && ! -e "$vggt_dst" ]]; then
    ln -sf "$vggt_drive" "$vggt_dst"
    echo "[Link] vggt_weights.pt Drive'dan bağlandı."
  elif [[ ! -e "$vggt_dst" ]]; then
    echo "[Download] facebook/VGGT-1B model.pt indiriliyor..."
    micromamba run -p "$ENV_PREFIX" python -c "
from huggingface_hub import hf_hub_download
import shutil, pathlib
p = hf_hub_download(repo_id='facebook/VGGT-1B', filename='model.pt')
shutil.copy2(p, '${vggt_dst}')
print('İndirildi:', '${vggt_dst}')
"
    if [[ -d "${WEIGHTS_DIR}" && -w "${WEIGHTS_DIR}" ]]; then
      cp -f "$vggt_dst" "$vggt_drive"
      echo "[Backup] vggt_weights.pt Drive'a yedeklendi."
    fi
  fi

  # Bilinen pyfacer yaması (§3.5 madde 5): bbox_scale_factor=1.25 argümanını kaldır
  if [[ -f "${vf_dir}/preprocess.py" ]]; then
    sed -i 's/, *bbox_scale_factor=1\.25//g; s/bbox_scale_factor=1\.25, *//g' "${vf_dir}/preprocess.py"
  fi

  # Çalışan paket sürümlerini sabitle
  micromamba run -p "$ENV_PREFIX" pip freeze > "${REPO_ROOT}/requirements-b.txt"
  echo "[Freeze] requirements-b.txt güncellendi."
}

pack_env_archive() {
  if [[ ! -d "$DRIVE_ROOT" || ! -w "$DRIVE_ROOT" ]]; then
    echo "[HATA] Paketleme için yazılabilir DRIVE_ROOT gerekli: ${DRIVE_ROOT}" >&2
    exit 1
  fi
  local archive="${DRIVE_ROOT}/env_p3dmm.tgz"
  echo "[Pack] /opt/p3dmm -> ${archive} paketleniyor (birkaç dakika sürebilir)..."
  tar -czf "${archive}.tmp" -C /opt "$(basename "$ENV_PREFIX")"
  mv -f "${archive}.tmp" "$archive"
  ls -lh "$archive"
}

install_micromamba

if [[ "$DO_RESTORE" -eq 1 ]]; then
  restore_env_archive
  # Repo + .env + linkleri tazele
  link_weights_if_present "${THIRD_PARTY}/pixel3dmm" || true
else
  create_base_env
  install_bp_stack
  if [[ "$WITH_BV" -eq 1 ]]; then
    install_bv_stack
  fi
fi

if [[ "$DO_PACK" -eq 1 ]]; then
  pack_env_archive
fi

if [[ "$SKIP_SMOKE" -eq 0 ]]; then
  echo "[7/7] Smoke test çalıştırılıyor..."
  local_bv_flag=""
  if [[ "$WITH_BV" -eq 1 ]]; then
    local_bv_flag="--check-bv"
  fi
  micromamba run -p "$ENV_PREFIX" python "${REPO_ROOT}/core_b/smoke_test.py" ${local_bv_flag}
fi

echo "[Plan B Setup] BAŞARILI."
