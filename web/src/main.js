import './styles.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { jsPDF } from 'jspdf';
import {
  applyTools,
  buildChangesJson,
  computeClinicalMetrics,
  computeDiffHeatmapColors,
  getAnchorPos,
  mapFlame5023ToSplit,
} from './tools.js';

// F10: 6 standart klinik kamera açısı (FLAME kanonik uzayı: x sol, -x sağ, y yukarı, z öne)
const CAMERA_VIEWS = {
  front: { label: 'Ön (0°)', dir: [0, 0.02, 1], radiusMult: 1.12, focus: 'face' },
  right45: { label: 'Sağ Çapraz (+45°)', dir: [-0.707, 0.02, 0.707], radiusMult: 1.14, focus: 'face' },
  right_profile: { label: 'Sağ Profil (+90°)', dir: [-0.995, 0.02, 0.09], radiusMult: 1.16, focus: 'face' },
  left45: { label: 'Sol Çapraz (−45°)', dir: [0.707, 0.02, 0.707], radiusMult: 1.14, focus: 'face' },
  left_profile: { label: 'Sol Profil (−90°)', dir: [0.995, 0.02, 0.09], radiusMult: 1.16, focus: 'face' },
  bottom: { label: 'Alt Görünüm', dir: [0, -0.78, 0.625], radiusMult: 0.92, focus: 'nose' },
};

const STAGE_LABELS_TR = {
  kalite: 'Fotoğraf kalite ve poz kontrolü (F2)...',
  kareler: 'Video kareleri seçiliyor (F13)...',
  cekirdek: '3D kafa geometrisi üretiliyor...',
  doku: 'Fotoğraflardan UV ten dokusu giydiriliyor...',
  disa_aktarma: 'GLB modeli hazırlanıyor...',
};

// Uygulama durumu
const state = {
  tools: [],
  anchors: null,
  regions: null,
  mirror: null,
  splitMap: null,
  activeTab: 'temel',
  viewMode: 'single', // 'single' | 'side' | 'curtain'
  activeView: 'front',
  activeToolId: null,
  showHeatmap: false,
  showMeasures: false,
  curtainRatio: 0.5,
  values: {},
  undoStack: [],
  redoStack: [],
  base5023: null,
  current5023: null,
  flameVertexMap: null,
  currentJobId: null,
  modelName: 'kisi1_before.glb',
  beforeGlbBlob: null,
  timerInterval: null,
  timerStartMs: 0,
};

// DOM referansları
const canvas = document.getElementById('glCanvas');
const viewportWrap = document.getElementById('viewportWrap');
const badgeBefore = document.getElementById('badgeBefore');
const badgeAfter = document.getElementById('badgeAfter');
const curtainDivider = document.getElementById('curtainDivider');
const heatmapLegend = document.getElementById('heatmapLegend');
const metricsHud = document.getElementById('metricsHud');
const metricsGrid = document.getElementById('metricsGrid');
const emptyState = document.getElementById('emptyState');
const statusStrip = document.getElementById('statusStrip');
const stageLabel = document.getElementById('stageLabel');
const progressPct = document.getElementById('progressPct');
const progressFill = document.getElementById('progressFill');
const warningsList = document.getElementById('warningsList');
const timerValue = document.getElementById('timerValue');
const slidersContainer = document.getElementById('slidersContainer');
const uploadModal = document.getElementById('uploadModal');
const uploadForm = document.getElementById('uploadForm');

// Three.js iki senkronize sahne (Öncesi ve Sonrası — F8 & F9)
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.02;

function createScene() {
  const s = new THREE.Scene();
  s.background = new THREE.Color(0x0d1526);
  // 360° klinik stüdyo ışığı: doku zaten fotoğraftan gelen gölgeyi taşır; bu yüzden düz ve
  // dengeli aydınlatma (arka kafa/boyun asla zifiri karanlık kalmaz, yüzde sert parlama olmaz).
  const hemi = new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.55);
  s.add(hemi);
  const key = new THREE.DirectionalLight(0xffffff, 0.95);
  key.position.set(0.5, 0.7, 1.4);
  s.add(key);
  const fill = new THREE.DirectionalLight(0xf1f5f9, 0.55);
  fill.position.set(-1.0, 0.25, 0.7);
  s.add(fill);
  const backL = new THREE.DirectionalLight(0xffffff, 0.75);
  backL.position.set(0.7, 0.4, -1.2);
  s.add(backL);
  const backR = new THREE.DirectionalLight(0xffffff, 0.75);
  backR.position.set(-0.7, 0.4, -1.2);
  s.add(backR);
  const under = new THREE.DirectionalLight(0xffffff, 0.25);
  under.position.set(0, -1.0, 0.4);
  s.add(under);
  return s;
}

const sceneBefore = createScene();
const sceneAfter = createScene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 10);
const targetCenter = new THREE.Vector3(0, 0.0, 0.03);
const noseFocus = new THREE.Vector3(0, -0.015, 0.075);
let headRadius = 0.135;
const CAM_DIST = 0.62;
camera.position.set(0, 0.0, 0.03 + CAM_DIST);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.copy(targetCenter);
controls.minDistance = 0.22;
controls.maxDistance = 1.6;

let meshBefore = null;
let meshAfter = null;
let origMaterialAfter = null;
let heatmapMaterialAfter = null;
let measureLinesGroup = new THREE.Group();
sceneAfter.add(measureLinesGroup);

function getActiveAspect() {
  const w = Math.max(1, viewportWrap.clientWidth || 1);
  const h = Math.max(1, viewportWrap.clientHeight || 1);
  return state.viewMode === 'side' ? (w * 0.5) / h : w / h;
}

function computeViewPose(viewKey, aspect = getActiveAspect()) {
  const cfg = CAMERA_VIEWS[viewKey] || CAMERA_VIEWS.front;
  const focus = cfg.focus === 'nose' ? noseFocus : targetCenter;
  const dirVec = new THREE.Vector3(cfg.dir[0], cfg.dir[1], cfg.dir[2]).normalize();

  const vHalf = THREE.MathUtils.degToRad(camera.fov * 0.5);
  const hHalf = Math.atan(Math.tan(vHalf) * Math.max(0.4, aspect));
  const minHalf = Math.min(vHalf, hHalf);
  const fitR = headRadius * (cfg.radiusMult ?? 1.12);
  const dist = Math.max(0.36, Math.min(1.25, fitR / Math.sin(minHalf)));

  const endPos = focus.clone().addScaledVector(dirVec, dist);
  return { focus: focus.clone(), endPos, dist };
}

// Yumuşak kamera geçiş animasyonu (F7 & F10)
let camAnim = null;
function setCameraView(viewKey, instant = false) {
  const cfg = CAMERA_VIEWS[viewKey];
  if (!cfg) return;
  state.activeView = viewKey;
  document.querySelectorAll('.view-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.view === viewKey);
  });
  const { focus, endPos } = computeViewPose(viewKey);
  if (instant) {
    camera.position.copy(endPos);
    controls.target.copy(focus);
    controls.update();
    camAnim = null;
  } else {
    camAnim = {
      startPos: camera.position.clone(),
      endPos,
      startTarget: controls.target.clone(),
      endTarget: focus,
      t0: performance.now(),
      duration: 380,
    };
  }
}

// Statik varlıkları yükle (/assets/tools.json & /assets/template/*)
async function loadStaticAssets() {
  const [toolsRes, anchorsRes, regionsRes, mirrorRes, splitRes] = await Promise.all([
    fetch('./assets/tools.json'),
    fetch('./assets/template/anchors.json'),
    fetch('./assets/template/regions.json'),
    fetch('./assets/template/mirror.json'),
    fetch('./assets/template/split_map.json').catch(() => null),
  ]);
  const toolsDoc = await toolsRes.json();
  const anchorsDoc = await anchorsRes.json();
  const regionsDoc = await regionsRes.json();
  const mirrorDoc = await mirrorRes.json();

  state.tools = toolsDoc.tools;
  state.anchors = anchorsDoc.points;
  state.regions = regionsDoc.regions;
  state.mirror = mirrorDoc.mirror;
  if (splitRes && splitRes.ok) {
    state.splitMap = (await splitRes.json()).flameVertexMap;
  }

  for (const t of state.tools) {
    state.values[t.id] = t.default ?? 0;
  }
  renderSliders();
}

function renderSliders() {
  slidersContainer.innerHTML = '';
  const visible = state.tools.filter((t) => t.level === state.activeTab);
  for (const tool of visible) {
    const val = Number(state.values[tool.id] ?? 0);
    const card = document.createElement('div');
    card.className = 'tool-card' + (state.activeToolId === tool.id ? ' active' : '');
    card.dataset.toolId = tool.id;
    card.innerHTML = `
      <div class="tool-head">
        <span class="tool-name">${tool.label_tr}</span>
        <span class="tool-val" id="val_${tool.id}">${formatToolValue(val, tool.unit)}</span>
      </div>
      <input type="range" id="rng_${tool.id}" min="${tool.min}" max="${tool.max}" step="${tool.step ?? 0.1}" value="${val}" />
      <div class="tool-ends">
        <span>${tool.min_label_tr ?? tool.min + ' ' + tool.unit}</span>
        <span>${tool.max_label_tr ?? '+' + tool.max + ' ' + tool.unit}</span>
      </div>
    `;

    const range = card.querySelector('input');
    const activateTool = () => {
      state.activeToolId = tool.id;
      document.querySelectorAll('.tool-card').forEach((c) => {
        c.classList.toggle('active', c.dataset.toolId === tool.id);
      });
      // F7: Araca göre otomatik kamera açısı + ikincil görünüm vurgusu
      if (tool.reference_view) setCameraView(tool.reference_view);
      document.querySelectorAll('.view-btn').forEach((b) => {
        b.classList.toggle('secondary-hint', Boolean(tool.secondary_view && b.dataset.view === tool.secondary_view));
      });
    };

    card.querySelector('.tool-name').addEventListener('click', activateTool);
    range.addEventListener('pointerdown', () => {
      activateTool();
      pushUndoSnapshot();
    });
    range.addEventListener('input', () => {
      state.values[tool.id] = Number(range.value);
      document.getElementById(`val_${tool.id}`).textContent = formatToolValue(state.values[tool.id], tool.unit);
      scheduleDeformUpdate();
    });
    slidersContainer.appendChild(card);
  }
}

function formatToolValue(val, unit) {
  const sign = val > 0 && unit !== '%' ? '+' : '';
  const num = unit === '%' ? Math.round(val) : Number(val).toFixed(1);
  return `${sign}${num} ${unit}`;
}

function pushUndoSnapshot() {
  state.undoStack.push({ ...state.values });
  if (state.undoStack.length > 60) state.undoStack.shift();
  state.redoStack = [];
  updateHistoryButtons();
}

function updateHistoryButtons() {
  document.getElementById('btnUndo').disabled = state.undoStack.length === 0;
  document.getElementById('btnRedo').disabled = state.redoStack.length === 0;
}

let deformQueued = false;
function scheduleDeformUpdate() {
  if (deformQueued) return;
  deformQueued = true;
  requestAnimationFrame(() => {
    deformQueued = false;
    updateDeformedMesh();
  });
}

function updateDeformedMesh() {
  if (!state.base5023 || !meshAfter) return;
  const ctx = {
    tools: state.tools,
    regions: state.regions,
    anchors: state.anchors,
    mirror: state.mirror,
  };
  const next5023 = applyTools(state.base5023, state.values, ctx);
  state.current5023 = next5023;

  const posAttr = meshAfter.geometry.attributes.position;
  if (state.flameVertexMap && posAttr.count === state.flameVertexMap.length) {
    mapFlame5023ToSplit(next5023, state.flameVertexMap, posAttr.array);
  } else if (posAttr.count === next5023.length / 3) {
    posAttr.array.set(next5023);
  }
  posAttr.needsUpdate = true;
  meshAfter.geometry.computeVertexNormals();

  if (state.showHeatmap) {
    updateHeatmapColors();
  }
  if (state.showMeasures) {
    updateMeasurementOverlay();
  }
}

function updateHeatmapColors() {
  if (!meshAfter || !meshBefore) return;
  const baseArr = meshBefore.geometry.attributes.position.array;
  const curArr = meshAfter.geometry.attributes.position.array;
  const colors = computeDiffHeatmapColors(baseArr, curArr, 5.0);
  meshAfter.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}

function updateMeasurementOverlay() {
  if (!state.current5023 || !state.anchors) return;
  const m = computeClinicalMetrics(state.current5023, state.anchors);
  metricsGrid.innerHTML = `
    <span class="m-label">Alın–Burun Açısı</span><span class="m-val">${m.nasofrontal_deg}°</span>
    <span class="m-label">Burun–Dudak Açısı</span><span class="m-val">${m.nasolabial_deg}°</span>
    <span class="m-label">Burun Ucu Çıkıklığı</span><span class="m-val">${m.tip_projection_mm} mm</span>
    <span class="m-label">Burun Uzunluğu</span><span class="m-val">${m.nose_length_mm} mm</span>
    <span class="m-label">Kanat Tabanı Gen.</span><span class="m-val">${m.alar_base_width_mm} mm</span>
    <span class="m-label">Burun Ucu Gen.</span><span class="m-val">${m.tip_width_mm} mm</span>
    <span class="m-label">Burun Sırtı Gen.</span><span class="m-val">${m.dorsum_width_mm} mm</span>
    <span class="m-label">Köprü Görünürlüğü</span><span class="m-val">${m.columella_show_mm} mm</span>
  `;

  // 3D ölçüm çizgilerini yenile
  measureLinesGroup.clear();
  const pairs = [
    ['nasion', 'pronasale', 0x38bdf8],
    ['subnasale', 'pronasale', 0x10b981],
    ['subnasale', 'labrale_superius', 0xf59e0b],
    ['alar_base_L', 'alar_base_R', 0xf43f5e],
    ['tip_L', 'tip_R', 0xa855f7],
    ['dorsum_L', 'dorsum_R', 0x22d3ee],
  ];
  for (const [aName, bName, hex] of pairs) {
    const a = getAnchorPos(state.current5023, state.anchors, aName);
    const b = getAnchorPos(state.current5023, state.anchors, bName);
    const geom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(a[0], a[1], a[2] + 0.0015),
      new THREE.Vector3(b[0], b[1], b[2] + 0.0015),
    ]);
    const mat = new THREE.LineBasicMaterial({ color: hex, depthTest: false });
    measureLinesGroup.add(new THREE.Line(geom, mat));
  }
}

// GLB yükleme ve 5023-vertex temel konum çıkarımı
async function loadGlbFromBlob(blob, filename = 'kisi1_before.glb') {
  state.beforeGlbBlob = blob;
  state.modelName = filename;
  const url = URL.createObjectURL(blob);
  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync(url);
  URL.revokeObjectURL(url);

  let foundMesh = null;
  gltf.scene.traverse((obj) => {
    if (obj.isMesh && !foundMesh) foundMesh = obj;
  });
  if (!foundMesh) throw new Error('GLB içinde 3D mesh bulunamadı');

  // Eski mesh'leri temizle
  if (meshBefore) sceneBefore.remove(meshBefore);
  if (meshAfter) sceneAfter.remove(meshAfter);

  const geomBefore = foundMesh.geometry.clone();
  const geomAfter = foundMesh.geometry.clone();
  const matBefore = foundMesh.material.clone();
  origMaterialAfter = foundMesh.material.clone();
  // Eğik açılarda (profil, alt görünüm) keskin doku: anizotropik filtreleme
  const maxAniso = renderer.capabilities.getMaxAnisotropy ? renderer.capabilities.getMaxAnisotropy() : 1;
  for (const m of [matBefore, origMaterialAfter]) {
    if (m.map) {
      m.map.anisotropy = Math.min(8, maxAniso);
      m.map.needsUpdate = true;
    }
  }
  heatmapMaterialAfter = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.7,
    metalness: 0.0,
  });

  meshBefore = new THREE.Mesh(geomBefore, matBefore);
  meshAfter = new THREE.Mesh(geomAfter, state.showHeatmap ? heatmapMaterialAfter : origMaterialAfter);
  sceneBefore.add(meshBefore);
  sceneAfter.add(meshAfter);

  // FLAME 5023-vertex haritasını çöz
  const vMap = foundMesh.userData?.flameVertexMap || state.splitMap;
  const posArr = geomBefore.attributes.position.array;
  if (vMap && geomBefore.attributes.position.count === vMap.length) {
    state.flameVertexMap = vMap;
    const base5023 = new Float32Array(5023 * 3);
    for (let i = 0; i < vMap.length; i++) {
      const fi = vMap[i] * 3;
      const si = i * 3;
      base5023[fi] = posArr[si];
      base5023[fi + 1] = posArr[si + 1];
      base5023[fi + 2] = posArr[si + 2];
    }
    state.base5023 = base5023;
  } else {
    state.flameVertexMap = null;
    state.base5023 = new Float32Array(posArr);
  }
  state.current5023 = new Float32Array(state.base5023);

  // Otomatik yüz & burun merkezleme (profil ve alt görünümde burun/yüz daima ekran ortasında)
  geomBefore.computeBoundingBox();
  const bb = geomBefore.boundingBox;
  const bbCenter = new THREE.Vector3();
  const bbSize = new THREE.Vector3();
  bb.getCenter(bbCenter);
  bb.getSize(bbSize);
  headRadius = Math.max(0.11, Math.max(bbSize.x, bbSize.y * 0.92, bbSize.z) * 0.52);

  if (state.base5023 && state.anchors) {
    const nas = getAnchorPos(state.base5023, state.anchors, 'nasion');
    const pro = getAnchorPos(state.base5023, state.anchors, 'pronasale');
    const sub = getAnchorPos(state.base5023, state.anchors, 'subnasale');
    // Alt görünüm doğrudan burun tabanı / deliklerine odaklanır
    noseFocus.set(
      (pro[0] + sub[0]) * 0.5,
      (pro[1] + sub[1]) * 0.5,
      (pro[2] + sub[2]) * 0.5,
    );
    // Ön/çapraz/profil görünümler yüz+burun merkezine odaklanır (kafa arkası değil!)
    const faceMidY = (nas[1] + sub[1]) * 0.5;
    const faceMidZ = bbCenter.z * 0.35 + pro[2] * 0.65;
    targetCenter.set((nas[0] + pro[0]) * 0.5, faceMidY, faceMidZ);
  } else {
    targetCenter.set(bbCenter.x, bbCenter.y + bbSize.y * 0.08, bbCenter.z + bbSize.z * 0.22);
    noseFocus.set(bbCenter.x, bbCenter.y + bbSize.y * 0.02, bb.max.z - 0.015);
  }
  setCameraView('front', true);

  emptyState.classList.add('hidden');
  enableExportButtons(true);
  updateDeformedMesh();
}

function enableExportButtons(enabled) {
  ['btnExportBefore', 'btnExportAfter', 'btnExportJson', 'btnExportSheetPng', 'btnExportSheetPdf'].forEach((id) => {
    document.getElementById(id).disabled = !enabled;
  });
}

// Kronometre (F18)
function startTimer() {
  stopTimer();
  state.timerStartMs = performance.now();
  state.timerInterval = setInterval(() => {
    const s = (performance.now() - state.timerStartMs) / 1000;
    timerValue.textContent = formatElapsed(s);
  }, 100);
}
function stopTimer(finalSeconds = null) {
  if (state.timerInterval) clearInterval(state.timerInterval);
  state.timerInterval = null;
  if (finalSeconds !== null) timerValue.textContent = formatElapsed(finalSeconds);
}
function formatElapsed(sec) {
  const m = Math.floor(sec / 60);
  const rem = sec - m * 60;
  return `${String(m).padStart(2, '0')}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`;
}

// API ile 3D model üretim akışı (göreli /api/... yolları — Colab tüneli ile tam uyumlu)
async function submitReconstruction(formData) {
  uploadModal.classList.add('hidden');
  statusStrip.classList.remove('hidden');
  warningsList.innerHTML = '';
  stageLabel.textContent = 'Fotoğraflar yükleniyor...';
  progressPct.textContent = '5%';
  progressFill.style.width = '5%';

  const res = await fetch('./api/reconstruct', { method: 'POST', body: formData });
  if (!res.ok) {
    const txt = await res.text();
    stageLabel.textContent = `Yükleme hatası: ${txt}`;
    return;
  }
  const { job_id } = await res.json();
  state.currentJobId = job_id;
  // F18: Süre yükleme bittiği an başlar
  startTimer();

  while (true) {
    await new Promise((r) => setTimeout(r, 600));
    const jr = await fetch(`./api/jobs/${job_id}`);
    if (!jr.ok) continue;
    const job = await jr.json();

    const pct = Math.round((job.progress ?? 0) * 100);
    progressPct.textContent = `${pct}%`;
    progressFill.style.width = `${pct}%`;
    stageLabel.textContent = STAGE_LABELS_TR[job.stage] || job.stage || 'İşleniyor...';
    if (job.elapsed_s != null) timerValue.textContent = formatElapsed(job.elapsed_s);

    warningsList.innerHTML = '';
    for (const w of job.warnings || []) {
      const li = document.createElement('li');
      li.textContent = w.message_tr || w.code;
      warningsList.appendChild(li);
    }

    if (job.status === 'done') {
      const glbRes = await fetch(`./api/jobs/${job_id}/model.glb`);
      const blob = await glbRes.blob();
      await loadGlbFromBlob(blob, `${job_id}_before.glb`);
      stopTimer(job.elapsed_s);
      stageLabel.textContent = `Model hazır (${formatElapsed(job.elapsed_s)})`;
      break;
    }
    if (job.status === 'error') {
      stopTimer(job.elapsed_s);
      stageLabel.textContent = `Üretim hatası: ${job.error || 'Bilinmeyen hata'}`;
      break;
    }
  }
}

// F17: 6 Görünüm Öncesi / Sonrası Klinik Pafta (PNG & PDF)
function renderSixViewSheetCanvas() {
  const keys = ['front', 'right45', 'right_profile', 'left45', 'left_profile', 'bottom'];
  const cellW = 320;
  const cellH = 340;
  const cols = 4; // [Öncesi | Sonrası] x 2 görünüm/satır, 3 satır = 12 render
  const rows = 3;
  const headerH = 68;
  const out = document.createElement('canvas');
  out.width = cols * cellW;
  out.height = headerH + rows * cellH;
  const ctx2d = out.getContext('2d');
  ctx2d.fillStyle = '#0b1120';
  ctx2d.fillRect(0, 0, out.width, out.height);

  ctx2d.fillStyle = '#f8fafc';
  ctx2d.font = 'bold 24px system-ui, sans-serif';
  ctx2d.fillText('3D Burun Simülasyonu — 6 Standart Görünüm Öncesi / Sonrası Paftası', 24, 34);
  ctx2d.fillStyle = '#94a3b8';
  ctx2d.font = '14px system-ui, sans-serif';
  ctx2d.fillText(`Tarih: ${new Date().toLocaleString('tr-TR')}  ·  Model: ${state.modelName}`, 24, 56);

  const offAspect = cellW / (cellH - 32);
  const offCam = new THREE.PerspectiveCamera(32, offAspect, 0.01, 10);
  const savedSize = new THREE.Vector2();
  renderer.getSize(savedSize);
  renderer.setScissorTest(false);
  renderer.setSize(cellW, cellH - 32, false);

  keys.forEach((vk, i) => {
    const cfg = CAMERA_VIEWS[vk];
    const { focus, endPos } = computeViewPose(vk, offAspect);
    offCam.position.copy(endPos);
    offCam.lookAt(focus);
    const row = Math.floor(i / 2);
    const colBase = (i % 2) * 2;

    [
      { scene: sceneBefore, tag: `${cfg.label} · Öncesi`, col: colBase },
      { scene: sceneAfter, tag: `${cfg.label} · Sonrası`, col: colBase + 1 },
    ].forEach(({ scene, tag, col }) => {
      renderer.render(scene, offCam);
      const x = col * cellW;
      const y = headerH + row * cellH;
      ctx2d.drawImage(renderer.domElement, x, y, cellW, cellH - 32);
      ctx2d.fillStyle = '#111827';
      ctx2d.fillRect(x, y + cellH - 32, cellW, 32);
      ctx2d.fillStyle = tag.includes('Sonrası') ? '#38bdf8' : '#e2e8f0';
      ctx2d.font = '600 13px system-ui, sans-serif';
      ctx2d.fillText(tag, x + 10, y + cellH - 11);
      ctx2d.strokeStyle = '#273549';
      ctx2d.strokeRect(x, y, cellW, cellH);
    });
  });

  renderer.setSize(savedSize.x, savedSize.y, false);
  return out;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Etkileşim bağlamaları
function bindUI() {
  // Karşılaştırma modu (Tek / Yan yana / Perde)
  document.querySelectorAll('.pill[data-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.viewMode = btn.dataset.mode;
      document.querySelectorAll('.pill[data-mode]').forEach((b) => b.classList.toggle('active', b === btn));
      const isCompare = state.viewMode !== 'single';
      badgeBefore.classList.toggle('hidden', !isCompare);
      badgeAfter.classList.toggle('hidden', !isCompare);
      curtainDivider.classList.toggle('hidden', state.viewMode !== 'curtain');
      // Yan yana moda geçince daralan kadraja göre kamerayı otomatik sığdır
      setCameraView(state.activeView, false);
    });
  });

  // 6 görünüm düğmeleri (F10)
  document.querySelectorAll('.view-btn').forEach((btn) => {
    btn.addEventListener('click', () => setCameraView(btn.dataset.view));
  });

  // Sekmeler (Temel 6 / Ek 6)
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.activeTab = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderSliders();
    });
  });

  // Isı haritası (F16)
  document.getElementById('btnHeatmap').addEventListener('click', (e) => {
    state.showHeatmap = !state.showHeatmap;
    e.currentTarget.classList.toggle('active', state.showHeatmap);
    heatmapLegend.classList.toggle('hidden', !state.showHeatmap);
    if (meshAfter) {
      meshAfter.material = state.showHeatmap ? heatmapMaterialAfter : origMaterialAfter;
      if (state.showHeatmap) updateHeatmapColors();
    }
  });

  // Ölçüm çizgileri (F15)
  document.getElementById('btnMeasure').addEventListener('click', (e) => {
    state.showMeasures = !state.showMeasures;
    e.currentTarget.classList.toggle('active', state.showMeasures);
    metricsHud.classList.toggle('hidden', !state.showMeasures);
    measureLinesGroup.visible = state.showMeasures;
    if (state.showMeasures) updateMeasurementOverlay();
  });
  measureLinesGroup.visible = false;

  // F11: Geri al / İleri al / Sıfırla
  document.getElementById('btnUndo').addEventListener('click', () => {
    if (!state.undoStack.length) return;
    state.redoStack.push({ ...state.values });
    state.values = state.undoStack.pop();
    renderSliders();
    updateHistoryButtons();
    updateDeformedMesh();
  });
  document.getElementById('btnRedo').addEventListener('click', () => {
    if (!state.redoStack.length) return;
    state.undoStack.push({ ...state.values });
    state.values = state.redoStack.pop();
    renderSliders();
    updateHistoryButtons();
    updateDeformedMesh();
  });
  document.getElementById('btnReset').addEventListener('click', () => {
    pushUndoSnapshot();
    for (const t of state.tools) state.values[t.id] = t.default ?? 0;
    renderSliders();
    updateDeformedMesh();
  });

  // F9: Perde sürükleme
  let draggingCurtain = false;
  curtainDivider.addEventListener('pointerdown', (e) => {
    draggingCurtain = true;
    curtainDivider.setPointerCapture(e.pointerId);
  });
  window.addEventListener('pointermove', (e) => {
    if (!draggingCurtain) return;
    const rect = viewportWrap.getBoundingClientRect();
    state.curtainRatio = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    curtainDivider.style.left = `${state.curtainRatio * 100}%`;
  });
  window.addEventListener('pointerup', () => {
    draggingCurtain = false;
  });

  // Yükleme modalı & dosya önizlemeleri (F1)
  document.getElementById('btnOpenUpload').onclick = () => uploadModal.classList.remove('hidden');
  document.getElementById('btnStartUpload').onclick = () => uploadModal.classList.remove('hidden');
  document.getElementById('btnCloseUpload').onclick = () => uploadModal.classList.add('hidden');

  document.getElementById('localGlbInput').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (f) await loadGlbFromBlob(f, f.name);
  });

  uploadForm.querySelectorAll('.drop-card input').forEach((inp) => {
    inp.addEventListener('change', () => {
      const card = inp.closest('.drop-card');
      const f = inp.files[0];
      card.classList.toggle('filled', Boolean(f));
      if (!f) return;
      if (inp.name === 'video') {
        document.getElementById('videoLabel').textContent = `Video: ${f.name}`;
      } else {
        const thumb = card.querySelector('.thumb');
        const svg = card.querySelector('.pose-svg');
        thumb.src = URL.createObjectURL(f);
        thumb.classList.remove('hidden');
        if (svg) svg.classList.add('hidden');
      }
    });
  });

  uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const fd = new FormData(uploadForm);
    await submitReconstruction(fd);
  });

  // F12 & F17 Dışa aktarma düğmeleri
  document.getElementById('btnExportBefore').addEventListener('click', () => {
    if (state.beforeGlbBlob) downloadBlob(state.beforeGlbBlob, state.modelName);
  });
  document.getElementById('btnExportAfter').addEventListener('click', () => {
    if (!meshAfter) return;
    const exporter = new GLTFExporter();
    const prevMat = meshAfter.material;
    meshAfter.material = origMaterialAfter;
    exporter.parse(
      meshAfter,
      (res) => {
        meshAfter.material = prevMat;
        const blob = new Blob([res], { type: 'model/gltf-binary' });
        downloadBlob(blob, state.modelName.replace('_before', '_after'));
      },
      (err) => {
        meshAfter.material = prevMat;
        console.error(err);
      },
      { binary: true },
    );
  });
  document.getElementById('btnExportJson').addEventListener('click', () => {
    const doc = buildChangesJson(state.values, state.tools, state.modelName);
    const blob = new Blob([JSON.stringify(doc, null, 2)], { type: 'application/json' });
    downloadBlob(blob, state.modelName.replace('_before.glb', '_changes.json'));
  });
  document.getElementById('btnExportSheetPng').addEventListener('click', () => {
    const c = renderSixViewSheetCanvas();
    c.toBlob((blob) => {
      if (blob) downloadBlob(blob, '6_gorunum_pafta.png');
    }, 'image/png');
  });
  document.getElementById('btnExportSheetPdf').addEventListener('click', () => {
    const c = renderSixViewSheetCanvas();
    const imgData = c.toDataURL('image/png');
    const pdf = new jsPDF({ orientation: 'landscape', unit: 'px', format: [c.width, c.height] });
    pdf.addImage(imgData, 'PNG', 0, 0, c.width, c.height);
    pdf.save('6_gorunum_klinik_pafta.pdf');
  });
}

// Render döngüsü
function resizeIfNeeded() {
  const w = viewportWrap.clientWidth;
  const h = viewportWrap.clientHeight;
  if (w <= 0 || h <= 0) return { w: 1, h: 1 };
  const pr = renderer.getPixelRatio();
  if (canvas.width !== Math.floor(w * pr) || canvas.height !== Math.floor(h * pr)) {
    renderer.setSize(w, h, false);
  }
  return { w, h };
}

function animate(now) {
  requestAnimationFrame(animate);
  const { w, h } = resizeIfNeeded();

  if (camAnim) {
    const u = Math.min(1, (now - camAnim.t0) / camAnim.duration);
    const ease = u * u * (3 - 2 * u);
    camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
    if (u >= 1) camAnim = null;
  }
  controls.update();

  if (state.viewMode === 'single') {
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.render(sceneAfter, camera);
  } else if (state.viewMode === 'side') {
    // F8: Yan yana aynı kamera
    const half = Math.floor(w / 2);
    renderer.setScissorTest(true);
    camera.aspect = half / h;
    camera.updateProjectionMatrix();

    renderer.setViewport(0, 0, half, h);
    renderer.setScissor(0, 0, half, h);
    renderer.render(sceneBefore, camera);

    renderer.setViewport(half, 0, w - half, h);
    renderer.setScissor(half, 0, w - half, h);
    renderer.render(sceneAfter, camera);
  } else {
    // F9: Kaydırmalı perde (WebGL scissor test)
    const splitX = Math.floor(w * state.curtainRatio);
    renderer.setScissorTest(true);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setViewport(0, 0, w, h);

    renderer.setScissor(0, 0, splitX, h);
    renderer.render(sceneBefore, camera);

    renderer.setScissor(splitX, 0, w - splitX, h);
    renderer.render(sceneAfter, camera);
  }
}

bindUI();
loadStaticAssets().catch((err) => console.error('Varlık yükleme hatası:', err));
requestAnimationFrame(animate);
