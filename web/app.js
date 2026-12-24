/*
 * app.js - NAM Baker Web Workbench (Pure Vanilla ES Module + WASM SIMD128)
 *
 * Features:
 *   - Blank canvas on startup (zero heavy assets), desktop-compatible .nambake.json
 *   - Skeuomorphic brushed-metal pedals, rounded orthogonal SVG patch cables
 *   - Interactive Gain knob, NAM OLED + .zip dropdown, EQ 8-band, Mixer Phase/Auto-Align, Demixer Crossover
 *   - Web Audio AudioWorklet real-time DAG + Live Guitar / DI / Custom WAV + Teacher/Full/Lite A/B
 *   - Dual Web Worker parallel A2-Full & A2-Lite WASM SIMD128 distillation + .nam/.namb download
 *   - Shared locales/en.json & locales/zh_CN.json i18n + Light/Dark theme persistence
 */

const STORAGE_KEY = 'nam_baker_web_prefs_v1';
const CABLE_OFFSET = 4000;

const DEMO_MODELS = [
  {
    key: 'boost',
    label: 'Boost Pedal Pack (12 Pedals)',
    shortLabel: 'Boost Pack',
    url: 'assets/models/BOOST_PEDAL_PACK.zip',
    vpath: '/models/BOOST_PEDAL_PACK.zip',
    defaultEntry: 'KLON KTR (WARM AUDIO).nam',
  },
  {
    key: 'fender',
    label: '1965 Fender Super Reverb (A2)',
    shortLabel: "'65 Super Rev",
    url: 'assets/models/Fender_Super_Reverb_1965.zip',
    vpath: '/models/Fender_Super_Reverb_1965.zip',
    defaultEntry: 'FNDR BFSR VB Edge WRM2 CAB FREE.nam',
  },
  {
    key: 'vox',
    label: '1964 VOX AC30 Top Boost (A2)',
    shortLabel: "'64 VOX AC30",
    url: 'assets/models/VOX_AC30_1964.zip',
    vpath: '/models/VOX_AC30_1964.zip',
    defaultEntry: 'VX TB30 BR Edge0 BAL2 CAB FREE.nam',
  },
];

const DEMO_DIS = {
  di_clean: 'assets/di_clean_chords.mp3',
  di_rock: 'assets/di_rock_riff.mp3',
};

const PEDAL_DEFS = [
  { type: 'input',   label: 'Input',   cls: 'pedal-input',   inPorts: 0, outPorts: 1 },
  { type: 'nam',     label: 'NAM',     cls: 'pedal-nam',     inPorts: 1, outPorts: 1 },
  { type: 'gain',    label: 'Gain',    cls: 'pedal-gain',    inPorts: 1, outPorts: 1 },
  { type: 'eq',      label: 'EQ',      cls: 'pedal-eq',      inPorts: 1, outPorts: 1 },
  { type: 'mixer',   label: 'Mixer',   cls: 'pedal-mixer',   inPorts: 2, outPorts: 1 },
  { type: 'demixer', label: 'Demixer', cls: 'pedal-demixer', inPorts: 1, outPorts: 2 },
  { type: 'output',  label: 'Output',  cls: 'pedal-output',  inPorts: 1, outPorts: 0 },
];

const state = {
  wasm: null,
  wasmBinary: null,
  wasmJsText: null,

  // Preferences (persisted in localStorage)
  prefs: { theme: 'light', lang: 'en', inputDeviceId: '' },
  i18n: {},

  // Graph state (matches .nambake.json schema v1)
  sampleRate: 48000,
  nextNodeId: 1,
  nodes: [],
  edges: [],
  selectedNodeId: null,
  clipboardNode: null,
  dirty: false,

  // Mounted binary files in MEMFS: Map<virtualPath, Uint8Array>
  vfiles: new Map(),
  zipEntries: new Map(), // Map<zipVirtualPath, string[]>

  // Canvas pan/zoom
  panX: 0,
  panY: 0,
  zoom: 1.0,
  draggingCable: null, // { srcNode, srcPort, x1, y1, x2, y2 }
  pendingFileTargetNodeId: null,

  // Milk Frog Easter Egg (3 consecutive clicks on status area right of Preferences)
  frogMode: false,
  frogMap: new Map(),     // nodeId -> 1..4
  dockFrogMap: new Map(), // pedalType -> 1..4

  // AudioWorklet state
  audioCtx: null,
  workletNode: null,
  liveStream: null,
  liveSource: null,
  audioPlaying: false,
  audioMode: 'di_clean',
  auditionSource: 0, // 0=Teacher, 1=Full, 2=Lite
  customWavSamples: null,
  builtinDiCache: {}, // { di_clean: Float32Array, di_rock: Float32Array }
  previewDi: null,

  // Baked results
  baked: {
    fullWeights: null,
    liteWeights: null,
    fullEsr: null,
    liteEsr: null,
    meta: { loudness_db: -18.0, input_dbu: 12.0, sample_rate: 48000 },
    teacherWave: null,
    fullWave: null,
    liteWave: null,
  },
  baking: false,
  workers: [],

  // Mobile bottom-sheet UI state
  mobileSheetOpen: false,
  mobileSheetTab: 'bake',
};

// ============================================================================
// DOM Helpers & I18N
// ============================================================================

const $ = (id) => document.getElementById(id);

function tr(key, fallback) {
  return (state.i18n && state.i18n[key]) ? state.i18n[key] : (fallback ?? key);
}

async function loadLocale(lang) {
  try {
    const res = await fetch(`locales/${lang}.json`);
    if (res.ok) {
      const data = await res.json();
      state.i18n = data.strings || data;
    }
  } catch (_) {}
  applyI18n();
}

function isMobileViewport() {
  return window.matchMedia('(max-width: 900px)').matches;
}

function updateMobileBarUI() {
  const dock = $('right-dock');
  const backdrop = $('sheet-backdrop');
  const btnInsp = $('btn-mob-inspector');
  const btnBake = $('btn-mob-bake');
  const tabInsp = $('sheet-tab-inspector');
  const tabBake = $('sheet-tab-bake');
  if (!dock || !btnInsp || !btnBake) return;

  dock.dataset.mobileTab = state.mobileSheetTab;
  const open = state.mobileSheetOpen && isMobileViewport();
  dock.classList.toggle('sheet-open', open);
  if (backdrop) {
    backdrop.classList.toggle('visible', open);
  }
  btnInsp.classList.toggle('active', open && state.mobileSheetTab === 'inspector');
  btnBake.classList.toggle('active', open && state.mobileSheetTab === 'bake');
  if (tabInsp) tabInsp.classList.toggle('active', state.mobileSheetTab === 'inspector');
  if (tabBake) tabBake.classList.toggle('active', state.mobileSheetTab === 'bake');

  // Update selected node chip on mobile Inspector button
  const chip = $('mob-inspector-chip');
  if (chip) {
    const node = state.nodes.find((n) => n.id === state.selectedNodeId);
    if (node) {
      chip.textContent = node.label;
      chip.hidden = false;
    } else {
      chip.hidden = true;
    }
  }
}

function setMobileBakeStatus(text, isRunning) {
  const dot = $('mob-bake-dot');
  const badge = $('mob-bake-badge');
  if (dot) dot.hidden = !isRunning;
  if (badge) {
    if (text) {
      badge.textContent = text;
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
  }
}

function openMobileSheet(tab) {
  state.mobileSheetTab = tab || state.mobileSheetTab || 'bake';
  state.mobileSheetOpen = true;
  updateMobileBarUI();
}

function closeMobileSheet() {
  state.mobileSheetOpen = false;
  const dock = $('right-dock');
  if (dock) {
    dock.classList.remove('sheet-dragging');
    dock.style.transform = '';
  }
  updateMobileBarUI();
}

function toggleMobileSheet(tab) {
  if (state.mobileSheetOpen && state.mobileSheetTab === tab) {
    closeMobileSheet();
  } else {
    openMobileSheet(tab);
  }
}

function fitCanvasToRig() {
  const wrap = $('canvas-wrap');
  const cw = wrap ? wrap.clientWidth : 1000;
  const ch = wrap ? wrap.clientHeight : 450;
  if (state.nodes.length === 0) {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    applyCanvasTransform();
    return;
  }
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const n of state.nodes) {
    minX = Math.min(minX, n.x);
    minY = Math.min(minY, n.y);
    maxX = Math.max(maxX, n.x + 88);
    maxY = Math.max(maxY, n.y + 136);
  }
  const rigW = Math.max(240, maxX - minX);
  const rigH = Math.max(160, maxY - minY);
  const padX = isMobileViewport() ? 24 : 40;
  const padY = isMobileViewport() ? 24 : 30;
  const fitZoom = Math.min(1.0, Math.max(0.28, Math.min((cw - padX) / rigW, (ch - padY) / rigH)));
  state.zoom = fitZoom;
  state.panX = Math.round((cw - rigW * fitZoom) * 0.5 - minX * fitZoom);
  state.panY = Math.round((ch - rigH * fitZoom) * 0.5 - minY * fitZoom);
  applyCanvasTransform();
}

function applyI18n() {
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const k = el.getAttribute('data-i18n');
    if (state.i18n[k]) el.textContent = state.i18n[k];
  });
}

function loadPrefs() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
    Object.assign(state.prefs, saved);
  } catch (_) {}
  applyTheme(state.prefs.theme);
  $('pref-theme').value = state.prefs.theme;
  $('pref-lang').value = state.prefs.lang;
}

function savePrefs() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state.prefs)); } catch (_) {}
}

function applyTheme(theme) {
  state.prefs.theme = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', state.prefs.theme);
  drawWaveform();
}

// ============================================================================
// WASM Initialization & MEMFS Helpers
// ============================================================================

function wasmWriteStr(str) {
  const len = state.wasm.lengthBytesUTF8(str) + 1;
  const ptr = state.wasm._malloc(len);
  state.wasm.stringToUTF8(str, ptr, len);
  return ptr;
}

function wasmCallJson(fn, ...args) {
  const ptr = fn(...args);
  return JSON.parse(state.wasm.UTF8ToString(ptr));
}

function ensureMemfsDir(mod, path) {
  const parts = path.split('/').filter(Boolean);
  let cur = '';
  for (let i = 0; i < parts.length - 1; ++i) {
    cur += '/' + parts[i];
    try { mod.FS.mkdir(cur); } catch (_) {}
  }
}

function mountVFile(vpath, uint8) {
  state.vfiles.set(vpath, uint8);
  if (state.wasm) {
    ensureMemfsDir(state.wasm, vpath);
    state.wasm.FS.writeFile(vpath, uint8);
  }
  if (state.workletNode) {
    state.workletNode.port.postMessage({ type: 'put_file', path: vpath, bytes: uint8.slice() });
  }
}

async function initWasm() {
  const [wasmRes, jsRes] = await Promise.all([
    fetch('nam_baker_wasm.wasm'),
    fetch('nam_baker_wasm.js'),
  ]);
  state.wasmBinary = await wasmRes.arrayBuffer();
  state.wasmJsText = await jsRes.text();

  const initBytes = state.wasmBinary.slice(0);
  state.wasm = await window.createNamBakerWasm({
    instantiateWasm(imports, cb) {
      WebAssembly.instantiate(initBytes, imports).then((r) => cb(r.instance, r.module));
      return {};
    },
  });
  state.wasm._nbw_init();
  try { state.wasm.FS.mkdir('/models'); } catch (_) {}
  try { state.wasm.FS.mkdir('/tmp'); } catch (_) {}

  const backendName = state.wasm.UTF8ToString(state.wasm._nbw_backend_name());
  let webgpuAvailable = false;
  let webgpuLabel = '';
  if (window.NBWebGPU) {
    const gpu = await window.NBWebGPU.probeWebGPU();
    if (gpu.available) {
      webgpuAvailable = true;
      webgpuLabel = gpu.name || 'WebGPU';
    }
  }
  state.webgpuAvailable = webgpuAvailable;
  const badge = $('backend-badge');
  if (webgpuAvailable) {
    const shortGpu = webgpuLabel.length > 26 ? webgpuLabel.slice(0, 25) + '…' : webgpuLabel;
    badge.textContent = `WebGPU (${shortGpu})`;
    badge.style.color = 'var(--ok)';
    badge.style.borderColor = 'rgba(22, 163, 74, 0.35)';
  } else {
    badge.textContent = backendName;
  }

  // Generate fallback synthetic DI first, then load real studio guitar MP3 DI
  const n = Math.floor(state.sampleRate * 2.0);
  const p = state.wasm._malloc(n * 4);
  const got = state.wasm._nbw_generate_audition_di(state.sampleRate, 2.0, p, n);
  state.previewDi = new Float32Array(state.wasm.HEAPF32.buffer, p, got).slice();
  state.wasm._free(p);
}

async function loadBuiltInDi(modeKey) {
  const url = DEMO_DIS[modeKey];
  if (!url) return null;
  if (state.builtinDiCache[modeKey]) return state.builtinDiCache[modeKey];
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const arrBuf = await res.arrayBuffer();
    const decodeCtx = new (window.OfflineAudioContext || window.AudioContext)(1, 1, state.sampleRate);
    const decoded = await decodeCtx.decodeAudioData(arrBuf);
    const samples = decoded.getChannelData(0).slice();
    state.builtinDiCache[modeKey] = samples;
    return samples;
  } catch (e) {
    console.warn('[NAM Baker Web] Failed to decode built-in DI:', url, e);
    return null;
  }
}

async function ensureDemoModelMounted(key) {
  const spec = DEMO_MODELS.find((m) => m.key === key);
  if (!spec || !state.wasm) return null;
  if (!state.vfiles.has(spec.vpath)) {
    const res = await fetch(spec.url);
    if (!res.ok) return null;
    const buf = new Uint8Array(await res.arrayBuffer());
    mountVFile(spec.vpath, buf);
  }
  if (!state.zipEntries.has(spec.vpath)) {
    const p = wasmWriteStr(spec.vpath);
    const entries = wasmCallJson(state.wasm._nbw_list_zip_models, p);
    state.wasm._free(p);
    state.zipEntries.set(spec.vpath, entries);
  }
  return spec;
}

async function applyDemoModelToNode(key, node) {
  const spec = await ensureDemoModelMounted(key);
  if (!spec) return;
  const entries = state.zipEntries.get(spec.vpath) || [];
  const chosen = entries.includes(spec.defaultEntry) ? spec.defaultEntry : entries[0];
  node.params._zipPath = spec.vpath;
  node.params.model_path = chosen ? `${spec.vpath}|${chosen}` : '';
  probeNodeModel(node);
  state.dirty = true;
  renderAll();
  syncGraphEverywhere();
}

async function loadDemoRig() {
  if (!state.wasm) return;
  clearBakedResults();
  await Promise.all(DEMO_MODELS.map((m) => ensureDemoModelMounted(m.key)));

  const mkNam = (id, label, x, y, key) => {
    const spec = DEMO_MODELS.find((m) => m.key === key);
    const entries = (spec && state.zipEntries.get(spec.vpath)) || [];
    const chosen = (spec && entries.includes(spec.defaultEntry)) ? spec.defaultEntry : entries[0];
    const params = defaultParamsFor('nam');
    if (spec && chosen) {
      params._zipPath = spec.vpath;
      params.model_path = `${spec.vpath}|${chosen}`;
    }
    const n = { id, type: 'nam', label, x, y, params };
    probeNodeModel(n);
    return n;
  };

  state.nodes = [
    { id: 1, type: 'input',   label: 'Input',         x: 32,  y: 112, params: defaultParamsFor('input') },
    mkNam(2, 'Boost Pack',                            158, 112, 'boost'),
    { id: 3, type: 'demixer', label: 'Demixer',       x: 284, y: 112, params: defaultParamsFor('demixer') },
    mkNam(4, "'65 Super Rev",                         414, 24,  'fender'),
    mkNam(5, "'64 VOX AC30",                          414, 196, 'vox'),
    { id: 6, type: 'mixer',   label: 'Mixer',         x: 544, y: 112, params: defaultParamsFor('mixer') },
    { id: 7, type: 'output',  label: 'Output',        x: 670, y: 112, params: defaultParamsFor('output') },
  ];
  state.edges = [
    { src_node: 1, src_port: 0, dst_node: 2, dst_port: 0 },
    { src_node: 2, src_port: 0, dst_node: 3, dst_port: 0 },
    { src_node: 3, src_port: 0, dst_node: 4, dst_port: 0 },
    { src_node: 3, src_port: 1, dst_node: 5, dst_port: 0 },
    { src_node: 4, src_port: 0, dst_node: 6, dst_port: 0 },
    { src_node: 5, src_port: 0, dst_node: 6, dst_port: 1 },
    { src_node: 6, src_port: 0, dst_node: 7, dst_port: 0 },
  ];
  state.nextNodeId = 8;
  state.selectedNodeId = 2;
  state.dirty = false;

  // Auto-fit view nicely inside current canvas viewport
  fitCanvasToRig();

  renderAll();
  syncGraphEverywhere();
}

// ============================================================================
// Graph Model & Serialization (.nambake.json schema v1)
// ============================================================================

function defaultParamsFor(type) {
  switch (type) {
    case 'input':
    case 'output':
      return { trim_db: 0.0, reference_dbu: 12.0 };
    case 'nam':
      return {
        model_path: '', bypass: 0, auto_dbu_calibrate: 1, active_tier: 0,
        input_trim_db: 0.0, output_trim_db: 0.0,
        _meta: null, _zipPath: ''
      };
    case 'gain':
      return { gain_db: 0.0, invert_polarity: 0, bypass: 0 };
    case 'eq':
      return {
        bypass: 0,
        bands: [
          { enabled: 1, type: 1, freq_hz: 100,  gain_db: 0, q: 0.71 },
          { enabled: 1, type: 0, freq_hz: 400,  gain_db: 0, q: 1.0  },
          { enabled: 1, type: 0, freq_hz: 1200, gain_db: 0, q: 1.0  },
          { enabled: 1, type: 2, freq_hz: 4500, gain_db: 0, q: 0.71 },
        ]
      };
    case 'mixer':
      return {
        num_inputs: 2, master_gain_db: 0.0,
        input_gain_db: [0, 0, 0, 0],
        input_mute: [0, 0, 0, 0],
        input_invert_polarity: [0, 0, 0, 0],
        input_phase_deg: [0, 0, 0, 0],
        input_delay_ms: [0, 0, 0, 0],
      };
    case 'demixer':
      return {
        num_outputs: 2, mode: 0, slope: 1, low_freq_hz: 800, high_freq_hz: 2500,
        output_gain_db: [0, 0, 0, 0],
        output_mute: [0, 0, 0, 0],
      };
    default:
      return {};
  }
}

function getPortCounts(node) {
  if (node.type === 'mixer') return { ins: Math.max(2, Math.min(4, node.params.num_inputs || 2)), outs: 1 };
  if (node.type === 'demixer') {
    const m = node.params.mode || 0;
    const outs = m === 2 ? 3 : (m === 1 ? 2 : Math.max(2, Math.min(4, node.params.num_outputs || 2)));
    return { ins: 1, outs };
  }
  const def = PEDAL_DEFS.find((d) => d.type === node.type);
  return { ins: def ? def.inPorts : 1, outs: def ? def.outPorts : 1 };
}

function addNode(type, x, y, customParams = null, customLabel = null) {
  const def = PEDAL_DEFS.find((d) => d.type === type);
  if (!def) return null;
  const id = state.nextNodeId++;
  const node = {
    id,
    type,
    label: customLabel || def.label,
    x: Math.round(x),
    y: Math.round(y),
    params: customParams ? structuredClone(customParams) : defaultParamsFor(type),
  };
  state.nodes.push(node);
  state.selectedNodeId = id;
  state.dirty = true;
  renderAll();
  syncGraphEverywhere();
  return node;
}

function deleteNode(id) {
  state.nodes = state.nodes.filter((n) => n.id !== id);
  state.edges = state.edges.filter((e) => e.src_node !== id && e.dst_node !== id);
  if (state.selectedNodeId === id) state.selectedNodeId = null;
  state.dirty = true;
  renderAll();
  syncGraphEverywhere();
}

function duplicateNode(id) {
  const src = state.nodes.find((n) => n.id === id);
  if (!src) return;
  addNode(src.type, src.x + 36, src.y + 36, src.params, src.label);
}

function exportRecipeJson() {
  return JSON.stringify({
    schema_version: 1,
    target_sample_rate: state.sampleRate,
    nodes: state.nodes.map((n) => {
      const p = structuredClone(n.params);
      delete p._meta;
      delete p._zipPath;
      return {
        id: n.id,
        type: n.type,
        label: n.label,
        pos: { x: n.x, y: n.y },
        params: p,
      };
    }),
    edges: state.edges.map((e) => ({
      src_node: e.src_node,
      src_port: e.src_port,
      dst_node: e.dst_node,
      dst_port: e.dst_port,
    })),
  }, null, 2);
}

function loadRecipeFromObject(obj) {
  clearBakedResults();
  state.nodes = [];
  state.edges = [];
  state.selectedNodeId = null;
  state.sampleRate = obj.target_sample_rate || 48000;
  let maxId = 0;
  (obj.nodes || []).forEach((raw, idx) => {
    if (raw.type === 'vst3') return; // Browser cannot host native VST3 DLLs
    const id = raw.id || (idx + 1);
    if (id > maxId) maxId = id;
    const base = defaultParamsFor(raw.type);
    const params = Object.assign(base, raw.params || {});
    const x = raw.pos ? raw.pos.x : (80 + idx * 190);
    const y = raw.pos ? raw.pos.y : 120;
    state.nodes.push({ id, type: raw.type, label: raw.label || raw.type.toUpperCase(), x, y, params });
  });
  state.nextNodeId = maxId + 1;
  const validIds = new Set(state.nodes.map((n) => n.id));
  const loadedEdges = [];
  for (const e of (obj.edges || [])) {
    if (!validIds.has(e.src_node) || !validIds.has(e.dst_node) || e.src_node === e.dst_node) continue;
    // Enforce 1-to-1 port connections (no output fan-out, no input fan-in)
    for (let i = loadedEdges.length - 1; i >= 0; --i) {
      const prev = loadedEdges[i];
      if ((prev.src_node === e.src_node && prev.src_port === e.src_port) ||
          (prev.dst_node === e.dst_node && prev.dst_port === e.dst_port)) {
        loadedEdges.splice(i, 1);
      }
    }
    loadedEdges.push({ src_node: e.src_node, src_port: e.src_port, dst_node: e.dst_node, dst_port: e.dst_port });
  }
  state.edges = loadedEdges;
  state.dirty = false;
  fitCanvasToRig();
  renderAll();
  syncGraphEverywhere();
}

function clearBakedResults() {
  state.baked.fullWeights = null;
  state.baked.liteWeights = null;
  state.baked.fullEsr = null;
  state.baked.liteEsr = null;
  state.baked.fullWave = null;
  state.baked.liteWave = null;
  state.auditionSource = 0;
  updateAbButtons();
  $('export-row').hidden = true;
  $('bake-progress').hidden = true;
  setMobileBakeStatus('', false);
  if (state.workletNode) state.workletNode.port.postMessage({ type: 'clear_baked' });
}

// ============================================================================
// Sync Graph -> WASM Validation + AudioWorklet + Waveform Preview
// ============================================================================

let previewTimer = null;

function syncGraphEverywhere() {
  if (!state.wasm) return;
  const json = exportRecipeJson();
  const p = wasmWriteStr(json);
  const val = wasmCallJson(state.wasm._nbw_validate_graph_json, p, state.sampleRate);
  state.wasm._free(p);

  const badge = $('dag-status');
  if (state.nodes.length === 0) {
    badge.className = 'status-pill status-neutral';
    badge.textContent = 'Empty Canvas';
  } else if (val.valid) {
    badge.className = 'status-pill status-ok';
    badge.textContent = tr('status.valid_dag', 'Valid DAG');
  } else {
    badge.className = 'status-pill status-err';
    badge.textContent = val.message || 'Invalid DAG';
  }

  if (state.workletNode && val.valid) {
    state.workletNode.port.postMessage({ type: 'sync_graph', json });
  }

  clearTimeout(previewTimer);
  previewTimer = setTimeout(() => updateTeacherWaveform(val.valid, json), 180);
}

function updateTeacherWaveform(isValid, json) {
  if (!isValid || !state.wasm || !state.previewDi) {
    state.baked.teacherWave = null;
    drawWaveform();
    return;
  }
  const n = state.previewDi.length;
  const inPtr = state.wasm._malloc(n * 4);
  const outPtr = state.wasm._malloc(n * 4);
  state.wasm.HEAPF32.set(state.previewDi, inPtr >> 2);
  const jPtr = wasmWriteStr(json);
  const rc = state.wasm._nbw_render_graph_offline(jPtr, state.sampleRate, inPtr, outPtr, n);
  state.wasm._free(jPtr);
  if (rc === 0) {
    state.baked.teacherWave = new Float32Array(state.wasm.HEAPF32.buffer, outPtr, n).slice();
  }
  state.wasm._free(inPtr);
  state.wasm._free(outPtr);
  drawWaveform();
}

function renderStudentWaveform(isFull, weights) {
  if (!state.wasm || !state.previewDi || !weights) return;
  const n = state.previewDi.length;
  const wPtr = state.wasm._malloc(weights.length * 4);
  const inPtr = state.wasm._malloc(n * 4);
  const outPtr = state.wasm._malloc(n * 4);
  state.wasm.HEAPF32.set(weights, wPtr >> 2);
  state.wasm.HEAPF32.set(state.previewDi, inPtr >> 2);
  const rc = state.wasm._nbw_render_a2_weights_offline(
    isFull ? 8 : 3, wPtr, weights.length, state.sampleRate, inPtr, outPtr, n
  );
  if (rc === 0) {
    const wave = new Float32Array(state.wasm.HEAPF32.buffer, outPtr, n).slice();
    if (isFull) state.baked.fullWave = wave;
    else state.baked.liteWave = wave;
  }
  state.wasm._free(wPtr);
  state.wasm._free(inPtr);
  state.wasm._free(outPtr);
  drawWaveform();
}

// ============================================================================
// Model / ZIP File Loading into MEMFS
// ============================================================================

async function loadModelFileIntoNode(file, node) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const safeName = file.name.replace(/[^a-zA-Z0-9._\-\u4e00-\u9fff]/g, '_');
  const vpath = `/models/${Date.now()}_${safeName}`;
  mountVFile(vpath, buf);

  if (file.name.toLowerCase().endsWith('.zip')) {
    const p = wasmWriteStr(vpath);
    const entries = wasmCallJson(state.wasm._nbw_list_zip_models, p);
    state.wasm._free(p);
    state.zipEntries.set(vpath, entries);
    node.params._zipPath = vpath;
    if (entries.length > 0) {
      node.params.model_path = `${vpath}|${entries[0]}`;
      probeNodeModel(node);
    }
  } else {
    node.params._zipPath = '';
    node.params.model_path = vpath;
    probeNodeModel(node);
  }
  state.dirty = true;
  renderAll();
  syncGraphEverywhere();
}

function probeNodeModel(node) {
  if (!state.wasm || !node.params.model_path) return;
  const p = wasmWriteStr(node.params.model_path);
  const meta = wasmCallJson(state.wasm._nbw_probe_nam, p);
  state.wasm._free(p);
  node.params._meta = meta.ok ? meta : null;
}

function shortModelTitle(modelPath) {
  if (!modelPath) return 'Drop .nam / .zip';
  const pipe = modelPath.indexOf('|');
  const raw = pipe >= 0 ? modelPath.slice(pipe + 1) : modelPath.split('/').pop();
  const clean = raw.replace(/^\d+_/, '').replace(/\.(nam|namb)$/i, '');
  return clean.length > 18 ? clean.slice(0, 17) + '…' : clean;
}

// ============================================================================
// Rounded Orthogonal SVG Patch Cables
// ============================================================================

function buildRoundedOrthoPath(x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const stub = 22;
  const rMax = 14;
  let pts;
  if (dx >= stub * 2) {
    const midX = x1 + dx * 0.5;
    pts = [[x1, y1], [midX, y1], [midX, y2], [x2, y2]];
  } else {
    const midY = Math.abs(dy) > 20 ? (y1 + dy * 0.5) : (y1 + 68);
    pts = [[x1, y1], [x1 + stub, y1], [x1 + stub, midY], [x2 - stub, midY], [x2 - stub, y2], [x2, y2]];
  }

  // Convert polyline corners into smooth quadratic arcs
  let d = `M ${pts[0][0] + CABLE_OFFSET} ${pts[0][1] + CABLE_OFFSET}`;
  for (let i = 1; i < pts.length - 1; ++i) {
    const p0 = pts[i - 1], p1 = pts[i], p2 = pts[i + 1];
    const v1x = p0[0] - p1[0], v1y = p0[1] - p1[1];
    const v2x = p2[0] - p1[0], v2y = p2[1] - p1[1];
    const l1 = Math.hypot(v1x, v1y), l2 = Math.hypot(v2x, v2y);
    const r = Math.min(rMax, l1 * 0.45, l2 * 0.45);
    if (r < 1) {
      d += ` L ${p1[0] + CABLE_OFFSET} ${p1[1] + CABLE_OFFSET}`;
      continue;
    }
    const ax = p1[0] + (v1x / l1) * r;
    const ay = p1[1] + (v1y / l1) * r;
    const bx = p1[0] + (v2x / l2) * r;
    const by = p1[1] + (v2y / l2) * r;
    d += ` L ${ax + CABLE_OFFSET} ${ay + CABLE_OFFSET}`;
    d += ` Q ${p1[0] + CABLE_OFFSET} ${p1[1] + CABLE_OFFSET} ${bx + CABLE_OFFSET} ${by + CABLE_OFFSET}`;
  }
  const last = pts[pts.length - 1];
  d += ` L ${last[0] + CABLE_OFFSET} ${last[1] + CABLE_OFFSET}`;
  return d;
}

function getJackCanvasCoords(nodeId, isOutput, portIdx) {
  const sel = `.jack[data-node="${nodeId}"][data-dir="${isOutput ? 'out' : 'in'}"][data-port="${portIdx}"]`;
  const el = $('node-layer').querySelector(sel);
  if (!el) return null;
  const pedal = el.closest('.pedal');
  const node = state.nodes.find((n) => n.id === nodeId);
  if (!pedal || !node) return null;
  return {
    x: node.x + el.offsetLeft + el.offsetWidth * 0.5,
    y: node.y + el.offsetTop + el.offsetHeight * 0.5,
  };
}

function renderCables() {
  const svg = $('cable-layer');
  svg.innerHTML = '';

  state.edges.forEach((e, idx) => {
    const a = getJackCanvasCoords(e.src_node, true, e.src_port);
    const b = getJackCanvasCoords(e.dst_node, false, e.dst_port);
    if (!a || !b) return;
    const d = buildRoundedOrthoPath(a.x, a.y, b.x, b.y);
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.setAttribute('class', 'cable-group');
    g.innerHTML = `
      <path class="cable-shadow" d="${d}" transform="translate(0, 2.5)" />
      <path class="cable-main" d="${d}" />
      <path class="cable-sheen" d="${d}" transform="translate(0, -0.7)" />
      <path class="cable-hit" d="${d}" />
    `;
    g.addEventListener('click', (ev) => {
      ev.stopPropagation();
      state.edges.splice(idx, 1);
      state.dirty = true;
      renderCables();
      syncGraphEverywhere();
    });
    svg.appendChild(g);
  });

  if (state.draggingCable) {
    const dc = state.draggingCable;
    const d = buildRoundedOrthoPath(dc.x1, dc.y1, dc.x2, dc.y2);
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    p.setAttribute('class', 'cable-preview');
    p.setAttribute('d', d);
    svg.appendChild(p);
  }
}

// ============================================================================
// Render Skeuomorphic Pedals & Dock
// ============================================================================

/* Mondrian / De Stijl x Starfield color-block artwork (reference render aesthetic):
 * Tonal ceramic upper deck + stepped L-block, horizontal gold bar, burnt orange block,
 * translucent dark overlap tiles, bold crimson bottom-right & crisp ivory architectural gridlines. */
function buildStarfieldStripesSvg(type, w = 88, h = 136, mini = false) {
  const configs = {
    input:   { cL: 'var(--sf-navy)',   cBar: 'var(--sf-gold)',   cTopR: 'var(--sf-panel-mid)', cBotR: 'var(--sf-panel-mid)', flip: false, minimal: true },
    output:  { cL: 'var(--sf-red)',    cBar: 'var(--sf-gold)',   cTopR: 'var(--sf-panel-mid)', cBotR: 'var(--sf-panel-mid)', flip: true,  minimal: true },
    nam:     { cL: 'var(--sf-navy)',   cBar: 'var(--sf-gold)',   cTopR: 'var(--sf-orange)',    cBotR: 'var(--sf-red)',       flip: false, minimal: false },
    gain:    { cL: 'var(--sf-red)',    cBar: 'var(--sf-orange)', cTopR: 'var(--sf-gold)',      cBotR: 'var(--sf-navy)',      flip: false, minimal: false },
    eq:      { cL: 'var(--sf-navy)',   cBar: 'var(--sf-gold)',   cTopR: 'var(--sf-red)',       cBotR: 'var(--sf-orange)',    flip: true,  minimal: false },
    mixer:   { cL: 'var(--sf-gold)',   cBar: 'var(--sf-navy)',   cTopR: 'var(--sf-red)',       cBotR: 'var(--sf-orange)',    flip: false, minimal: false },
    demixer: { cL: 'var(--sf-orange)', cBar: 'var(--sf-gold)',   cTopR: 'var(--sf-navy)',      cBotR: 'var(--sf-red)',       flip: true,  minimal: false },
  };
  const cfg = configs[type] || configs.nam;
  const rx = (u) => (cfg.flip ? 1 - u : u) * w;
  const ry = (v) => v * h;
  const rect = (u0, v0, u1, v1, fill, op = 0.96) => {
    const a = rx(u0), b = rx(u1);
    const x = Math.min(a, b), rw = Math.abs(b - a);
    const y = ry(v0), rh = ry(v1) - y;
    return `<rect x="${x.toFixed(2)}" y="${y.toFixed(2)}" width="${rw.toFixed(2)}" height="${rh.toFixed(2)}" fill="${fill}" fill-opacity="${op}" />`;
  };
  const line = (u0, v0, u1, v1, cls, sw) =>
    `<line class="${cls}" x1="${rx(u0).toFixed(2)}" y1="${ry(v0).toFixed(2)}" x2="${rx(u1).toFixed(2)}" y2="${ry(v1).toFixed(2)}" stroke-width="${sw}" />`;

  const gw = mini ? 1.0 : 1.3;
  const fgw = mini ? 0.75 : 1.0;

  const blocks = [
    /* Tonal upper & bottom-left panels */
    rect(0.00, 0.00, 0.23, 0.35, 'var(--sf-panel-bright)', 1),
    rect(0.23, 0.00, 0.77, 0.35, 'var(--sf-panel-warm)', 1),
    rect(0.77, 0.00, 1.00, 0.35, 'var(--sf-panel-mid)', 1),
    rect(0.00, 0.72, 0.50, 1.00, 'var(--sf-panel-mid)', 1),
    /* Stepped L-shaped primary block */
    rect(0.00, 0.35, 0.23, 0.72, cfg.cL),
    rect(0.23, 0.35, 0.31, 0.465, cfg.cL),
    rect(0.23, 0.60, 0.50, 0.72, cfg.cL),
    /* Inner dark forest-teal overlap */
    rect(0.23, 0.465, 0.31, 0.60, '#243e37', 0.94),
    /* Central horizontal gold bar */
    rect(0.31, 0.465, 0.77, 0.60, cfg.cBar),
    rect(0.77, 0.465, 1.00, cfg.minimal ? 0.60 : 0.555, cfg.cBar),
    ...(cfg.minimal
      ? [rect(0.50, 0.60, 0.77, 0.72, '#243e37', 0.92)]
      : [
          rect(0.77, 0.35,  1.00, 0.465, cfg.cTopR),
          rect(0.77, 0.555, 1.00, 1.00,  cfg.cBotR),
          rect(0.50, 0.72,  0.77, 1.00,  cfg.cBotR),
          rect(0.50, 0.555, 0.77, 0.60,  '#8e242e', 0.94),
          rect(0.50, 0.60,  0.77, 0.72,  '#4a212d', 0.95),
        ]),
    /* Architectural Mondrian ivory gridlines */
    line(0.23, 0.35,  0.23, 0.60,  'mondrian-grid', gw),
    line(0.50, 0.00,  0.50, 0.35,  'mondrian-grid-faint', fgw),
    line(0.50, 0.60,  0.50, 1.00,  'mondrian-grid', gw),
    line(0.77, 0.00,  0.77, 0.35,  'mondrian-grid-faint', fgw),
    line(0.77, 0.35,  0.77, 1.00,  'mondrian-grid', gw),
    line(0.00, 0.16,  1.00, 0.16,  'mondrian-grid-faint', fgw),
    line(0.00, 0.35,  1.00, 0.35,  'mondrian-grid', gw),
    line(0.23, 0.465, 1.00, 0.465, 'mondrian-grid', gw),
    line(0.23, 0.60,  1.00, 0.60,  'mondrian-grid', gw),
    line(0.00, 0.72,  0.77, 0.72,  'mondrian-grid', gw),
    line(0.00, 0.85,  0.50, 0.85,  'mondrian-grid-faint', fgw),
  ].join('');

  return `<svg class="pedal-stripes" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">${blocks}</svg>`;
}

function randomFrogId() {
  return 1 + Math.floor(Math.random() * 4);
}

function getFrogIdForNode(nodeId) {
  let id = state.frogMap.get(nodeId);
  if (!id) {
    id = randomFrogId();
    state.frogMap.set(nodeId, id);
  }
  return id;
}

function getFrogIdForDock(type) {
  let id = state.dockFrogMap.get(type);
  if (!id) {
    id = randomFrogId();
    state.dockFrogMap.set(type, id);
  }
  return id;
}

function buildPedalBgMarkup(type, w, h, mini, frogId) {
  if (state.frogMode) {
    return `<img class="pedal-frog-bg" src="./assets/nw${frogId}.webp" alt="" draggable="false" />`;
  }
  return buildStarfieldStripesSvg(type, w, h, mini);
}

function renderPedalDock() {
  const dock = $('pedal-dock');
  dock.innerHTML = '';
  PEDAL_DEFS.forEach((def) => {
    const el = document.createElement('div');
    el.className = `dock-pedal ${def.cls}`;
    el.draggable = true;
    const isStomp = ['nam', 'gain', 'eq'].includes(def.type);
    let iconHtml = '<div class="dock-mini-knob"></div>';
    if (def.type === 'nam') iconHtml = '<div class="dock-mini-oled"></div>';
    else if (def.type === 'eq') iconHtml = '<div class="dock-mini-bars"><i style="height:8px"></i><i style="height:13px"></i><i style="height:10px"></i><i style="height:6px"></i></div>';
    else if (def.type === 'mixer' || def.type === 'demixer') {
      iconHtml = '<div class="dock-mini-bars"><i style="height:12px"></i><i style="height:7px"></i><i style="height:12px"></i></div>';
    }

    el.innerHTML = `
      ${buildPedalBgMarkup(def.type, 56, 80, true, getFrogIdForDock(def.type))}
      <div class="dock-pedal-head">
        <div class="dock-pedal-name">${def.label}</div>
        ${isStomp ? '<span class="dock-pill"></span>' : ''}
      </div>
      <div class="dock-pedal-icon">${iconHtml}</div>
      ${isStomp ? '<div class="dock-mini-switch"></div>' : '<div class="dock-mini-bracket"></div>'}
    `;
    el.addEventListener('dragstart', (ev) => {
      ev.dataTransfer.setData('application/x-nb-pedal', def.type);
    });
    el.addEventListener('click', () => {
      const rect = $('canvas-wrap').getBoundingClientRect();
      const cx = (rect.width * 0.5 - state.panX) / state.zoom - 44 + (state.nodes.length % 5) * 18;
      const cy = (rect.height * 0.5 - state.panY) / state.zoom - 68 + (state.nodes.length % 4) * 16;
      addNode(def.type, cx, cy);
    });
    dock.appendChild(el);
  });
}

/* Reusable sculpted 3D reference-style porcelain dial knob with recessed dark groove & warm amber arc */
function createSculptedKnob({ value, min, max, defaultVal, bipolar = false, log = false, size = 64, formatVal, onChange }) {
  const wrap = document.createElement('div');
  wrap.className = 'knob-wrap';

  const toNorm = (v) => {
    if (log) {
      const l0 = Math.log10(Math.max(1, min));
      const l1 = Math.log10(Math.max(1, max));
      return Math.max(0, Math.min(1, (Math.log10(Math.max(1, v)) - l0) / (l1 - l0)));
    }
    return Math.max(0, Math.min(1, (v - min) / (max - min)));
  };
  const fromNorm = (t) => {
    const c = Math.max(0, Math.min(1, t));
    if (log) {
      const l0 = Math.log10(Math.max(1, min));
      const l1 = Math.log10(Math.max(1, max));
      return Math.pow(10, l0 + c * (l1 - l0));
    }
    return min + c * (max - min);
  };

  const knob = document.createElement('div');
  knob.className = 'dial-knob';
  knob.style.width = `${size}px`;
  knob.style.height = `${size}px`;
  knob.innerHTML = `
    <div class="dial-cap">
      <img class="dial-cap-img dial-pointer-wrap" src="./assets/knob.webp" alt="" draggable="false" />
    </div>
  `;
  const valEl = document.createElement('div');
  valEl.className = 'knob-val';
  wrap.append(knob, valEl);

  const ptrWrap = knob.querySelector('.dial-pointer-wrap');

  let curVal = value;
  const paint = (v) => {
    curVal = v;
    const n = toNorm(v);
    const deg = n * 270 - 135;
    ptrWrap.style.transform = `rotate(${deg.toFixed(1)}deg)`;
    valEl.textContent = formatVal(v);
  };
  paint(curVal);

  knob.addEventListener('pointerdown', (ev) => {
    ev.stopPropagation();
    ev.preventDefault();
    knob.setPointerCapture(ev.pointerId);
    const startY = ev.clientY;
    const startNorm = toNorm(curVal);
    const onMove = (mv) => {
      if (mv.pointerId !== ev.pointerId) return;
      const sens = mv.shiftKey ? 0.0018 : 0.006;
      const next = fromNorm(startNorm + (startY - mv.clientY) * sens);
      paint(next);
      onChange(next);
    };
    const onUp = (upEv) => {
      if (upEv.pointerId !== ev.pointerId) return;
      knob.removeEventListener('pointermove', onMove);
      knob.removeEventListener('pointerup', onUp);
      knob.removeEventListener('pointercancel', onUp);
    };
    knob.addEventListener('pointermove', onMove);
    knob.addEventListener('pointerup', onUp);
    knob.addEventListener('pointercancel', onUp);
  });
  knob.addEventListener('dblclick', (ev) => {
    ev.stopPropagation();
    paint(defaultVal);
    onChange(defaultVal);
  });

  return wrap;
}

function renderNodes() {
  const layer = $('node-layer');
  layer.innerHTML = '';

  for (const node of state.nodes) {
    const def = PEDAL_DEFS.find((d) => d.type === node.type) || PEDAL_DEFS[0];
    const hasBypass = ['nam', 'gain', 'eq'].includes(node.type);
    const bypassed = hasBypass && !!node.params.bypass;

    const el = document.createElement('div');
    el.className = `pedal ${def.cls}${node.id === state.selectedNodeId ? ' selected' : ''}${bypassed ? ' is-bypassed' : ''}`;
    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;
    el.dataset.id = String(node.id);

    // Mondrian color-block artwork (or Milk Frog easter egg background!)
    el.insertAdjacentHTML('afterbegin', buildPedalBgMarkup(node.type, 88, 136, false, getFrogIdForNode(node.id)));

    const toggleBypass = () => {
      if (!hasBypass) return;
      node.params.bypass = node.params.bypass ? 0 : 1;
      renderAll();
      syncGraphEverywhere();
    };

    // Top Silkscreen Header + Reference Pill Toggle Switch (or Hardware Tag)
    const head = document.createElement('div');
    head.className = 'pedal-head';
    head.innerHTML = `<span class="pedal-title">${node.label}</span>`;
    if (hasBypass) {
      const toggle = document.createElement('button');
      toggle.type = 'button';
      toggle.className = `pill-toggle${bypassed ? ' bypassed' : ''}`;
      toggle.title = bypassed ? 'Bypassed (Click to engage)' : 'Active (Click to bypass)';
      toggle.innerHTML = '<span class="pill-toggle-nub"></span><img class="led-bezel-img" src="./assets/led_bezel.webp" alt="" draggable="false" />';
      toggle.addEventListener('pointerdown', (ev) => ev.stopPropagation());
      toggle.addEventListener('click', (ev) => {
        ev.stopPropagation();
        toggleBypass();
      });
      head.appendChild(toggle);
    } else {
      const tag = document.createElement('span');
      tag.className = 'pedal-badge';
      if (node.type === 'input') tag.textContent = 'IN';
      else if (node.type === 'output') tag.textContent = 'OUT';
      else if (node.type === 'mixer') tag.textContent = `${node.params.num_inputs || 2}CH`;
      else if (node.type === 'demixer') {
        const m = node.params.mode || 0;
        tag.textContent = m === 2 ? '3-WAY' : (m === 1 ? '2-WAY' : 'SPLIT');
      }
      head.appendChild(tag);
    }
    el.appendChild(head);

    // Unified Faceplate Body
    const body = document.createElement('div');
    body.className = 'pedal-body';

    if (node.type === 'input' || node.type === 'output') {
      const sub = document.createElement('div');
      sub.className = 'pedal-subtitle';
      sub.textContent = node.type === 'input' ? 'HI-Z BUFFER' : 'LINE DRIVER';
      body.appendChild(sub);

      const knobWrap = createSculptedKnob({
        value: node.params.trim_db || 0,
        min: -24,
        max: 24,
        defaultVal: 0,
        bipolar: true,
        size: 38,
        formatVal: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}dB`,
        onChange: (v) => {
          node.params.trim_db = Math.round(v * 10) / 10;
          if (state.selectedNodeId === node.id) renderInspector();
          syncGraphEverywhere();
        },
      });
      body.appendChild(knobWrap);

      const meter = document.createElement('div');
      meter.className = 'meter-bar';
      meter.innerHTML = `<div class="meter-fill" id="meter-${node.id}"></div>`;
      body.appendChild(meter);

      const jackEmblem = document.createElement('div');
      jackEmblem.className = 'jack-emblem';
      jackEmblem.innerHTML = '<div class="jack-emblem-hex"></div><div class="jack-emblem-ring"><div class="jack-emblem-hole"></div></div>';
      body.appendChild(jackEmblem);
    } else if (node.type === 'nam') {
      const sub = document.createElement('div');
      sub.className = 'pedal-subtitle';
      sub.textContent = node.params.model_path ? shortModelTitle(node.params.model_path) : 'NEURAL AMP MODEL';
      body.appendChild(sub);

      const oled = document.createElement('div');
      oled.className = `pedal-oled${node.params.model_path ? '' : ' is-empty'}`;
      if (node.params.model_path && node.params._meta) {
        const srK = Math.round((node.params._meta.sample_rate || 48000) / 1000);
        oled.textContent = `${node.params._meta.architecture || 'NAM'} · ${srK}k`;
      } else {
        oled.textContent = shortModelTitle(node.params.model_path);
      }
      oled.addEventListener('pointerdown', (ev) => ev.stopPropagation());
      oled.addEventListener('click', (ev) => {
        ev.stopPropagation();
        state.pendingFileTargetNodeId = node.id;
        $('file-model').click();
      });
      body.appendChild(oled);

      // Reference-style ◀ ▶ preset stepper + dropdown when loaded from .zip pack
      const zEntries = node.params._zipPath ? state.zipEntries.get(node.params._zipPath) : null;
      if (zEntries && zEntries.length > 0) {
        const stepper = document.createElement('div');
        stepper.className = 'preset-stepper';
        const curIdx = Math.max(0, zEntries.findIndex((entry) => `${node.params._zipPath}|${entry}` === node.params.model_path));

        const stepTo = (nextIdx) => {
          const idx = (nextIdx + zEntries.length) % zEntries.length;
          node.params.model_path = `${node.params._zipPath}|${zEntries[idx]}`;
          probeNodeModel(node);
          renderAll();
          syncGraphEverywhere();
        };

        const prevBtn = document.createElement('button');
        prevBtn.type = 'button';
        prevBtn.className = 'tactile-btn tactile-step';
        prevBtn.textContent = '◀';
        prevBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
        prevBtn.addEventListener('click', (ev) => { ev.stopPropagation(); stepTo(curIdx - 1); });

        const sel = document.createElement('select');
        sel.className = 'pedal-select';
        zEntries.forEach((entry) => {
          const opt = document.createElement('option');
          opt.value = `${node.params._zipPath}|${entry}`;
          opt.textContent = entry.split('/').pop().replace(/\.(nam|namb)$/i, '');
          if (opt.value === node.params.model_path) opt.selected = true;
          sel.appendChild(opt);
        });
        sel.addEventListener('pointerdown', (ev) => ev.stopPropagation());
        sel.addEventListener('change', () => {
          node.params.model_path = sel.value;
          probeNodeModel(node);
          renderAll();
          syncGraphEverywhere();
        });

        const nextBtn = document.createElement('button');
        nextBtn.type = 'button';
        nextBtn.className = 'tactile-btn tactile-step';
        nextBtn.textContent = '▶';
        nextBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
        nextBtn.addEventListener('click', (ev) => { ev.stopPropagation(); stepTo(curIdx + 1); });

        stepper.append(prevBtn, sel, nextBtn);
        body.appendChild(stepper);
      } else {
        const loadBtn = document.createElement('button');
        loadBtn.type = 'button';
        loadBtn.className = 'tactile-btn tactile-wide';
        loadBtn.textContent = node.params.model_path ? 'Change .nam…' : '+ Load .nam / .zip';
        loadBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
        loadBtn.addEventListener('click', (ev) => {
          ev.stopPropagation();
          state.pendingFileTargetNodeId = node.id;
          $('file-model').click();
        });
        body.appendChild(loadBtn);
      }

      const meter = document.createElement('div');
      meter.className = 'meter-bar';
      meter.innerHTML = `<div class="meter-fill" id="meter-${node.id}"></div>`;
      body.appendChild(meter);
    } else if (node.type === 'gain') {
      const sub = document.createElement('div');
      sub.className = 'pedal-subtitle';
      sub.textContent = 'LEVEL / BOOST';
      body.appendChild(sub);

      const knobWrap = createSculptedKnob({
        value: node.params.gain_db || 0,
        min: -24,
        max: 24,
        defaultVal: 0,
        bipolar: true,
        size: 40,
        formatVal: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}dB`,
        onChange: (v) => {
          node.params.gain_db = Math.round(v * 10) / 10;
          if (state.selectedNodeId === node.id) renderInspector();
          syncGraphEverywhere();
        },
      });
      body.appendChild(knobWrap);

      const polBtn = document.createElement('button');
      polBtn.type = 'button';
      polBtn.className = `tactile-btn${node.params.invert_polarity ? ' active' : ''}`;
      polBtn.textContent = node.params.invert_polarity ? 'Ø INV' : 'Ø';
      polBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
      polBtn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        node.params.invert_polarity = node.params.invert_polarity ? 0 : 1;
        renderAll();
        syncGraphEverywhere();
      });
      body.appendChild(polBtn);

      const meter = document.createElement('div');
      meter.className = 'meter-bar';
      meter.innerHTML = `<div class="meter-fill" id="meter-${node.id}"></div>`;
      body.appendChild(meter);
    } else if (node.type === 'eq') {
      const bands = node.params.bands || [];
      const enabledCount = bands.filter((b) => b.enabled).length;
      const sub = document.createElement('div');
      sub.className = 'pedal-subtitle';
      sub.textContent = `${enabledCount} / ${bands.length} BANDS`;
      body.appendChild(sub);

      const well = document.createElement('div');
      well.className = 'eq-well';
      bands.forEach((b) => {
        const col = document.createElement('div');
        col.className = 'eq-fader-col';
        const gnorm = Math.max(-1, Math.min(1, (b.gain_db || 0) / 18));
        const topPct = 50 - gnorm * 38;
        col.innerHTML = `
          <div class="eq-fader-track"></div>
          <div class="eq-fader-cap${b.enabled ? '' : ' off'}" style="top:${topPct.toFixed(1)}%"></div>
        `;
        well.appendChild(col);
      });
      body.appendChild(well);

      const meter = document.createElement('div');
      meter.className = 'meter-bar';
      meter.innerHTML = `<div class="meter-fill" id="meter-${node.id}"></div>`;
      body.appendChild(meter);
    } else if (node.type === 'mixer') {
      const rows = document.createElement('div');
      rows.className = 'mixer-rows';
      const nin = node.params.num_inputs || 2;
      for (let k = 0; k < nin; ++k) {
        const row = document.createElement('div');
        row.className = 'inline-ch';
        const invBtn = document.createElement('button');
        invBtn.type = 'button';
        invBtn.className = `tactile-btn tiny-chip${node.params.input_invert_polarity[k] ? ' active' : ''}`;
        invBtn.textContent = 'Ø';
        invBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
        invBtn.addEventListener('click', (ev) => {
          ev.stopPropagation();
          node.params.input_invert_polarity[k] = node.params.input_invert_polarity[k] ? 0 : 1;
          renderAll();
          syncGraphEverywhere();
        });
        const sl = document.createElement('input');
        sl.type = 'range'; sl.min = '0'; sl.max = '10'; sl.step = '0.05';
        sl.value = String(node.params.input_delay_ms[k] || 0);
        sl.addEventListener('pointerdown', (ev) => ev.stopPropagation());
        sl.addEventListener('input', () => {
          node.params.input_delay_ms[k] = parseFloat(sl.value);
          valSpan.textContent = `${node.params.input_delay_ms[k].toFixed(1)}ms`;
          syncGraphEverywhere();
        });
        const valSpan = document.createElement('span');
        valSpan.style.fontFamily = 'var(--font-mono)';
        valSpan.style.minWidth = '20px';
        valSpan.style.textAlign = 'right';
        valSpan.textContent = `${(node.params.input_delay_ms[k] || 0).toFixed(1)}`;
        row.append(invBtn, sl, valSpan);
        rows.appendChild(row);
      }
      body.appendChild(rows);

      const alignBtn = document.createElement('button');
      alignBtn.type = 'button';
      alignBtn.className = 'tactile-btn tactile-wide';
      alignBtn.textContent = 'Align';
      alignBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
      alignBtn.addEventListener('click', (ev) => { ev.stopPropagation(); runAutoAlign(node); });
      body.appendChild(alignBtn);

      const meter = document.createElement('div');
      meter.className = 'meter-bar';
      meter.innerHTML = `<div class="meter-fill" id="meter-${node.id}"></div>`;
      body.appendChild(meter);
    } else if (node.type === 'demixer') {
      const m = node.params.mode || 0;
      const sub = document.createElement('div');
      sub.className = 'pedal-subtitle';
      sub.textContent = m === 2 ? 'LR4 3-WAY XOVER' : (m === 1 ? 'LR4 2-WAY XOVER' : `${node.params.num_outputs || 2}× PARALLEL SPLIT`);
      body.appendChild(sub);

      if (m === 1) {
        const k1 = createSculptedKnob({
          value: node.params.low_freq_hz || 800,
          min: 60,
          max: 12000,
          defaultVal: 800,
          log: true,
          size: 38,
          formatVal: (v) => `${Math.round(v)}Hz`,
          onChange: (v) => {
            node.params.low_freq_hz = Math.round(v);
            if (state.selectedNodeId === node.id) renderInspector();
            syncGraphEverywhere();
          },
        });
        body.appendChild(k1);
      } else if (m === 2) {
        const dual = document.createElement('div');
        dual.className = 'knob-row-dual';
        dual.appendChild(createSculptedKnob({
          value: node.params.low_freq_hz || 500,
          min: 60,
          max: 10000,
          defaultVal: 500,
          log: true,
          size: 30,
          formatVal: (v) => `${Math.round(v)}`,
          onChange: (v) => {
            node.params.low_freq_hz = Math.round(v);
            if (state.selectedNodeId === node.id) renderInspector();
            syncGraphEverywhere();
          },
        }));
        dual.appendChild(createSculptedKnob({
          value: node.params.high_freq_hz || 2500,
          min: 120,
          max: 12000,
          defaultVal: 2500,
          log: true,
          size: 30,
          formatVal: (v) => `${Math.round(v)}`,
          onChange: (v) => {
            node.params.high_freq_hz = Math.round(v);
            if (state.selectedNodeId === node.id) renderInspector();
            syncGraphEverywhere();
          },
        }));
        body.appendChild(dual);
      } else {
        const outsCnt = Math.max(2, Math.min(4, node.params.num_outputs || 2));
        const win = document.createElement('div');
        win.className = 'split-window';
        const lines = [];
        for (let k = 0; k < outsCnt; ++k) {
          const ty = 12 + (k / (outsCnt - 1)) * 30;
          lines.push(`<line x1="56" y1="27" x2="112" y2="${ty.toFixed(1)}" stroke="#f472b6" stroke-width="2" />`);
          lines.push(`<circle cx="112" cy="${ty.toFixed(1)}" r="3.2" fill="#f472b6" />`);
        }
        win.innerHTML = `<svg viewBox="0 0 132 54"><line x1="18" y1="27" x2="56" y2="27" stroke="#f472b6" stroke-width="2.2" /><circle cx="18" cy="27" r="3.4" fill="#f472b6" />${lines.join('')}</svg>`;
        body.appendChild(win);

        const modeBtn = document.createElement('button');
        modeBtn.type = 'button';
        modeBtn.className = 'tactile-btn tactile-wide';
        modeBtn.textContent = `Outputs: ${outsCnt}×`;
        modeBtn.addEventListener('pointerdown', (ev) => ev.stopPropagation());
        modeBtn.addEventListener('click', (ev) => {
          ev.stopPropagation();
          node.params.num_outputs = outsCnt >= 4 ? 2 : (outsCnt + 1);
          renderAll();
          syncGraphEverywhere();
        });
        body.appendChild(modeBtn);
      }

      const meter = document.createElement('div');
      meter.className = 'meter-bar';
      meter.innerHTML = `<div class="meter-fill" id="meter-${node.id}"></div>`;
      body.appendChild(meter);
    }

    // Unified Footer: Sculpted 3D Brushed-Chrome Footswitch (bypassable) + Silkscreen Bracket
    const footer = document.createElement('div');
    footer.className = 'pedal-footer';
    if (hasBypass) {
      const fsw = document.createElement('button');
      fsw.type = 'button';
      fsw.className = 'footswitch';
      fsw.title = 'Footswitch (Toggle Bypass)';
      fsw.innerHTML = '<img class="footswitch-img" src="./assets/footswitch.webp" alt="" draggable="false" />';
      fsw.addEventListener('pointerdown', (ev) => ev.stopPropagation());
      fsw.addEventListener('click', (ev) => {
        ev.stopPropagation();
        toggleBypass();
      });
      footer.appendChild(fsw);
    }
    const bracket = document.createElement('div');
    bracket.className = 'pedal-bracket';
    footer.appendChild(bracket);
    body.appendChild(footer);

    el.appendChild(body);

    // Input & Output Jacks
    const { ins, outs } = getPortCounts(node);
    for (let i = 0; i < ins; ++i) {
      const jack = document.createElement('div');
      jack.className = 'jack jack-in';
      jack.dataset.node = String(node.id);
      jack.dataset.dir = 'in';
      jack.dataset.port = String(i);
      jack.style.top = `${((i + 1) / (ins + 1)) * 100}%`;
      jack.style.transform = 'translateY(-50%)';
      jack.innerHTML = '<img class="jack-img" src="./assets/jack.webp" alt="" draggable="false" />';
      jack.addEventListener('pointerup', (ev) => {
        ev.stopPropagation();
        if (state.draggingCable) {
          finishCable(node.id, i);
        }
      });
      el.appendChild(jack);
    }

    const bandTags = node.type === 'demixer'
      ? (node.params.mode === 2 ? ['L', 'M', 'H'] : (node.params.mode === 1 ? ['L', 'H'] : null))
      : null;

    for (let o = 0; o < outs; ++o) {
      const jack = document.createElement('div');
      const bandCls = bandTags ? ` jack-band-${bandTags[o]}` : '';
      jack.className = `jack jack-out${bandCls}`;
      jack.dataset.node = String(node.id);
      jack.dataset.dir = 'out';
      jack.dataset.port = String(o);
      jack.style.top = `${((o + 1) / (outs + 1)) * 100}%`;
      jack.style.transform = 'translateY(-50%)';
      jack.innerHTML = '<img class="jack-img" src="./assets/jack.webp" alt="" draggable="false" />';
      jack.addEventListener('pointerdown', (ev) => {
        ev.stopPropagation();
        ev.preventDefault();
        const pt = getJackCanvasCoords(node.id, true, o);
        if (!pt) return;
        state.draggingCable = { srcNode: node.id, srcPort: o, x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y };
      });
      if (bandTags) {
        const tag = document.createElement('span');
        tag.className = 'jack-tag';
        tag.textContent = bandTags[o];
        tag.style.top = jack.style.top;
        tag.style.transform = 'translateY(-50%)';
        el.appendChild(tag);
      }
      el.appendChild(jack);
    }

    // Drag pedal on canvas (Pointer Events for desktop mouse + mobile touch)
    el.addEventListener('pointerdown', (ev) => {
      if (ev.pointerType === 'mouse' && ev.button !== 0) return;
      if (ev.target.closest('select, input, button, .jack, .dial-knob, .pill-toggle, .footswitch, .pedal-oled')) return;
      ev.stopPropagation();
      state.selectedNodeId = node.id;
      renderInspector();
      document.querySelectorAll('.pedal.selected').forEach((p) => p.classList.remove('selected'));
      el.classList.add('selected');

      const pid = ev.pointerId;
      const sx = ev.clientX, sy = ev.clientY;
      const nx = node.x, ny = node.y;
      let moved = false;
      const onMove = (mv) => {
        if (mv.pointerId !== pid) return;
        if (!moved && Math.hypot(mv.clientX - sx, mv.clientY - sy) < 4) return;
        moved = true;
        node.x = Math.round(nx + (mv.clientX - sx) / state.zoom);
        node.y = Math.round(ny + (mv.clientY - sy) / state.zoom);
        el.style.left = `${node.x}px`;
        el.style.top = `${node.y}px`;
        renderCables();
      };
      const onUp = (upEv) => {
        if (upEv.pointerId !== pid) return;
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });

    // Right-click context menu
    el.addEventListener('contextmenu', (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      state.selectedNodeId = node.id;
      renderAll();
      const menu = $('ctx-menu');
      menu.style.left = `${ev.clientX}px`;
      menu.style.top = `${ev.clientY}px`;
      $('ctx-bypass').hidden = !hasBypass;
      menu.hidden = false;
    });

    // Drop .nam / .zip directly onto a NAM pedal
    if (node.type === 'nam') {
      el.addEventListener('dragover', (ev) => { ev.preventDefault(); ev.stopPropagation(); });
      el.addEventListener('drop', async (ev) => {
        ev.preventDefault(); ev.stopPropagation();
        $('canvas-wrap').classList.remove('drag-over');
        const f = ev.dataTransfer.files && ev.dataTransfer.files[0];
        if (f && /\.(nam|namb|zip)$/i.test(f.name)) {
          await loadModelFileIntoNode(f, node);
        }
      });
    }

    layer.appendChild(el);
  }

  requestAnimationFrame(renderCables);
}

function hasGraphPath(edges, fromNode, targetNode) {
  if (fromNode === targetNode) return true;
  const visited = new Set([fromNode]);
  const queue = [fromNode];
  while (queue.length > 0) {
    const cur = queue.shift();
    for (const e of edges) {
      if (e.src_node === cur && !visited.has(e.dst_node)) {
        if (e.dst_node === targetNode) return true;
        visited.add(e.dst_node);
        queue.push(e.dst_node);
      }
    }
  }
  return false;
}

function finishCable(dstNode, dstPort) {
  const dc = state.draggingCable;
  state.draggingCable = null;
  if (!dc || dc.srcNode === dstNode) { renderCables(); return; }
  const exists = state.edges.some((e) =>
    e.src_node === dc.srcNode && e.src_port === dc.srcPort && e.dst_node === dstNode && e.dst_port === dstPort
  );
  if (!exists) {
    // Disallow output fan-out (require Demixer) and input fan-in (require Mixer):
    // connecting to a new target replaces any existing cable on the same output/input port.
    const nextEdges = state.edges.filter((e) =>
      !(e.src_node === dc.srcNode && e.src_port === dc.srcPort) &&
      !(e.dst_node === dstNode && e.dst_port === dstPort)
    );
    if (hasGraphPath(nextEdges, dstNode, dc.srcNode)) {
      renderCables();
      return;
    }
    nextEdges.push({ src_node: dc.srcNode, src_port: dc.srcPort, dst_node: dstNode, dst_port: dstPort });
    state.edges = nextEdges;
    state.dirty = true;
    syncGraphEverywhere();
  }
  renderCables();
}

function runAutoAlign(node) {
  if (!state.wasm) return;
  const json = exportRecipeJson();
  const p = wasmWriteStr(json);
  const res = wasmCallJson(state.wasm._nbw_auto_align_mixer, p, node.id, state.sampleRate);
  state.wasm._free(p);
  if (res.ok) {
    for (let k = 0; k < (res.input_delay_ms || []).length; ++k) {
      node.params.input_invert_polarity[k] = res.input_invert_polarity[k];
      node.params.input_phase_deg[k] = res.input_phase_deg[k];
      node.params.input_delay_ms[k] = res.input_delay_ms[k];
    }
    renderAll();
    syncGraphEverywhere();
  }
}

// ============================================================================
// Right Inspector Panel
// ============================================================================

function renderInspector() {
  const body = $('inspector-body');
  const title = $('inspector-title');
  const node = state.nodes.find((n) => n.id === state.selectedNodeId);
  updateMobileBarUI();
  if (!node) {
    title.textContent = 'Inspector';
    body.innerHTML = '<div class="empty-hint">Select a pedal on the canvas.</div>';
    return;
  }

  title.textContent = `${node.label} (#${node.id})`;
  body.innerHTML = '';

  // Mobile-only quick actions (duplicate / delete without right-click)
  const mobActions = document.createElement('div');
  mobActions.className = 'mob-node-actions';
  const dupBtn = document.createElement('button');
  dupBtn.textContent = tr('ctx.duplicate', 'Duplicate');
  dupBtn.addEventListener('click', () => duplicateNode(node.id));
  const delBtn = document.createElement('button');
  delBtn.className = 'danger';
  delBtn.textContent = tr('ctx.delete', 'Delete');
  delBtn.addEventListener('click', () => { deleteNode(node.id); closeMobileSheet(); });
  mobActions.append(dupBtn, delBtn);
  body.appendChild(mobActions);

  const addRange = (label, min, max, step, val, unit, onChange) => {
    const row = document.createElement('div');
    row.className = 'form-row';
    const lbl = document.createElement('label');
    const valSpan = document.createElement('span');
    valSpan.textContent = `${Number(val).toFixed(step < 0.1 ? 2 : (step < 1 ? 1 : 0))}${unit}`;
    lbl.append(document.createTextNode(label), valSpan);
    const input = document.createElement('input');
    input.type = 'range'; input.min = min; input.max = max; input.step = step; input.value = val;
    input.addEventListener('input', () => {
      const v = parseFloat(input.value);
      valSpan.textContent = `${v.toFixed(step < 0.1 ? 2 : (step < 1 ? 1 : 0))}${unit}`;
      onChange(v);
    });
    row.append(lbl, input);
    body.appendChild(row);
  };

  if (node.type === 'input' || node.type === 'output') {
    addRange('Trim', -24, 24, 0.1, node.params.trim_db, ' dB', (v) => { node.params.trim_db = v; renderNodes(); syncGraphEverywhere(); });
    addRange('Reference Level', 0, 24, 0.5, node.params.reference_dbu, ' dBu', (v) => { node.params.reference_dbu = v; renderNodes(); syncGraphEverywhere(); });
  } else if (node.type === 'nam') {
    const btn = document.createElement('button');
    btn.className = 'secondary-btn';
    btn.textContent = node.params.model_path ? `Change Model (${shortModelTitle(node.params.model_path)})` : 'Load .nam / .namb / .zip…';
    btn.addEventListener('click', () => { state.pendingFileTargetNodeId = node.id; $('file-model').click(); });
    body.appendChild(btn);

    // Built-in Demo Model Quick Picker
    const demoRow = document.createElement('div');
    demoRow.className = 'form-row';
    demoRow.innerHTML = '<label>Built-in Demo Pack</label>';
    const demoSel = document.createElement('select');
    demoSel.innerHTML = '<option value="">— Pick a bundled demo pack —</option>' +
      DEMO_MODELS.map((m) => `<option value="${m.key}" ${node.params._zipPath === m.vpath ? 'selected' : ''}>${m.label}</option>`).join('');
    demoSel.addEventListener('change', () => {
      if (demoSel.value) applyDemoModelToNode(demoSel.value, node);
    });
    demoRow.appendChild(demoSel);
    body.appendChild(demoRow);

    if (node.params._meta && node.params._meta.is_slimmable) {
      const row = document.createElement('div');
      row.className = 'form-row';
      row.innerHTML = '<label>Active Tier (Slimmable)</label>';
      const sel = document.createElement('select');
      sel.innerHTML = '<option value="0">Full</option><option value="1">Lite</option>';
      sel.value = String(node.params.active_tier || 0);
      sel.addEventListener('change', () => { node.params.active_tier = parseInt(sel.value, 10); syncGraphEverywhere(); });
      row.appendChild(sel);
      body.appendChild(row);
    }

    const cal = document.createElement('label');
    cal.className = 'check-row';
    cal.innerHTML = `<input type="checkbox" ${node.params.auto_dbu_calibrate ? 'checked' : ''} /> Auto dBu Calibrate`;
    cal.querySelector('input').addEventListener('change', (ev) => {
      node.params.auto_dbu_calibrate = ev.target.checked ? 1 : 0;
      syncGraphEverywhere();
    });
    body.appendChild(cal);

    addRange('Input Trim', -24, 24, 0.1, node.params.input_trim_db, ' dB', (v) => { node.params.input_trim_db = v; syncGraphEverywhere(); });
    addRange('Output Trim', -24, 24, 0.1, node.params.output_trim_db, ' dB', (v) => { node.params.output_trim_db = v; syncGraphEverywhere(); });
  } else if (node.type === 'gain') {
    addRange('Gain', -24, 24, 0.1, node.params.gain_db, ' dB', (v) => { node.params.gain_db = v; renderNodes(); syncGraphEverywhere(); });
    const inv = document.createElement('label');
    inv.className = 'check-row';
    inv.innerHTML = `<input type="checkbox" ${node.params.invert_polarity ? 'checked' : ''} /> Invert Polarity (Ø)`;
    inv.querySelector('input').addEventListener('change', (ev) => {
      node.params.invert_polarity = ev.target.checked ? 1 : 0;
      renderNodes();
      syncGraphEverywhere();
    });
    body.appendChild(inv);
  } else if (node.type === 'eq') {
    (node.params.bands || []).forEach((b, idx) => {
      const card = document.createElement('div');
      card.className = 'eq-band-card';
      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <label class="check-row"><input type="checkbox" ${b.enabled ? 'checked' : ''} /> Band ${idx + 1}</label>
          <select style="height:24px;font-size:11px;border-radius:4px;border:1px solid var(--border);background:var(--bg-panel);color:var(--text);">
            <option value="0" ${b.type===0?'selected':''}>Peak</option>
            <option value="1" ${b.type===1?'selected':''}>Low Shelf</option>
            <option value="2" ${b.type===2?'selected':''}>High Shelf</option>
            <option value="3" ${b.type===3?'selected':''}>High Pass</option>
            <option value="4" ${b.type===4?'selected':''}>Low Pass</option>
          </select>
        </div>
      `;
      card.querySelector('input[type="checkbox"]').addEventListener('change', (ev) => {
        b.enabled = ev.target.checked ? 1 : 0; renderNodes(); syncGraphEverywhere();
      });
      card.querySelector('select').addEventListener('change', (ev) => {
        b.type = parseInt(ev.target.value, 10); syncGraphEverywhere();
      });
      const mkMini = (lbl, min, max, step, val, unit, fn) => {
        const r = document.createElement('div');
        r.className = 'form-row';
        r.innerHTML = `<label><span>${lbl}</span><span>${val}${unit}</span></label><input type="range" min="${min}" max="${max}" step="${step}" value="${val}" />`;
        const s = r.querySelector('input'), sp = r.querySelectorAll('span')[1];
        s.addEventListener('input', () => { const v = parseFloat(s.value); sp.textContent = `${v}${unit}`; fn(v); syncGraphEverywhere(); });
        card.appendChild(r);
      };
      mkMini('Freq', 30, 14000, 10, b.freq_hz, ' Hz', (v) => { b.freq_hz = v; });
      mkMini('Gain', -18, 18, 0.5, b.gain_db, ' dB', (v) => { b.gain_db = v; renderNodes(); });
      mkMini('Q', 0.3, 8.0, 0.1, b.q, '', (v) => { b.q = v; });
      body.appendChild(card);
    });
  } else if (node.type === 'mixer') {
    const chRow = document.createElement('div');
    chRow.className = 'form-row';
    chRow.innerHTML = '<label>Inputs</label>';
    const sel = document.createElement('select');
    sel.innerHTML = '<option value="2">2</option><option value="3">3</option><option value="4">4</option>';
    sel.value = String(node.params.num_inputs || 2);
    sel.addEventListener('change', () => { node.params.num_inputs = parseInt(sel.value, 10); renderAll(); syncGraphEverywhere(); });
    chRow.appendChild(sel);
    body.appendChild(chRow);

    addRange('Master Gain', -24, 12, 0.1, node.params.master_gain_db, ' dB', (v) => { node.params.master_gain_db = v; syncGraphEverywhere(); });
    for (let k = 0; k < (node.params.num_inputs || 2); ++k) {
      addRange(`In ${k + 1} Gain`, -24, 12, 0.1, node.params.input_gain_db[k], ' dB', (v) => { node.params.input_gain_db[k] = v; syncGraphEverywhere(); });
      addRange(`In ${k + 1} Phase`, 0, 180, 1, node.params.input_phase_deg[k], '°', (v) => { node.params.input_phase_deg[k] = v; syncGraphEverywhere(); });
      addRange(`In ${k + 1} Delay`, 0, 10, 0.02, node.params.input_delay_ms[k], ' ms', (v) => { node.params.input_delay_ms[k] = v; renderNodes(); syncGraphEverywhere(); });
    }
    const ab = document.createElement('button');
    ab.className = 'secondary-btn'; ab.textContent = 'Auto Align Phase & Delay';
    ab.addEventListener('click', () => runAutoAlign(node));
    body.appendChild(ab);
  } else if (node.type === 'demixer') {
    const mRow = document.createElement('div');
    mRow.className = 'form-row';
    mRow.innerHTML = '<label>Mode</label>';
    const sel = document.createElement('select');
    sel.innerHTML = '<option value="0">Parallel Split</option><option value="1">2-Way Crossover</option><option value="2">3-Way Crossover</option>';
    sel.value = String(node.params.mode || 0);
    sel.addEventListener('change', () => {
      node.params.mode = parseInt(sel.value, 10);
      if (node.params.mode === 1) node.params.num_outputs = 2;
      if (node.params.mode === 2) node.params.num_outputs = 3;
      renderAll();
      syncGraphEverywhere();
    });
    mRow.appendChild(sel);
    body.appendChild(mRow);

    if (node.params.mode > 0) {
      const sRow = document.createElement('div');
      sRow.className = 'form-row';
      sRow.innerHTML = '<label>Slope</label>';
      const ss = document.createElement('select');
      ss.innerHTML = '<option value="1">LR4 (24 dB/oct)</option><option value="0">LR2 (12 dB/oct)</option>';
      ss.value = String(node.params.slope ?? 1);
      ss.addEventListener('change', () => { node.params.slope = parseInt(ss.value, 10); syncGraphEverywhere(); });
      sRow.appendChild(ss);
      body.appendChild(sRow);

      addRange('Low Cutoff', 60, 12000, 10, node.params.low_freq_hz, ' Hz', (v) => { node.params.low_freq_hz = v; renderNodes(); syncGraphEverywhere(); });
      if (node.params.mode === 2) {
        addRange('High Cutoff', 120, 12000, 10, node.params.high_freq_hz, ' Hz', (v) => { node.params.high_freq_hz = v; renderNodes(); syncGraphEverywhere(); });
      }
    }
  }
}

function renderAll() {
  renderNodes();
  renderInspector();
}

// ============================================================================
// Web Audio AudioWorklet Engine (DI Loop / Custom WAV / Live Guitar + A/B)
// ============================================================================

async function ensureAudioWorklet() {
  if (state.audioCtx && state.workletNode) {
    if (state.audioCtx.state === 'suspended') await state.audioCtx.resume();
    return;
  }
  const ctx = new AudioContext({ sampleRate: state.sampleRate, latencyHint: 'interactive' });
  state.audioCtx = ctx;
  state.sampleRate = ctx.sampleRate;

  await ctx.audioWorklet.addModule('audio_worklet.js');
  const node = new AudioWorkletNode(ctx, 'nam-baker-processor', {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [2],
  });
  node.connect(ctx.destination);
  state.workletNode = node;

  await new Promise((resolve, reject) => {
    node.port.onmessage = (ev) => {
      const m = ev.data;
      if (m.type === 'ready') resolve();
      else if (m.type === 'error') reject(new Error(m.error));
      else if (m.type === 'meters') updateLiveMeters(m.json);
    };
    node.port.postMessage({
      type: 'init',
      wasmJsText: state.wasmJsText,
      wasmBinary: state.wasmBinary.slice(0),
    });
  });

  // Upload any already-loaded models & current graph + baked weights
  for (const [vpath, bytes] of state.vfiles.entries()) {
    node.port.postMessage({ type: 'put_file', path: vpath, bytes: bytes.slice() });
  }
  node.port.postMessage({ type: 'sync_graph', json: exportRecipeJson() });
  node.port.postMessage({ type: 'set_mode', mode: state.audioMode });
  node.port.postMessage({ type: 'set_audition_source', source: state.auditionSource });
  if (state.audioMode === 'wav' && state.customWavSamples) {
    node.port.postMessage({ type: 'set_wav', samples: state.customWavSamples.slice() });
  } else if (DEMO_DIS[state.audioMode]) {
    const di = await loadBuiltInDi(state.audioMode);
    if (di) node.port.postMessage({ type: 'set_wav', samples: di.slice() });
  }
  if (state.baked.fullWeights) {
    node.port.postMessage({ type: 'load_baked', isFull: true, weights: state.baked.fullWeights.slice() });
  }
  if (state.baked.liteWeights) {
    node.port.postMessage({ type: 'load_baked', isFull: false, weights: state.baked.liteWeights.slice() });
  }
}

async function connectLiveGuitarInput() {
  disconnectLiveGuitarInput();
  const constraints = {
    audio: {
      deviceId: state.prefs.inputDeviceId ? { exact: state.prefs.inputDeviceId } : undefined,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  };
  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  state.liveStream = stream;
  state.liveSource = state.audioCtx.createMediaStreamSource(stream);
  state.liveSource.connect(state.workletNode);
  refreshInputDevices();
}

function disconnectLiveGuitarInput() {
  if (state.liveSource) { try { state.liveSource.disconnect(); } catch (_) {} state.liveSource = null; }
  if (state.liveStream) { state.liveStream.getTracks().forEach((t) => t.stop()); state.liveStream = null; }
}

async function toggleAudio() {
  if (!state.audioPlaying) {
    await ensureAudioWorklet();
    if (state.audioMode === 'live') {
      await connectLiveGuitarInput();
    }
    state.audioPlaying = true;
    state.workletNode.port.postMessage({ type: 'set_playing', playing: true });
    $('btn-audio-toggle').classList.add('active');
    $('btn-audio-label').textContent = state.audioMode === 'live' ? 'LIVE IN' : 'PLAYING';
  } else {
    state.audioPlaying = false;
    if (state.workletNode) state.workletNode.port.postMessage({ type: 'set_playing', playing: false });
    disconnectLiveGuitarInput();
    $('btn-audio-toggle').classList.remove('active');
    $('btn-audio-label').textContent = 'INPUT';
  }
}

function updateLiveMeters(jsonStr) {
  let obj;
  try { obj = JSON.parse(jsonStr); } catch (_) { return; }
  for (const [idStr, dbu] of Object.entries(obj)) {
    const bar = $(`meter-${idStr}`);
    if (!bar) continue;
    const pct = Math.max(0, Math.min(100, ((dbu + 60) / 72) * 100));
    bar.style.width = `${pct.toFixed(1)}%`;
  }
}

function updateAbButtons() {
  document.querySelectorAll('#ab-group .ab-btn').forEach((btn) => {
    const src = parseInt(btn.dataset.src, 10);
    if (src === 1) btn.disabled = !state.baked.fullWeights;
    if (src === 2) btn.disabled = !state.baked.liteWeights;
    btn.classList.toggle('active', src === state.auditionSource);
  });
}

async function refreshInputDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  const devs = await navigator.mediaDevices.enumerateDevices();
  const sel = $('pref-input-dev');
  const cur = state.prefs.inputDeviceId;
  sel.innerHTML = '<option value="">Default System Input</option>';
  devs.filter((d) => d.kind === 'audioinput').forEach((d) => {
    const opt = document.createElement('option');
    opt.value = d.deviceId;
    opt.textContent = d.label || `Audio Input (${d.deviceId.slice(0, 6)})`;
    if (d.deviceId === cur) opt.selected = true;
    sel.appendChild(opt);
  });
}

// ============================================================================
// Waveform Comparison Canvas
// ============================================================================

function drawWaveform() {
  const canvas = $('waveform-canvas');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (w <= 0 || h <= 0) return;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  // Center line
  ctx.strokeStyle = state.prefs.theme === 'dark' ? 'rgba(255,255,255,0.10)' : 'rgba(15,23,42,0.10)';
  ctx.beginPath(); ctx.moveTo(0, h * 0.5); ctx.lineTo(w, h * 0.5); ctx.stroke();

  const plot = (samples, color, alpha) => {
    if (!samples || samples.length === 0) return;
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    const step = Math.max(1, Math.floor(samples.length / w));
    for (let x = 0; x < w; ++x) {
      const start = Math.floor((x / w) * samples.length);
      let mn = 1, mx = -1;
      for (let i = 0; i < step && start + i < samples.length; ++i) {
        const v = samples[start + i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      const y1 = h * 0.5 - Math.max(-1, Math.min(1, mx)) * (h * 0.44);
      const y2 = h * 0.5 - Math.max(-1, Math.min(1, mn)) * (h * 0.44);
      ctx.moveTo(x + 0.5, y1);
      ctx.lineTo(x + 0.5, Math.max(y1 + 0.8, y2));
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  };

  if (state.baked.teacherWave) {
    plot(state.baked.teacherWave, '#2563eb', state.auditionSource === 0 ? 0.92 : 0.35);
  }
  if (state.auditionSource === 1 && state.baked.fullWave) {
    plot(state.baked.fullWave, '#f59e0b', 0.92);
  } else if (state.auditionSource === 2 && state.baked.liteWave) {
    plot(state.baked.liteWave, '#10b981', 0.92);
  }

  const meta = $('waveform-meta');
  if (state.auditionSource === 1 && state.baked.fullEsr != null) {
    meta.textContent = `A2-Full · ESR ${state.baked.fullEsr.toFixed(4)}`;
  } else if (state.auditionSource === 2 && state.baked.liteEsr != null) {
    meta.textContent = `A2-Lite · ESR ${state.baked.liteEsr.toFixed(4)}`;
  } else if (state.baked.teacherWave) {
    meta.textContent = 'Teacher';
  } else {
    meta.textContent = '';
  }
}

// ============================================================================
// Dual Web Worker Parallel Distillation (A2-Full + A2-Lite)
// ============================================================================

function startBake() {
  if (state.baking || !state.wasm) return;
  const json = exportRecipeJson();
  const p = wasmWriteStr(json);
  const val = wasmCallJson(state.wasm._nbw_validate_graph_json, p, state.sampleRate);
  state.wasm._free(p);
  if (!val.valid) {
    alert(`DAG invalid: ${val.message}`);
    return;
  }

  const reqBackend = $('bake-backend').value || 'auto';
  const epochs = Math.max(1, parseInt($('bake-epochs').value, 10) || 60);
  const batchSize = Math.max(1, parseInt($('bake-batch').value, 10) || 8);
  const durationSec = Math.max(10, parseFloat($('bake-duration').value) || 40);
  const targetEsr = Math.max(0, parseFloat($('bake-target-esr').value) || 0);

  state.baking = true;
  state.baked.fullWeights = null;
  state.baked.liteWeights = null;
  state.baked.fullEsr = null;
  state.baked.liteEsr = null;
  updateAbButtons();

  $('btn-bake-start').hidden = true;
  $('btn-bake-stop').hidden = false;
  $('export-row').hidden = true;
  $('bake-progress').hidden = false;
  $('prog-lite-bar').style.width = '0%';
  $('prog-lite-meta').textContent = '…';
  $('bake-stage-text').textContent = 'Rendering Teacher DAG…';
  setMobileBakeStatus('0%', true);

  // Step 1: Render Teacher DAG in a dedicated worker so UI stays 60fps
  const teacherWorker = new Worker('bake_worker.js');
  state.workers = [teacherWorker];

  const files = [];
  for (const [vpath, bytes] of state.vfiles.entries()) {
    files.push({ path: vpath, bytes: bytes.slice() });
  }

  teacherWorker.onmessage = (ev) => {
    const msg = ev.data;
    if (msg.type === 'error') {
      finishBakeAll(`Error: ${msg.error}`);
      return;
    }
    if (msg.type === 'teacher_ready') {
      teacherWorker.terminate();
      state.baked.meta = msg.meta;
      const useGpu = (reqBackend === 'webgpu') || (reqBackend === 'auto' && state.webgpuAvailable);
      $('bake-stage-text').textContent = useGpu
        ? 'Training NAM A2 (WebGPU GPU)…'
        : 'Training NAM A2 (WASM SIMD128)…';

      // Web Demo trains A2-Lite (3ch) only
      const pendingTiers = [{ tier: 'lite', channels: 3, seed: 42 }];
      let remaining = pendingTiers.length;
      state.workers = [];

      pendingTiers.forEach((cfg) => {
        const w = new Worker('bake_worker.js');
        state.workers.push(w);
        w.onmessage = (wev) => {
          const m = wev.data;
          if (m.type === 'progress') {
            if (m.backendUsed) {
              $('bake-stage-text').textContent = `Training NAM A2 (${m.backendUsed})…`;
            }
            const pct = Math.min(100, (m.epoch / m.totalEpochs) * 100);
            const bar = m.tier === 'full' ? $('prog-full-bar') : $('prog-lite-bar');
            const meta = m.tier === 'full' ? $('prog-full-meta') : $('prog-lite-meta');
            bar.style.width = `${pct.toFixed(1)}%`;
            meta.textContent = `E${m.epoch}/${m.totalEpochs} · ESR ${m.bestValEsr.toFixed(4)} · ${m.eta.toFixed(0)}s`;
            setMobileBakeStatus(`${Math.round(pct)}%`, true);
          } else if (m.type === 'tier_done') {
            w.terminate();
            if (m.tier === 'full') {
              state.baked.fullWeights = m.weights;
              state.baked.fullEsr = m.bestValEsr;
              $('prog-full-bar').style.width = '100%';
              $('prog-full-meta').textContent = `Done · ESR ${m.bestValEsr.toFixed(4)}`;
              renderStudentWaveform(true, m.weights);
              if (state.workletNode) {
                state.workletNode.port.postMessage({ type: 'load_baked', isFull: true, weights: m.weights.slice() });
              }
            } else {
              state.baked.liteWeights = m.weights;
              state.baked.liteEsr = m.bestValEsr;
              $('prog-lite-bar').style.width = '100%';
              $('prog-lite-meta').textContent = `Done · ESR ${m.bestValEsr.toFixed(4)}`;
              renderStudentWaveform(false, m.weights);
              if (state.workletNode) {
                state.workletNode.port.postMessage({ type: 'load_baked', isFull: false, weights: m.weights.slice() });
              }
            }
            updateAbButtons();
            if (--remaining === 0) {
              finishBakeAll(m.stoppedByUser ? 'Stopped (Best Checkpoint Saved)' : 'Bake Complete!');
            }
          } else if (m.type === 'error') {
            w.terminate();
            finishBakeAll(`Error (${m.tier}): ${m.error}`);
          }
        };

        const xCopy = msg.x.slice();
        const yCopy = msg.y.slice();
        w.postMessage({
          type: 'train_tier',
          backend: reqBackend,
          wasmBinary: state.wasmBinary.slice(0),
          tier: cfg.tier,
          channels: cfg.channels,
          x: xCopy,
          y: yCopy,
          epochs,
          batchSize,
          segLen: 8192,
          targetEsr,
          seed: cfg.seed,
        }, [xCopy.buffer, yCopy.buffer]);
      });
    }
  };

  teacherWorker.postMessage({
    type: 'render_teacher',
    wasmBinary: state.wasmBinary.slice(0),
    graphJson: json,
    sampleRate: state.sampleRate,
    durationSec,
    files,
    seed: 42,
  });
}

function stopBake() {
  if (!state.baking) return;
  $('bake-stage-text').textContent = 'Stopping & saving best checkpoint…';
  state.workers.forEach((w) => w.postMessage({ type: 'stop' }));
}

function finishBakeAll(statusText) {
  state.baking = false;
  $('btn-bake-start').hidden = false;
  $('btn-bake-stop').hidden = true;
  $('bake-stage-text').textContent = statusText;
  const hasAny = !!state.baked.liteWeights;
  $('export-row').hidden = !hasAny;
  $('btn-dl-namb-lite').hidden = !state.baked.liteWeights;
  setMobileBakeStatus(
    state.baked.liteEsr != null ? `ESR ${state.baked.liteEsr.toFixed(3)}` : '',
    false
  );
  updateAbButtons();
}

// ============================================================================
// Export Downloads (.nam / .namb / .nambake.json)
// ============================================================================

function triggerDownload(filename, bytes, mime = 'application/octet-stream') {
  const blob = new Blob([bytes], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function downloadBakedNam() {
  if (!state.wasm) return;
  const name = ($('bake-name').value || 'baked_rig').trim();
  const safe = name.replace(/[^a-zA-Z0-9._\-]/g, '_');
  const outPath = '/tmp/export.nam';
  const pOut = wasmWriteStr(outPath);
  const pName = wasmWriteStr(name);

  let lPtr = 0, lN = 0, fPtr = 0, fN = 0;
  if (state.baked.liteWeights) {
    lN = state.baked.liteWeights.length;
    lPtr = state.wasm._malloc(lN * 4);
    state.wasm.HEAPF32.set(state.baked.liteWeights, lPtr >> 2);
  }
  if (state.baked.fullWeights) {
    fN = state.baked.fullWeights.length;
    fPtr = state.wasm._malloc(fN * 4);
    state.wasm.HEAPF32.set(state.baked.fullWeights, fPtr >> 2);
  }
  const m = state.baked.meta;
  const rc = state.wasm._nbw_export_nam(pOut, lPtr, lN, fPtr, fN, pName, m.sample_rate, m.loudness_db, m.input_dbu);
  if (lPtr) state.wasm._free(lPtr);
  if (fPtr) state.wasm._free(fPtr);
  state.wasm._free(pOut);
  state.wasm._free(pName);

  if (rc === 0) {
    const bytes = state.wasm.FS.readFile(outPath);
    triggerDownload(`${safe}.nam`, bytes, 'application/json');
  }
}

function downloadBakedNamb(isFull) {
  const w = isFull ? state.baked.fullWeights : state.baked.liteWeights;
  if (!state.wasm || !w) return;
  const name = ($('bake-name').value || 'baked_rig').trim();
  const safe = name.replace(/[^a-zA-Z0-9._\-]/g, '_');
  const outPath = '/tmp/export.namb';
  const pOut = wasmWriteStr(outPath);
  const pName = wasmWriteStr(name);
  const wPtr = state.wasm._malloc(w.length * 4);
  state.wasm.HEAPF32.set(w, wPtr >> 2);
  const m = state.baked.meta;
  const rc = state.wasm._nbw_export_namb(pOut, isFull ? 8 : 3, wPtr, w.length, pName, m.sample_rate, m.loudness_db, m.input_dbu);
  state.wasm._free(wPtr);
  state.wasm._free(pOut);
  state.wasm._free(pName);

  if (rc === 0) {
    const bytes = state.wasm.FS.readFile(outPath);
    triggerDownload(`${safe}_${isFull ? 'full' : 'lite'}.namb`, bytes);
  }
}

// ============================================================================
// Canvas Pan / Zoom / Drag-Drop / Keyboard Shortcuts
// ============================================================================

function applyCanvasTransform() {
  $('canvas-stage').style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
}

function setupEvents() {
  const wrap = $('canvas-wrap');

  // Panning & 2-finger pinch-zoom on empty canvas (Pointer Events)
  const activePointers = new Map();
  let panAnchor = null;
  let pinchAnchor = null;

  const getPinchMetrics = () => {
    const pts = Array.from(activePointers.values());
    const dx = pts[1].x - pts[0].x;
    const dy = pts[1].y - pts[0].y;
    return {
      dist: Math.max(1, Math.hypot(dx, dy)),
      cx: (pts[0].x + pts[1].x) * 0.5,
      cy: (pts[0].y + pts[1].y) * 0.5,
    };
  };

  wrap.addEventListener('pointerdown', (ev) => {
    $('ctx-menu').hidden = true;
    if (ev.target.closest('.pedal') || ev.target.closest('.canvas-controls')) return;
    if (ev.pointerType === 'mouse' && ev.button !== 0 && ev.button !== 1) return;

    activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    try { wrap.setPointerCapture(ev.pointerId); } catch (_) {}

    if (activePointers.size === 1) {
      state.selectedNodeId = null;
      renderAll();
      wrap.classList.add('panning');
      panAnchor = { x: ev.clientX, y: ev.clientY, px: state.panX, py: state.panY };
      pinchAnchor = null;
    } else if (activePointers.size === 2) {
      panAnchor = null;
      const m = getPinchMetrics();
      const rect = wrap.getBoundingClientRect();
      pinchAnchor = {
        dist: m.dist,
        zoom: state.zoom,
        cx: m.cx - rect.left,
        cy: m.cy - rect.top,
        panX: state.panX,
        panY: state.panY,
      };
    }
  });

  wrap.addEventListener('pointermove', (ev) => {
    if (!activePointers.has(ev.pointerId)) return;
    activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });

    if (activePointers.size === 2 && pinchAnchor) {
      const m = getPinchMetrics();
      const rect = wrap.getBoundingClientRect();
      const curCx = m.cx - rect.left;
      const curCy = m.cy - rect.top;
      const nextZoom = Math.max(0.25, Math.min(2.0, pinchAnchor.zoom * (m.dist / pinchAnchor.dist)));
      const ratio = nextZoom / pinchAnchor.zoom;
      state.zoom = nextZoom;
      state.panX = curCx - (pinchAnchor.cx - pinchAnchor.panX) * ratio;
      state.panY = curCy - (pinchAnchor.cy - pinchAnchor.panY) * ratio;
      applyCanvasTransform();
    } else if (activePointers.size === 1 && panAnchor) {
      state.panX = panAnchor.px + (ev.clientX - panAnchor.x);
      state.panY = panAnchor.py + (ev.clientY - panAnchor.y);
      applyCanvasTransform();
    }
  });

  const endCanvasPointer = (ev) => {
    if (!activePointers.has(ev.pointerId)) return;
    activePointers.delete(ev.pointerId);
    if (activePointers.size === 1) {
      const rem = Array.from(activePointers.values())[0];
      panAnchor = { x: rem.x, y: rem.y, px: state.panX, py: state.panY };
      pinchAnchor = null;
    } else if (activePointers.size === 0) {
      panAnchor = null;
      pinchAnchor = null;
      wrap.classList.remove('panning');
    }
  };
  wrap.addEventListener('pointerup', endCanvasPointer);
  wrap.addEventListener('pointercancel', endCanvasPointer);

  // Cable drag tracking (works for both desktop mouse and mobile touch)
  window.addEventListener('pointermove', (ev) => {
    if (!state.draggingCable) return;
    const rect = wrap.getBoundingClientRect();
    state.draggingCable.x2 = (ev.clientX - rect.left - state.panX) / state.zoom;
    state.draggingCable.y2 = (ev.clientY - rect.top - state.panY) / state.zoom;
    renderCables();
  });
  const finishOrCancelCable = (ev) => {
    if (!state.draggingCable) return;
    if (ev && ev.type === 'pointerup') {
      const target = document.elementFromPoint(ev.clientX, ev.clientY);
      const inJack = target && target.closest ? target.closest('.jack-in') : null;
      if (inJack) {
        finishCable(parseInt(inJack.dataset.node, 10), parseInt(inJack.dataset.port, 10));
        return;
      }
    }
    state.draggingCable = null;
    renderCables();
  };
  window.addEventListener('pointerup', finishOrCancelCable);
  window.addEventListener('pointercancel', finishOrCancelCable);

  // Wheel zoom
  wrap.addEventListener('wheel', (ev) => {
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.08 : 0.92;
    const next = Math.max(0.25, Math.min(2.0, state.zoom * factor));
    const rect = wrap.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    state.panX = mx - (mx - state.panX) * (next / state.zoom);
    state.panY = my - (my - state.panY) * (next / state.zoom);
    state.zoom = next;
    applyCanvasTransform();
  }, { passive: false });

  $('btn-zoom-in').addEventListener('click', () => { state.zoom = Math.min(2.0, state.zoom * 1.15); applyCanvasTransform(); });
  $('btn-zoom-out').addEventListener('click', () => { state.zoom = Math.max(0.25, state.zoom / 1.15); applyCanvasTransform(); });
  $('btn-zoom-reset').addEventListener('click', () => {
    if (isMobileViewport()) {
      fitCanvasToRig();
    } else {
      state.zoom = 1; state.panX = 0; state.panY = 0; applyCanvasTransform();
    }
  });

  // Mobile bottom menu bar & slide-up bottom sheet
  $('btn-mob-inspector').addEventListener('click', () => toggleMobileSheet('inspector'));
  $('btn-mob-bake').addEventListener('click', () => toggleMobileSheet('bake'));
  $('sheet-tab-inspector').addEventListener('click', () => openMobileSheet('inspector'));
  $('sheet-tab-bake').addEventListener('click', () => openMobileSheet('bake'));
  $('sheet-close').addEventListener('click', closeMobileSheet);
  $('sheet-backdrop').addEventListener('click', closeMobileSheet);

  // Swipe down on mobile sheet header to dismiss
  const sheetHeader = $('sheet-header');
  const rightDock = $('right-dock');
  if (sheetHeader && rightDock) {
    sheetHeader.addEventListener('pointerdown', (ev) => {
      if (!isMobileViewport() || !state.mobileSheetOpen) return;
      if (ev.target.closest('button')) return;
      const pid = ev.pointerId;
      const startY = ev.clientY;
      let dy = 0;
      rightDock.classList.add('sheet-dragging');
      const onMove = (mv) => {
        if (mv.pointerId !== pid) return;
        dy = Math.max(0, mv.clientY - startY);
        rightDock.style.transform = `translateY(${dy}px)`;
      };
      const onUp = (upEv) => {
        if (upEv.pointerId !== pid) return;
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        rightDock.classList.remove('sheet-dragging');
        rightDock.style.transform = '';
        if (dy > 60) closeMobileSheet();
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });
  }

  // Drop pedals from dock OR external .nam / .zip / .nambake.json files onto canvas
  wrap.addEventListener('dragover', (ev) => {
    ev.preventDefault();
    if (ev.dataTransfer.types.includes('Files')) wrap.classList.add('drag-over');
  });
  wrap.addEventListener('dragleave', () => wrap.classList.remove('drag-over'));
  wrap.addEventListener('drop', async (ev) => {
    ev.preventDefault();
    wrap.classList.remove('drag-over');
    const rect = wrap.getBoundingClientRect();
    const cx = (ev.clientX - rect.left - state.panX) / state.zoom - 70;
    const cy = (ev.clientY - rect.top - state.panY) / state.zoom - 40;

    const pedalType = ev.dataTransfer.getData('application/x-nb-pedal');
    if (pedalType) {
      addNode(pedalType, cx, cy);
      return;
    }

    const files = Array.from(ev.dataTransfer.files || []);
    for (let i = 0; i < files.length; ++i) {
      const f = files[i];
      if (/\.json$/i.test(f.name)) {
        try { loadRecipeFromObject(JSON.parse(await f.text())); } catch (e) { alert('Invalid recipe JSON.'); }
      } else if (/\.(nam|namb|zip)$/i.test(f.name)) {
        const n = addNode('nam', cx + i * 32, cy + i * 24);
        await loadModelFileIntoNode(f, n);
      }
    }
  });

  // Topbar actions
  $('btn-demo').addEventListener('click', () => loadDemoRig());
  $('btn-new').addEventListener('click', () => {
    if (state.dirty && state.nodes.length > 0 && !confirm('Discard current unsaved recipe?')) return;
    clearBakedResults();
    state.nodes = []; state.edges = []; state.selectedNodeId = null; state.nextNodeId = 1; state.dirty = false;
    renderAll(); syncGraphEverywhere();
  });
  $('btn-open').addEventListener('click', () => $('file-recipe').click());
  $('btn-save').addEventListener('click', () => {
    triggerDownload('rig.nambake.json', exportRecipeJson(), 'application/json');
    state.dirty = false;
  });

  $('file-recipe').addEventListener('change', async (ev) => {
    const f = ev.target.files[0]; ev.target.value = '';
    if (!f) return;
    try { loadRecipeFromObject(JSON.parse(await f.text())); } catch (_) { alert('Failed to parse recipe JSON.'); }
  });

  $('file-model').addEventListener('change', async (ev) => {
    const f = ev.target.files[0]; ev.target.value = '';
    if (!f) return;
    const node = state.nodes.find((n) => n.id === state.pendingFileTargetNodeId);
    if (node) await loadModelFileIntoNode(f, node);
  });

  $('file-wav').addEventListener('change', async (ev) => {
    const f = ev.target.files[0]; ev.target.value = '';
    if (!f) return;
    const ctx = new AudioContext({ sampleRate: state.sampleRate });
    const decoded = await ctx.decodeAudioData(await f.arrayBuffer());
    state.customWavSamples = decoded.getChannelData(0).slice();
    ctx.close();
    if (state.workletNode) {
      state.workletNode.port.postMessage({ type: 'set_wav', samples: state.customWavSamples.slice() });
    }
    state.previewDi = state.customWavSamples.slice(0, Math.min(state.customWavSamples.length, state.sampleRate * 2));
    syncGraphEverywhere();
  });

  // Audio controls
  $('btn-audio-toggle').addEventListener('click', () => toggleAudio().catch((e) => alert(e.message)));
  $('sel-audio-mode').addEventListener('change', async (ev) => {
    state.audioMode = ev.target.value;
    $('btn-load-wav').hidden = state.audioMode !== 'wav';
    if (DEMO_DIS[state.audioMode]) {
      const di = await loadBuiltInDi(state.audioMode);
      if (di) {
        state.previewDi = di.slice(0, Math.min(di.length, Math.floor(state.sampleRate * 2.5)));
        if (state.workletNode) state.workletNode.port.postMessage({ type: 'set_wav', samples: di.slice() });
        syncGraphEverywhere();
      }
    } else if (state.audioMode === 'wav' && state.customWavSamples) {
      state.previewDi = state.customWavSamples.slice(0, Math.min(state.customWavSamples.length, Math.floor(state.sampleRate * 2.5)));
      if (state.workletNode) state.workletNode.port.postMessage({ type: 'set_wav', samples: state.customWavSamples.slice() });
      syncGraphEverywhere();
    }
    if (state.workletNode) state.workletNode.port.postMessage({ type: 'set_mode', mode: state.audioMode });
    if (state.audioPlaying) {
      if (state.audioMode === 'live') await connectLiveGuitarInput().catch((e) => alert(e.message));
      else disconnectLiveGuitarInput();
      $('btn-audio-label').textContent = state.audioMode === 'live' ? 'LIVE IN' : 'PLAYING';
    }
  });
  $('btn-load-wav').addEventListener('click', () => $('file-wav').click());

  document.querySelectorAll('#ab-group .ab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.disabled) return;
      state.auditionSource = parseInt(btn.dataset.src, 10);
      updateAbButtons();
      if (state.workletNode) {
        state.workletNode.port.postMessage({ type: 'set_audition_source', source: state.auditionSource });
      }
      drawWaveform();
    });
  });

  // Bake & Export buttons
  $('btn-bake-start').addEventListener('click', startBake);
  $('btn-bake-stop').addEventListener('click', stopBake);
  $('btn-dl-nam').addEventListener('click', downloadBakedNam);
  $('btn-dl-namb-lite').addEventListener('click', () => downloadBakedNamb(false));

  // Context menu
  window.addEventListener('click', () => { $('ctx-menu').hidden = true; });
  $('ctx-dup').addEventListener('click', () => { if (state.selectedNodeId) duplicateNode(state.selectedNodeId); });
  $('ctx-del').addEventListener('click', () => { if (state.selectedNodeId) deleteNode(state.selectedNodeId); });
  $('ctx-bypass').addEventListener('click', () => {
    const n = state.nodes.find((x) => x.id === state.selectedNodeId);
    if (n && 'bypass' in n.params) { n.params.bypass = n.params.bypass ? 0 : 1; renderAll(); syncGraphEverywhere(); }
  });

  // Preferences modal
  $('btn-prefs').addEventListener('click', () => { refreshInputDevices(); $('prefs-modal').hidden = false; });
  $('prefs-close').addEventListener('click', () => { $('prefs-modal').hidden = true; });
  $('prefs-modal').addEventListener('click', (ev) => { if (ev.target === $('prefs-modal')) $('prefs-modal').hidden = true; });
  $('pref-theme').addEventListener('change', (ev) => { applyTheme(ev.target.value); savePrefs(); });
  $('pref-lang').addEventListener('change', (ev) => { state.prefs.lang = ev.target.value; savePrefs(); loadLocale(state.prefs.lang); });
  $('pref-input-dev').addEventListener('change', (ev) => { state.prefs.inputDeviceId = ev.target.value; savePrefs(); });

  // Milk Frog Easter Egg: 3 consecutive clicks on the status bar right of Preferences
  (() => {
    const statusArea = document.querySelector('.topbar-right');
    if (!statusArea) return;
    let streak = 0;
    let lastMs = 0;
    let flashTimer = null;
    statusArea.addEventListener('click', () => {
      const now = performance.now();
      streak = (now - lastMs <= 1250) ? (streak + 1) : 1;
      lastMs = now;
      if (streak >= 3) {
        streak = 0;
        state.frogMode = !state.frogMode;
        if (state.frogMode) {
          state.frogMap.clear();
          state.dockFrogMap.clear();
          state.nodes.forEach((n) => state.frogMap.set(n.id, randomFrogId()));
          PEDAL_DEFS.forEach((d) => state.dockFrogMap.set(d.type, randomFrogId()));
        }
        renderPedalDock();
        renderNodes();
        const stEl = $('dag-status');
        if (stEl) {
          if (flashTimer) clearTimeout(flashTimer);
          const prevText = stEl.textContent;
          stEl.textContent = state.frogMode ? 'Milk Frog Mode!' : 'Mondrian Mode';
          flashTimer = setTimeout(() => {
            if (stEl.textContent === 'Milk Frog Mode!' || stEl.textContent === 'Mondrian Mode') {
              stEl.textContent = prevText;
            }
          }, 1500);
        }
      }
    });
  })();

  // Keyboard shortcuts: Ctrl+C, Ctrl+V, Delete
  window.addEventListener('keydown', (ev) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) return;
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'c' && state.selectedNodeId) {
      const n = state.nodes.find((x) => x.id === state.selectedNodeId);
      if (n) state.clipboardNode = structuredClone(n);
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'v' && state.clipboardNode) {
      addNode(state.clipboardNode.type, state.clipboardNode.x + 36, state.clipboardNode.y + 36, state.clipboardNode.params, state.clipboardNode.label);
    } else if ((ev.key === 'Delete' || ev.key === 'Backspace') && state.selectedNodeId) {
      deleteNode(state.selectedNodeId);
    } else if (ev.key === 'Escape' && state.mobileSheetOpen) {
      closeMobileSheet();
    }
  });

  window.addEventListener('resize', () => {
    drawWaveform();
    updateMobileBarUI();
  });
}

// ============================================================================
// Bootstrap
// ============================================================================

async function main() {
  loadPrefs();
  renderPedalDock();
  setupEvents();
  await loadLocale(state.prefs.lang);
  try {
    await initWasm();
    const di = await loadBuiltInDi(state.audioMode);
    if (di) {
      state.previewDi = di.slice(0, Math.min(di.length, Math.floor(state.sampleRate * 2.5)));
    }
    await loadDemoRig();
  } catch (e) {
    $('backend-badge').textContent = 'WASM Load Failed';
    console.error(e);
  }
}

main();
