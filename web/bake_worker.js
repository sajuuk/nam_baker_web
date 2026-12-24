/*
 * bake_worker.js - Dedicated Web Worker for Teacher DAG rendering and
 * isolated single-tier NAM A2 distillation.
 *
 * Supports dual compute backends:
 *   1. WebGPU Compute Shaders (WGSL, zero-dependency, Apple Silicon / NVIDIA / AMD / Intel)
 *   2. WASM SIMD128 CPU fallback (zero SharedArrayBuffer requirement)
 *
 * A2-Full and A2-Lite run in 2 isolated Workers concurrently!
 */

importScripts('nam_baker_wasm.js', 'webgpu_trainer.js');

let mod = null;
let stopRequested = false;

async function ensureWasm(wasmBinary) {
  if (mod) return mod;
  const opts = wasmBinary
    ? {
        instantiateWasm(imports, cb) {
          WebAssembly.instantiate(wasmBinary, imports).then((r) => cb(r.instance, r.module));
          return {};
        },
      }
    : {};
  mod = await createNamBakerWasm(opts);
  mod._nbw_init();
  try { mod.FS.mkdir('/models'); } catch (_) {}
  try { mod.FS.mkdir('/tmp'); } catch (_) {}
  return mod;
}

function writeStr(str) {
  const len = mod.lengthBytesUTF8(str) + 1;
  const ptr = mod._malloc(len);
  mod.stringToUTF8(str, ptr, len);
  return ptr;
}

function ensureDir(path) {
  const parts = path.split('/').filter(Boolean);
  let cur = '';
  for (let i = 0; i < parts.length - 1; ++i) {
    cur += '/' + parts[i];
    try { mod.FS.mkdir(cur); } catch (_) {}
  }
}

async function runWebGPUTier(msg) {
  const probe = await self.NBWebGPU.probeWebGPU();
  if (!probe.available || !probe.adapter) {
    throw new Error(probe.reason || 'WebGPU unavailable');
  }
  const device = await probe.adapter.requestDevice();
  let firstGpuError = null;
  device.addEventListener('uncapturederror', (ev) => {
    const m = ev.error ? ev.error.message : 'WebGPU uncaptured error';
    console.error('[NAM Baker WebGPU]', m);
    if (!firstGpuError) firstGpuError = m;
  });

  const x = new Float32Array(msg.x);
  const y = new Float32Array(msg.y);
  device.pushErrorScope('validation');
  const trainer = new self.NBWebGPU.WebGPUTierTrainer(device, {
    channels: msg.channels,
    x,
    y,
    epochs: msg.epochs,
    batchSize: msg.batchSize,
    segLen: msg.segLen || 8192,
    lr: msg.lr || 0.004,
    lrGamma: msg.lrGamma || 0.994,
    weightDecay: msg.weightDecay ?? 3.17e-7,
    targetEsr: msg.targetEsr || 0.0,
    seed: msg.seed || 42,
  });

  const t0 = performance.now();
  let lastInfo = null;

  try {
    await trainer.validateInit();
    const initErr = await device.popErrorScope();
    if (initErr) throw new Error(`Init validation: ${initErr.message}`);

    while (!stopRequested) {
      lastInfo = await trainer.runEpoch();
      if (firstGpuError) throw new Error(firstGpuError);

      const elapsed = (performance.now() - t0) / 1000.0;
      const eta = (lastInfo.epoch > 0)
        ? (elapsed / lastInfo.epoch) * Math.max(0, lastInfo.total_epochs - lastInfo.epoch)
        : 0;

      self.postMessage({
        type: 'progress',
        tier: msg.tier,
        backendUsed: 'WebGPU',
        epoch: lastInfo.epoch,
        totalEpochs: lastInfo.total_epochs,
        trainLoss: lastInfo.train_loss,
        valEsr: lastInfo.val_esr,
        bestValEsr: lastInfo.best_val_esr,
        elapsed,
        eta,
        stoppedByEsr: lastInfo.stopped_by_esr,
      });

      if (lastInfo.done || stopRequested) break;
      // Yield briefly to event loop so 'stop' messages are received promptly
      await new Promise((r) => setTimeout(r, 0));
    }

    const weights = trainer.bestWeights.slice();
    trainer.destroy();
    try { device.destroy(); } catch (_) {}

    self.postMessage(
      {
        type: 'tier_done',
        tier: msg.tier,
        backendUsed: 'WebGPU',
        channels: msg.channels,
        bestValEsr: lastInfo ? lastInfo.best_val_esr : 1.0,
        stoppedByUser: stopRequested,
        stoppedByEsr: lastInfo ? lastInfo.stopped_by_esr : false,
        weights,
      },
      [weights.buffer]
    );
  } catch (e) {
    trainer.destroy();
    try { device.destroy(); } catch (_) {}
    throw e;
  }
}

async function runWasmTier(msg) {
  await ensureWasm(msg.wasmBinary);
  const x = new Float32Array(msg.x);
  const y = new Float32Array(msg.y);
  const xPtr = mod._malloc(x.length * 4);
  const yPtr = mod._malloc(y.length * 4);
  mod.HEAPF32.set(x, xPtr >> 2);
  mod.HEAPF32.set(y, yPtr >> 2);

  const handle = mod._nbw_tier_create(
    msg.channels,
    xPtr, yPtr, x.length,
    msg.epochs, msg.batchSize, msg.segLen || 8192,
    msg.lr || 0.004, msg.lrGamma || 0.994, msg.weightDecay || 3.17e-7,
    msg.mrstftWeight ?? 0.0005, msg.targetEsr || 0.0,
    msg.seed || 42
  );
  mod._free(xPtr);
  mod._free(yPtr);

  if (!handle) {
    self.postMessage({ type: 'error', tier: msg.tier, error: 'Failed to create WASM trainer.' });
    return;
  }

  const t0 = performance.now();
  let lastInfo = null;

  const finish = (stoppedByUser) => {
    const wCount = lastInfo ? lastInfo.weight_count : (msg.channels === 8 ? 12146 : 1871);
    const wPtr = mod._malloc(wCount * 4);
    const got = mod._nbw_tier_get_best_weights(handle, wPtr, wCount);
    const weights = (got > 0) ? new Float32Array(mod.HEAPF32.buffer, wPtr, got).slice() : new Float32Array(0);
    mod._free(wPtr);
    mod._nbw_tier_destroy(handle);

    self.postMessage(
      {
        type: 'tier_done',
        tier: msg.tier,
        backendUsed: 'WASM SIMD128',
        channels: msg.channels,
        bestValEsr: lastInfo ? lastInfo.best_val_esr : 1.0,
        stoppedByUser,
        stoppedByEsr: lastInfo ? lastInfo.stopped_by_esr : false,
        weights,
      },
      [weights.buffer]
    );
  };

  const stepLoop = () => {
    if (stopRequested) {
      finish(true);
      return;
    }
    const infoJson = mod.UTF8ToString(mod._nbw_tier_run_epoch(handle));
    lastInfo = JSON.parse(infoJson);
    const elapsed = (performance.now() - t0) / 1000.0;
    const eta = (lastInfo.epoch > 0)
      ? (elapsed / lastInfo.epoch) * Math.max(0, lastInfo.total_epochs - lastInfo.epoch)
      : 0;

    self.postMessage({
      type: 'progress',
      tier: msg.tier,
      backendUsed: 'WASM SIMD128',
      epoch: lastInfo.epoch,
      totalEpochs: lastInfo.total_epochs,
      trainLoss: lastInfo.train_loss,
      valEsr: lastInfo.val_esr,
      bestValEsr: lastInfo.best_val_esr,
      elapsed,
      eta,
      stoppedByEsr: lastInfo.stopped_by_esr,
    });

    if (lastInfo.done || stopRequested) {
      finish(stopRequested);
    } else {
      setTimeout(stepLoop, 0);
    }
  };

  stepLoop();
}

self.onmessage = async (ev) => {
  const msg = ev.data;

  if (msg.type === 'stop') {
    stopRequested = true;
    return;
  }

  try {
    if (msg.type === 'render_teacher') {
      await ensureWasm(msg.wasmBinary);
      for (const f of (msg.files || [])) {
        ensureDir(f.path);
        mod.FS.writeFile(f.path, new Uint8Array(f.bytes));
      }
      const gPtr = writeStr(msg.graphJson);
      const wPtr = writeStr(msg.customWavPath || '');
      const nSamples = mod._nbw_bake_render_teacher(
        gPtr, msg.sampleRate || 48000, msg.durationSec || 40.0, wPtr, msg.seed || 42
      );
      mod._free(gPtr);
      mod._free(wPtr);

      if (nSamples <= 0) {
        const err = mod.UTF8ToString(mod._nbw_last_error());
        self.postMessage({ type: 'error', error: err || 'Teacher render failed.' });
        return;
      }

      const xPtr = mod._nbw_bake_get_x_ptr();
      const yPtr = mod._nbw_bake_get_y_ptr();
      const meta = JSON.parse(mod.UTF8ToString(mod._nbw_bake_get_meta_json()));

      const xArr = new Float32Array(mod.HEAPF32.buffer, xPtr, nSamples).slice();
      const yArr = new Float32Array(mod.HEAPF32.buffer, yPtr, nSamples).slice();

      self.postMessage(
        { type: 'teacher_ready', x: xArr, y: yArr, meta },
        [xArr.buffer, yArr.buffer]
      );
      return;
    }

    if (msg.type === 'train_tier') {
      stopRequested = false;
      const reqBackend = msg.backend || 'auto';
      if (reqBackend === 'auto' || reqBackend === 'webgpu') {
        try {
          await runWebGPUTier(msg);
          return;
        } catch (gpuErr) {
          if (reqBackend === 'webgpu') {
            self.postMessage({ type: 'error', tier: msg.tier, error: `WebGPU failed: ${gpuErr.message || gpuErr}` });
            return;
          }
          // Auto fallback to WASM SIMD128
          console.warn('[NAM Baker Web] WebGPU unavailable, falling back to WASM SIMD128:', gpuErr);
        }
      }
      await runWasmTier(msg);
    }
  } catch (e) {
    self.postMessage({ type: 'error', tier: msg.tier, error: String(e) });
  }
};
