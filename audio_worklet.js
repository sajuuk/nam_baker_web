/*
 * audio_worklet.js - Real-Time Web Audio AudioWorkletProcessor running
 * NAM Baker's compiled C++ DAG + NeuralAmpModelerCore WASM engine at 128-sample blocks.
 */

class NamBakerWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.mod = null;
    this.rtHandle = 0;
    this.inPtr = 0;
    this.outPtr = 0;
    this.blockCap = 256;

    this.mode = 'di';         // 'di' | 'wav' | 'live'
    this.playing = false;
    this.diBuf = null;
    this.diPos = 0;
    this.meterCounter = 0;

    this.port.onmessage = (ev) => this._onMsg(ev.data);
  }

  _writeStr(str) {
    const len = this.mod.lengthBytesUTF8(str) + 1;
    const ptr = this.mod._malloc(len);
    this.mod.stringToUTF8(str, ptr, len);
    return ptr;
  }

  _ensureDir(path) {
    const parts = path.split('/').filter(Boolean);
    let cur = '';
    for (let i = 0; i < parts.length - 1; ++i) {
      cur += '/' + parts[i];
      try { this.mod.FS.mkdir(cur); } catch (_) {}
    }
  }

  async _onMsg(msg) {
    if (msg.type === 'init') {
      try {
        // Load Emscripten JS factory via Function (AudioWorklet has no importScripts/fetch)
        const factory = new Function(msg.wasmJsText + '\nreturn createNamBakerWasm;')();
        const wasmBytes = msg.wasmBinary;
        this.mod = await factory({
          instantiateWasm(imports, cb) {
            WebAssembly.instantiate(wasmBytes, imports).then((r) => cb(r.instance, r.module));
            return {};
          },
        });
        this.mod._nbw_init();
        try { this.mod.FS.mkdir('/models'); } catch (_) {}
        try { this.mod.FS.mkdir('/tmp'); } catch (_) {}

        this.rtHandle = this.mod._nbw_rt_create(sampleRate);
        this.inPtr = this.mod._malloc(this.blockCap * 4);
        this.outPtr = this.mod._malloc(this.blockCap * 4);

        // Generate built-in 6-second plucked guitar DI riff
        const diLen = Math.floor(sampleRate * 6.0);
        const tmpPtr = this.mod._malloc(diLen * 4);
        const got = this.mod._nbw_generate_audition_di(sampleRate, 6.0, tmpPtr, diLen);
        this.diBuf = new Float32Array(this.mod.HEAPF32.buffer, tmpPtr, got).slice();
        this.mod._free(tmpPtr);

        this.port.postMessage({ type: 'ready', sampleRate });
      } catch (e) {
        this.port.postMessage({ type: 'error', error: String(e) });
      }
      return;
    }

    if (!this.mod || !this.rtHandle) return;

    if (msg.type === 'put_file') {
      this._ensureDir(msg.path);
      this.mod.FS.writeFile(msg.path, new Uint8Array(msg.bytes));
      return;
    }

    if (msg.type === 'sync_graph') {
      const p = this._writeStr(msg.json);
      this.mod._nbw_rt_sync_graph_json(this.rtHandle, p);
      this.mod._free(p);
      return;
    }

    if (msg.type === 'set_playing') {
      this.playing = !!msg.playing;
      return;
    }

    if (msg.type === 'set_mode') {
      this.mode = msg.mode || 'di';
      this.diPos = 0;
      return;
    }

    if (msg.type === 'set_wav') {
      this.diBuf = new Float32Array(msg.samples);
      this.diPos = 0;
      return;
    }

    if (msg.type === 'set_audition_source') {
      this.mod._nbw_rt_set_audition_source(this.rtHandle, msg.source | 0);
      return;
    }

    if (msg.type === 'load_baked') {
      const w = new Float32Array(msg.weights);
      const ptr = this.mod._malloc(w.length * 4);
      this.mod.HEAPF32.set(w, ptr >> 2);
      this.mod._nbw_rt_load_baked_weights(this.rtHandle, msg.isFull ? 1 : 0, ptr, w.length, sampleRate);
      this.mod._free(ptr);
      return;
    }

    if (msg.type === 'clear_baked') {
      this.mod._nbw_rt_clear_baked(this.rtHandle);
      return;
    }
  }

  process(inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out[1];
    const n = outL.length;

    if (!this.playing || !this.mod || !this.rtHandle) {
      outL.fill(0);
      if (outR) outR.fill(0);
      return true;
    }

    if (n > this.blockCap) {
      this.mod._free(this.inPtr);
      this.mod._free(this.outPtr);
      this.blockCap = n;
      this.inPtr = this.mod._malloc(n * 4);
      this.outPtr = this.mod._malloc(n * 4);
    }

    const heapIn = this.mod.HEAPF32.subarray(this.inPtr >> 2, (this.inPtr >> 2) + n);

    if (this.mode === 'live') {
      const inp = inputs[0];
      if (inp && inp.length > 0 && inp[0].length >= n) {
        heapIn.set(inp[0].subarray(0, n));
      } else {
        heapIn.fill(0);
      }
    } else if (this.diBuf && this.diBuf.length > 0) {
      const len = this.diBuf.length;
      for (let i = 0; i < n; ++i) {
        heapIn[i] = this.diBuf[this.diPos];
        if (++this.diPos >= len) this.diPos = 0;
      }
    } else {
      heapIn.fill(0);
    }

    this.mod._nbw_rt_process(this.rtHandle, this.inPtr, this.outPtr, n);
    const heapOut = this.mod.HEAPF32.subarray(this.outPtr >> 2, (this.outPtr >> 2) + n);

    for (let i = 0; i < n; ++i) {
      let s = heapOut[i];
      if (!Number.isFinite(s)) s = 0;
      if (s > 1.0) s = 1.0;
      else if (s < -1.0) s = -1.0;
      outL[i] = s;
      if (outR) outR[i] = s;
    }

    // Throttle meter updates to ~20 Hz
    if (++this.meterCounter >= 18) {
      this.meterCounter = 0;
      const mPtr = this.mod._nbw_rt_get_meters_json(this.rtHandle);
      const mJson = this.mod.UTF8ToString(mPtr);
      this.port.postMessage({ type: 'meters', json: mJson });
    }
    return true;
  }
}

registerProcessor('nam-baker-processor', NamBakerWorkletProcessor);
