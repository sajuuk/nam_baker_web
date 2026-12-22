/*
 * webgpu_trainer.js - Zero-Dependency Hand-Crafted WebGPU (WGSL) Compute Shader
 * Backend for NAM Architecture 2 (A2-Lite 3ch & A2-Full 8ch) Distillation.
 *
 * 1:1 architectural mirror of backends/cuda/cuda_backend.cu:
 *   - Canonical flat weight vector matching core/distill/a2_spec.h
 *   - 11 fused WGSL Compute Shaders (zero atomics, deterministic workgroup reductions)
 *   - Pre-baked 256-byte aligned static uniform slots + pre-built GPUBindGroups
 *   - Single GPUCommandEncoder submission per mini-batch step (CUDA-Graph style)
 *   - Works across NVIDIA, AMD, Intel iGPU, and Apple Silicon (Metal) in browser
 *
 * License: GNU General Public License v3.0 (GPLv3)
 */

const NB_A2_NUM_LAYERS       = 23;
const NB_A2_HEAD_KERNEL_SIZE = 16;
const NB_A2_PREWARM_SAMPLES  = 6346;
const NB_A2_HEAD_SCALE       = 0.01;
const NB_A2_LEAKY_SLOPE      = 0.01;

const NB_A2_KERNEL_SIZES = [
  6, 6, 6, 6, 6, 6, 6,
  6, 6, 6, 6, 6, 6, 6,
  15, 15,
  6, 6, 6, 6, 6, 6, 6
];

const NB_A2_DILATIONS = [
  1, 3, 7, 17, 41, 101, 239,
  1, 3, 7, 17, 41, 101, 239,
  1, 13,
  1, 3, 7, 17, 41, 101, 239
];

function computeWeightLayout(C) {
  let off = 0;
  const rechannel_w = off;
  off += C;
  const layers = [];
  for (let i = 0; i < NB_A2_NUM_LAYERS; ++i) {
    const k = NB_A2_KERNEL_SIZES[i];
    const conv_w = off; off += C * C * k;
    const conv_b = off; off += C;
    const input_mixer_w = off; off += C;
    const layer1x1_w = off; off += C * C;
    const layer1x1_b = off; off += C;
    layers.push({ conv_w, conv_b, input_mixer_w, layer1x1_w, layer1x1_b });
  }
  const head_rechannel_w = off; off += C * NB_A2_HEAD_KERNEL_SIZE;
  const head_rechannel_b = off; off += 1;
  const head_scale = off; off += 1;
  return { rechannel_w, layers, head_rechannel_w, head_rechannel_b, head_scale, total_weights: off };
}

function computeLayerLengths(outLen) {
  const L_in = new Uint32Array(NB_A2_NUM_LAYERS);
  const L_out = new Uint32Array(NB_A2_NUM_LAYERS);
  let cur = outLen + NB_A2_PREWARM_SAMPLES;
  for (let i = 0; i < NB_A2_NUM_LAYERS; ++i) {
    const shrink = (NB_A2_KERNEL_SIZES[i] - 1) * NB_A2_DILATIONS[i];
    L_in[i] = cur;
    cur -= shrink;
    L_out[i] = cur;
  }
  return { L_in, L_out };
}

/* Deterministic Mulberry32 PRNG for reproducible Kaiming uniform init & batch shuffle */
function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
  };
}

function initA2WeightsUniform(C, seed) {
  const layout = computeWeightLayout(C);
  const w = new Float32Array(layout.total_weights);
  const rand = makeRng(seed);
  const fillUnif = (off, count, fanIn) => {
    const bound = 1.0 / Math.sqrt(fanIn);
    for (let i = 0; i < count; ++i) {
      w[off + i] = (rand() * 2.0 - 1.0) * bound;
    }
  };
  fillUnif(layout.rechannel_w, C, 1);
  for (let i = 0; i < NB_A2_NUM_LAYERS; ++i) {
    const k = NB_A2_KERNEL_SIZES[i];
    const lo = layout.layers[i];
    fillUnif(lo.conv_w, C * C * k, C * k);
    fillUnif(lo.conv_b, C, C * k);
    fillUnif(lo.input_mixer_w, C, 1);
    fillUnif(lo.layer1x1_w, C * C, C);
    fillUnif(lo.layer1x1_b, C, C);
  }
  fillUnif(layout.head_rechannel_w, C * NB_A2_HEAD_KERNEL_SIZE, C * NB_A2_HEAD_KERNEL_SIZE);
  fillUnif(layout.head_rechannel_b, 1, C * NB_A2_HEAD_KERNEL_SIZE);
  w[layout.head_scale] = NB_A2_HEAD_SCALE;
  return w;
}

/* ============================================================================
 * WGSL Compute Shaders (11 Hand-Crafted Kernels, @workgroup_size(256))
 * ============================================================================ */

const WGSL_COMMON_PARAMS = /* wgsl */ `
struct Params {
  u0: u32, u1: u32, u2: u32, u3: u32,
  u4: u32, u5: u32, u6: u32, u7: u32,
  u8: u32, u9: u32, u10: u32, u11: u32,
  f0: f32, f1: f32, f2: f32, f3: f32,
};
`;

const SHADER_RECHANNEL_FWD = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x_raw: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> x0: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let B = p.u0; let C = p.u1; let in_len = p.u2; let w_off = p.u3;
  let t = gid.x; let oc = gid.y; let b = gid.z;
  if (t >= in_len || oc >= C || b >= B) { return; }
  x0[(b * C + oc) * in_len + t] = weights[w_off + oc] * x_raw[b * in_len + t];
}
`;

const SHADER_LAYER_CONV_FWD = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> x_raw: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> act_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> head_sum: array<f32>;

var<workgroup> s_w: array<f32, 128>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id)  lid: vec3<u32>
) {
  let B = p.u0; let C = p.u1; let k = p.u2; let d = p.u3;
  let Lin = p.u4; let Lout = p.u5; let in_len = p.u6; let L_head = p.u7;
  let off_cw = p.u8; let off_cb = p.u9; let off_mw = p.u10;
  let slope = p.f0;

  let oc = gid.y;
  let b  = gid.z;
  let ck = C * k;
  if (lid.x < ck && oc < C) {
    s_w[lid.x] = weights[off_cw + oc * ck + lid.x];
  }
  workgroupBarrier();

  let t = gid.x;
  if (t >= Lout || oc >= C || b >= B) { return; }

  let c_off = in_len - Lout;
  let skip_off = Lout - L_head;
  var acc: f32 = weights[off_cb + oc];
  let x_b = b * C * Lin;

  for (var ic: u32 = 0u; ic < C; ic = ic + 1u) {
    let x_ic = x_b + ic * Lin + t;
    let w_ic = ic * k;
    for (var m: u32 = 0u; m < k; m = m + 1u) {
      acc = fma(s_w[w_ic + m], x_in[x_ic + m * d], acc);
    }
  }
  acc = fma(weights[off_mw + oc], x_raw[b * in_len + c_off + t], acc);

  let a = select(slope * acc, acc, acc > 0.0);
  act_out[(b * C + oc) * Lout + t] = a;
  if (t >= skip_off) {
    let hidx = (b * C + oc) * L_head + (t - skip_off);
    head_sum[hidx] = head_sum[hidx] + a;
  }
}
`;

const SHADER_LAYER_1X1_FWD = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> act: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> x_next: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let B = p.u0; let C = p.u1; let Lin = p.u2; let Lout = p.u3;
  let shrink = p.u4; let off_w = p.u5; let off_b = p.u6;
  let t = gid.x; let oc = gid.y; let b = gid.z;
  if (t >= Lout || oc >= C || b >= B) { return; }

  var acc: f32 = weights[off_b + oc] + x_in[(b * C + oc) * Lin + shrink + t];
  let a_b = b * C * Lout + t;
  let w_oc = off_w + oc * C;
  for (var ic: u32 = 0u; ic < C; ic = ic + 1u) {
    acc = fma(weights[w_oc + ic], act[a_b + ic * Lout], acc);
  }
  x_next[(b * C + oc) * Lout + t] = acc;
}
`;

const SHADER_HEAD_FWD = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> head_sum: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> s_w: array<f32, 128>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id)  lid: vec3<u32>
) {
  let B = p.u0; let C = p.u1; let head_k = p.u2; let L_head = p.u3;
  let out_len = p.u4; let off_w = p.u5; let off_b = p.u6;
  let head_scale = p.f0;

  let ck = C * head_k;
  if (lid.x < ck) {
    s_w[lid.x] = weights[off_w + lid.x];
  }
  workgroupBarrier();

  let t = gid.x; let b = gid.y;
  if (t >= out_len || b >= B) { return; }

  var acc: f32 = weights[off_b];
  let hs_b = b * C * L_head;
  for (var ic: u32 = 0u; ic < C; ic = ic + 1u) {
    let hs_ic = hs_b + ic * L_head + t;
    let w_ic = ic * head_k;
    for (var m: u32 = 0u; m < head_k; m = m + 1u) {
      acc = fma(s_w[w_ic + m], head_sum[hs_ic + m], acc);
    }
  }
  y_out[b * out_len + t] = head_scale * acc;
}
`;

const SHADER_MSE_ESR_LOSS = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> tgt: array<f32>;
@group(0) @binding(3) var<storage, read_write> d_pred: array<f32>;
@group(0) @binding(4) var<storage, read_write> batch_stats: array<f32>;

var<workgroup> s_err: array<f32, 256>;
var<workgroup> s_tgt: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id)        wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let B = p.u0; let out_len = p.u1;
  let scale = p.f0;
  let b = wid.x;
  let tid = lid.x;

  var le: f32 = 0.0;
  var lt: f32 = 0.0;
  if (b < B) {
    let base = b * out_len;
    for (var i: u32 = tid; i < out_len; i = i + 256u) {
      let pv = pred[base + i];
      let yv = tgt[base + i];
      let diff = pv - yv;
      le = fma(diff, diff, le);
      lt = fma(yv, yv, lt);
      d_pred[base + i] = scale * diff;
    }
  }
  s_err[tid] = le;
  s_tgt[tid] = lt;
  workgroupBarrier();

  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      s_err[tid] = s_err[tid] + s_err[tid + s];
      s_tgt[tid] = s_tgt[tid] + s_tgt[tid + s];
    }
    workgroupBarrier();
  }
  if (tid == 0u && b < B) {
    batch_stats[b * 2u]      = s_err[0];
    batch_stats[b * 2u + 1u] = s_tgt[0];
  }
}
`;

const SHADER_HEAD_BWD_DX = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_out: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> d_head_sum: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let B = p.u0; let C = p.u1; let head_k = p.u2; let L_head = p.u3;
  let out_len = p.u4; let off_w = p.u5;
  let head_scale = p.f0;

  let th = gid.x; let ic = gid.y; let b = gid.z;
  if (th >= L_head || ic >= C || b >= B) { return; }

  let dy_b = b * out_len;
  let w_ic = off_w + ic * head_k;
  var acc: f32 = 0.0;
  for (var m: u32 = 0u; m < head_k; m = m + 1u) {
    let t = i32(th) - i32(m);
    if (t >= 0 && t < i32(out_len)) {
      acc = fma(weights[w_ic + m], head_scale * d_out[dy_b + u32(t)], acc);
    }
  }
  d_head_sum[(b * C + ic) * L_head + th] = acc;
}
`;

const SHADER_HEAD_BWD_DW = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_out: array<f32>;
@group(0) @binding(2) var<storage, read> head_sum: array<f32>;
@group(0) @binding(3) var<storage, read_write> grads: array<f32>;

var<workgroup> s_red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id)        wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let B = p.u0; let C = p.u1; let head_k = p.u2; let L_head = p.u3;
  let out_len = p.u4; let off_w = p.u5; let off_b = p.u6;
  let head_scale = p.f0;

  let idx = wid.x;
  let tid = lid.x;
  let total_w = C * head_k;
  var acc: f32 = 0.0;

  if (idx < total_w) {
    let ic = idx / head_k;
    let m  = idx - ic * head_k;
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dy_b = b * out_len;
      let hs_b = (b * C + ic) * L_head + m;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < out_len; t = t + 256u) {
        loc = fma(d_out[dy_b + t], head_sum[hs_b + t], loc);
      }
      acc = acc + head_scale * loc;
    }
  } else if (idx == total_w) {
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dy_b = b * out_len;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < out_len; t = t + 256u) {
        loc = loc + d_out[dy_b + t];
      }
      acc = acc + head_scale * loc;
    }
  }

  s_red[tid] = acc;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { s_red[tid] = s_red[tid] + s_red[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    if (idx < total_w) { grads[off_w + idx] = s_red[0]; }
    else if (idx == total_w) { grads[off_b] = s_red[0]; }
  }
}
`;

const SHADER_LAYER_1X1_SKIP_ACT_BWD = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_x_cur: array<f32>;
@group(0) @binding(2) var<storage, read> d_head_sum: array<f32>;
@group(0) @binding(3) var<storage, read> act: array<f32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> d_z1: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let B = p.u0; let C = p.u1; let Lout = p.u2; let L_head = p.u3;
  let off_w1x1 = p.u4; let is_last = p.u5;
  let slope = p.f0;

  let t = gid.x; let ic = gid.y; let b = gid.z;
  if (t >= Lout || ic >= C || b >= B) { return; }

  var d_a: f32 = 0.0;
  if (is_last == 0u) {
    let dx_b = b * C * Lout + t;
    for (var oc: u32 = 0u; oc < C; oc = oc + 1u) {
      d_a = fma(weights[off_w1x1 + oc * C + ic], d_x_cur[dx_b + oc * Lout], d_a);
    }
  }
  let skip_off = Lout - L_head;
  if (t >= skip_off) {
    d_a = d_a + d_head_sum[(b * C + ic) * L_head + (t - skip_off)];
  }
  let idx = (b * C + ic) * Lout + t;
  let a_val = act[idx];
  d_z1[idx] = select(slope * d_a, d_a, a_val > 0.0);
}
`;

const SHADER_LAYER_1X1_BWD_DW = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_x_cur: array<f32>;
@group(0) @binding(2) var<storage, read> act: array<f32>;
@group(0) @binding(3) var<storage, read_write> grads: array<f32>;

var<workgroup> s_red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id)        wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let B = p.u0; let C = p.u1; let Lout = p.u2;
  let off_w = p.u3; let off_b = p.u4;
  let idx = wid.x; let tid = lid.x;
  let cc = C * C;
  var acc: f32 = 0.0;

  if (idx < cc) {
    let oc = idx / C;
    let ic = idx - oc * C;
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dx_b = (b * C + oc) * Lout;
      let a_b  = (b * C + ic) * Lout;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < Lout; t = t + 256u) {
        loc = fma(d_x_cur[dx_b + t], act[a_b + t], loc);
      }
      acc = acc + loc;
    }
  } else if (idx < cc + C) {
    let oc = idx - cc;
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dx_b = (b * C + oc) * Lout;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < Lout; t = t + 256u) {
        loc = loc + d_x_cur[dx_b + t];
      }
      acc = acc + loc;
    }
  }

  s_red[tid] = acc;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { s_red[tid] = s_red[tid] + s_red[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    if (idx < cc) { grads[off_w + idx] = s_red[0]; }
    else if (idx < cc + C) { grads[off_b + (idx - cc)] = s_red[0]; }
  }
}
`;

const SHADER_LAYER_CONV_RES_BWD_DX = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_x_cur: array<f32>;
@group(0) @binding(2) var<storage, read> d_z1: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> d_x_prev: array<f32>;

var<workgroup> s_wt: array<f32, 128>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id)  lid: vec3<u32>
) {
  let B = p.u0; let C = p.u1; let k = p.u2; let d = p.u3;
  let Lin = p.u4; let Lout = p.u5; let shrink = p.u6;
  let off_cw = p.u7; let is_last = p.u8;

  let ic = gid.y; let b = gid.z;
  let ck = C * k;
  if (lid.x < ck && ic < C) {
    let oc = lid.x / k;
    let m  = lid.x - oc * k;
    s_wt[lid.x] = weights[off_cw + (oc * C + ic) * k + m];
  }
  workgroupBarrier();

  let t_in = gid.x;
  if (t_in >= Lin || ic >= C || b >= B) { return; }

  var acc: f32 = 0.0;
  if (is_last == 0u && t_in >= shrink) {
    acc = d_x_cur[(b * C + ic) * Lout + (t_in - shrink)];
  }
  let dz_b = b * C * Lout;
  for (var m: u32 = 0u; m < k; m = m + 1u) {
    let t_out = i32(t_in) - i32(m * d);
    if (t_out >= 0 && t_out < i32(Lout)) {
      let ut = u32(t_out);
      for (var oc: u32 = 0u; oc < C; oc = oc + 1u) {
        acc = fma(s_wt[oc * k + m], d_z1[dz_b + oc * Lout + ut], acc);
      }
    }
  }
  d_x_prev[(b * C + ic) * Lin + t_in] = acc;
}
`;

const SHADER_LAYER_CONV_MIX_BWD_DW = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_z1: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read> x_raw: array<f32>;
@group(0) @binding(4) var<storage, read_write> grads: array<f32>;

var<workgroup> s_red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id)        wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let B = p.u0; let C = p.u1; let k = p.u2; let d = p.u3;
  let Lin = p.u4; let Lout = p.u5; let in_len = p.u6;
  let off_cw = p.u7; let off_cb = p.u8; let off_mw = p.u9;

  let idx = wid.x; let tid = lid.x;
  let cck = C * C * k;
  let c_off = in_len - Lout;
  var acc: f32 = 0.0;

  if (idx < cck) {
    let ck  = C * k;
    let oc  = idx / ck;
    let rem = idx - oc * ck;
    let ic  = rem / k;
    let m   = rem - ic * k;
    let md  = m * d;
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dz_b = (b * C + oc) * Lout;
      let x_b  = (b * C + ic) * Lin + md;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < Lout; t = t + 256u) {
        loc = fma(d_z1[dz_b + t], x_in[x_b + t], loc);
      }
      acc = acc + loc;
    }
  } else if (idx < cck + C) {
    let oc = idx - cck;
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dz_b = (b * C + oc) * Lout;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < Lout; t = t + 256u) {
        loc = loc + d_z1[dz_b + t];
      }
      acc = acc + loc;
    }
  } else if (idx < cck + 2u * C) {
    let oc = idx - cck - C;
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dz_b = (b * C + oc) * Lout;
      let xr_b = b * in_len + c_off;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < Lout; t = t + 256u) {
        loc = fma(d_z1[dz_b + t], x_raw[xr_b + t], loc);
      }
      acc = acc + loc;
    }
  }

  s_red[tid] = acc;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { s_red[tid] = s_red[tid] + s_red[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    if (idx < cck) { grads[off_cw + idx] = s_red[0]; }
    else if (idx < cck + C) { grads[off_cb + (idx - cck)] = s_red[0]; }
    else if (idx < cck + 2u * C) { grads[off_mw + (idx - cck - C)] = s_red[0]; }
  }
}
`;

const SHADER_RECHANNEL_BWD_DW = WGSL_COMMON_PARAMS + /* wgsl */ `
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_x0: array<f32>;
@group(0) @binding(2) var<storage, read> x_raw: array<f32>;
@group(0) @binding(3) var<storage, read_write> grads: array<f32>;

var<workgroup> s_red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id)        wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let B = p.u0; let C = p.u1; let in_len = p.u2; let off_w = p.u3;
  let oc = wid.x; let tid = lid.x;
  var acc: f32 = 0.0;
  if (oc < C) {
    for (var b: u32 = 0u; b < B; b = b + 1u) {
      let dx_b = (b * C + oc) * in_len;
      let xr_b = b * in_len;
      var loc: f32 = 0.0;
      for (var t: u32 = tid; t < in_len; t = t + 256u) {
        loc = fma(d_x0[dx_b + t], x_raw[xr_b + t], loc);
      }
      acc = acc + loc;
    }
  }
  s_red[tid] = acc;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { s_red[tid] = s_red[tid] + s_red[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u && oc < C) {
    grads[off_w + oc] = s_red[0];
  }
}
`;

const SHADER_ADAM_STEP = /* wgsl */ `
struct AdamParams {
  n_trainable: u32,
  skip_beg: u32,
  skip_end: u32,
  _pad: u32,
  b1: f32,
  b2: f32,
  eps: f32,
  wd: f32,
  step_size: f32,
  inv_sqrt_bc2: f32,
  _pad2: f32,
  _pad3: f32,
};

@group(0) @binding(0) var<uniform> p: AdamParams;
@group(0) @binding(1) var<storage, read_write> w: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n_trainable) { return; }
  if (i >= p.skip_beg && i < p.skip_end) { return; }

  var gi = g[i];
  if (p.wd != 0.0) { gi = fma(p.wd, w[i], gi); }

  let mi = p.b1 * m[i] + (1.0 - p.b1) * gi;
  let vi = p.b2 * v[i] + (1.0 - p.b2) * gi * gi;
  m[i] = mi;
  v[i] = vi;

  let denom = sqrt(max(vi, 0.0)) * p.inv_sqrt_bc2 + p.eps;
  w[i] = w[i] - p.step_size * (mi / denom);
}
`;

/* ============================================================================
 * WebGPU Device Probe & Trainer Class
 * ============================================================================ */

async function probeWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return { available: false, reason: 'navigator.gpu not supported' };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { available: false, reason: 'No WebGPU adapter found' };
    let name = 'WebGPU GPU';
    try {
      const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
      if (info) {
        const desc = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ');
        if (desc.trim()) name = desc.trim();
      }
    } catch (_) {}
    return { available: true, name, adapter };
  } catch (e) {
    return { available: false, reason: String(e) };
  }
}

function divUp(a, b) {
  return Math.floor((a + b - 1) / b);
}

class WebGPUTierTrainer {
  constructor(device, opts) {
    this.device = device;
    this.C = opts.channels;
    this.B = opts.batchSize;
    this.L = opts.segLen || 8192;
    this.inLen = this.L + NB_A2_PREWARM_SAMPLES;
    this.L_head = this.L + (NB_A2_HEAD_KERNEL_SIZE - 1);
    this.lr = opts.lr || 0.004;
    this.lrGamma = opts.lrGamma || 0.994;
    this.wd = opts.weightDecay ?? 3.17e-7;
    this.b1 = 0.9;
    this.b2 = 0.999;
    this.eps = 1e-8;
    this.epochs = opts.epochs || 100;
    this.targetEsr = opts.targetEsr || 0.0;
    this.seed = opts.seed || 42;
    this.rng = makeRng(this.seed);

    this.layout = computeWeightLayout(this.C);
    const { L_in, L_out } = computeLayerLengths(this.L);
    this.L_in = L_in;
    this.L_out = L_out;

    this.adamStep = 0;
    this.curEpoch = 0;
    this.bestEsr = 1e9;
    this.hasCheckpoint = false;
    this.stoppedByEsr = false;

    this._initDataSplits(opts.x, opts.y);
    this._initPipelines();
    this._initBuffers(opts.initialWeights || initA2WeightsUniform(this.C, this.seed));
    this._initBindGroups();
  }

  async validateInit() {
    for (const [name, mod] of this._shaderModules) {
      if (!mod.getCompilationInfo) continue;
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length > 0) {
        const e = errs[0];
        throw new Error(`WGSL compile error in ${name} (L${e.lineNum}:${e.linePos}): ${e.message}`);
      }
    }
  }

  _initDataSplits(xAll, yAll) {
    this.xAll = xAll;
    this.yAll = yAll;
    const N = xAll.length;
    const prewarm = NB_A2_PREWARM_SAMPLES;
    let valSamples = Math.min(Math.floor(N / 10), Math.max(this.L * 4, 48000 * 3));
    if (valSamples < this.L) valSamples = this.L;
    const trainEnd = N - valSamples;
    this.valOutStart = trainEnd;
    this.valLen = N - trainEnd;

    this.trainStarts = [];
    for (let pos = prewarm; pos + this.L <= trainEnd; pos += this.L) {
      this.trainStarts.push(pos);
    }
    if (this.B > this.trainStarts.length) {
      this.B = Math.max(1, this.trainStarts.length);
    }

    this.hBatchIn = new Float32Array(this.B * this.inLen);
    this.hBatchTgt = new Float32Array(this.B * this.L);
    this.hValIn = new Float32Array(this.inLen);
    this.hValTgt = new Float32Array(this.L);
  }

  _initPipelines() {
    this._shaderModules = [];
    const mk = (name, code) => {
      const mod = this.device.createShaderModule({ label: name, code });
      this._shaderModules.push([name, mod]);
      return this.device.createComputePipeline({
        label: name,
        layout: 'auto',
        compute: { module: mod, entryPoint: 'main' }
      });
    };
    this.pRechFwd      = mk('rechannel_fwd',      SHADER_RECHANNEL_FWD);
    this.pLayerConvFwd = mk('layer_conv_fwd',     SHADER_LAYER_CONV_FWD);
    this.pLayer1x1Fwd  = mk('layer_1x1_fwd',      SHADER_LAYER_1X1_FWD);
    this.pHeadFwd      = mk('head_fwd',           SHADER_HEAD_FWD);
    this.pLoss         = mk('mse_esr_loss',       SHADER_MSE_ESR_LOSS);
    this.pHeadBwdDx    = mk('head_bwd_dx',        SHADER_HEAD_BWD_DX);
    this.pHeadBwdDw    = mk('head_bwd_dw',        SHADER_HEAD_BWD_DW);
    this.p1x1SkipBwd   = mk('layer_1x1_skip_bwd', SHADER_LAYER_1X1_SKIP_ACT_BWD);
    this.p1x1BwdDw     = mk('layer_1x1_bwd_dw',   SHADER_LAYER_1X1_BWD_DW);
    this.pConvBwdDx    = mk('layer_conv_bwd_dx',  SHADER_LAYER_CONV_RES_BWD_DX);
    this.pConvBwdDw    = mk('layer_conv_bwd_dw',  SHADER_LAYER_CONV_MIX_BWD_DW);
    this.pRechBwdDw    = mk('rechannel_bwd_dw',   SHADER_RECHANNEL_BWD_DW);
    this.pAdam         = mk('adam_step',          SHADER_ADAM_STEP);
  }

  _mkBuf(bytes, usage) {
    const aligned = Math.max(16, (bytes + 3) & ~3);
    const b = this.device.createBuffer({ size: aligned, usage });
    this._allBuffers.push(b);
    return b;
  }

  _initBuffers(initW) {
    this._allBuffers = [];
    const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const C = this.C, B = this.B;

    this.bestWeights = new Float32Array(initW);

    this.bufWeights = this._mkBuf(initW.byteLength, STORAGE);
    this.device.queue.writeBuffer(this.bufWeights, 0, initW);

    this.bufGrads = this._mkBuf(initW.byteLength, STORAGE);
    this.bufAdamM = this._mkBuf(initW.byteLength, STORAGE);
    this.bufAdamV = this._mkBuf(initW.byteLength, STORAGE);

    this.bufInput  = this._mkBuf(B * this.inLen * 4, STORAGE);
    this.bufTarget = this._mkBuf(B * this.L * 4, STORAGE);
    this.bufPred   = this._mkBuf(B * this.L * 4, STORAGE);
    this.bufDPred  = this._mkBuf(B * this.L * 4, STORAGE);

    this.bufLayerXIn = [];
    this.bufLayerAct = [];
    for (let i = 0; i < NB_A2_NUM_LAYERS; ++i) {
      this.bufLayerXIn.push(this._mkBuf(B * C * this.L_in[i] * 4, STORAGE));
      this.bufLayerAct.push(this._mkBuf(B * C * this.L_out[i] * 4, STORAGE));
    }

    this.bufHeadSum  = this._mkBuf(B * C * this.L_head * 4, STORAGE);
    this.bufDHeadSum = this._mkBuf(B * C * this.L_head * 4, STORAGE);
    this.bufDxA      = this._mkBuf(B * C * this.inLen * 4, STORAGE);
    this.bufDxB      = this._mkBuf(B * C * this.inLen * 4, STORAGE);
    this.bufDz1      = this._mkBuf(B * C * this.inLen * 4, STORAGE);

    this.bufBatchStats = this._mkBuf(B * 2 * 4, STORAGE);
    this.bufStatsRead  = this._mkBuf(B * 2 * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    this.bufWeightsRead = this._mkBuf(initW.byteLength, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    this.bufAdamUniform = this._mkBuf(64, UNIFORM);

    // Static uniform buffer: 256-byte aligned slots for both Train (B) and Val (B=1)
    this.uniformSlots = [];
    this._slotData = [];
  }

  _allocUniform(uArr, fArr) {
    const slotIdx = this._slotData.length;
    const raw = new ArrayBuffer(64);
    const u32 = new Uint32Array(raw, 0, 12);
    const f32 = new Float32Array(raw, 48, 4);
    for (let i = 0; i < uArr.length; ++i) u32[i] = uArr[i] >>> 0;
    for (let i = 0; i < fArr.length; ++i) f32[i] = fArr[i];
    this._slotData.push(new Uint8Array(raw));
    return slotIdx * 256;
  }

  _finalizeUniformBuffer() {
    const totalBytes = Math.max(256, this._slotData.length * 256);
    this.bufStaticUniforms = this._mkBuf(totalBytes, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const staged = new Uint8Array(totalBytes);
    for (let i = 0; i < this._slotData.length; ++i) {
      staged.set(this._slotData[i], i * 256);
    }
    this.device.queue.writeBuffer(this.bufStaticUniforms, 0, staged);
  }

  _bg(pipeline, entries) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((res, i) => ({ binding: i, resource: res }))
    });
  }

  _uRes(offset) {
    return { buffer: this.bufStaticUniforms, offset, size: 64 };
  }

  _initBindGroups() {
    const C = this.C, L = this.L, inLen = this.inLen, L_head = this.L_head;
    const lo = this.layout;

    // Allocate all uniform offsets first, then upload once, then build bind groups
    const allocSet = (B, mseWeight, includeBwd) => {
      const s = {
        B,
        rechFwd: this._allocUniform([B, C, inLen, lo.rechannel_w], []),
        layersConvFwd: [],
        layers1x1Fwd: [],
        headFwd: this._allocUniform([B, C, NB_A2_HEAD_KERNEL_SIZE, L_head, L, lo.head_rechannel_w, lo.head_rechannel_b], [NB_A2_HEAD_SCALE]),
        loss: this._allocUniform([B, L], [mseWeight > 0 ? (2.0 * mseWeight / (B * L)) : 0.0]),
        headBwdDx: includeBwd ? this._allocUniform([B, C, NB_A2_HEAD_KERNEL_SIZE, L_head, L, lo.head_rechannel_w], [NB_A2_HEAD_SCALE]) : 0,
        headBwdDw: includeBwd ? this._allocUniform([B, C, NB_A2_HEAD_KERNEL_SIZE, L_head, L, lo.head_rechannel_w, lo.head_rechannel_b], [NB_A2_HEAD_SCALE]) : 0,
        layers1x1SkipBwd: [],
        layers1x1BwdDw: [],
        layersConvBwdDx: [],
        layersConvBwdDw: [],
        rechBwdDw: includeBwd ? this._allocUniform([B, C, inLen, lo.rechannel_w], []) : 0,
      };
      for (let i = 0; i < NB_A2_NUM_LAYERS; ++i) {
        const k = NB_A2_KERNEL_SIZES[i], d = NB_A2_DILATIONS[i];
        const Lin = this.L_in[i], Lout = this.L_out[i], shrink = Lin - Lout;
        const ll = lo.layers[i];
        const isLast = (i === NB_A2_NUM_LAYERS - 1) ? 1 : 0;
        s.layersConvFwd.push(this._allocUniform([B, C, k, d, Lin, Lout, inLen, L_head, ll.conv_w, ll.conv_b, ll.input_mixer_w], [NB_A2_LEAKY_SLOPE]));
        s.layers1x1Fwd.push(this._allocUniform([B, C, Lin, Lout, shrink, ll.layer1x1_w, ll.layer1x1_b], []));
        if (includeBwd) {
          s.layers1x1SkipBwd.push(this._allocUniform([B, C, Lout, L_head, ll.layer1x1_w, isLast], [NB_A2_LEAKY_SLOPE]));
          s.layers1x1BwdDw.push(this._allocUniform([B, C, Lout, ll.layer1x1_w, ll.layer1x1_b], []));
          s.layersConvBwdDx.push(this._allocUniform([B, C, k, d, Lin, Lout, shrink, ll.conv_w, isLast], []));
          s.layersConvBwdDw.push(this._allocUniform([B, C, k, d, Lin, Lout, inLen, ll.conv_w, ll.conv_b, ll.input_mixer_w], []));
        }
      }
      return s;
    };

    const uTrain = allocSet(this.B, 1.0, true);
    const uVal   = allocSet(1, 0.0, false);
    this._finalizeUniformBuffer();

    const buildGroups = (u, includeBwd) => {
      const g = {
        rechFwd: this._bg(this.pRechFwd, [this._uRes(u.rechFwd), { buffer: this.bufInput }, { buffer: this.bufWeights }, { buffer: this.bufLayerXIn[0] }]),
        layersConvFwd: [],
        layers1x1Fwd: [],
        headFwd: this._bg(this.pHeadFwd, [this._uRes(u.headFwd), { buffer: this.bufHeadSum }, { buffer: this.bufWeights }, { buffer: this.bufPred }]),
        loss: this._bg(this.pLoss, [this._uRes(u.loss), { buffer: this.bufPred }, { buffer: this.bufTarget }, { buffer: this.bufDPred }, { buffer: this.bufBatchStats }]),
      };
      for (let i = 0; i < NB_A2_NUM_LAYERS; ++i) {
        g.layersConvFwd.push(this._bg(this.pLayerConvFwd, [
          this._uRes(u.layersConvFwd[i]),
          { buffer: this.bufLayerXIn[i] }, { buffer: this.bufInput }, { buffer: this.bufWeights },
          { buffer: this.bufLayerAct[i] }, { buffer: this.bufHeadSum }
        ]));
        if (i + 1 < NB_A2_NUM_LAYERS) {
          g.layers1x1Fwd.push(this._bg(this.pLayer1x1Fwd, [
            this._uRes(u.layers1x1Fwd[i]),
            { buffer: this.bufLayerXIn[i] }, { buffer: this.bufLayerAct[i] },
            { buffer: this.bufWeights }, { buffer: this.bufLayerXIn[i + 1] }
          ]));
        } else {
          g.layers1x1Fwd.push(null);
        }
      }

      if (includeBwd) {
        g.headBwdDx = this._bg(this.pHeadBwdDx, [this._uRes(u.headBwdDx), { buffer: this.bufDPred }, { buffer: this.bufWeights }, { buffer: this.bufDHeadSum }]);
        g.headBwdDw = this._bg(this.pHeadBwdDw, [this._uRes(u.headBwdDw), { buffer: this.bufDPred }, { buffer: this.bufHeadSum }, { buffer: this.bufGrads }]);
        g.layers1x1SkipBwd = new Array(NB_A2_NUM_LAYERS);
        g.layers1x1BwdDw   = new Array(NB_A2_NUM_LAYERS);
        g.layersConvBwdDx  = new Array(NB_A2_NUM_LAYERS);
        g.layersConvBwdDw  = new Array(NB_A2_NUM_LAYERS);

        // Ping-pong d_x_cur / d_x_prev from layer 22 down to 0
        let dxCur = this.bufDxA;
        let dxPrev = this.bufDxB;
        for (let i = NB_A2_NUM_LAYERS - 1; i >= 0; --i) {
          g.layers1x1SkipBwd[i] = this._bg(this.p1x1SkipBwd, [
            this._uRes(u.layers1x1SkipBwd[i]),
            { buffer: dxCur }, { buffer: this.bufDHeadSum }, { buffer: this.bufLayerAct[i] },
            { buffer: this.bufWeights }, { buffer: this.bufDz1 }
          ]);
          if (i < NB_A2_NUM_LAYERS - 1) {
            g.layers1x1BwdDw[i] = this._bg(this.p1x1BwdDw, [
              this._uRes(u.layers1x1BwdDw[i]),
              { buffer: dxCur }, { buffer: this.bufLayerAct[i] }, { buffer: this.bufGrads }
            ]);
          }
          g.layersConvBwdDx[i] = this._bg(this.pConvBwdDx, [
            this._uRes(u.layersConvBwdDx[i]),
            { buffer: dxCur }, { buffer: this.bufDz1 }, { buffer: this.bufWeights }, { buffer: dxPrev }
          ]);
          g.layersConvBwdDw[i] = this._bg(this.pConvBwdDw, [
            this._uRes(u.layersConvBwdDw[i]),
            { buffer: this.bufDz1 }, { buffer: this.bufLayerXIn[i] }, { buffer: this.bufInput }, { buffer: this.bufGrads }
          ]);
          const tmp = dxCur; dxCur = dxPrev; dxPrev = tmp;
        }
        // After loop, dxCur holds d_x0!
        g.rechBwdDw = this._bg(this.pRechBwdDw, [this._uRes(u.rechBwdDw), { buffer: dxCur }, { buffer: this.bufInput }, { buffer: this.bufGrads }]);
        g.adam = this._bg(this.pAdam, [
          { buffer: this.bufAdamUniform, offset: 0, size: 48 },
          { buffer: this.bufWeights }, { buffer: this.bufGrads }, { buffer: this.bufAdamM }, { buffer: this.bufAdamV }
        ]);
      }
      return g;
    };

    this.bgTrain = buildGroups(uTrain, true);
    this.bgVal   = buildGroups(uVal, false);
  }

  _encodeForward(enc, bg, B) {
    const C = this.C;
    enc.clearBuffer(this.bufHeadSum, 0, B * C * this.L_head * 4);

    const pass = enc.beginComputePass();
    pass.setPipeline(this.pRechFwd);
    pass.setBindGroup(0, bg.rechFwd);
    pass.dispatchWorkgroups(divUp(this.inLen, 256), C, B);

    for (let i = 0; i < NB_A2_NUM_LAYERS; ++i) {
      pass.setPipeline(this.pLayerConvFwd);
      pass.setBindGroup(0, bg.layersConvFwd[i]);
      pass.dispatchWorkgroups(divUp(this.L_out[i], 256), C, B);

      if (i + 1 < NB_A2_NUM_LAYERS) {
        pass.setPipeline(this.pLayer1x1Fwd);
        pass.setBindGroup(0, bg.layers1x1Fwd[i]);
        pass.dispatchWorkgroups(divUp(this.L_out[i], 256), C, B);
      }
    }

    pass.setPipeline(this.pHeadFwd);
    pass.setBindGroup(0, bg.headFwd);
    pass.dispatchWorkgroups(divUp(this.L, 256), B, 1);

    pass.setPipeline(this.pLoss);
    pass.setBindGroup(0, bg.loss);
    pass.dispatchWorkgroups(B, 1, 1);
    pass.end();
  }

  _encodeBackwardAndAdam(enc, currentLr) {
    const C = this.C, B = this.B;
    const bg = this.bgTrain;

    // Write Adam scalars uniform in FP64 on host for exact bias correction
    this.adamStep += 1;
    const bc1 = 1.0 - Math.pow(this.b1, this.adamStep);
    const bc2 = 1.0 - Math.pow(this.b2, this.adamStep);
    const stepSize = currentLr / bc1;
    const invSqrtBc2 = 1.0 / Math.sqrt(bc2);

    const lastLayer = this.layout.layers[NB_A2_NUM_LAYERS - 1];
    const ab = new ArrayBuffer(48);
    const u32 = new Uint32Array(ab, 0, 4);
    const f32 = new Float32Array(ab, 16, 8);
    u32[0] = this.layout.head_scale;
    u32[1] = lastLayer.layer1x1_w;
    u32[2] = lastLayer.layer1x1_b + C;
    u32[3] = 0;
    f32[0] = this.b1;
    f32[1] = this.b2;
    f32[2] = this.eps;
    f32[3] = this.wd;
    f32[4] = stepSize;
    f32[5] = invSqrtBc2;
    this.device.queue.writeBuffer(this.bufAdamUniform, 0, ab);

    enc.clearBuffer(this.bufGrads, 0, this.layout.total_weights * 4);

    const pass = enc.beginComputePass();

    // Head backward
    pass.setPipeline(this.pHeadBwdDx);
    pass.setBindGroup(0, bg.headBwdDx);
    pass.dispatchWorkgroups(divUp(this.L_head, 256), C, B);

    pass.setPipeline(this.pHeadBwdDw);
    pass.setBindGroup(0, bg.headBwdDw);
    pass.dispatchWorkgroups(C * NB_A2_HEAD_KERNEL_SIZE + 1, 1, 1);

    // 23 layers reverse backward
    for (let i = NB_A2_NUM_LAYERS - 1; i >= 0; --i) {
      const k = NB_A2_KERNEL_SIZES[i];
      pass.setPipeline(this.p1x1SkipBwd);
      pass.setBindGroup(0, bg.layers1x1SkipBwd[i]);
      pass.dispatchWorkgroups(divUp(this.L_out[i], 256), C, B);

      if (i < NB_A2_NUM_LAYERS - 1) {
        pass.setPipeline(this.p1x1BwdDw);
        pass.setBindGroup(0, bg.layers1x1BwdDw[i]);
        pass.dispatchWorkgroups(C * C + C, 1, 1);
      }

      pass.setPipeline(this.pConvBwdDx);
      pass.setBindGroup(0, bg.layersConvBwdDx[i]);
      pass.dispatchWorkgroups(divUp(this.L_in[i], 256), C, B);

      pass.setPipeline(this.pConvBwdDw);
      pass.setBindGroup(0, bg.layersConvBwdDw[i]);
      pass.dispatchWorkgroups(C * C * k + 2 * C, 1, 1);
    }

    // RechannelIn backward
    pass.setPipeline(this.pRechBwdDw);
    pass.setBindGroup(0, bg.rechBwdDw);
    pass.dispatchWorkgroups(C, 1, 1);

    // Adam update
    pass.setPipeline(this.pAdam);
    pass.setBindGroup(0, bg.adam);
    pass.dispatchWorkgroups(divUp(this.layout.head_scale, 256), 1, 1);
    pass.end();
  }

  async _readStats(B) {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufBatchStats, 0, this.bufStatsRead, 0, B * 2 * 4);
    this.device.queue.submit([enc.finish()]);
    await this.bufStatsRead.mapAsync(GPUMapMode.READ, 0, B * 2 * 4);
    const view = new Float32Array(this.bufStatsRead.getMappedRange(0, B * 2 * 4));
    let errSq = 0.0, tgtSq = 0.0;
    for (let b = 0; b < B; ++b) {
      errSq += view[b * 2];
      tgtSq += view[b * 2 + 1];
    }
    this.bufStatsRead.unmap();
    return { errSq, tgtSq };
  }

  async _downloadWeights() {
    const bytes = this.layout.total_weights * 4;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufWeights, 0, this.bufWeightsRead, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await this.bufWeightsRead.mapAsync(GPUMapMode.READ, 0, bytes);
    const copy = new Float32Array(this.bufWeightsRead.getMappedRange(0, bytes)).slice();
    this.bufWeightsRead.unmap();
    return copy;
  }

  async runEpoch() {
    const order = this.trainStarts.slice();
    for (let i = order.length - 1; i > 0; --i) {
      const j = Math.floor(this.rng() * (i + 1));
      const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }

    const curLr = this.lr * Math.pow(this.lrGamma, this.curEpoch);
    const B = this.B, L = this.L, inLen = this.inLen, prewarm = NB_A2_PREWARM_SAMPLES;

    let steps = 0;
    for (let bi = 0; bi + B <= order.length; bi += B) {
      for (let b = 0; b < B; ++b) {
        const outS = order[bi + b];
        this.hBatchIn.set(this.xAll.subarray(outS - prewarm, outS - prewarm + inLen), b * inLen);
        this.hBatchTgt.set(this.yAll.subarray(outS, outS + L), b * L);
      }
      this.device.queue.writeBuffer(this.bufInput, 0, this.hBatchIn);
      this.device.queue.writeBuffer(this.bufTarget, 0, this.hBatchTgt);

      const enc = this.device.createCommandEncoder();
      this._encodeForward(enc, this.bgTrain, B);
      this._encodeBackwardAndAdam(enc, curLr);
      this.device.queue.submit([enc.finish()]);
      ++steps;
    }

    // Read last batch MSE for train_loss indicator
    const lastTrain = steps > 0 ? await this._readStats(B) : { errSq: 0, tgtSq: 1 };
    const trainLoss = (B * L > 0) ? (lastTrain.errSq / (B * L)) : 0.0;

    // Validation ESR across validation chunks (B = 1)
    let valErrSq = 0.0, valTgtSq = 0.0;
    for (let off = 0; off + L <= this.valLen; off += L) {
      const outS = this.valOutStart + off;
      this.hValIn.set(this.xAll.subarray(outS - prewarm, outS - prewarm + inLen));
      this.hValTgt.set(this.yAll.subarray(outS, outS + L));
      this.device.queue.writeBuffer(this.bufInput, 0, this.hValIn);
      this.device.queue.writeBuffer(this.bufTarget, 0, this.hValTgt);

      const enc = this.device.createCommandEncoder();
      this._encodeForward(enc, this.bgVal, 1);
      this.device.queue.submit([enc.finish()]);
      const st = await this._readStats(1);
      valErrSq += st.errSq;
      valTgtSq += st.tgtSq;
    }

    const valEsr = (valTgtSq > 1e-12) ? (valErrSq / valTgtSq) : 1.0;
    if (!this.hasCheckpoint || valEsr < this.bestEsr) {
      this.bestEsr = valEsr;
      this.hasCheckpoint = true;
      this.bestWeights = await this._downloadWeights();
    }

    this.curEpoch += 1;
    if (this.targetEsr > 0.0 && valEsr <= this.targetEsr) {
      this.stoppedByEsr = true;
    }
    const done = this.stoppedByEsr || (this.curEpoch >= this.epochs);
    return {
      epoch: this.curEpoch,
      total_epochs: this.epochs,
      train_loss: trainLoss,
      val_esr: valEsr,
      best_val_esr: this.bestEsr,
      lr: curLr,
      done,
      stopped_by_esr: this.stoppedByEsr,
      weight_count: this.bestWeights.length,
    };
  }

  destroy() {
    for (const b of this._allBuffers) {
      try { b.destroy(); } catch (_) {}
    }
    this._allBuffers = [];
  }
}

/* Expose cleanly in both Dedicated Web Worker (importScripts) and Browser Window */
self.NBWebGPU = {
  probeWebGPU,
  WebGPUTierTrainer,
  computeWeightLayout,
  initA2WeightsUniform,
};
