// model.py의 1단계(패치 FFT -> 마스크 U-Net -> 역FFT)를 Web Worker에서 실행한다.
// WebGPU가 있으면 GPU로, 없으면 순수 JS로 같은 계산을 한다.
const N = 256, HOP = 128, U = 129, NW = 136;   // 패치, 간격, 스펙트럼 폭, 신경망 입력 폭
const WIDTH = 24;

// ---- FFT ----
const COS = new Float32Array(N / 2), SIN = new Float32Array(N / 2), REV = new Uint8Array(N);
for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / N); SIN[i] = Math.sin(2 * Math.PI * i / N); }
for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < 8; b++) if (i >> b & 1) r |= 128 >> b; REV[i] = r; }
const tr = new Float32Array(N), ti = new Float32Array(N);
function fft1(re, im, off, stride, sign) {
  for (let i = 0; i < N; i++) { const j = off + REV[i] * stride; tr[i] = re[j]; ti[i] = im[j]; }
  for (let size = 2; size <= N; size *= 2) {
    const half = size / 2, step = N / size;
    for (let s = 0; s < N; s += size) for (let k = 0; k < half; k++) {
      const c = COS[k * step], d = sign * SIN[k * step], a = s + k, b = a + half;
      const xr = tr[b] * c - ti[b] * d, xi = tr[b] * d + ti[b] * c;
      tr[b] = tr[a] - xr; ti[b] = ti[a] - xi; tr[a] += xr; ti[a] += xi;
    }
  }
  for (let i = 0, j = off; i < N; i++, j += stride) { re[j] = tr[i]; im[j] = ti[i]; }
}
function fft2(re, im, sign) {
  for (let y = 0; y < N; y++) fft1(re, im, y * N, 1, sign);
  for (let x = 0; x < N; x++) fft1(re, im, x, N, sign);
  for (let i = 0; i < N * N; i++) { re[i] /= N; im[i] /= N; }
}

// ---- 신경망 구조: PyTorch state_dict 순서와 같다 ----
const w = WIDTH;
const BLOCKS = [["d1", 9, w], ["d2", w, 2 * w], ["d3", 2 * w, 4 * w], ["mid", 4 * w, 4 * w],
                ["u3", 8 * w, 2 * w], ["u2", 4 * w, w], ["u1", 2 * w, w]];
function splitWeights(flat) {
  let p = 0; const take = n => flat.subarray(p, p += n), net = {};
  const conv = (i, o, k) => ({ i, o, k, w: take(i * o * k * k), b: take(o) }), norm = o => ({ w: take(o), b: take(o) });
  for (const [name, i, o] of BLOCKS) net[name] = [conv(i, o, 3), norm(o), conv(o, o, 3), norm(o)];
  net.out = conv(w, 3, 1);
  if (p !== flat.length) throw new Error("가중치 크기가 맞지 않습니다");
  return net;
}
const COORD = new Float32Array(3 * N * NW);
for (let y = 0; y < N; y++) for (let x = 0; x < NW; x++) {
  const v = -1 + y * 2 / N, u = Math.min(x, 128) / 128, i = y * NW + x;
  COORD[i] = v; COORD[N * NW + i] = u; COORD[2 * N * NW + i] = Math.log(Math.sqrt(u * u + v * v) + 1 / N) / 3;
}

// ---- CPU ----
function convCPU(x, W, H, L) {
  const { i: ni, o: no, k, w: wt, b } = L, out = new Float32Array(no * W * H);
  if (k === 1) {
    for (let o = 0; o < no; o++) { const q = out.subarray(o * W * H, (o + 1) * W * H).fill(b[o]);
      for (let i = 0; i < ni; i++) { const g = wt[o * ni + i], s = i * W * H; for (let j = 0; j < W * H; j++) q[j] += g * x[s + j]; } }
    return out;
  }
  const PW = W + 2, ps = PW * (H + 2), pad = new Float32Array(ni * ps);
  for (let i = 0; i < ni; i++) for (let y = 0; y < H; y++)
    pad.set(x.subarray((i * H + y) * W, (i * H + y + 1) * W), i * ps + (y + 1) * PW + 1);
  for (let o = 0; o < no; o++) {
    const base = o * W * H; out.fill(b[o], base, base + W * H);
    for (let i = 0; i < ni; i++) {
      const g = (o * ni + i) * 9, a0 = wt[g], a1 = wt[g + 1], a2 = wt[g + 2], a3 = wt[g + 3], a4 = wt[g + 4], a5 = wt[g + 5], a6 = wt[g + 6], a7 = wt[g + 7], a8 = wt[g + 8];
      for (let y = 0; y < H; y++) {
        let p = i * ps + y * PW, q = base + y * W;
        for (let e = q + W; q < e; q++, p++)
          out[q] += a0 * pad[p] + a1 * pad[p + 1] + a2 * pad[p + 2] + a3 * pad[p + PW] + a4 * pad[p + PW + 1] + a5 * pad[p + PW + 2]
                  + a6 * pad[p + 2 * PW] + a7 * pad[p + 2 * PW + 1] + a8 * pad[p + 2 * PW + 2];
      }
    }
  }
  return out;
}
function normCPU(x, area, L) {
  const C = L.w.length, G = C / 8;
  for (let g = 0; g < 8; g++) {
    const a = g * G * area, e = a + G * area; let s = 0, q = 0;
    for (let i = a; i < e; i++) { s += x[i]; q += x[i] * x[i]; }
    const n = G * area, m = s / n, d = 1 / Math.sqrt(Math.max(q / n - m * m, 0) + 1e-5);
    for (let c = g * G; c < (g + 1) * G; c++) { const k = L.w[c] * d, t = L.b[c] - m * k;
      for (let i = c * area, f = i + area; i < f; i++) { const v = x[i] * k + t; x[i] = v / (1 + Math.exp(-v)); } }
  }
  return x;
}
function poolCPU(x, W, H, C) {
  const w2 = W / 2, h2 = H / 2, out = new Float32Array(C * w2 * h2);
  for (let c = 0, q = 0; c < C; c++) for (let y = 0; y < h2; y++) for (let i = 0; i < w2; i++, q++) {
    const p = c * W * H + 2 * y * W + 2 * i; out[q] = Math.max(x[p], x[p + 1], x[p + W], x[p + W + 1]); }
  return out;
}
function joinCPU(a, b, W, H) {   // a를 2배로 키워 b 앞에 붙인다
  const Ca = a.length / (W * H / 4), out = new Float32Array(Ca * W * H + b.length);
  for (let c = 0, q = 0; c < Ca; c++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++, q++)
    out[q] = a[c * W * H / 4 + (y >> 1) * W / 2 + (x >> 1)];
  out.set(b, Ca * W * H); return out;
}
function netCPU(net) {
  const block = (x, W, H, B) => normCPU(convCPU(normCPU(convCPU(x, W, H, B[0]), W * H, B[1]), W, H, B[2]), W * H, B[3]);
  return async input => {
    const W = NW, H = N;
    const a = block(input, W, H, net.d1), b = block(poolCPU(a, W, H, w), W / 2, H / 2, net.d2);
    const c = block(poolCPU(b, W / 2, H / 2, 2 * w), W / 4, H / 4, net.d3), m = block(poolCPU(c, W / 4, H / 4, 4 * w), W / 8, H / 8, net.mid);
    const c2 = block(joinCPU(m, c, W / 4, H / 4), W / 4, H / 4, net.u3), b2 = block(joinCPU(c2, b, W / 2, H / 2), W / 2, H / 2, net.u2);
    const o = convCPU(block(joinCPU(b2, a, W, H), W, H, net.u1), W, H, net.out);
    const mask = new Float32Array(3 * N * U);
    for (let k = 0; k < 3; k++) for (let y = 0; y < N; y++) for (let x = 0; x < U; x++)
      mask[(k * N + y) * U + x] = 1 / (1 + Math.exp(-o[(k * H + y) * W + x]));
    return mask;
  };
}

// ---- WebGPU: 채널 4개를 vec4 하나로 묶고 (y, x, c/4) 순서로 저장한다 ----
const WGSL = {
  conv: `override K:i32=3; struct P{W:i32,H:i32,I:i32,O:i32}
@group(0)@binding(0) var<storage,read> x:array<vec4f>; @group(0)@binding(1) var<storage,read> w:array<mat4x4f>;
@group(0)@binding(2) var<storage,read> b:array<vec4f>; @group(0)@binding(3) var<storage,read_write> y:array<vec4f>; @group(0)@binding(4) var<uniform> p:P;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g:vec3u){ let q=vec3i(g); if(q.x>=p.W||q.y>=p.H){return;}
 var s=b[q.z]; let r=K/2;
 for(var j=0;j<K;j++){ let yy=q.y+j-r; if(yy<0||yy>=p.H){continue;}
  for(var i=0;i<K;i++){ let xx=q.x+i-r; if(xx<0||xx>=p.W){continue;}
   let e=(yy*p.W+xx)*p.I; let f=((q.z*K+j)*K+i)*p.I;
   for(var c=0;c<p.I;c++){ s+=w[f+c]*x[e+c]; } } }
 y[(q.y*p.W+q.x)*p.O+q.z]=s; }`,
  rows: `struct P{W:i32,H:i32,C:i32,z:i32} @group(0)@binding(0) var<storage,read> x:array<vec4f>; @group(0)@binding(1) var<storage,read_write> r:array<vec4f>; @group(0)@binding(2) var<uniform> p:P;
@compute @workgroup_size(8,1) fn main(@builtin(global_invocation_id) g:vec3u){ let q=vec3i(g); if(q.x>=p.H){return;} var s=vec4f(0); var t=vec4f(0);
 for(var i=0;i<p.W;i++){ let v=x[(q.x*p.W+i)*p.C+q.y]; s+=v; t+=v*v; } let k=(q.x*p.C+q.y)*2; r[k]=s; r[k+1]=t; }`,
  stat: `struct P{W:i32,H:i32,C:i32,z:i32} @group(0)@binding(0) var<storage,read> r:array<vec4f>; @group(0)@binding(1) var<storage,read> a:array<vec4f>; @group(0)@binding(2) var<storage,read_write> k:array<vec4f>; @group(0)@binding(3) var<uniform> p:P;
var<private> s:array<f32,96>; var<private> t:array<f32,96>;
@compute @workgroup_size(1) fn main(){ let n=p.C*4; let G=n/8;
 for(var c=0;c<p.C;c++){ var u=vec4f(0); var v=vec4f(0); for(var y=0;y<p.H;y++){ let i=(y*p.C+c)*2; u+=r[i]; v+=r[i+1]; } for(var j=0;j<4;j++){ s[c*4+j]=u[j]; t[c*4+j]=v[j]; } }
 for(var g=0;g<8;g++){ var u=0.0; var v=0.0; for(var j=0;j<G;j++){ u+=s[g*G+j]; v+=t[g*G+j]; } let m=f32(G*p.W*p.H); s[g]=u/m; t[g]=1.0/sqrt(max(v/m-(u/m)*(u/m),0.0)+1e-5); }
 for(var c=0;c<p.C;c++){ var m=vec4f(0); var d=vec4f(0); for(var j=0;j<4;j++){ let g=(c*4+j)/G; m[j]=s[g]; d[j]=t[g]; } let q=a[c]*d; k[c*2]=q; k[c*2+1]=a[p.C+c]-m*q; } }`,
  act: `struct P{W:i32,H:i32,C:i32,z:i32} @group(0)@binding(0) var<storage,read_write> x:array<vec4f>; @group(0)@binding(1) var<storage,read> k:array<vec4f>; @group(0)@binding(2) var<uniform> p:P;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g:vec3u){ let q=vec3i(g); if(q.x>=p.W||q.y>=p.H){return;} let i=(q.y*p.W+q.x)*p.C+q.z; let v=x[i]*k[q.z*2]+k[q.z*2+1]; x[i]=v/(1.0+exp(-max(v,vec4f(-30)))); }`,
  pool: `struct P{W:i32,H:i32,C:i32,z:i32} @group(0)@binding(0) var<storage,read> x:array<vec4f>; @group(0)@binding(1) var<storage,read_write> y:array<vec4f>; @group(0)@binding(2) var<uniform> p:P;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g:vec3u){ let q=vec3i(g); if(q.x>=p.W||q.y>=p.H){return;} let S=p.W*2; let a=(q.y*2*S+q.x*2)*p.C+q.z; let d=S*p.C;
 y[(q.y*p.W+q.x)*p.C+q.z]=max(max(x[a],x[a+p.C]),max(x[a+d],x[a+d+p.C])); }`,
  join: `struct P{W:i32,H:i32,A:i32,B:i32} @group(0)@binding(0) var<storage,read> a:array<vec4f>; @group(0)@binding(1) var<storage,read> b:array<vec4f>; @group(0)@binding(2) var<storage,read_write> y:array<vec4f>; @group(0)@binding(3) var<uniform> p:P;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g:vec3u){ let q=vec3i(g); if(q.x>=p.W||q.y>=p.H){return;} let C=p.A+p.B; let o=(q.y*p.W+q.x)*C+q.z;
 if(q.z<p.A){ y[o]=a[((q.y/2)*(p.W/2)+q.x/2)*p.A+q.z]; } else { y[o]=b[(q.y*p.W+q.x)*p.B+q.z-p.A]; } }`,
};
async function openGPU() {
  if (!self.navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info?.isFallbackAdapter) return null;   // 소프트웨어 흉내는 CPU 경로보다 느리다
  const dev = await adapter.requestDevice(), pipe = {};
  for (const k in WGSL) pipe[k] = await dev.createComputePipelineAsync({ layout: "auto", compute: { module: dev.createShaderModule({ code: WGSL[k] }), entryPoint: "main" } });
  pipe.conv1 = await dev.createComputePipelineAsync({ layout: "auto", compute: { module: dev.createShaderModule({ code: WGSL.conv }), entryPoint: "main", constants: { K: 1 } } });
  dev.addEventListener("uncapturederror", e => { dev.failed = e.error.message; });
  return { dev, pipe };
}
function netGPU({ dev, pipe }, net) {
  const ST = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, steps = [];
  const buf = (floats, usage = ST) => dev.createBuffer({ size: floats * 4, usage });
  const load = (a, usage = ST) => { const b = dev.createBuffer({ size: a.byteLength, usage: usage | CD }); dev.queue.writeBuffer(b, 0, a); return b; };
  const add = (name, bufs, dims, groups) => {
    const all = [...bufs, load(new Int32Array(dims), GPUBufferUsage.UNIFORM)];
    steps.push([pipe[name], dev.createBindGroup({ layout: pipe[name].getBindGroupLayout(0), entries: all.map((buffer, binding) => ({ binding, resource: { buffer } })) }), groups]);
  };
  const g8 = (W, H, C) => [Math.ceil(W / 8), Math.ceil(H / 8), C];
  const conv = (x, W, H, L) => {
    const I = Math.ceil(L.i / 4), O = Math.ceil(L.o / 4), K = L.k, m = new Float32Array(O * K * K * I * 16), bias = new Float32Array(O * 4); bias.set(L.b);
    for (let o = 0; o < L.o; o++) for (let i = 0; i < L.i; i++) for (let k = 0; k < K * K; k++)
      m[((((o >> 2) * K * K + k) * I) + (i >> 2)) * 16 + (i & 3) * 4 + (o & 3)] = L.w[(o * L.i + i) * K * K + k];
    const y = buf(W * H * O * 4, ST | GPUBufferUsage.COPY_SRC);
    add(K === 1 ? "conv1" : "conv", [x, load(m), load(bias), y], [W, H, I, O], g8(W, H, O)); return y;
  };
  const norm = (x, W, H, L) => {
    const C = L.w.length / 4, r = buf(H * C * 8), k = buf(C * 8), a = new Float32Array(C * 8); a.set(L.w); a.set(L.b, C * 4);
    add("rows", [x, r], [W, H, C, 0], [Math.ceil(H / 8), C, 1]); add("stat", [r, load(a), k], [W, H, C, 0], [1, 1, 1]); add("act", [x, k], [W, H, C, 0], g8(W, H, C)); return x;
  };
  const block = (x, W, H, B) => norm(conv(norm(conv(x, W, H, B[0]), W, H, B[1]), W, H, B[2]), W, H, B[3]);
  const pool = (x, W, H, C) => { const y = buf(W * H * C); add("pool", [x, y], [W, H, C / 4, 0], g8(W, H, C / 4)); return y; };
  const join = (a, b, W, H, A, B) => { const y = buf(W * H * (A + B)); add("join", [a, b, y], [W, H, A / 4, B / 4], g8(W, H, (A + B) / 4)); return y; };
  const W = NW, H = N, input = buf(W * H * 12, ST | CD);
  const a = block(input, W, H, net.d1), b = block(pool(a, W / 2, H / 2, w), W / 2, H / 2, net.d2);
  const c = block(pool(b, W / 4, H / 4, 2 * w), W / 4, H / 4, net.d3), m = block(pool(c, W / 8, H / 8, 4 * w), W / 8, H / 8, net.mid);
  const c2 = block(join(m, c, W / 4, H / 4, 4 * w, 4 * w), W / 4, H / 4, net.u3), b2 = block(join(c2, b, W / 2, H / 2, 2 * w, 2 * w), W / 2, H / 2, net.u2);
  const last = conv(block(join(b2, a, W, H, w, w), W, H, net.u1), W, H, net.out);
  const read = dev.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.MAP_READ | CD }), packed = new Float32Array(W * H * 12);
  return async x => {
    for (let k = 0; k < 9; k++) for (let i = 0, s = k * W * H; i < W * H; i++) packed[i * 12 + k] = x[s + i];
    dev.queue.writeBuffer(input, 0, packed);
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    for (const [p, g, d] of steps) { pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(...d); }
    pass.end(); enc.copyBufferToBuffer(last, 0, read, 0, W * H * 16); dev.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    if (dev.failed) throw new Error("GPU: " + dev.failed);
    const o = new Float32Array(read.getMappedRange()), mask = new Float32Array(3 * N * U);
    for (let k = 0; k < 3; k++) for (let y = 0; y < N; y++) for (let i = 0; i < U; i++) mask[(k * N + y) * U + i] = 1 / (1 + Math.exp(-o[(y * W + i) * 4 + k]));
    read.unmap(); return mask;
  };
}

// ---- 사진 처리 ----
const WIN = new Float32Array(N); for (let i = 0; i < N; i++) WIN[i] = Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * i / N));
function layout(width, height) {
  const bottom = HOP + (HOP - height % HOP) % HOP, right = HOP + (HOP - width % HOP) % HOP;
  const PW = width + HOP + right, PH = height + HOP + bottom;
  return { PW, PH, cols: PW / HOP - 1, rows: PH / HOP - 1, reflect: Math.max(bottom, right) < Math.min(height, width) };
}
let job, nets = {}, raw = {}, gpu = null;
const zr = [0, 1, 2].map(() => new Float32Array(N * N)), zi = [0, 1, 2].map(() => new Float32Array(N * N));
function source(p, size) { let s = p - HOP; if (job.reflect) { if (s < 0) s = -s; if (s >= size) s = 2 * (size - 1) - s; return s; } return Math.min(Math.max(s, 0), size - 1); }
function loadTile(t, part) {   // 두 패치를 복소수의 실수부와 허수부에 하나씩 넣어 FFT를 절반으로 줄인다
  const r = Math.floor(t / job.cols), c = t % job.cols, { rgba, width, height } = job;
  for (let y = 0; y < N; y++) { const sy = source(r * HOP + y, height) * width;
    for (let x = 0; x < N; x++) { const p = (sy + source(c * HOP + x, width)) * 4, g = WIN[y] * WIN[x] / 255, i = y * N + x;
      part[0][i] = rgba[p] * g; part[1][i] = rgba[p + 1] * g; part[2][i] = rgba[p + 2] * g; } }
}
function forward(t, pair) {
  loadTile(t, zr); if (pair) loadTile(t + 1, zi); else zi.forEach(z => z.fill(0));
  for (let k = 0; k < 3; k++) fft2(zr[k], zi[k], -1);
}
function logs(k, second, out, off) {   // fftshift된 순서의 log(|X| + 1e-3)
  const R = zr[k], I = zi[k], s = second ? -1 : 1;
  for (let r = 0; r < N; r++) { const y = (r + 128) & 255, yn = (N - y) & 255;
    for (let u = 0; u < U; u++) { const p = y * N + u, q = yn * N + ((N - u) & 255);
      const a = R[p] + s * R[q], b = I[p] - s * I[q]; out[off + r * U + u] = Math.log(Math.sqrt(a * a + b * b) / 2 + 1e-3); } }
}
const tick = n => postMessage({ type: "tick", id: job.id, n });
const breathe = () => new Promise(r => setTimeout(r));
async function meanPass() {
  const sum = new Float64Array(3 * N * U), tmp = new Float32Array(N * U);
  for (let t = job.start; t < job.end; t += 2) { const pair = t + 1 < job.end; forward(t, pair);
    for (let k = 0; k < 3; k++) for (let s = 0; s <= +pair; s++) { logs(k, s, tmp, 0); for (let i = 0; i < N * U; i++) sum[k * N * U + i] += tmp[i]; }
    tick((pair ? 2 : 1) * 0.15); }
  return sum;
}
async function maskFor(second, mean, run) {
  const x = new Float32Array(9 * N * NW), lp = new Float32Array(3 * N * U);
  for (let k = 0; k < 3; k++) logs(k, second, lp, k * N * U);
  for (let k = 0; k < 3; k++) for (let y = 0; y < N; y++) for (let i = 0; i < NW; i++) { const s = (k * N + y) * U + Math.min(i, 128), d = (k * N + y) * NW + i;
    x[d] = lp[s] / 3; x[3 * N * NW + d] = mean[s] / 3; }
  x.set(COORD, 6 * N * NW);
  const m = await run(x);
  for (let k = 0; k < 3; k++) {
    for (let v = -1; v <= 1; v++) for (let u = 0; u <= 1; u++) if (v * v + u * u <= 2) m[(k * N + 128 + v) * U + u] = 1;   // 평균 밝기는 항상 통과
    for (const u of [0, 128]) for (let v = 1; v < 128; v++) { const a = (k * N + 128 + v) * U + u, b = (k * N + 128 - v) * U + u; m[a] = m[b] = (m[a] + m[b]) / 2; }
  }
  return m;
}
async function filterPass(mean) {
  const run = nets[job.model] ??= gpu ? netGPU(gpu, splitWeights(raw[job.model])) : netCPU(splitWeights(raw[job.model]));
  const r0 = Math.floor(job.start / job.cols), r1 = Math.floor((job.end - 1) / job.cols), y0 = r0 * HOP, bandH = (r1 - r0) * HOP + N, band = new Float32Array(3 * job.PW * bandH);
  for (let t = job.start; t < job.end; t += 2) { const pair = t + 1 < job.end; forward(t, pair);
    const ma = await maskFor(false, mean, run), mb = pair ? await maskFor(true, mean, run) : null;
    for (let k = 0; k < 3; k++) { const R = zr[k], I = zi[k], nr = new Float32Array(N * N), ni = new Float32Array(N * N);
      for (let y = 0; y < N; y++) { const yn = (N - y) & 255;
        for (let x = 0; x < N; x++) { const p = y * N + x, q = yn * N + ((N - x) & 255), neg = x > 128, mi = (k * N + (((neg ? yn : y) + 128) & 255)) * U + (neg ? N - x : x);
          const ar = (R[p] + R[q]) / 2, ai = (I[p] - I[q]) / 2, br = (R[p] - R[q]) / 2, bi = (I[p] + I[q]) / 2, a = ma[mi], b = mb ? mb[mi] : 0;
          nr[p] = ar * a + br * b; ni[p] = ai * a + bi * b; } }
      fft2(nr, ni, 1);
      for (let s = 0; s <= +pair; s++) { const src = s ? ni : nr, tt = t + s, r = Math.floor(tt / job.cols) - r0, c = tt % job.cols;
        for (let y = 0; y < N; y++) { let d = (k * bandH + r * HOP + y) * job.PW + c * HOP; for (let x = 0; x < N; x++, d++) band[d] += src[y * N + x] * WIN[y] * WIN[x]; } } }
    tick((pair ? 2 : 1) * 0.85); if (!gpu) await breathe(); }
  return { band, y0, bandH };
}
self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === "init") { raw = m.weights; gpu = m.cpu ? null : await openGPU().catch(() => null); postMessage({ type: "ready", gpu: !!gpu }); }
    if (m.type === "mean") { job = { ...m, ...layout(m.width, m.height) }; postMessage({ type: "done", id: m.id, sum: await meanPass() }); }
    if (m.type === "filter") { const r = await filterPass(m.mean); postMessage({ type: "done", id: m.id, ...r }, [r.band.buffer]); }
  } catch (e) { postMessage({ type: "error", id: m.id, message: String(e.message || e) }); }
};
