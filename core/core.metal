// Carry-on core: the writing pass of Qwen4-35B-A3B, steps of a layer melted together. T tokens (1 to 8) go through at once.
#pragma METAL internals : enable
#include <metal_stdlib>
using namespace metal;
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
constant thread_scope SYS = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
typedef half bf; typedef half4 bf4;   // the M2 has no bfloat in hardware; every number of the model fits half
struct Pass { uint T, L, prev, cap, b0, peek, ring, pring; };   // tokens in the block, tokens in the state, tokens kept of the last block, room, first block to pool, a run ahead that must leave no trace, where the new rows of the two histories begin
constant float EPS = 1e-6f;
constant uint TT [[function_constant(5)]];   // tokens that go through together, up to four
#define UN _Pragma("clang loop unroll(full)")   // without it the compiler keeps the sums of three and four tokens in memory: a third slower (studies/kernels/turned.metal)
#define TOKENS UN for (uint t = 0; t < 4; t++) if (t < TT)
inline float4 even(uint w) { return float4(as_type<uchar4>(w & 0x0f0f0f0fu)); }
inline float4 odd(uint w) { return float4(as_type<uchar4>((w >> 4) & 0x0f0f0f0fu)); }
inline float sig(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float4 silu(float4 x) { return x / (1.0f + exp(-x)); }
inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float4 lo4(uint w) { return float4((uint4(w) >> uint4(0, 4, 8, 12)) & 15u); }
inline float4 hi4(uint w) { return float4((uint4(w) >> uint4(16, 20, 24, 28)) & 15u); }

// ---- flags between the GPU and the processor inside one command buffer
kernel void publish(device const bf* a [[buffer(0)]], volatile coherent(system) device float* out [[buffer(1)]], volatile coherent(system) device uint* flag [[buffer(2)]],
                    constant uint& value [[buffer(3)]], constant uint& n [[buffer(4)]], uint i [[thread_index_in_threadgroup]]) {
  for (uint k = i; k < n; k += 256) out[k] = float(a[k]);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, SYS); threadgroup_barrier(mem_flags::mem_device);
  if (i == 0) { flag[0] = value; atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, SYS); }
}
kernel void hold(volatile coherent(system) device uint* flag [[buffer(0)]], constant uint& value [[buffer(1)]], volatile coherent(system) device uint* lost [[buffer(2)]]) {
  for (uint k = 0; k < 40000000u; k++) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, SYS); if (flag[0] == value || lost[0]) return; }
  lost[0] = 1;   // never hang the screen: give up, the processor sees it
}

constant bool EIGHT [[function_constant(3)]];   // weights of 8 bits, not 4
// ---- hyper-connection: h += branch * gate, then the norm of h
constant bool ADD [[function_constant(0)]];
kernel void hc_in(device const bf* h [[buffer(0)]], device const bf* branch [[buffer(1), function_constant(ADD)]], device const bf* inj [[buffer(2), function_constant(ADD)]],
                  device const bf* w0 [[buffer(3)]], device bf* n0 [[buffer(4)]], device bf* to [[buffer(5), function_constant(ADD)]],
                  uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]]) {
  threadgroup float part[8]; uint s = g.x * 2048 + l * 8, at = g.y * 8192 + s; device const bf4* p = (device const bf4*)(h + at); float4 a = float4(p[0]), b = float4(p[1]);
  if (ADD) { device bf4* o = (device bf4*)(to + at);
    float k = 2 * sig(float(inj[g.y * 4 + g.x]) * 0.25f); device const bf4* q = (device const bf4*)(branch + g.y * 2048 + l * 8);
    bf4 c = bf4(a + float4(q[0]) * k), d = bf4(b + float4(q[1]) * k); o[0] = c; o[1] = d; a = float4(c); b = float4(d);
  }
  float e = simd_sum(dot(a, a) + dot(b, b)); if (sl == 0) part[sg] = e; threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0; for (uint i = 0; i < 8; i++) t += part[i]; float r = rsqrt(t / 2048 + EPS); a *= r; b *= r;
  device const bf4* u = (device const bf4*)(w0 + s); device bf4* z = (device bf4*)(n0 + at); z[0] = bf4(a * (1 + float4(u[0]))); z[1] = bf4(b * (1 + float4(u[1])));
}
// four streams -> one: x[k] = mean over s of sigmoid(up[s,k] . d) * normed[s,k]; the product that makes d has put it through silu(d / 4) already
kernel void hc_mix(device const uint* w [[buffer(0)]], device const bf* sc [[buffer(1)]], device const bf* bi [[buffer(2)]], device const bf* d [[buffer(3)]], device const bf* normed [[buffer(4)]],
                   device bf* x [[buffer(5)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint k = g * 4 + sg; float4 a[4], b[4], y[4]; float sum[4]; const uint per = EIGHT ? 2 : 1;
  TOKENS { device const bf4* v = (device const bf4*)(d + t * 256 + l * 8); a[t] = float4(v[0]); b[t] = float4(v[1]); sum[t] = dot(a[t] + b[t], float4(1)); }
#define STREAM(s, c) { uint row = s * 2048 + k, q = w[(row * 32 + l) * per]; float4 A, B; if (EIGHT) { A = float4(as_type<uchar4>(q)); B = float4(as_type<uchar4>(w[(row * 32 + l) * per + 1])); } else { A = lo4(q); B = hi4(q); } float S = sc[row * 4 + l / 8], Z = bi[row * 4 + l / 8]; TOKENS y[t].c = S * (dot(A, a[t]) + dot(B, b[t])) + Z * sum[t]; }
  STREAM(0, x) STREAM(1, y) STREAM(2, z) STREAM(3, w)
  TOKENS { float4 z = simd_sum(y[t]); if (l == 0) { device const bf* n = normed + t * 8192 + k; float4 m = float4(n[0], n[2048], n[4096], n[6144]); x[t * 2048 + k] = bf(dot(m, 1.0f / (1.0f + exp(-z))) * 0.25f); } }
}
// products with very few rows (the injection gates: 4 rows of 8192; the gate of the shared expert: 1 row of 2048)
constant uint RK [[function_constant(2)]];
kernel void few_rows(device const uint* w [[buffer(0)]], device const bf* sc [[buffer(1)]], device const bf* bi [[buffer(2)]], device const bf* x [[buffer(3)]], device bf* y [[buffer(4)]],
                     constant uint& N [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint row = g.x, words = EIGHT ? RK / 4 : RK / 8, per = EIGHT ? 4 : 8; float acc = 0; threadgroup float part[8]; x += g.y * RK;
  for (uint i = sg * 32 + l; i < words; i += sgs * 32) {
    uint q = w[row * words + i], gr = row * (RK / 64) + i * per / 64; float s = sc[gr], b = bi[gr];
    if (EIGHT) { float4 v = float4(((device const bf4*)x)[i]); acc += s * dot(float4(as_type<uchar4>(q)), v) + b * dot(v, float4(1)); }
    else { device const bf4* p = (device const bf4*)x + i * 2; float4 a = float4(p[0]), c = float4(p[1]); acc += s * (dot(lo4(q), a) + dot(hi4(q), c)) + b * dot(a + c, float4(1)); }
  }
  acc = simd_sum(acc); if (l == 0) part[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && l == 0) { float t = 0; for (uint i = 0; i < sgs; i++) t += part[i]; y[g.y * N + row] = bf(t); }
}

// the big products: up to four tokens read the weights together, and the result does not depend on how many do. Four rows a simdgroup, eight weights a step (kernels/mul.mm compares variants)
constant bool BEND [[function_constant(1)]];   // y = silu(y / 4), what the hyper-connections want: once here, not once for every row there
kernel void mul_many(device const uint* w [[buffer(0)]], device const bf* sc [[buffer(1)]], device const bf* bi [[buffer(2)]], device const bf* x [[buffer(3)]], device bf* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                     uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint row = g * 8 + sg * 4, per = EIGHT ? 2 : 1, words = K / 8 * per, G = K / 64; float acc[4][4]; UN for (uint t = 0; t < 4; t++) UN for (uint r = 0; r < 4; r++) acc[t][r] = 0;
  device const uint* W = w + row * words + l * per; device const bf* S = sc + row * G + l / 8; device const bf* B = bi + row * G + l / 8; device const bf4* X = (device const bf4*)x + l * 2;
  for (uint k = 0; k < K; k += 256) {
    float4 u[4], v[4]; float sum[4]; TOKENS { float4 a = float4(X[t * (K / 4)]), b = float4(X[t * (K / 4) + 1]); sum[t] = dot(a + b, float4(1)); if (EIGHT) { u[t] = a; v[t] = b; } else { u[t] = float4(a.xz, b.xz); v[t] = float4(a.yw, b.yw); } }
    UN for (uint r = 0; r < 4; r++) {
      uint q = W[r * words]; float4 a, b; if (EIGHT) { a = float4(as_type<uchar4>(q)); b = float4(as_type<uchar4>(W[r * words + 1])); } else { a = even(q); b = odd(q); }
      float s = S[r * G], z = B[r * G]; TOKENS acc[t][r] += s * (dot(a, u[t]) + dot(b, v[t])) + z * sum[t];
    }
    W += 32 * per; S += 4; B += 4; X += 64;
  }
  TOKENS { float4 a = simd_sum(float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3])); if (BEND) a = silu(a * 0.25f); if (l == 0) ((device bf4*)(y + t * N + row))[0] = bf4(a); }
}

// ---- recurrent layer
// causal convolution over the last 4 tokens, silu, and unit length for q and k. raw: T new rows, they go into the history too; groups 0-15 q, 16-31 k, 32-63 v
kernel void rec_prep(device bf* hist [[buffer(0)]], device const bf* raw [[buffer(1)]], device const bf* w [[buffer(2)]], device bf* out [[buffer(3)]], constant Pass& P [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  uint j = g.x * 128 + l * 4; float4 a = 0; device const bf4* u = (device const bf4*)(w + j * 4);
  for (uint m = 0; m < 4; m++) { int i = int(g.y + m) - 3; bf4 x = i < 0 ? ((device const bf4*)(hist + (int(P.ring) + i) * 8192 + j))[0] : ((device const bf4*)(raw + i * 8192 + j))[0]; a += float4(x) * float4(u[0][m], u[1][m], u[2][m], u[3][m]); if (m == 3) ((device bf4*)(hist + (P.ring + g.y) * 8192 + j))[0] = x; }
  a = silu(a); if (g.x < 32) { a *= rsqrt(simd_sum(dot(a, a)) + EPS); if (g.x < 16) a *= rsqrt(128.0f); }
  ((device bf4*)(out + g.y * 8192 + j))[0] = bf4(a);
}
struct Row { device const bf *qkv, *a, *b; };
kernel void rec_scan(device float4* S [[buffer(0)]], device const bf* qkv0 [[buffer(1)]], device const bf* a0 [[buffer(2)]], device const bf* b0 [[buffer(3)]], device const bf* qkv [[buffer(4)]], device const bf* a [[buffer(5)]],
                     device const bf* b [[buffer(6)]], device const bf* A_log [[buffer(7)]], device const bf* dt [[buffer(8)]], device bf* y [[buffer(9)]], constant Pass& P [[buffer(10)]],
                     uint3 pos [[thread_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
  uint dv = pos.y, hv = pos.z, hk = hv / 2; device float4* sp = S + (hv * 128 + dv) * 32 + l; float4 s = sp[0]; float eA = exp(float(A_log[hv])), d = dt[hv];
#define MOVE(Q, A, B, t) float x_ = float(A[t * 32 + hv]) + d; float4 k = float4(((device const bf4*)(Q + t * 8192 + 2048 + hk * 128))[l]); s *= exp(-eA * (x_ > 20 ? x_ : log(1 + exp(x_)))); \
    s += k * ((float(Q[t * 8192 + 4096 + hv * 128 + dv]) - simd_sum(dot(s, k))) * sig(B[t * 32 + hv]));
  if (P.prev) { for (uint t = 0; t < P.prev; t++) { MOVE(qkv0, a0, b0, t) } if (!P.peek) sp[0] = s; }
  for (uint t = 0; t < P.T; t++) { MOVE(qkv, a, b, t) float o = simd_sum(dot(s, float4(((device const bf4*)(qkv + t * 8192 + hk * 128))[l]))); if (l == 0) y[t * 4096 + hv * 128 + dv] = bf(o); }
}
kernel void rec_out(device bf* y [[buffer(0)]], device const bf* z [[buffer(1)]], device const bf* w [[buffer(2)]], uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  uint j = g * 128 + l * 4; device bf4* p = (device bf4*)(y + j); float4 a = float4(p[0]); a *= rsqrt(simd_sum(dot(a, a)) / 128 + EPS) * float4(((device const bf4*)w)[l]);
  p[0] = bf4(a / (1.0f + exp(-float4(((device const bf4*)(z + j))[0]))));
}

// ---- attention
inline float freq(uint i) { return pow(1e7f, -float(i) / 32.0f); }
inline void turn(threadgroup float* a, uint i, uint pos) { float th = float(pos) * freq(i), c = cos(th), s = sin(th), u = a[i], v = a[i + 32]; a[i] = u * c - v * s; a[i + 32] = v * c + u * s; }
// groups 0-15: q heads; 16, 17: k heads into the cache; 18, 19: v heads; 20-23: index queries; 24: the token's own index key, into a ring of 64 rows: it is needed until its block of 4 is whole
kernel void att_prep(device const bf* q [[buffer(0)]], device const bf* k [[buffer(1)]], device const bf* v [[buffer(2)]], device const bf* ix [[buffer(3)]], device const bf* qw [[buffer(4)]], device const bf* kw [[buffer(5)]],
                     device const bf* iw [[buffer(6)]], device bf* Q [[buffer(7)]], device bf* K [[buffer(8)]], device bf* V [[buffer(9)]], device bf* IQ [[buffer(10)]], device bf* IK [[buffer(11)]], constant Pass& P [[buffer(12)]],
                     uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup float a[256]; uint t = g.y, h = g.x, pos = P.L + t, D = h < 20 ? 256 : 128, n = D / 32;
  device const bf* in = h < 16 ? q + t * 8192 + h * 512 : h < 18 ? k + t * 512 + (h - 16) * 256 : h < 20 ? v + t * 512 + (h - 18) * 256 : ix + t * 640 + (h - 20) * 128;
  device bf* out = h < 16 ? Q + (t * 16 + h) * 256 : h < 18 ? K + ((h - 16) * P.cap + pos) * 256 : h < 20 ? V + ((h - 18) * P.cap + pos) * 256 : h < 24 ? IQ + (t * 4 + h - 20) * 128 : IK + pos % 64 * 128;
  if ((h >= 18 && h < 20) || h == 24) { for (uint i = l; i < D; i += 32) out[i] = in[i]; return; }
  device const bf* w = h < 16 ? qw : h < 18 ? kw : iw; float e = 0; for (uint i = 0; i < n; i++) { float x = in[l * n + i]; e += x * x; } float r = rsqrt(simd_sum(e) / D + EPS);
  for (uint i = l; i < D; i += 32) a[i] = float(bf(float(in[i]) * r * (1 + float(w[i])))); threadgroup_barrier(mem_flags::mem_threadgroup);
  turn(a, l, pos); threadgroup_barrier(mem_flags::mem_threadgroup); for (uint i = l; i < D; i += 32) out[i] = bf(a[i]);
}
// one key for every 4 tokens
kernel void att_blocks(device const bf* IK [[buffer(0)]], device const bf* w [[buffer(1)]], device bf* BK [[buffer(2)]], constant Pass& P [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup float a[128]; uint b = P.b0 + g; if (b >= (P.L + P.T) / 4) return; device const bf* p = IK + b % 16 * 512; float e = 0;
  for (uint i = l; i < 128; i += 32) { a[i] = float(bf((float(p[i]) + float(p[i + 128]) + float(p[i + 256]) + float(p[i + 384])) * 0.25f)); e += a[i] * a[i]; }
  float r = rsqrt(simd_sum(e) / 128 + EPS); for (uint i = l; i < 128; i += 32) a[i] = float(bf(a[i] * r * (1 + float(w[i])))); threadgroup_barrier(mem_flags::mem_threadgroup);
  turn(a, l, b * 4); threadgroup_barrier(mem_flags::mem_threadgroup); for (uint i = l; i < 128; i += 32) BK[b * 128 + i] = bf(a[i]);
}
// the 512 blocks with the best scores; with 512 or fewer all are taken
kernel void att_pick(device const bf* IQ [[buffer(0)]], device const bf* BK [[buffer(1)]], device float* score [[buffer(2)]], device uint* list [[buffer(3)]], constant Pass& P [[buffer(4)]],
                     uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint c = (P.L + t + 1) / 4; if (c <= 512) return; const uint TH = 1024; score += t * (P.cap / 4); threadgroup atomic_uint cnt; threadgroup uint part[32]; device const bf4* q = (device const bf4*)(IQ + t * 512);
  for (uint b = i; b < c; b += TH) {
    device const bf4* k = (device const bf4*)(BK + b * 128); float4 s = 0;
    for (uint j = 0; j < 32; j++) { float4 x = float4(k[j]); s += float4(dot(x, float4(q[j])), dot(x, float4(q[j + 32])), dot(x, float4(q[j + 64])), dot(x, float4(q[j + 96]))); }
    s = max(s, 0.0f); score[b] = s.x + s.y + s.z + s.w;
  }
  threadgroup_barrier(mem_flags::mem_device); uint lo = 0, hi = 0x7f800000u;   // the largest threshold that still leaves 512
  while (hi - lo > 1) {
    uint mid = lo + (hi - lo) / 2, n = 0; if (i == 0) atomic_store_explicit(&cnt, 0, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = i; b < c; b += TH) n += as_type<uint>(score[b]) >= mid; n = simd_sum(n); if (l == 0) atomic_fetch_add_explicit(&cnt, n, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup);
    n = atomic_load_explicit(&cnt, memory_order_relaxed); if (n >= 512) lo = mid; else hi = mid; if (n == 512) break; threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint n = 0; for (uint b = i; b < c; b += TH) n += as_type<uint>(score[b]) >= lo; uint before = simd_prefix_exclusive_sum(n), all = simd_sum(n); if (l == 0) part[sg] = all; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < sg; k++) before += part[k]; for (uint b = i; b < c; b += TH) if (as_type<uint>(score[b]) >= lo) { if (before < 512) list[t * 512 + before] = b; before++; }
}
kernel void att(device const bf* Q [[buffer(0)]], device const bf* K [[buffer(1)]], device const bf* V [[buffer(2)]], device const uint* list [[buffer(3)]], device const bf* gate [[buffer(4)]], device bf* out [[buffer(5)]], constant Pass& P [[buffer(6)]],
                uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint h = g.x, t = g.y, c = (P.L + t + 1) / 4, n = min(c, 512u) * 4, tail = P.L + t + 1 - c * 4; bool pick = c > 512; list += t * 512; Q += (t * 16 + h) * 256 + l * 8;
  K += h / 8 * P.cap * 256 + l * 8; V += h / 8 * P.cap * 256 + l * 8; float4 a = float4(((device const bf4*)Q)[0]) / 16, b = float4(((device const bf4*)Q)[1]) / 16, x = 0, y = 0; float top = -INFINITY, sum = 0;
  for (uint i = sg; i < n + tail; i += sgs) {
    uint p = i >= n ? c * 4 + i - n : pick ? list[i / 4] * 4 + i % 4 : i; device const bf4* k = (device const bf4*)(K + p * 256); device const bf4* v = (device const bf4*)(V + p * 256);
    float s = simd_sum(dot(a, float4(k[0])) + dot(b, float4(k[1]))), m = max(top, s), f = exp(top - m), e = exp(s - m); top = m; sum = sum * f + e; x = x * f + float4(v[0]) * e; y = y * f + float4(v[1]) * e;
  }
  threadgroup float M[16], S[16]; threadgroup float4 X[16 * 32], Y[16 * 32]; if (l == 0) { M[sg] = top; S[sg] = sum; } X[l * 16 + sg] = x; Y[l * 16 + sg] = y; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return; float m = -INFINITY; for (uint i = 0; i < sgs; i++) m = max(m, M[i]); sum = 0; x = 0; y = 0; for (uint i = 0; i < sgs; i++) { float f = exp(M[i] - m); sum += S[i] * f; x += X[l * 16 + i] * f; y += Y[l * 16 + i] * f; }
  device const bf4* z = (device const bf4*)(gate + t * 8192 + h * 512 + 256 + l * 8); device bf4* o = (device bf4*)(out + t * 4096 + h * 256 + l * 8); o[0] = bf4(x / sum / (1.0f + exp(-float4(z[0])))); o[1] = bf4(y / sum / (1.0f + exp(-float4(z[1]))));
}

// ---- experts: slots of the pool, written by the SSD. Neighbouring tokens share a quarter to two fifths of their experts, so the list names each expert once, with a bit for every token that wants it
// and its share for each: the weights are read once. The list goes by the experts' numbers, so the sum of a token does not depend on who shares its pass. a = silu(gate . x) * (up . x) for four rows at a time
constant bool ONE [[function_constant(4)]];   // the shared expert: its own weights, no slots, every token
// four rows of an expert for the M tokens that want it; X and out: where each of them reads and writes. No branch inside: it would throw the sums out of the registers
template <uint M> void expert(device const uint* gw, device const bf* gs, device const bf* gb, device const uint* uw, device const bf* us, device const bf* ub, device const bf* x, thread const uint* who, device bf* out, uint l) {
#define EACH UN for (uint t = 0; t < M; t++)
#define ROWS4 UN for (uint r = 0; r < 4; r++)
  device const bf4* X[M]; EACH X[t] = (device const bf4*)(x + who[t] * 2048) + l * 4; float G[M][4], U[M][4]; EACH ROWS4 G[t][r] = U[t][r] = 0;
  for (uint i = 0; i < 8; i++) { uint k = i / 2, h = i % 2;   // not unrolled: eight times this no longer fits the cache for instructions, 10 times slower
    float4 u[M], v[M]; float sum[M]; EACH { float4 a = float4(X[t][k * 128 + h * 2]), b = float4(X[t][k * 128 + h * 2 + 1]); sum[t] = dot(a + b, float4(1)); u[t] = float4(a.xz, b.xz); v[t] = float4(a.yw, b.yw); }
    ROWS4 {
      uint p = gw[r * 256 + k * 64 + h]; float4 a = even(p), b = odd(p); float s = gs[r * 32 + k * 8], z = gb[r * 32 + k * 8]; EACH G[t][r] += s * (dot(a, u[t]) + dot(b, v[t])) + z * sum[t];
      p = uw[r * 256 + k * 64 + h]; a = even(p); b = odd(p); s = us[r * 32 + k * 8]; z = ub[r * 32 + k * 8]; EACH U[t][r] += s * (dot(a, u[t]) + dot(b, v[t])) + z * sum[t];
    }
  }
  EACH { float4 a = simd_sum(float4(G[t][0], G[t][1], G[t][2], G[t][3])), b = simd_sum(float4(U[t][0], U[t][1], U[t][2], U[t][3])); if (l == 0) ((device bf4*)(out + who[t] * 512))[0] = bf4(silu(a) * b); }
}
kernel void exp_in(device const uint* gw [[buffer(0)]], device const bf* gs [[buffer(1)]], device const bf* gb [[buffer(2)]], device const uint* uw [[buffer(3)]], device const bf* us [[buffer(4)]], device const bf* ub [[buffer(5)]],
                   device const bf* x [[buffer(6)]], volatile coherent(system) device const uint2* list [[buffer(7)]], device bf* out [[buffer(8)]], constant uint& t0 [[buffer(9)]],
                   uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint e = ONE ? 0 : g.y, slot = 0, m = (1 << TT) - 1, row = g.x * 16 + sg * 4; if (!ONE) { slot = list[e].x; m &= list[e].y >> t0; if (!m) return; }
  ulong wo = (ulong(slot) * 512 + row) * 256 + l * 2, so = (ulong(slot) * 512 + row) * 32 + l / 4; gw += wo; uw += wo; gs += so; gb += so; us += so; ub += so; x += t0 * 2048; out += (e * 8 + t0) * 512 + row;
  uint n = popcount(m), who[4]; UN for (uint t = 0; t < 4; t++) { who[t] = ctz(m); m &= m - 1; }
#define GO(M) expert<M>(gw, gs, gb, uw, us, ub, x, who, out, l)
  if (ONE) { if (TT == 1) GO(1); else if (TT == 2) GO(2); else if (TT == 3) GO(3); else GO(4); }
  else if (n == 1) GO(1); else if (TT > 1 && n == 2) GO(2); else if (TT > 2 && n == 3) GO(3); else if (TT > 3) GO(4);
}
// the way back: first what each expert says to each token that asked, then for each token the sum by shares, in the order of the list
template <uint M> void answer(device const uint* W, device const bf* S, device const bf* B, device const bf* a, thread const uint* who, device float* out, uint l) {
  device const bf4* V[M]; EACH V[t] = (device const bf4*)(a + who[t] * 512) + l * 4; float acc[M][4]; EACH ROWS4 acc[t][r] = 0;
  _Pragma("clang loop unroll(disable)") for (uint h = 0; h < 2; h++) {
    float4 u[M], v[M]; float sum[M]; EACH { float4 c = float4(V[t][h * 2]), d = float4(V[t][h * 2 + 1]); sum[t] = dot(c + d, float4(1)); u[t] = float4(c.xz, d.xz); v[t] = float4(c.yw, d.yw); }
    ROWS4 { uint q = W[r * 64 + h]; float4 c = even(q), d = odd(q); float y = S[r * 8], z = B[r * 8]; EACH acc[t][r] += y * (dot(c, u[t]) + dot(d, v[t])) + z * sum[t]; }
  }
  EACH { float4 y = simd_sum(float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3])); if (l == 0) ((device float4*)(out + who[t] * 2048))[0] = y; }
}
kernel void exp_out(device const uint* w [[buffer(0)]], device const bf* s [[buffer(1)]], device const bf* b [[buffer(2)]], device const bf* a [[buffer(3)]], volatile coherent(system) device const uint2* list [[buffer(4)]], device float* out [[buffer(5)]], constant uint& t0 [[buffer(6)]],
                    uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint e = g.y, m = list[e].y >> t0 & ((1 << TT) - 1); if (!m) return; ulong at = ulong(list[e].x) * 2048 + g.x * 16 + sg * 4; w += at * 64 + l * 2; s += at * 8 + l / 4; b += at * 8 + l / 4; a += (e * 8 + t0) * 512; out += (e * 8 + t0) * 2048 + g.x * 16 + sg * 4;
  uint n = popcount(m), who[4]; UN for (uint t = 0; t < 4; t++) { who[t] = ctz(m); m &= m - 1; }
  if (n == 1) answer<1>(w, s, b, a, who, out, l); else if (TT > 1 && n == 2) answer<2>(w, s, b, a, who, out, l); else if (TT > 2 && n == 3) answer<3>(w, s, b, a, who, out, l); else if (TT > 3) answer<4>(w, s, b, a, who, out, l);
}
kernel void exp_sum(device const float* said [[buffer(0)]], device const bf* one [[buffer(1)]], volatile coherent(system) device const uint2* list [[buffer(2)]], volatile coherent(system) device const float* share [[buffer(3)]], device const bf* gate [[buffer(4)]], device bf* out [[buffer(5)]], constant uint& most [[buffer(6)]],
                    uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
  uint at[8], n = 0; float k[8]; for (uint e = 0; e < most && n < 8; e++) if (list[e].y >> t & 1) { at[n] = e * 8 + t; k[n++] = share[e * 8 + t]; }
  float one_ = sig(gate[t]); for (uint j = i; j < 512; j += 256) { float4 y = 0; for (uint e = 0; e < n; e++) y += k[e] * ((device const float4*)(said + at[e] * 2048))[j]; ((device bf4*)(out + t * 2048))[j] = bf4(y + one_ * float4(((device const bf4*)(one + t * 2048))[j])); }
}

// ---- the n-gram table: gate per stream, then a sparse convolution over the last tokens
kernel void ple_gate(device const bf* h [[buffer(0)]], device const bf* key [[buffer(1)]], device const bf* val [[buffer(2)]], device const bf* kw [[buffer(3)]], device const bf* qw [[buffer(4)]], device const bf* cw [[buffer(5)]],
                     device bf* gv [[buffer(6)]], device bf* hist [[buffer(7)]], constant Pass& P [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]]) {
  threadgroup float4 part[8]; uint s = g.x * 2048 + l * 8, at = g.y * 8192 + s; float4 k[2], q[2], v[2]; float a = 0, b = 0, c = 0, d = 0;
  for (uint i = 0; i < 2; i++) { k[i] = float4(((device const bf4*)(key + at))[i]); q[i] = float4(((device const bf4*)(h + at))[i]); v[i] = float4(((device const bf4*)(val + g.y * 2048 + l * 8))[i]);
    a += dot(k[i], k[i]); b += dot(q[i], q[i]); d += dot(v[i], v[i]); k[i] *= 1 + float4(((device const bf4*)(kw + s))[i]); q[i] *= 1 + float4(((device const bf4*)(qw + s))[i]); c += dot(k[i], q[i]); }
  float4 e = simd_sum(float4(a, b, c, d)); if (sl == 0) part[sg] = e; threadgroup_barrier(mem_flags::mem_threadgroup); e = 0; for (uint i = 0; i < 8; i++) e += part[i];
  float z = e.z * rsqrt(e.x / 2048 + EPS) * rsqrt(e.y / 2048 + EPS) / sqrt(2048.0f), m = sig(sign(z) * sqrt(max(abs(z), 1e-6f))), r = rsqrt(e.w * m * m / 2048 + EPS) * m;
  for (uint i = 0; i < 2; i++) { ((device bf4*)(gv + at))[i] = bf4(v[i] * m); ((device bf4*)(hist + P.pring * 8192 + at))[i] = bf4(v[i] * r * (1 + float4(((device const bf4*)(cw + s))[i]))); }
}
kernel void ple_add(device bf* h [[buffer(0)]], device const bf* gv [[buffer(1)]], device const bf* hist [[buffer(2)]], device const bf* w [[buffer(3)]], constant Pass& P [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
  float a = 0; for (uint m = 0; m < 4; m++) a += float(hist[(P.pring - 9 + p.y + 3 * m) * 8192 + p.x]) * float(w[p.x * 4 + m]); uint i = p.y * 8192 + p.x; h[i] = bf(float(h[i]) + float(bf(float(gv[i]) + silu(a))));
}

// ---- the look-ahead head: the streams after the last layer under one common norm, the embedding of the token that follows under its own
kernel void head_in(device const bf* h [[buffer(0)]], device const bf* hw [[buffer(1)]], device const bf* e [[buffer(2)]], device const bf* ew [[buffer(3)]], device bf* hn [[buffer(4)]], device bf* en [[buffer(5)]],
                    uint t [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[8]; h += t * 8192; hn += t * 8192; e += t * 2048; en += t * 2048; float2 s = 0;
  for (uint i = l; i < 2048; i += 256) { float4 a = float4(((device const bf4*)h)[i]); s.x += dot(a, a); } for (uint i = l; i < 512; i += 256) { float4 a = float4(((device const bf4*)e)[i]); s.y += dot(a, a); }
  s = simd_sum(s); if (sl == 0) part[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup); s = 0; for (uint i = 0; i < 8; i++) s += part[i]; s = rsqrt(s / float2(8192, 2048) + EPS);
  for (uint i = l; i < 2048; i += 256) ((device bf4*)hn)[i] = bf4(float4(((device const bf4*)h)[i]) * s.x * (1 + float4(((device const bf4*)hw)[i]))); for (uint i = l; i < 512; i += 256) ((device bf4*)en)[i] = bf4(float4(((device const bf4*)e)[i]) * s.y * (1 + float4(((device const bf4*)ew)[i])));
}
kernel void head_sum(device const bf* four [[buffer(0)]], device const bf* e [[buffer(1)]], device bf* out [[buffer(2)]], uint2 p [[thread_position_in_grid]]) { uint i = p.y * 8192 + p.x; out[i] = bf(float(four[i]) + float(e[p.y * 2048 + p.x % 2048])); }
// the eight best of those experts that the head has kept, and their shares
kernel void head_pick(device const bf* z [[buffer(0)]], device const uint* map [[buffer(1)]], device uint2* list [[buffer(2)]], device float* share [[buffer(3)]]) {
  float v[8]; uint at[8]; for (uint j = 0; j < 8; j++) { v[j] = -INFINITY; at[j] = 0; }
  for (uint i = 0; i < 256; i++) { if (map[i] == 0xffffffffu) continue; float x = z[i]; if (x <= v[7]) continue; uint j = 7; while (j > 0 && v[j - 1] < x) { v[j] = v[j - 1]; at[j] = at[j - 1]; j--; } v[j] = x; at[j] = map[i]; }
  float sum = 0; for (uint j = 0; j < 8; j++) sum += exp(v[j] - v[0]); for (uint j = 0; j < 8; j++) { list[j] = uint2(at[j], 1); share[j * 8] = exp(v[j] - v[0]) / sum; }
}
