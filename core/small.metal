// Experts of any kind from a pool that is one block of bytes: the list names the place of an expert in pages of 4,096, its matrices lie one after another.
// 4 bits: codes, scales and biases as in MLX. 1 to 3: the kinds of small.py, 16 columns to a word, so a lane takes one word; 2 and 3 bits with a scale for every 16 columns, kind 1 is 2 bits with a step for every 64.
constant uint BITS [[function_constant(6)]];   // of this kernel's matrices
constant uint BLOCKS = 4096;   // of 256 weights, in every matrix: 512 x 2,048 or 2,048 x 512
#pragma METAL fp math_mode(safe)   // sums in the order written here: otherwise the compiler orders them by the number of tokens, and the answer depends a little on how many were proposed (tests/block_test.py)
struct Small { device const uint* w; device const uint* t; device const uchar* s; device const bf* d; };
inline uint small_pages() { return BITS == 4 ? 144 : BITS == 3 ? 110 : BITS == 2 ? 84 : 72; }
inline Small small(device const uchar* p) { Small m; m.w = (device const uint*)p; p += BLOCKS * 64; m.t = (device const uint*)p; if (BITS == 3) p += BLOCKS * 32; m.s = p; p += BLOCKS * (BITS == 3 ? 12 : BITS == 2 ? 16 : 0); m.d = (device const bf*)p; return m; }
inline float4 few(uint w) { return float4(as_type<uchar4>(w)); }
// group g of 16 weights against the 16 numbers x of M tokens
template <uint M> inline void group(thread const Small& m, uint g, thread const float4 (&x)[M][4], thread const float (&sum)[M], thread float* acc) {
  uint q = m.w[g], b = g / 16, j = g % 16; float s, z; float4 c[4];
  if (BITS == 1) { s = float(m.d[g / 4]); z = -s; UN for (uint k = 0; k < 4; k++) c[k] = few((q >> (2 * k)) & 0x03030303u); }
  else if (BITS == 2) { uint a = m.s[g]; s = float(m.d[2 * b]) * float(a & 15); z = -float(m.d[2 * b + 1]) * float(a >> 4); UN for (uint k = 0; k < 4; k++) c[k] = few((q >> (2 * k)) & 0x03030303u); }
  else { uint a = (m.s[b * 12 + j % 8] >> (j / 8 * 4) & 15) | (m.s[b * 12 + 8 + j % 4] >> (j / 4 * 2) & 3) << 4, t = m.t[g / 2] >> (g % 2 * 4); s = float(m.d[b]) * (float(a) - 32); z = -4 * s; UN for (uint k = 0; k < 4; k++) c[k] = few(((q >> (2 * k)) & 0x03030303u) | ((t >> k) & 0x01010101u) << 2); }
  UN for (uint t = 0; t < M; t++) acc[t * 4] += s * (dot(c[0], x[t][0]) + dot(c[1], x[t][1]) + dot(c[2], x[t][2]) + dot(c[3], x[t][3])) + z * sum[t];
}
template <uint M> void small_in_(Small a, Small b, device const bf* x, thread const uint* who, device bf* out, uint row, uint l) {
  float G[M][4], U[M][4]; EACH ROWS4 G[t][r] = U[t][r] = 0;
  _Pragma("clang loop unroll(disable)") for (uint k = 0; k < 4; k++) {
    float4 X[M][4]; float sum[M]; EACH { device const bf4* v = (device const bf4*)(x + who[t] * 2048 + k * 512) + l * 4; UN for (uint i = 0; i < 4; i++) X[t][i] = float4(v[i]); sum[t] = dot(X[t][0] + X[t][1] + X[t][2] + X[t][3], float4(1)); }
    ROWS4 { uint g = (row + r) * 128 + k * 32 + l; group<M>(a, g, X, sum, &G[0][r]); group<M>(b, g, X, sum, &U[0][r]); }
  }
  EACH { float4 p = simd_sum(float4(G[t][0], G[t][1], G[t][2], G[t][3])), q = simd_sum(float4(U[t][0], U[t][1], U[t][2], U[t][3])); if (l == 0) ((device bf4*)(out + who[t] * 512))[0] = bf4(silu(p) * q); }
}
template <uint M> void small_out_(Small m, device const bf* a, thread const uint* who, device float* out, uint row, uint l) {
  float acc[M][4]; EACH ROWS4 acc[t][r] = 0; float4 X[M][4]; float sum[M];
  EACH { device const bf4* v = (device const bf4*)(a + who[t] * 512) + l * 4; UN for (uint i = 0; i < 4; i++) X[t][i] = float4(v[i]); sum[t] = dot(X[t][0] + X[t][1] + X[t][2] + X[t][3], float4(1)); }
  ROWS4 group<M>(m, (row + r) * 32 + l, X, sum, &acc[0][r]);
  EACH { float4 y = simd_sum(float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3])); if (l == 0) ((device float4*)(out + who[t] * 2048))[0] = y; }
}
#define BY_COUNT(F, ...) { if (n == 1) F<1>(__VA_ARGS__); else if (TT > 1 && n == 2) F<2>(__VA_ARGS__); else if (TT > 2 && n == 3) F<3>(__VA_ARGS__); else if (TT > 3) F<4>(__VA_ARGS__); }
// the same places in x, a and said as in exp_in and exp_out
kernel void small_in(device const uchar* pool [[buffer(0)]], device const bf* x [[buffer(6)]], volatile coherent(system) device const uint2* list [[buffer(7)]], device bf* out [[buffer(8)]], constant uint& t0 [[buffer(9)]],
                     uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint e = g.y, m = list[e].y >> t0 & ((1 << TT) - 1); if (!m) return; device const uchar* p = pool + ulong(list[e].x) * 4096; uint n = popcount(m), who[4]; UN for (uint t = 0; t < 4; t++) { who[t] = ctz(m); m &= m - 1; }
  uint row = g.x * 16 + sg * 4; x += t0 * 2048; out += (e * 8 + t0) * 512 + row; device const uchar* u = p + small_pages() * 4096;
  if (BITS == 4) { uint w = row * 256 + l * 2, s = row * 32 + l / 4; BY_COUNT(expert, (device const uint*)p + w, (device const bf*)(p + 524288) + s, (device const bf*)(p + 557056) + s, (device const uint*)u + w, (device const bf*)(u + 524288) + s, (device const bf*)(u + 557056) + s, x, who, out, l) }
  else { Small a = small(p), b = small(u); BY_COUNT(small_in_, a, b, x, who, out, row, l) }
}
kernel void small_out(device const uchar* pool [[buffer(0)]], device const bf* a [[buffer(3)]], volatile coherent(system) device const uint2* list [[buffer(4)]], device float* out [[buffer(5)]], constant uint& t0 [[buffer(6)]], constant uint& skip [[buffer(7)]],   // skip: where down begins in an expert, in pages
                      uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint e = g.y, m = list[e].y >> t0 & ((1 << TT) - 1); if (!m) return; uint n = popcount(m), who[4]; UN for (uint t = 0; t < 4; t++) { who[t] = ctz(m); m &= m - 1; }
  uint row = g.x * 16 + sg * 4; a += (e * 8 + t0) * 512; out += (e * 8 + t0) * 2048 + row; device const uchar* p = pool + (ulong(list[e].x) + skip) * 4096;
  if (BITS == 4) { uint s = row * 8 + l / 4; BY_COUNT(answer, (device const uint*)p + row * 64 + l * 2, (device const bf*)(p + 524288) + s, (device const bf*)(p + 557056) + s, a, who, out, l) }
  else { Small w = small(p); BY_COUNT(small_out_, w, a, who, out, row, l) }
}
