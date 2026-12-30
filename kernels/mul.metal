#include <metal_stdlib>
using namespace metal; typedef bfloat bf; typedef bfloat4 bf4;
constant uint TT [[function_constant(0)]];
inline float4 lo4(uint w) { return float4((uint4(w) >> uint4(0, 4, 8, 12)) & 15u); }
inline float4 hi4(uint w) { return float4((uint4(w) >> uint4(16, 20, 24, 28)) & 15u); }
#if KIND == 0
inline float4 A4(uint w) { return lo4(w); } inline float4 B4(uint w) { return hi4(w); }
#elif KIND == 1   // spread the nibbles to bytes, then let the hardware unpack
inline float4 A4(uint w) { return unpack_unorm4x8_to_float((w & 0xfu) | ((w & 0xf0u) << 4) | ((w & 0xf00u) << 8) | ((w & 0xf000u) << 12)) * 255.0f; } inline float4 B4(uint w) { return A4(w >> 16); }
#elif KIND == 2   // even and odd nibbles: two masks for eight weights (x is reordered to match)
inline float4 A4(uint w) { return float4(as_type<uchar4>(w & 0x0f0f0f0fu)); } inline float4 B4(uint w) { return float4(as_type<uchar4>((w >> 4) & 0x0f0f0f0fu)); }
#endif
// WORDS uints (8 weights each) a lane and step, ROWS rows a simdgroup
kernel void mul(device const uint* w [[buffer(0)]], device const bf* sc [[buffer(1)]], device const bf* bi [[buffer(2)]], device const bf* x [[buffer(3)]], device bf* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint row = (g * 2 + sg) * ROWS, words = K / 8; float acc[ROWS][4]; for (uint r = 0; r < ROWS; r++) for (uint t = 0; t < TT; t++) acc[r][t] = 0; float bias[ROWS][4]; (void)bias;
  device const uint* W = w + row * words + l * WORDS; device const bf* S = sc + row * (K / 64) + l * WORDS / 8; device const bf* B = bi + row * (K / 64) + l * WORDS / 8; device const bf4* X = (device const bf4*)x + l * WORDS * 2;
  for (uint k = 0; k < words; k += 32 * WORDS) {
    float4 v[4][WORDS * 2]; float sum[4];
    for (uint t = 0; t < TT; t++) { device const bf4* p = X + t * (K / 4); float4 e = 0; for (uint j = 0; j < WORDS; j++) { float4 a = float4(p[2 * j]), b = float4(p[2 * j + 1]); e += a + b;
#if KIND == 2
      v[t][2 * j] = float4(a.xz, b.xz); v[t][2 * j + 1] = float4(a.yw, b.yw);
#else
      v[t][2 * j] = a; v[t][2 * j + 1] = b;
#endif
    } sum[t] = dot(e, float4(1)); }
    for (uint r = 0; r < ROWS; r++) {
      device const uint* q = W + r * words; float s = S[r * (K / 64)], z = B[r * (K / 64)]; float4 a[WORDS * 2]; for (uint j = 0; j < WORDS; j++) { a[2 * j] = A4(q[j]); a[2 * j + 1] = B4(q[j]); }
      for (uint t = 0; t < TT; t++) { float d = 0; for (uint j = 0; j < 2 * WORDS; j++) d += dot(a[j], v[t][j]); acc[r][t] += s * d + z * sum[t]; }
    }
    W += 32 * WORDS; S += 4 * WORDS; B += 4 * WORDS; X += 64 * WORDS;
  }
  for (uint r = 0; r < ROWS; r++) for (uint t = 0; t < TT; t++) { float a = simd_sum(acc[r][t]); if (l == 0) y[t * N + row + r] = bf(a); }
}
