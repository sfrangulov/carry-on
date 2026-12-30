// turned: a lane keeps a row and all 32 lanes read the same x, against the kernel of the core, where a lane keeps a piece of four rows (V 0)
#include <metal_stdlib>
using namespace metal; typedef half bf; typedef half4 bf4;
constant uint TT [[function_constant(0)]];
#if V >= 10
#if V == 11
#define XC constant
#else
#define XC device
#endif
#if V == 15
#define R 2
#elif V == 16
#define R 8
#else
#define R 4
#endif
#define UN _Pragma("clang loop unroll(full)")
kernel void mul(device const uint* w [[buffer(0)]], device const bf* sc [[buffer(1)]], device const bf* bi [[buffer(2)]], XC const bf* x [[buffer(3)]], device bf* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                     uint g [[threadgroup_position_in_grid]], uint n [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint row = (g * n + sg) * R, words = K / 8, G = K / 64; float acc[4][R]; UN for (uint t = 0; t < 4; t++) UN for (uint r = 0; r < R; r++) acc[t][r] = 0;
  device const uint* W = w + row * words + l; device const bf* S = sc + row * G + l / 8; device const bf* B = bi + row * G + l / 8; XC const bf4* X = (XC const bf4*)x + l * 2;
  for (uint k = 0; k < K; k += 256) {
#if V == 14   // two tokens at a time: the weights are unpacked twice, fewer numbers are held
    UN for (uint h = 0; h < 4; h += 2) if (h < TT) {
      float4 u[2], v[2]; float sum[2]; UN for (uint t = 0; t < 2; t++) if (h + t < TT) { float4 a = float4(X[(h + t) * (K / 4)]), b = float4(X[(h + t) * (K / 4) + 1]); sum[t] = dot(a + b, float4(1)); u[t] = float4(a.xz, b.xz); v[t] = float4(a.yw, b.yw); }
      UN for (uint r = 0; r < R; r++) { uint q = W[r * words]; float4 a = float4(as_type<uchar4>(q & 0x0f0f0f0fu)), b = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu)); float s = S[r * G], z = B[r * G]; UN for (uint t = 0; t < 2; t++) if (h + t < TT) acc[h + t][r] += s * (dot(a, u[t]) + dot(b, v[t])) + z * sum[t]; }
    }
#else
    float4 u[4], v[4]; float sum[4];
    UN for (uint t = 0; t < 4; t++) if (t < TT) {
#if V == 12   // only to see what reading x costs: every token reads the same one
      float4 a = float4(X[0]) * (t + 1), b = float4(X[1]) * (t + 1);
#else
      float4 a = float4(X[t * (K / 4)]), b = float4(X[t * (K / 4) + 1]);
#endif
      sum[t] = dot(a + b, float4(1)); u[t] = float4(a.xz, b.xz); v[t] = float4(a.yw, b.yw); }
    UN for (uint r = 0; r < R; r++) { uint q = W[r * words];
#if V == 13   // no conversion: the four bits go straight into the fraction of a number between 1 and 2
      float4 a = as_type<float4>((uint4(q) << uint4(19, 11, 3, 0) >> uint4(0, 0, 0, 5) & 0x780000u) | 0x3f800000u), b = as_type<float4>((uint4(q >> 4) << uint4(19, 11, 3, 0) >> uint4(0, 0, 0, 5) & 0x780000u) | 0x3f800000u); float s = S[r * G] * 16.0f, z = B[r * G] - s;
#else
      float4 a = float4(as_type<uchar4>(q & 0x0f0f0f0fu)), b = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu)); float s = S[r * G], z = B[r * G];
#endif
      UN for (uint t = 0; t < 4; t++) if (t < TT) acc[t][r] += s * (dot(a, u[t]) + dot(b, v[t])) + z * sum[t]; }
#endif
    W += 32; S += 4; B += 4; X += 64;
  }
  UN for (uint t = 0; t < 4; t++) if (t < TT) UN for (uint r = 0; r < R; r++) { float a = simd_sum(acc[t][r]); if (l == 0) y[t * N + row + r] = bf(a); }
}
#elif V == 0
kernel void mul(device const uint* w [[buffer(0)]], device const bf* sc [[buffer(1)]], device const bf* bi [[buffer(2)]], device const bf* x [[buffer(3)]], device bf* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                     uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  uint row = g * 8 + sg * 4, words = K / 8, G = K / 64; float4 acc[4]; for (uint t = 0; t < TT; t++) acc[t] = 0;
  device const uint* W = w + row * words + l; device const bf* S = sc + row * G + l / 8; device const bf* B = bi + row * G + l / 8; device const bf4* X = (device const bf4*)x + l * 2;
  for (uint k = 0; k < K; k += 256) {
    float4 u[4], v[4], sum; for (uint t = 0; t < TT; t++) { float4 a = float4(X[t * (K / 4)]), b = float4(X[t * (K / 4) + 1]); sum[t] = dot(a + b, float4(1)); u[t] = float4(a.xz, b.xz); v[t] = float4(a.yw, b.yw); }
    for (uint r = 0; r < 4; r++) { uint q = W[r * words]; float4 a = float4(as_type<uchar4>(q & 0x0f0f0f0fu)), b = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
      float s = S[r * G], z = B[r * G]; for (uint t = 0; t < TT; t++) acc[t][r] += s * (dot(a, u[t]) + dot(b, v[t])) + z * sum[t]; }
    W += 32; S += 4; B += 4; X += 64;
  }
  for (uint t = 0; t < TT; t++) { float4 a = simd_sum(acc[t]); if (l == 0) ((device bf4*)(y + t * N + row))[0] = bf4(a); }
}
#else
#if V == 1
#define XS device
#else
#define XS constant
#endif
kernel void mul(device const uint* w [[buffer(0)]], device const bf* sc [[buffer(1)]], device const bf* bi [[buffer(2)]], XS const bf* x [[buffer(3)]], device bf* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                     uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
  threadgroup float4 sum[128]; uint G = K / 64, row = g * n + i;
  for (uint j = i; j < G; j += n) { float4 e = 0; for (uint t = 0; t < TT; t++) { float4 a = 0; XS const bf4* p = (XS const bf4*)(x + t * K + j * 64); for (uint c = 0; c < 16; c++) a += float4(p[c]); e[t] = dot(a, float4(1)); } sum[j] = e; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uint4* W = (device const uint4*)(w + row * (K / 8)); device const bf* S = sc + row * G; device const bf* B = bi + row * G; float4 acc = 0;
  for (uint j = 0; j < G; j++) {
    float4 d = 0;
    for (uint h = 0; h < 2; h++) { uint4 q = W[j * 2 + h], lo = q & 0x0f0f0f0fu, hi = (q >> 4) & 0x0f0f0f0fu;
      for (uint c = 0; c < 4; c++) { float4 a = float4(as_type<uchar4>(lo[c])), b = float4(as_type<uchar4>(hi[c]));
        for (uint t = 0; t < TT; t++) { XS const bf4* p = (XS const bf4*)(x + t * K + j * 64 + h * 32 + c * 8); float4 u = float4(p[0]), v = float4(p[1]); d[t] += dot(a, float4(u.xz, v.xz)) + dot(b, float4(u.yw, v.yw)); } } }
    acc += float(S[j]) * d + float(B[j]) * sum[j];
  }
  for (uint t = 0; t < TT; t++) y[t * N + row] = bf(acc[t]);
}
#endif
