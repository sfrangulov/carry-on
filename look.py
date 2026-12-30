"""Sparse attention for reading: every token looks at its own 512 blocks of 4 earlier tokens. Eight heads share keys and values, so one threadgroup serves all eight and reads them once, where they lie."""
import mlx.core as mx

SOURCE = """
  // 32 keys at a time in each of N simdgroups: first a lane takes a key and scores it for 8 heads, then a lane takes 8 of the 256 numbers and adds up the values
  uint t = threadgroup_position_in_grid.y / 2, kv = threadgroup_position_in_grid.y % 2, sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup, me = thread_position_in_threadgroup.x;
  threadgroup half4 q[64 * 8]; threadgroup float w[N * 32 * 8]; int end = ends[t]; device const int* list = blocks + t * TOP;
  auto Q = (device const half4*)(queries + kv * 8 * queries_strides[1] + t * queries_strides[2]); for (uint i = me; i < 512; i += N * 32) q[i] = ((device const half4*)((device const half*)Q + (i % 8) * queries_strides[1]))[i / 8];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const half* K = keys + kv * keys_strides[1]; device const half* V = values + kv * values_strides[1]; long ks = keys_strides[2], vs = values_strides[2]; threadgroup float* W = w + sg * 256;
  float top[8], sum[8]; float4 x[8], y[8]; for (int h = 0; h < 8; h++) { top[h] = -INFINITY; sum[h] = 0; x[h] = 0; y[h] = 0; }
  for (uint b = sg; b <= TOP / 8; b += N) {   // the last batch holds the tokens after the last whole block
    uint slot = b * 8 + l / 4; int at = slot < TOP ? list[slot] : slot == TOP ? end / 4 : -1, p = at * 4 + int(l % 4); bool ok = at >= 0 && p < end; float s[8]; for (int h = 0; h < 8; h++) s[h] = 0;
    if (ok) { auto k = (device const half4*)(K + p * ks); for (uint d = 0; d < 64; d++) { float4 z = float4(k[d]); for (int h = 0; h < 8; h++) s[h] += dot(z, float4(q[d * 8 + h])); } }
    for (int h = 0; h < 8; h++) {
      float a = ok ? s[h] * scale[0] : -INFINITY, m = max(top[h], simd_max(a)); if (m == -INFINITY) { W[l * 8 + h] = 0; continue; }
      float f = exp(top[h] - m), e = ok ? exp(a - m) : 0; top[h] = m; sum[h] = sum[h] * f + simd_sum(e); x[h] *= f; y[h] *= f; W[l * 8 + h] = e;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 32; j++) {
      uint o = b * 8 + j / 4; int c = o < TOP ? list[o] : o == TOP ? end / 4 : -1, r = c * 4 + int(j % 4); if (c < 0 || r >= end) continue;
      auto v = (device const half4*)(V + r * vs) + l * 2; float4 v0 = float4(v[0]), v1 = float4(v[1]); for (int h = 0; h < 8; h++) { float e = W[j * 8 + h]; x[h] += e * v0; y[h] += e * v1; }
    }
  }
  threadgroup float M[N * 8], S[N * 8]; threadgroup float4 X[N * 32]; if (l == 0) for (int h = 0; h < 8; h++) { M[sg * 8 + h] = top[h]; S[sg * 8 + h] = sum[h]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int h = 0; h < 8; h++) {
    float m = -INFINITY, all = 0; for (uint i = 0; i < N; i++) m = max(m, M[i * 8 + h]); for (uint i = 0; i < N; i++) all += S[i * 8 + h] * exp(M[i * 8 + h] - m);
    device half4* o = (device half4*)(out + ((kv * 8 + h) * LEN + t) * 256) + l * 2; float f = exp(top[h] - m) / all;
    for (int part = 0; part < 2; part++) {
      X[sg * 32 + l] = (part ? y[h] : x[h]) * f; threadgroup_barrier(mem_flags::mem_threadgroup); if (sg == 0) { float4 z = 0; for (uint i = 0; i < N; i++) z += X[i * 32 + l]; o[part] = half4(z); } threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
"""
KERNEL = mx.fast.metal_kernel(name="look", input_names=["queries", "keys", "values", "blocks", "ends", "scale"], output_names=["out"], source=SOURCE, ensure_row_contiguous=False)
def look(q, k, v, blocks, ends, scale, groups=4):
    """q: 1, 16, T, 256; k, v: 1, 2, any, 256; blocks: 1, T, 512, -1 for none; ends: 1, T, how many tokens each one sees."""
    T = q.shape[2]; b = mx.contiguous(blocks.astype(mx.int32)); e = mx.contiguous(ends.astype(mx.int32))
    return KERNEL(inputs=[q, k, v, b, e, mx.array([scale])], template=[("LEN", T), ("TOP", b.shape[-1]), ("N", groups)], grid=(groups * 32, 2 * T, 1), threadgroup=(groups * 32, 1, 1), output_shapes=[q.shape], output_dtypes=[mx.float16])[0]

BEST = """
  // the largest threshold that still leaves TOP blocks, found by halving the bits of the numbers, then their list; 1,024 lanes for a token
  uint t = threadgroup_position_in_grid.y, i = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup, n = uint(ends[t]) / 4; auto o = out + t * TOP;
  if (n <= TOP) { for (uint b = i; b < TOP; b += 1024) o[b] = b < n ? int(b) : -1; return; }
  auto s = (device const uint*)(scores + t * scores_shape[1]); threadgroup uint part[64]; uint lo = 0, hi = 0x7f800000u;   // scores are never below 0, so their bits are in the order of their values
  while (hi - lo > 1) {
    uint mid = lo + (hi - lo) / 2, c = 0; for (uint b = i; b < n; b += 1024) c += s[b] >= mid; c = simd_sum(c); if (l == 0) part[sg] = c; threadgroup_barrier(mem_flags::mem_threadgroup);
    c = simd_sum(l < simdgroups_per_threadgroup ? part[l] : 0); if (c >= TOP) lo = mid; else hi = mid; if (c == TOP) break; threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup); uint c = 0; for (uint b = i; b < n; b += 1024) c += s[b] > lo; uint before = simd_prefix_exclusive_sum(c), all = simd_sum(c); if (l == 0) part[sg] = all; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < sg; k++) before += part[k]; uint above = 0; for (uint k = 0; k < simdgroups_per_threadgroup; k++) above += part[k]; for (uint b = i; b < n; b += 1024) if (s[b] > lo) o[before++] = int(b);
  c = 0; for (uint b = i; b < n; b += 1024) c += s[b] == lo; before = simd_prefix_exclusive_sum(c); all = simd_sum(c); threadgroup_barrier(mem_flags::mem_threadgroup); if (l == 0) part[sg] = all; threadgroup_barrier(mem_flags::mem_threadgroup);   // equals of the last one, as many as are missing
  before += above; for (uint k = 0; k < sg; k++) before += part[k]; for (uint b = i; b < n; b += 1024) if (s[b] == lo) { if (before < TOP) o[before] = int(b); before++; }
"""
PICK = mx.fast.metal_kernel(name="best", input_names=["scores", "ends"], output_names=["out"], source=BEST)
def best(scores, ends, top=512):
    """The blocks with the best scores for every token; scores: T, blocks, float32, none below 0; ends: T, how many tokens each one sees."""
    T = scores.shape[0]; return PICK(inputs=[scores, ends.astype(mx.int32)], template=[("TOP", top)], grid=(1024, T, 1), threadgroup=(1024, 1, 1), output_shapes=[(T, top)], output_dtypes=[mx.int32])[0]
