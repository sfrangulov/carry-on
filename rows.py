"""Two kernels for reading, with the same bits as MLX's own operations in less time.
The experts: the rows are fetched where they lie, not copied into the order of the experts first, 32 of them meet the weights at a time, not 16, and an expert's gate, up and activation go in one pass. The mixing of the four streams: one pass, nothing in between."""
import mlx.core as mx
HEAD = """
#include <metal_simdgroup_matrix>
#define ALL _Pragma("clang loop unroll(full)") for   // or the blocks leave the registers
#define CALM simdgroup_barrier(mem_flags::mem_none);   // and this keeps the compiler from fetching everything at once
typedef simdgroup_matrix<float, 8, 8> M8;
inline thread float2& of(thread M8& m) { return reinterpret_cast<thread float2&>(m.thread_elements()); }
inline half2 silu(half2 x) { float2 y = 1 / (1 + precise::exp(float2(abs(x)))); return x * half2(select(1 - y, y, x < 0)); }   // MLX's formula
struct Part { device const uint* w; device const half* s; device const half* b; };
// One simdgroup: m rows, R blocks of 8, against 32 rows of weights. MATS 2: 16 of them are gate's, 16 up's. list: where a row lies in x, none: one after another; to: where its result goes. The blocks of 8 go in MLX's order, so a row's bits do not depend on its neighbours
template <int R, int K, int N, int MATS, bool LIST, bool TO> void tile(device const half* x, Part p0, Part p1, device const uint* list, device half* out, int e, int r0, int m, uint strip, uint l, threadgroup half* B) {
  constexpr int COLS = 32 / MATS, GROUPS = K / 64; ushort q = l / 4, sm = (q & 4) + ((l / 2) % 4), sn = (q & 2) * 2 + (l % 2) * 2;   // the two numbers of a block that a lane holds
  device const half* rows[R]; ALL (int i = 0; i < R; i++) { int r = r0 + min(i * 8 + int(sm), m - 1); rows[i] = x + long(LIST ? list[r] / 8 : r) * K + sn; }
  M8 acc[R][4]; ALL (int i = 0; i < R; i++) ALL (int c = 0; c < 4; c++) of(acc[i][c]) = 0;
  Part p = l / COLS ? p1 : p0; long row = long(e) * N + strip * COLS + l % COLS; device const uint* w = p.w + row * (K / 8); device const half* s = p.s + row * GROUPS; device const half* b = p.b + row * GROUPS;
  for (int k = 0; k < K; k += 32) {
    float fs = s[k / 64], fb = b[k / 64]; threadgroup half4* o = (threadgroup half4*)(B + l * 32); simdgroup_barrier(mem_flags::mem_threadgroup);   // a lane unpacks a row of weights
    ALL (int j = 0; j < 4; j++) { uint v = w[k / 8 + j]; o[2 * j] = half4(fs * float4((uint4(v) >> uint4(0, 4, 8, 12)) & 15u) + fb); o[2 * j + 1] = half4(fs * float4((uint4(v) >> uint4(16, 20, 24, 28)) & 15u) + fb); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ALL (int kk = 0; kk < 4; kk++) {
      M8 X[R], W[4]; CALM
      ALL (int i = 0; i < R; i++) of(X[i]) = float2(*(device const half2*)(rows[i] + k + kk * 8));
      CALM ALL (int c = 0; c < 4; c++) { threadgroup const half* z = B + (c * 8 + sn) * 32 + kk * 8 + sm; of(W[c]) = float2(z[0], z[32]); }
      CALM ALL (int i = 0; i < R; i++) ALL (int c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[i][c], X[i], W[c], acc[i][c]);
    }
  }
  ALL (int i = 0; i < R; i++) { int r = i * 8 + sm; if (r >= m) continue; device half* y = out + long(TO ? list[r0 + r] : r0 + r) * N + strip * COLS + sn;
    if (MATS == 2) ALL (int c = 0; c < 2; c++) *(device half2*)(y + c * 8) = silu(half2(of(acc[i][c]))) * half2(of(acc[i][c + 2]));
    else ALL (int c = 0; c < 4; c++) *(device half2*)(y + c * 8) = half2(of(acc[i][c])); }
}
#define GO(R) case R: tile<R, K, N, MATS, LIST, TO>(x, p0, p1, list, out, e, r0, m, strip, lane, B); break;
#define ROWS switch ((m + 7) / 8) { GO(1) GO(2) GO(3) GO(4) }
"""
EXPERTS = mx.fast.metal_kernel(name="experts", header=HEAD, input_names=["x", "w0", "s0", "b0", "w1", "s1", "b1", "list", "first", "tiles"], output_names=["out"], source="""
  // tiles[e]: how many tiles the experts before e have; first[e]: how many rows
  uint strip = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup; int t = threadgroup_position_in_grid.y, e = 0; if (t >= tiles[256]) return; for (int d = 128; d; d /= 2) if (tiles[e + d] <= t) e += d;
  int r0 = first[e] + (t - tiles[e]) * 32, m = min(32, first[e + 1] - r0); threadgroup half B[1024]; Part p0 = {w0, s0, b0}, p1 = {w1, s1, b1}; ROWS""")
parts = lambda p: (p.weight, p.scales, p.biases)
def experts(x, idx, g):
    """x: 1, T, 2048; idx: 1, T, 8, the experts each token goes to; g: a layer's 256 experts in a row. Returns 1, T, 8, 2048."""
    T = x.shape[1]; i = idx.reshape(-1).astype(mx.uint32); order = mx.argsort(i).astype(mx.uint32); first = mx.searchsorted(i[order], mx.arange(257, dtype=mx.uint32)).astype(mx.int32); tiles = mx.concatenate([mx.zeros(1, mx.int32), mx.cumsum((first[1:] - first[:-1] + 31) // 32)])
    how = lambda K, N, M, a, b: dict(template=[("K", K), ("N", N), ("MATS", M), ("LIST", a), ("TO", b)], grid=(N * M, T // 4 + 256, 1), threadgroup=(32, 1, 1), output_dtypes=[mx.float16])
    mid = EXPERTS(inputs=[x, *parts(g.gate_proj), *parts(g.up_proj), order, first, tiles], output_shapes=[(T * 8, 512)], **how(2048, 512, 2, True, False))[0]
    return EXPERTS(inputs=[mid, *parts(g.down_proj), *parts(g.down_proj), order, first, tiles], output_shapes=[(1, T, 8, 2048)], **how(512, 2048, 1, False, True))[0]
MIX = mx.fast.metal_kernel(name="mix", input_names=["up", "x"], output_names=["y"], source="""
  uint t = thread_position_in_grid.y, i = thread_position_in_grid.x; auto u = (device const half4*)(up + t * 8192) + i, a = (device const half4*)(x + t * 8192) + i; half4 s = 0;
  for (int k = 0; k < 4; k++) { half4 p = u[k * 512]; float4 f = 1 / (1 + precise::exp(float4(abs(p)))); s += half4(half4(half4(select(1 - f, f, p < 0))) * a[k * 512]); }   // rounded after each step, as MLX does
  ((device half4*)(y + t * 2048))[i] = s * 0.25h;""")
def mix(up, x):
    """Four streams into one: the mean of sigmoid(up) * x over them. Both 1, T, 8192."""
    return MIX(inputs=[up, x], grid=(512, up.shape[1], 1), threadgroup=(512, 1, 1), output_shapes=[(1, up.shape[1], 2048)], output_dtypes=[mx.float16])[0]
