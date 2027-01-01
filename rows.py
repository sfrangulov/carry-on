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
// where a matrix lies; row(): 32 numbers of a row of K, unpacked
struct Part { device const uint* w; device const half* s; device const half* b;
  template <int K> void row(long r, int k, threadgroup half4* o) const thread { float fs = s[r * (K / 64) + k / 64], fb = b[r * (K / 64) + k / 64];
    ALL (int j = 0; j < 4; j++) { uint v = w[r * (K / 8) + k / 8 + j]; o[2 * j] = half4(fs * float4((uint4(v) >> uint4(0, 4, 8, 12)) & 15u) + fb); o[2 * j + 1] = half4(fs * float4((uint4(v) >> uint4(16, 20, 24, 28)) & 15u) + fb); } } };
// 1 to 3: the kinds of small.py
template <int BITS> struct Tight { device const uint* w; device const uint* t; device const uchar* s; device const half* d;
  template <int K> void row(long r, int k, threadgroup half4* o) const thread { ALL (int g = 0; g < 2; g++) { long at = r * (K / 16) + k / 16 + g, b = at / 16; int j = at % 16; uint q = w[at];
    if (BITS == 1) { float S = float(d[at / 4]); ALL (int i = 0; i < 4; i++) o[4 * g + i] = half4(S * (float4(as_type<uchar4>((q >> (2 * i)) & 0x03030303u)) - 1)); }
    else if (BITS == 2) { uint a = s[at]; float S = float(d[2 * b]) * float(a & 15), Z = float(d[2 * b + 1]) * float(a >> 4); ALL (int i = 0; i < 4; i++) o[4 * g + i] = half4(S * float4(as_type<uchar4>((q >> (2 * i)) & 0x03030303u)) - Z); }
    else { uint a = ((s[b * 12 + j % 8] >> (j / 8 * 4)) & 15) | (((s[b * 12 + 8 + j % 4] >> (j / 4 * 2)) & 3) << 4), h = t[at / 2] >> (at % 2 * 4); float S = float(d[b]) * (float(a) - 32); ALL (int i = 0; i < 4; i++) o[4 * g + i] = half4(S * (float4(as_type<uchar4>(((q >> (2 * i)) & 0x03030303u) | (((h >> i) & 0x01010101u) << 2))) - 4)); } } } };
template <int BITS> struct Lie { typedef Tight<BITS> Kind; static constant int PAGES = BITS == 3 ? 110 : BITS == 2 ? 84 : 72; static Kind at(device const uchar* p) { constexpr int U = 4096, up = BITS == 3 ? U * 32 : 0; return {(device const uint*)p, (device const uint*)(p + U * 64), p + U * 64 + up, (device const half*)(p + U * 64 + up + U * (BITS == 3 ? 12 : BITS == 2 ? 16 : 0))}; } };
template <> struct Lie<4> { typedef Part Kind; static constant int PAGES = 144; static Kind at(device const uchar* p) { return {(device const uint*)p, (device const half*)(p + 524288), (device const half*)(p + 557056)}; } };
// One simdgroup: m rows, R blocks of 8, against 32 rows of weights. MATS 2: 16 of them are gate's, 16 up's. list: where a row lies in x, none: one after another; to: where its result goes. The blocks of 8 go in MLX's order, so a row's bits do not depend on its neighbours
template <class P, int R, int K, int N, int MATS, bool LIST, bool TO> void tile(device const half* x, P p0, P p1, device const uint* list, device half* out, int e, int r0, int m, uint strip, uint l, threadgroup half* B) {
  constexpr int COLS = 32 / MATS; ushort q = l / 4, sm = (q & 4) + ((l / 2) % 4), sn = (q & 2) * 2 + (l % 2) * 2;   // the two numbers of a block that a lane holds
  device const half* rows[R]; ALL (int i = 0; i < R; i++) { int r = r0 + min(i * 8 + int(sm), m - 1); rows[i] = x + long(LIST ? list[r] / 8 : r) * K + sn; }
  M8 acc[R][4]; ALL (int i = 0; i < R; i++) ALL (int c = 0; c < 4; c++) of(acc[i][c]) = 0;
  P p = l / COLS ? p1 : p0; long row = long(e) * N + strip * COLS + l % COLS;
  for (int k = 0; k < K; k += 32) {
    simdgroup_barrier(mem_flags::mem_threadgroup); p.template row<K>(row, k, (threadgroup half4*)(B + l * 32));   // a lane unpacks a row of weights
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
#define GO(R) case R: tile<KIND, R, K, N, MATS, LIST, TO>(x, p0, p1, list, out, e, r0, m, strip, lane, B); break;
#define ROWS switch ((m + 7) / 8) { GO(1) GO(2) GO(3) GO(4) }
"""
EXPERTS = mx.fast.metal_kernel(name="experts", header=HEAD, input_names=["x", "w0", "s0", "b0", "w1", "s1", "b1", "list", "first", "tiles"], output_names=["out"], source="""
  // tiles[e]: how many tiles the experts before e have; first[e]: how many rows
  uint strip = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup; int t = threadgroup_position_in_grid.y, e = 0; if (t >= tiles[256]) return; for (int d = 128; d; d /= 2) if (tiles[e + d] <= t) e += d;
  int r0 = first[e] + (t - tiles[e]) * 32, m = min(32, first[e + 1] - r0); threadgroup half B[1024]; Part p0 = {w0, s0, b0}, p1 = {w1, s1, b1};
#define KIND Part
  ROWS""")
parts = lambda p: (p.weight, p.scales, p.biases)
def experts(x, idx, g):
    """x: 1, T, 2048; idx: 1, T, 8, the experts each token goes to; g: a layer's 256 experts in a row. Returns 1, T, 8, 2048."""
    T = x.shape[1]; i = idx.reshape(-1).astype(mx.uint32); order = mx.argsort(i).astype(mx.uint32); first = mx.searchsorted(i[order], mx.arange(257, dtype=mx.uint32)).astype(mx.int32); tiles = mx.concatenate([mx.zeros(1, mx.int32), mx.cumsum((first[1:] - first[:-1] + 31) // 32)])
    how = lambda K, N, M, a, b: dict(template=[("K", K), ("N", N), ("MATS", M), ("LIST", a), ("TO", b)], grid=(N * M, T // 4 + 256, 1), threadgroup=(32, 1, 1), output_dtypes=[mx.float16])
    mid = EXPERTS(inputs=[x, *parts(g.gate_proj), *parts(g.up_proj), order, first, tiles], output_shapes=[(T * 8, 512)], **how(2048, 512, 2, True, False))[0]
    return EXPERTS(inputs=[mid, *parts(g.down_proj), *parts(g.down_proj), order, first, tiles], output_shapes=[(1, T, 8, 2048)], **how(512, 2048, 1, False, True))[0]
PAGED = mx.fast.metal_kernel(name="paged", header=HEAD, input_names=["x", "pool", "at", "list", "first", "tiles"], output_names=["out"], source="""
  // the same for a pool in pages of 4,096 bytes: at[e]: where expert e begins; SKIP: pages before the matrix, the second one follows it
  uint strip = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup; int t = threadgroup_position_in_grid.y, e = 0; if (t >= tiles[256]) return; for (int d = 128; d; d /= 2) if (tiles[e + d] <= t) e += d;
  int r0 = first[e] + (t - tiles[e]) * 32, m = min(32, first[e + 1] - r0); threadgroup half B[1024]; device const uchar* b = (device const uchar*)pool + (long(at[e]) + SKIP) * 4096; e = 0; typedef Lie<BITS> L; typename L::Kind p0 = L::at(b), p1 = L::at(b + (MATS == 2 ? L::PAGES * 4096 : 0));
#define KIND typename L::Kind
  ROWS""")
PAGES = {1: 72, 2: 84, 3: 110, 4: 144}
def paged(x, idx, pool, at, bits):
    """As experts(); pool: the whole pool, at: the page where each of the 256 experts begins (any number for those nobody asks), bits: of gate and up, of down."""
    T = x.shape[1]; i = idx.reshape(-1).astype(mx.uint32); order = mx.argsort(i).astype(mx.uint32); first = mx.searchsorted(i[order], mx.arange(257, dtype=mx.uint32)).astype(mx.int32); tiles = mx.concatenate([mx.zeros(1, mx.int32), mx.cumsum((first[1:] - first[:-1] + 31) // 32)])
    how = lambda K, N, M, a, b, B, S: dict(template=[("K", K), ("N", N), ("MATS", M), ("LIST", a), ("TO", b), ("BITS", B), ("SKIP", S)], grid=(N * M, T // 4 + 256, 1), threadgroup=(32, 1, 1), output_dtypes=[mx.float16])
    mid = PAGED(inputs=[x, pool, at, order, first, tiles], output_shapes=[(T * 8, 512)], **how(2048, 512, 2, True, False, bits[0], 0))[0]
    return PAGED(inputs=[mid, pool, at, order, first, tiles], output_shapes=[(1, T, 8, 2048)], **how(512, 2048, 1, False, True, bits[1], 2 * PAGES[bits[0]]))[0]
MIX = mx.fast.metal_kernel(name="mix", input_names=["up", "x"], output_names=["y"], source="""
  uint t = thread_position_in_grid.y, i = thread_position_in_grid.x; auto u = (device const half4*)(up + t * 8192) + i, a = (device const half4*)(x + t * 8192) + i; half4 s = 0;
  for (int k = 0; k < 4; k++) { half4 p = u[k * 512]; float4 f = 1 / (1 + precise::exp(float4(abs(p)))); s += half4(half4(half4(select(1 - f, f, p < 0))) * a[k * 512]); }   // rounded after each step, as MLX does
  ((device half4*)(y + t * 2048))[i] = s * 0.25h;""")
def mix(up, x):
    """Four streams into one: the mean of sigmoid(up) * x over them. Both 1, T, 8192."""
    return MIX(inputs=[up, x], grid=(512, up.shape[1], 1), threadgroup=(512, 1, 1), output_shapes=[(1, up.shape[1], 2048)], output_dtypes=[mx.float16])[0]
