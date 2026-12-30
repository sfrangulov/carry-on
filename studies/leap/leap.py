"""The recurrent layer reads 64 tokens in one leap instead of 64 steps.

A step is S = g S;  e = v - S k;  S = S + b e k';  y = S q.  Over a block the errors e obey a triangular system that needs only the keys:
e_t = v_t - c(0,t) S0 k_t - sum over j < t of e_j L_jt,  L_jt = c(j,t) b_j (k_j . k_t),  c(j,t) = g_j+1 ... g_t.
So E = R W with W = (1 + L)^-1, and the outputs and the state after the block are products of matrices: the same mathematics, no waiting for the token before."""
import mlx.core as mx
from mlx_vlm.models.qwen3_5 import gated_delta
B = 64
_inverse = mx.fast.metal_kernel(name="unit_upper_inverse", input_names=["L"], output_names=["W"], source="""
  uint i = thread_position_in_grid.x, m = thread_position_in_grid.y; const device float4* l = (const device float4*)(L + m * N * N); float4 w[N / 4];   // L holds the transposed matrix: row t, column j
  for (uint a = 0; a < N / 4; a++) w[a] = 0; w[i / 4][i % 4] = 1;
  for (uint t = i + 1; t < N; t++) { float s = 0; for (uint a = i / 4; a <= (t - 1) / 4; a++) s += dot(w[a], l[t * (N / 4) + a]); w[t / 4][t % 4] = -s; }
  device float4* o = (device float4*)(W + (m * N + i) * N); for (uint a = 0; a < N / 4; a++) o[a] = w[a];
""")
def leap(q, k, v, g, beta, state):
    """q, k: [1, T, 16, 128], v: [1, T, 32, 128], g, beta: [1, T, 32], state: [1, 32, 128, 128] (values x keys); T a multiple of 64. Returns y like v, and the state."""
    T, Hk, Hv, D = q.shape[1], q.shape[2], v.shape[2], q.shape[3]; n = T // B; f = mx.float32; twice = lambda a: mx.repeat(a, Hv // Hk, axis=1)
    K, Q = (a[0].astype(f).reshape(n, B, Hk, D).transpose(0, 2, 1, 3) for a in (k, q)); V = v[0].astype(f).reshape(n, B, Hv, D).transpose(0, 2, 3, 1)   # n, heads, tokens, D; V: n, heads, D, tokens
    b = beta[0].astype(f).reshape(n, B, Hv).transpose(0, 2, 1); lg = mx.cumsum(mx.log(mx.maximum(g[0].astype(f), 1e-30)).reshape(n, B, Hv).transpose(0, 2, 1), axis=-1); C = mx.exp(lg)
    c = mx.triu(mx.exp(mx.minimum(lg[..., None, :] - lg[..., None], 0))) * b[..., None]                                                                # c[j, t] b[j] for j <= t
    L = mx.triu(c * twice(K @ K.swapaxes(-1, -2)), 1); Y = c * twice(K @ Q.swapaxes(-1, -2))
    W = _inverse(inputs=[L.swapaxes(-1, -2).reshape(-1, B, B)], template=[("N", B)], grid=(B, n * Hv, 1), threadgroup=(32, 1, 1), output_shapes=[(n * Hv, B, B)], output_dtypes=[f])[0].reshape(n, Hv, B, B)
    WY = W @ Y; WK = W @ (c[..., -1:] * twice(K)); KQ = twice(mx.concatenate([K, Q], axis=2)).swapaxes(-1, -2); S = state[0].astype(f); out = []
    for i in range(n):
        X = S @ KQ[i]; R = V[i] - X[..., :B] * C[i][:, None]; out.append(X[..., B:] * C[i][:, None] + R @ WY[i]); S = S * C[i][:, -1:, None] + R @ WK[i]
    return mx.concatenate(out, axis=-1).transpose(2, 0, 1)[None].astype(q.dtype), S[None]
_old = gated_delta.gated_delta_kernel
def kernel(q, k, v, g, beta, state, mask=None):
    T = q.shape[1]; n = T // B * B
    if n < 2 * B or mask is not None or g.ndim != 3 or q.shape[0] != 1: return _old(q, k, v, g, beta, state, mask)
    y, s = leap(q[:, :n], k[:, :n], v[:, :n], g[:, :n], beta[:, :n], state)
    if n < T: z, s = _old(q[:, n:], k[:, n:], v[:, n:], g[:, n:], beta[:, n:], s, None); y = mx.concatenate([y, z], axis=1)
    return y, s
def install(on=True): gated_delta.gated_delta_kernel = kernel if on else _old
