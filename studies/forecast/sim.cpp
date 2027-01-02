// sim.cpp: the pool of the pack gsq, replayed. An expert goes only to slots of its layer's size. Every missing expert is read and waited for (the GPU reads only the pool).
// run(): who leaves is told by a rule or by scores given from outside; before each token up to `ahead` experts may also be brought unasked.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
using namespace std;
static const int L = 40, X = 256, E = L * X;
// routes: n x 40 x 8. kind: size class of each layer. slots: per class. hl, w: k half-lives and weights (rule).
// score: null, or rows of E floats, row t/every is used after token t (every tokens one row); add: weight of the rule beside the score.
// future: 1 = the one needed last leaves. ahead: unasked reads a token at most; margin: the new one must be worth so much more than the one that leaves. horizon: for the rule that knows the future, unasked ones must be needed within so many tokens.
extern "C" void run(const uint8_t* routes, int n, const uint8_t* kind, const int* slots, int classes, const float* hl, const float* w, int k, const float* score, int every, float add, int future, int ahead, float margin, int horizon, int warm, double* out) {
    vector<float> use(k * E, 0), q(k); for (int i = 0; i < k; i++) q[i] = pow(2.0f, -1 / hl[i]);
    vector<char> held(E, 0); vector<int> many(classes, 0), stamp(E, -9), cls(E); for (int e = 0; e < E; e++) cls[e] = kind[e / X];
    vector<vector<int>> next(E); vector<int> at(E, 0);
    if (future) for (int t = 0; t < n; t++) for (int l = 0; l < L; l++) for (int j = 0; j < 8; j++) next[l * X + routes[(t * L + l) * 8 + j]].push_back(t);
    vector<float> v(E); double waited = 0, asked = 0, unasked = 0, wasted = 0; vector<char> gift(E, 0); vector<int> a, b;
    auto soon = [&](int e, int t) { auto& x = next[e]; while (at[e] < (int)x.size() && x[at[e]] <= t) at[e]++; return at[e] < (int)x.size() ? x[at[e]] - t : 99999; };
    for (int t = 0; t < n; t++) {
        for (int l = 0; l < L; l++) for (int j = 0; j < 8; j++) { int e = l * X + routes[(t * L + l) * 8 + j]; if (t >= warm) asked++; if (!held[e]) { if (t >= warm) waited++; held[e] = 1; many[cls[e]]++; } gift[e] = 0; stamp[e] = t; }
        for (int i = 0; i < k; i++) { float g = q[i]; float* u = &use[i * E]; for (int e = 0; e < E; e++) u[e] *= g; for (int l = 0; l < L; l++) for (int j = 0; j < 8; j++) u[l * X + routes[(t * L + l) * 8 + j]] += 1; }
        const float* s = score ? score + (size_t)(t / every) * E : nullptr;
        for (int e = 0; e < E; e++) { float x = 0; if (future) x = -(float)soon(e, t); else { for (int i = 0; i < k; i++) x += w[i] * use[i * E + e]; if (s) x = s[e] + add * x; } v[e] = x; }
        for (int c = 0; c < classes; c++) {
            a.clear(); for (int e = 0; e < E; e++) if (held[e] && cls[e] == c && (future || stamp[e] < t)) a.push_back(e);
            int over = many[c] - slots[c]; auto less = [&](int x, int y) { return v[x] < v[y]; };
            if (over > 0) { nth_element(a.begin(), a.begin() + over - 1, a.end(), less); for (int i = 0; i < over; i++) { held[a[i]] = 0; wasted += gift[a[i]] && t >= warm; gift[a[i]] = 0; } a.erase(a.begin(), a.begin() + over); many[c] = slots[c]; }
            if (!ahead) continue;
            b.clear(); for (int e = 0; e < E; e++) if (!held[e] && cls[e] == c && (!future || v[e] > -horizon)) b.push_back(e);
            int m = min({(ahead * slots[c] + slots[0] + slots[1] - 1) / max(1, slots[0] + slots[1]), (int)a.size(), (int)b.size()}); if (m <= 0) continue;
            partial_sort(a.begin(), a.begin() + m, a.end(), less); partial_sort(b.begin(), b.begin() + m, b.end(), [&](int x, int y) { return v[x] > v[y]; });
            for (int i = 0; i < m; i++) { if (v[b[i]] <= v[a[i]] + margin) break; held[a[i]] = 0; wasted += gift[a[i]] && t >= warm; gift[a[i]] = 0; held[b[i]] = 1; gift[b[i]] = 1; if (t >= warm) unasked++; }
        }
    }
    double d = n - warm; out[0] = waited / d; out[1] = unasked / d; out[2] = asked / d; out[3] = wasted / d;
}
