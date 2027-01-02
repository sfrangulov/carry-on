// Carry-on core, the processor's side: one command buffer per pass. The GPU never leaves it: at each layer it says which experts it wants
// and spins on a flag until the SSD has brought them. Weights and pool are the memory of MLX, shared without copies.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include <vector>
#include <cmath>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>
typedef std::string str; typedef uint16_t u16;
enum { LAYERS = 40, EXPERTS = 256, D = 2048, H = 8192, TM = 8, RING = 40, BUDGET = 512, DEEP = 4, ARGS = 48, LIST = 64 * 8, SHARES = 64 * 8 * 4, AWAKE = 3, OPEN = 64 }; const uint32_t NOBODY = 0xffffffff;
struct Arg { id<MTLBuffer> b; size_t o; Arg at(size_t n) const { return {b, o + n}; } char* p() const { return (char*)b.contents + o; } };
struct Mat { Arg w, s, b; int K, N, bits; };
struct Pass { uint32_t T, L, prev, cap, b0, peek, ring, pring; };
struct Hc { Arg norm; Mat down, up, inj; };
struct Layer {
  Hc a, m; Mat gate, sg, sgate, sup, sdown;                         // both hyper-connections, router, shared expert
  Mat qkv, z, beta, alpha, out; Arg A, dt, conv, rnorm;              // recurrent
  Mat q, k, v, ix, o; Arg qn, kn, iqn, ikn;                          // attention
  Arg S, hist, y2[2], a2[2], b2[2]; Arg K, V, IK, BK;                // state
  bool lin;
};
static double now_ms() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }

// MLX gives no access to its buffers, and a second buffer over the same bytes counts as new graphics memory: 7 GB became 13 and other programs got none (measure/neighbours.py). So the big buffers are noted when they are made, and wrap() finds the one it needs.
static std::mutex big_mu; static std::map<uintptr_t, std::pair<__weak id<MTLBuffer>, size_t>> big;
typedef id<MTLBuffer> (*NewBuffer)(id, SEL, NSUInteger, MTLResourceOptions) __attribute__((ns_returns_retained)); static NewBuffer plain_new = nullptr;
static id<MTLBuffer> noted_new(id self, SEL op, NSUInteger n, MTLResourceOptions o) __attribute__((ns_returns_retained));
static id<MTLBuffer> noted_new(id self, SEL op, NSUInteger n, MTLResourceOptions o) {
  id<MTLBuffer> b = plain_new(self, op, n, o); if (!b || n < 1 << 20 || b.storageMode != MTLStorageModeShared) return b;
  @autoreleasepool { std::lock_guard<std::mutex> k(big_mu); big[uintptr_t(b.contents)] = {b, size_t(n)}; } return b;   // .contents keeps the buffer alive until a pool is emptied, and MLX's own threads have none: without this one nothing was ever let go (tests/let_go_test.py)
}
static id<MTLBuffer> noted(uintptr_t p, size_t n) {
  std::lock_guard<std::mutex> k(big_mu); auto i = big.upper_bound(p); if (i == big.begin()) return nil; i--; id<MTLBuffer> b = i->second.first; if (!b) { big.erase(i); return nil; } bool in; @autoreleasepool { in = uintptr_t(b.contents) == i->first && p + n <= i->first + i->second.second; } return in ? b : nil;
}

struct Core {
  id<MTLDevice> dev; id<MTLCommandQueue> queue; id<MTLLibrary> own, mlx; std::unordered_map<str, id<MTLComputePipelineState>> pipes; std::unordered_map<str, Arg> weights; std::unordered_set<str> eight; str error;
  Layer layer[LAYERS]; Mat head; Hc mixer; Arg pool[9]; size_t cap = 0; uint32_t L = 0, kept = 0, ring = 3, pring = 9; int par = 0; uint64_t serial = 0;
  Arg said, one, h, n, d, inj, x, branch, rl, a, a1, sgv, z, bigq, IQ, score, list, atto, hidden, logits, key, val, ngram, gv, phist, tokens, attz;
  struct Way { Arg h, x, inj, rl, a1, sgv, a, said; } real, draft;   // what a layer's result still needs, and its double for the run ahead
  Arg ftable, frouter, fready, lost, orouter, slots, share, fanswer, fpeek, opeek, slots2, share2, args; std::vector<MTLSize> plan[LAYERS * DEEP]; int planning = -1, deep = 2, stay = 0; bool begun[LAYERS] = {}; Arg rest;   // stay: so many commands of a run ahead compute what the layer itself needs, they are never called off; begun: that has been done for this layer; rest: what is left to do
  //   // deep: how many layers a run ahead may go
  Mat pkey, pval; Arg pconv, pnk, pnq, pnc; 
  // pool
  int nslots; int32_t *where, *owner; int64_t *stamp, *clock; int fds[LAYERS]; std::atomic<int>* pending = nullptr; size_t bytes[9], expert = 0; double* stat;
  bool paged = false; const uint32_t* page; const uint8_t *sort, *kind; struct Make { uint32_t size, in, out; } made[LAYERS];   // a pool in pages (core_pages): where a slot begins and its size's number, by slot; by layer that number, the bytes of an expert, the bits of gate and up, of down
  struct Job { int layer, e, slot; int64_t when; }; std::deque<Job> jobs; std::mutex mu; std::condition_variable cv; std::vector<std::thread> threads; bool stop = false; std::atomic<int> bad{0};
  std::vector<std::pair<float, int>> order; float* use_;

  id<MTLComputePipelineState> pipe(const str& name, id<MTLLibrary> lib, const str& fn, MTLFunctionConstantValues* c = nil) {
    auto it = pipes.find(name); if (it != pipes.end()) return it->second; NSError* e = nil; id<MTLFunction> f = c ? [lib newFunctionWithName:@(fn.c_str()) constantValues:c error:&e] : [lib newFunctionWithName:@(fn.c_str())];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil; if (!p) error += name + ": " + (e ? e.localizedDescription.UTF8String : "no such function") + "\n"; return pipes[name] = p;
  }
  id<MTLResidencySet> home; bool fresh = true; int strangers = 0;   // strangers: pieces of memory the GPU knows twice
  id<MTLBuffer> settle(id<MTLBuffer> b) { if (b) { [home addAllocation:b]; fresh = true; } return b; }
  void leave(Arg a) { if (a.b) { [home removeAllocation:a.b]; fresh = true; } }
  Arg make(size_t n) { return {settle([dev newBufferWithLength:std::max(n, size_t(16384)) options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked]), 0}; }
  Arg wrap(void* p, size_t n) {   // somebody else's memory: the buffer it lies in, or else a new one over the whole pages around it
    if (id<MTLBuffer> b = noted(uintptr_t(p), n)) { settle(b); return {b, size_t(uintptr_t(p) - uintptr_t(b.contents))}; } strangers++;
    uintptr_t a0 = uintptr_t(p) & ~uintptr_t(16383), a1_ = (uintptr_t(p) + n + 16383) & ~uintptr_t(16383);
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void*)a0 length:a1_ - a0 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil]; if (!b) error += "cannot share memory with the GPU\n"; settle(b); return {b, size_t(uintptr_t(p) - a0)};
  }

  // ---- encoding
  Arg passes, raw; bool later = false;   // later: the numbers of the pass are not known yet, the kernels look them up in `passes`
  Arg pass_at(uint32_t peek) { return passes.at((par * 4 + peek) * 256); }
  void numbers(const Pass& P, int i) { if (later) { Arg a = pass_at(P.peek); [enc setBuffer:a.b offset:a.o atIndex:i]; } else [enc setBytes:&P length:sizeof P atIndex:i]; }
  id<MTLComputeCommandEncoder> enc; id<MTLComputePipelineState> last;
  // with `prof` every stage becomes an encoder of its own with time stamps: slower as a whole, but it shows the shares
  bool prof = false; id<MTLFence> order_; id<MTLCommandBuffer> pcb; id<MTLCounterSampleBuffer> marks; std::vector<str> stages; std::unordered_map<str, double> spent; std::unordered_map<void*, str> names;
  void open_stage() { MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor]; d.dispatchType = MTLDispatchTypeConcurrent; d.sampleBufferAttachments[0].sampleBuffer = marks; d.sampleBufferAttachments[0].startOfEncoderSampleIndex = stages.size() * 2; d.sampleBufferAttachments[0].endOfEncoderSampleIndex = stages.size() * 2 + 1; stages.push_back(""); enc = [pcb computeCommandEncoderWithDescriptor:d]; last = nil; if (!order_) order_ = [dev newFence]; if (stages.size() > 1) [enc waitForFence:order_]; }
  void bar() { if (prof) { [enc updateFence:order_]; [enc endEncoding]; open_stage(); } else [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
  void use(id<MTLComputePipelineState> p) { if (p != last) [enc setComputePipelineState:p]; last = p; if (prof) { if (names.empty()) for (auto& q : pipes) names[(__bridge void*)q.second] = q.first; auto& n = names[(__bridge void*)p]; if (stages.back().find(n) == str::npos) stages.back() += (stages.back().empty() ? "" : " + ") + n; } }
  void bind(std::initializer_list<Arg> l, int i = 0) { for (auto& a : l) { if (a.b) [enc setBuffer:a.b offset:a.o atIndex:i]; i++; } }
  void val32(uint32_t v, int i) { [enc setBytes:&v length:4 atIndex:i]; }
  void go(int x, int y, int z, int t, int t2 = 1) {   // in a run ahead the size lies in memory: zero, nothing happens, until the processor writes it
    if (planning < 0) { [enc dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(t, t2, 1)]; return; }
    auto& p = plan[planning]; [enc dispatchThreadgroupsWithIndirectBuffer:args.b indirectBufferOffset:args.o + (planning * ARGS + p.size()) * 12 threadsPerThreadgroup:MTLSizeMake(t, t2, 1)]; p.push_back(MTLSizeMake(x, y, z));
  }
  void mul(const Mat& m, Arg x, Arg y, int T, bool bend = false) {   // up to four tokens read the weights together
    bind({m.w, m.s, m.b}); val32(m.K, 5); val32(m.N, 6);
    for (int t = 0; t < T; t += 4) { int n = std::min(4, T - t); auto& p = p_mul[bend][m.bits == 8][n]; if (!p) p = special("mul_many", false, bend, 0, m.bits == 8, false, n); use(p); bind({x.at(size_t(t) * m.K * 2), y.at(size_t(t) * m.N * 2)}, 3); go(m.N / 8, 1, 1, 64); }
  }
  id<MTLComputePipelineState> special(const char* fn, bool add, bool two, uint32_t rk, bool eight, bool one, uint32_t tt = 1, uint32_t bits = 0) {   // a kernel with its constants
    MTLFunctionConstantValues* c = [MTLFunctionConstantValues new]; [c setConstantValue:&add type:MTLDataTypeBool atIndex:0]; [c setConstantValue:&two type:MTLDataTypeBool atIndex:1]; [c setConstantValue:&rk type:MTLDataTypeUInt atIndex:2]; [c setConstantValue:&eight type:MTLDataTypeBool atIndex:3]; [c setConstantValue:&one type:MTLDataTypeBool atIndex:4]; [c setConstantValue:&tt type:MTLDataTypeUInt atIndex:5]; [c setConstantValue:&bits type:MTLDataTypeUInt atIndex:6];
    return pipe(str(fn) + (add ? "a" : "") + (two ? "t" : "") + std::to_string(rk) + (eight ? "e" : "") + (one ? "o" : "") + "_" + std::to_string(tt) + (bits ? "b" + std::to_string(bits) : ""), own, fn, c);
  }
  void hc_in(bool add, Arg from, Arg inj, Arg to, Arg norm, int T) {   // from + branch -> to, normed -> n
    use(p_hc[add]); bind({from}); if (add) { bind({branch, inj}, 1); bind({to}, 5); } bind({norm, n}, 3); go(4, T, 1, 256);
  }
  id<MTLComputePipelineState> P(const char* fn) { return pipe(fn, own, fn); }
  id<MTLComputePipelineState> p_hc[2], p_mul[2][2][5], p_few[2][2], p_mix[2][5], p_one[5], p_in[5], p_out[5], p_page[2][5][5], p_sum, p_pub, p_hold, p_prep, p_scan, p_rout, p_aprep, p_ablk, p_pick, p_att, p_pg, p_pa;
  void few(const Mat& m, Arg x, Arg y, int T) { use(p_few[m.bits == 8][m.K == H]); bind({m.w, m.s, m.b, x, y}); val32(m.N, 5); go(m.N, T, 1, 256); }
  template <class F> void fours(int T, F f) { for (int t = 0; t < T; t += 4) f(t, std::min(4, T - t)); }   // up to four tokens read the weights together
  void mix(const Hc& c, Arg dn, Arg normed, Arg out, const Pass& P) { bind({c.up.w, c.up.s, c.up.b}); fours(P.T, [&](int t, int n) { use(p_mix[c.up.bits == 8][n]); bind({dn.at(size_t(t) * 512), normed.at(size_t(t) * H * 2), out.at(size_t(t) * D * 2)}, 3); go(512, 1, 1, 128); }); }
  void publish(Arg from, Arg to, Arg flag, uint32_t v, uint32_t n) { use(p_pub); bind({from, to, flag}); val32(v, 3); val32(n, 4); go(1, 1, 1, 256); }

  // attention or recurrent part and router of a layer; before it: hc_in has left the layer's normed state in n
  void front(Layer& l, const Way& w, const Pass& P) {
    int T = P.T, o = 1 - par; auto pass = [&](int at) { numbers(P, at); };
    bar(); mul(l.a.down, n, d, T, true); few(l.a.inj, n, w.inj, T);
    bar(); mix(l.a, d, n, w.x, P);
    bar();
    if (l.lin) {
      mul(l.qkv, w.x, raw, T); mul(l.z, w.x, z, T); mul(l.beta, w.x, l.b2[par], T); mul(l.alpha, w.x, l.a2[par], T);
      bar(); use(p_prep); bind({l.hist, raw, l.conv, l.y2[par]}); pass(4); go(64, T, 1, 32);
      bar(); use(p_scan); bind({l.S, l.y2[o], l.a2[o], l.b2[o], l.y2[par], l.a2[par], l.b2[par], l.A, l.dt, atto}); pass(10); go(1, 32, 32, 32, 4);
      bar(); use(p_rout); bind({atto, z, l.rnorm}); go(T * 32, 1, 1, 32); bar(); mul(l.out, atto, branch, T);
    } else {
      mul(l.q, w.x, bigq, T); mul(l.k, w.x, z, T); mul(l.v, w.x, z.at(TM * 1024), T); mul(l.ix, w.x, z.at(TM * 2048), T);
      bar(); use(p_aprep); bind({bigq, z, z.at(TM * 1024), z.at(TM * 2048), l.qn, l.kn, l.iqn, attz, l.K, l.V, IQ, l.IK}); pass(12); go(25, T, 1, 32);
      bar(); use(p_ablk); bind({l.IK, l.ikn, l.BK}); pass(3); go(T / 4 + 2, 1, 1, 32);
      if ((P.L + (later ? 2 * TM : 0) + T) / 4 > BUDGET) { bar(); use(p_pick); bind({IQ, l.BK, score, list}); pass(4); go(T, 1, 1, 1024); }
      bar(); use(p_att); bind({attz, l.K, l.V, list, bigq, atto}); pass(6); go(16, T, 1, 512); bar(); mul(l.o, atto, branch, T);
    }
    bar(); hc_in(true, w.h, w.inj, w.h, l.m.norm, T); bar(); mul(l.m.down, n, d, T, true); if (P.peek < 2) few(l.m.inj, n, w.inj, T); bar(); mix(l.m, d, n, w.x, P); bar(); mul(l.gate, w.x, w.rl, T);
  }
  void experts(Layer& l, int at, const Way& w, Arg todo, Arg sl, Arg sh, int T) {   // sl: every expert of the pass once, its slot and who wants it; sh: its share for each token; todo: the same list with only those whose answers are not there yet
    const Arg* pool = at < 0 ? g.pool : this->pool; bool pages = at >= 0 && paged; Make m = pages ? made[at] : Make{};   // at: which layer, -1: the look-ahead head, whose experts lie apart
    if (pages) bind({pool[0]}); else bind({pool[0], pool[1], pool[2], pool[3], pool[4], pool[5]}); bind({w.x, todo, w.a}, 6); fours(T, [&](int t, int n) { use(pages ? p_page[0][m.in][n] : p_in[n]); val32(t, 9); go(32, 8 * T, 1, 128); }); bar(); mul(l.sdown, w.a1, one, T);
    if (pages) { bind({pool[0]}); val32(2 * (m.in == 4 ? 144 : m.in == 3 ? 110 : m.in == 2 ? 84 : 72), 7); } else bind({pool[6], pool[7], pool[8]}); bind({w.a, todo, w.said}, 3); fours(T, [&](int t, int n) { use(pages ? p_page[1][m.out][n] : p_out[n]); val32(t, 6); go(128, 8 * T, 1, 128); }); bar();
    use(p_sum); bind({w.said, one, sl, sh, w.sgv, branch}); val32(8 * T, 6); go(T, 1, 1, 256);
  }
  void shared(Layer& l, const Way& w, int T) { bind({l.sg.w, l.sg.s, l.sg.b, l.sup.w, l.sup.s, l.sup.b, w.x, slots, w.a1}); fours(T, [&](int t, int n) { use(p_one[n]); val32(t, 9); go(32, 1, 1, 128); }); few(l.sgate, w.x, w.sgv, T); }
  void wait_for(Arg flag, uint32_t value) { use(p_hold); bind({flag}); val32(value, 1); bind({lost}, 2); go(1, 1, 1, 1); }
  void encode(int T, uint32_t tag) {
    Pass P = {uint32_t(T), L, kept, uint32_t(cap), L / 4, 0, ring, pring}, Q = P; last = nil; for (auto& p : plan) p.clear(); memset(args.p(), 0, LAYERS * DEEP * ARGS * 12);
    for (int i = 0; i < LAYERS; i++) {
      Layer& l = layer[i]; if (i) bar();
      if (i == 1) {   // the n-gram table comes in before the attention
        hc_in(true, h, inj, h, l.a.norm, T); wait_for(ftable, tag); bar(); mul(pkey, ngram, key, T); mul(pval, ngram, val, T); bar(); use(p_pg); bind({h, key, val, pnk, pnq, pnc, gv, phist}); numbers(P, 8); go(4, T, 1, 256); bar();
        use(p_pa); bind({h, gv, phist, pconv}); numbers(P, 4); go(H / 256, T, 1, 256); bar(); hc_in(false, h, inj, h, l.a.norm, T);
      } else hc_in(i > 0, h, inj, h, l.a.norm, T);
      front(l, real, P); shared(l, real, T);
      bar(); publish(rl, orouter.at(size_t(i) * TM * EXPERTS * 4), frouter, tag + i, T * EXPERTS); bar();
      // An expert is on its way from the SSD: meanwhile go on without it, layer after layer, only to learn what the next ones will want. Nothing of this stays.
      for (int s = 0; s < deep && i && i + s + 1 < LAYERS; s++) {
        size_t at = i * DEEP + s; const Way& w = s ? draft : real; Layer &a = layer[i + s], &b = layer[i + s + 1]; wait_for(fanswer.at(s * 4), tag + i); bar(); planning = i * DEEP + s; Q.peek = s + 1 < deep && i + s + 2 < LAYERS ? 1 : 2;   // 2: the last one, nobody asks for its result
       
        if (s) { shared(a, w, T); bar(); } experts(a, i + s, w, slots2.at(at * LIST), slots2.at(at * LIST), share2.at(at * SHARES), T); if (!s) stay = int(plan[planning].size()); bar(); hc_in(true, w.h, w.inj, draft.h, b.a.norm, T); front(b, draft, Q); bar(); publish(draft.rl, opeek.at(size_t(i + s + 1) * TM * EXPERTS * 4), fpeek.at(s * 4), tag + i, T * EXPERTS); planning = -1; bar();
      }
      wait_for(fready, tag + i); bar(); experts(l, i, real, rest.at(size_t(i) * LIST), slots.at(size_t(i) * LIST), share.at(size_t(i) * SHARES), T);
    }
    bar(); hc_in(true, h, inj, h, mixer.norm, T); bar(); mul(mixer.down, n, d, T, true); bar(); mix(mixer, d, n, hidden, P); bar(); mul(head, hidden, logits, T);
  }

  // ---- the model's own look-ahead head: one more attention layer that sees the streams after the last layer and the token that follows, and names the token after it.
  // Its experts always lie in memory, so the GPU routes them itself. It remembers at most 2,048 tokens and then starts afresh: that costs it a few guesses.
  struct Head { bool on = false; Layer l; Hc mix; Mat fe, fh; Arg ne, nh, map, pool[9], emb, four, hid, logits, slots, share; Way w; uint32_t L = 0, own = 0, cap = 2048; Mat words; std::vector<uint32_t> name; } g;   // words: the rows of the output matrix for the tokens it may guess, name: which tokens those are
  void enter(Arg from, Arg emb, int T) {   // both inputs normed and melted into four streams
    use(P("head_in")); bind({from, g.nh, emb, g.ne, n, x}); go(T, 1, 1, 256); bar(); mul(g.fh, n, g.four, T * 4); mul(g.fe, x, branch, T); bar(); use(P("head_sum")); bind({g.four, branch, g.w.h}); go(H / 256, T, 1, 256); bar(); hc_in(false, g.w.h, g.w.inj, g.w.h, g.l.a.norm, T);
  }
  Pass head_pass(int T, uint32_t at) { return {uint32_t(T), at, 0, g.cap, at / 4, 0, 0, 0}; }
  void remember(Arg from, Arg emb, int T, uint32_t at) {   // tokens that only have to be seen by later ones: keys and values, nothing else
    Pass P = head_pass(T, at); Layer& l = g.l; enter(from, emb, T); bar(); mul(l.a.down, n, d, T, true); bar(); mix(l.a, d, n, g.w.x, P); bar(); mul(l.k, g.w.x, z, T); mul(l.v, g.w.x, z.at(TM * 1024), T); mul(l.ix, g.w.x, z.at(TM * 2048), T); bar();
    use(p_aprep); bind({bigq, z, z.at(TM * 1024), z.at(TM * 2048), l.qn, l.kn, l.iqn, attz, l.K, l.V, IQ, l.IK}); [enc setBytes:&P length:sizeof P atIndex:12]; go(25, T, 1, 32); bar(); use(p_ablk); bind({l.IK, l.ikn, l.BK}); [enc setBytes:&P length:sizeof P atIndex:3]; go(T / 4 + 2, 1, 1, 32); bar();
  }
  void name_next(Arg from, Arg emb, uint32_t at) {
    Pass P = head_pass(1, at); Layer& l = g.l; enter(from, emb, 1); front(l, g.w, P); shared(l, g.w, 1); bar(); use(this->P("head_pick")); bind({g.w.rl, g.map, g.slots, g.share}); go(1, 1, 1, 1); bar(); experts(l, -1, g.w, g.slots, g.slots, g.share, 1);
    bar(); hc_in(true, g.w.h, g.w.inj, g.w.h, g.mix.norm, 1); bar(); mul(g.mix.down, n, d, 1, true); bar(); mix(g.mix, d, n, g.hid, P); bar(); mul(g.words, g.hid, g.logits, 1);
  }
  bool run(void (^body)()) {
    if (fresh) { [home commit]; [home requestResidency]; fresh = false; } bool was = prof; prof = false; id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; last = nil; body(); [enc endEncoding]; enc = nil; [cb commit]; [cb waitUntilCompleted]; prof = was;
    stat[9] += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (cb.error) error = cb.error.localizedDescription.UTF8String; return !cb.error;
  }
  // T > 0: the first T tokens of the last pass stay, emb are the tokens that follow each; with `name` it says what comes next. T = 0: goes on from its own last guess, whose embedding is emb.
  int guess(const int* ids, int T, bool name, float* sure) {
    @autoreleasepool {
      if (g.L + g.own + 2 * TM > g.cap) { if (!T) return -1; g.L = 0; } embed(ids, std::max(T, 1), (__fp16*)g.emb.p()); if (T) g.own = 0; uint32_t at = g.L + g.own;
      if (!run(^{ int k = T - name; if (k > 0) remember(h, g.emb, k, at); if (name) name_next(T ? h.at(size_t(k) * H * 2) : g.w.h, T ? g.emb.at(size_t(k) * D * 2) : g.emb, T ? at + k : at); })) return -2;
      if (T) g.L += T; else g.own++; if (!name) return -1;
      const __fp16* v = (const __fp16*)g.logits.p(); enum { B = 512 }; const int N = int(g.name.size()); static float tops[248320 / B + 1]; float m = -INFINITY; int best = 0; for (int b = 0; b < N / B; b++) { __fp16 t = -INFINITY; const __fp16* q = v + b * B; for (int i = 0; i < B; i++) t = q[i] > t ? q[i] : t; tops[b] = t; if (t > m) { m = t; best = b; } }
      int k = best * B; while (float(v[k]) != m && k < N - 1) k++; float sum = 0; for (int b = 0; b < N / B; b++) if (tops[b] > m - 9) for (int i = 0; i < B; i++) { float t = v[b * B + i]; if (t > m - 9) sum += std::exp(t - m); } *sure = 1 / sum; return g.name[k];
    }
  }
  int past(const u16* streams, const u16* emb, int N) {   // what was read before the answer
    @autoreleasepool { g.L = g.own = 0; if (!N) return 0; Arg s = make(size_t(N) * H * 2), e = make(size_t(N) * D * 2); memcpy(s.p(), streams, size_t(N) * H * 2); memcpy(e.p(), emb, size_t(N) * D * 2); bool ok = run(^{ for (int i = 0; i < N; i += TM) remember(s.at(size_t(i) * H * 2), e.at(size_t(i) * D * 2), std::min<int>(TM, N - i), i); }); leave(s); leave(e); g.L = N; return ok ? 0 : 1; }
  }

  // ---- the tables on the SSD: a row of embeddings for a token, 16 short rows of the n-gram table for a token and the two before it
  struct Tables { const uint8_t* rows = nullptr; const uint8_t* ew = nullptr; const __fp16 *es = nullptr, *eb = nullptr; int64_t mult[3], size[16], at[16], eos; int fine = 0; } tab; int64_t before[2] = {0, 0}; std::vector<int64_t> last_ids;
  std::deque<std::pair<int, int64_t>> lines; std::mutex lmu; std::condition_variable lcv; std::atomic<int> left{0}; uint32_t table_tag = 0;
  void embed(const int* ids, int n, __fp16* out) {
    #pragma clang fp contract(off)
    for (int t = 0; t < n; t++) { const uint8_t* w = tab.ew + size_t(ids[t]) * D / (tab.fine ? 1 : 2); const __fp16 *s = tab.es + size_t(ids[t]) * D / 64, *b = tab.eb + size_t(ids[t]) * D / 64; for (int g = 0; g < D / 64; g++) { float S = s[g], B = b[g]; if (tab.fine) { for (int i = 0; i < 64; i++) out[t * D + g * 64 + i] = __fp16(float(w[g * 64 + i]) * S + B); continue; } for (int i = 0; i < 32; i++) { uint8_t q = w[g * 32 + i]; float lo = float(q & 15) * S, hi = float(q >> 4) * S; out[t * D + g * 64 + 2 * i] = __fp16(lo + B); out[t * D + g * 64 + 2 * i + 1] = __fp16(hi + B); } } }
  }
  void reader() {
    #pragma clang fp contract(off)
    for (;;) {
      std::pair<int, int64_t> j; { std::unique_lock<std::mutex> k(lmu); lcv.wait(k, [&] { return stop || !lines.empty(); }); if (stop) return; j = lines.front(); lines.pop_front(); }
      const uint8_t* r = tab.rows + size_t(j.second) * 72; __fp16* o = (__fp16*)ngram.p() + size_t(j.first) * 128;   // 128 numbers of 4 bits, two scales and two biases in bfloat16
      for (int g = 0; g < 2; g++) { uint16_t a, b; memcpy(&a, r + 64 + 2 * g, 2); memcpy(&b, r + 68 + 2 * g, 2); uint32_t x = uint32_t(a) << 16, y = uint32_t(b) << 16; float S, Z; memcpy(&S, &x, 4); memcpy(&Z, &y, 4); for (int i = 0; i < 32; i++) { uint8_t q = r[g * 32 + i]; float lo = float(q & 15) * S, hi = float(q >> 4) * S; o[g * 64 + 2 * i] = __fp16(lo + Z); o[g * 64 + 2 * i + 1] = __fp16(hi + Z); } }
      if (left.fetch_sub(1) == 1) ((std::atomic<uint32_t>*)ftable.p())->store(table_tag, std::memory_order_seq_cst);
    }
  }
  void look_up(const int* ids, int T, uint32_t tag) {   // the GPU goes on meanwhile and waits for the rows before layer 1
    int64_t b = before[1], c = before[0]; std::vector<int64_t> at; for (int t = 0; t < T; t++) { int64_t a = ids[t], c1 = b == tab.eos ? tab.eos : c, two = a * tab.mult[0] ^ b * tab.mult[1], three = two ^ c1 * tab.mult[2]; for (int i = 0; i < 16; i++) at.push_back((i < 8 ? two : three) % tab.size[i] + tab.at[i]); c = b; b = a; }
    table_tag = tag; left = int(at.size()); { std::lock_guard<std::mutex> k(lmu); for (size_t i = 0; i < at.size(); i++) lines.push_back({int(i), at[i]}); } lcv.notify_all();
  }

  // ---- the pool
  // To wake a sleeping thread takes 0.2 ms, the SSD itself 0.5: while the core writes, a few readers stay awake (wfe: the processor's core dozes, but at once is back)
  std::atomic<int> waiting{0}, up{0}; std::atomic<double> busy_till{0};   // jobs in the queue; readers that are awake and free; when to go to sleep
  void worker(bool light) {
    for (;;) {
      Job j; bool got = false;
      if (light) { up++; for (int n = 1; !stop && !(got = waiting.load(std::memory_order_acquire) > 0); n++) { __asm__ volatile("wfe"); if (n % 64 == 0 && now_ms() > busy_till.load(std::memory_order_relaxed)) break; } up--; }
      { std::unique_lock<std::mutex> k(mu); if (got && jobs.empty()) continue; cv.wait(k, [&] { return stop || !jobs.empty(); }); if (stop) return; j = jobs.front(); jobs.pop_front(); waiting--; }
      if (paged) { size_t n = made[j.layer].size; if (pread(fds[j.layer], pool[0].p() + size_t(page[j.slot]) * 4096, n, off_t(j.e) * n) != ssize_t(n)) bad = 1; pending[j.slot].store(0, std::memory_order_release); continue; }
      struct iovec v[9]; for (int k = 0; k < 9; k++) v[k] = {pool[k].p() + size_t(j.slot) * bytes[k], bytes[k]};
      if (preadv(fds[j.layer], v, 9, off_t(j.e) * expert) != ssize_t(expert)) bad = 1; pending[j.slot].store(0, std::memory_order_release);
    }
  }
  float worth(int e) { return use_[e] + .4f * use_[e + LAYERS * EXPERTS] + .05f * use_[e + 2 * LAYERS * EXPERTS]; }   // uses in the last 2, 20 and 200 tokens
  void bring(int l, const std::vector<int>& miss, bool guest = false) {   // what is needed sooner goes first; guests: nobody waits for them, they come last and only push out what is worth less
    order.clear(); int64_t safe = *clock - 4; for (int s = 0; s < nslots; s++) if (!pending[s].load(std::memory_order_relaxed) && stamp[s] < safe && (!paged || sort[s] == kind[l])) { int e = owner[s]; order.push_back({e < 0 ? -1.f : worth(e), s}); }
    std::partial_sort(order.begin(), order.begin() + std::min(miss.size(), order.size()), order.end()); int n = 0; { std::lock_guard<std::mutex> k(mu);
      for (int e : miss) { if (n >= int(order.size())) break; if (guest && worth(l * EXPERTS + e) <= invite * order[n].first) continue; int s = order[n++].second; if (owner[s] >= 0) where[owner[s]] = -1; owner[s] = l * EXPERTS + e; where[owner[s]] = s; stamp[s] = *clock; pending[s] = 1; Job j = {l, e, s, guest ? INT64_MAX : int64_t(serial * 64 + l)}; auto p = jobs.end(); while (p != jobs.begin() && (p - 1)->when > j.when) p--; jobs.insert(p, j); } waiting += n; }
    for (int k = up.load(); k < n; k++) cv.notify_one(); stat[guest ? 10 : 1] += n;
  }
  template <class F> bool until(F f) { double t = 0; for (int n = 0; !f(); n++) { if (n > 200) { __asm__ volatile("wfe"); if (n % 4096 == 0) { if (!t) t = now_ms(); else if (now_ms() - t > 30000 || bad) return false; } } } return true; }
  void uniq(std::vector<int>& v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); if (!v.empty() && v[0] < 0) v.erase(v.begin()); }   // without the empty chairs
  // which experts the router wants and with what weights; the missing ones are ordered. True: all are here
  std::vector<int> wanted; 
  // The eight best of a token and their shares. An expert that is not in memory and has a small say is not waited for: its chair stays empty (-1, share 0).
  // Nobody stands in for it: the answers of two experts have nothing in common (cosine 0.01), so a neighbour in its place errs 1.7 times more than nobody (studies/portrait.py).
  // slack: how much may be missing in one layer for one token, the root of the sum of squared shares; 0: every expert is waited for. Eight equal ones have 0.125 each.
  // An absent one is fetched for the next time if it is worth `invite` times more than the one that would leave for it.
  float slack[LAYERS] = {}, ease[TM] = {1, 1, 1, 1, 1, 1, 1, 1}, invite = 4;   // ease: the slack of each token of the pass times this
  std::vector<int> guests;
  void choose(int l, int t, const volatile float* z, int* out, float* sh, bool real) {   // real: not a run ahead, so it counts
    std::pair<float, int> v[EXPERTS]; for (int i = 0; i < EXPERTS; i++) v[i] = {-z[i], i}; std::partial_sort(v, v + 8, v + EXPERTS); float e[8], sum = 0, gone = 0, may = slack[l] * ease[t]; may *= may; for (int j = 0; j < 8; j++) sum += e[j] = std::exp(v[0].first - v[j].first);
    for (int j = 7; j >= 0; j--) {
      int x = v[j].second, s = where[l * EXPERTS + x]; float p = e[j] / sum; if (real) for (int k = 0; k < 3; k++) use_[(k * LAYERS + l) * EXPERTS + x] += 1;
      if (may > 0 && (s < 0 || pending[s].load()) && gone + p * p <= may) { gone += p * p; if (real) { stat[8]++; if (s < 0) guests.push_back(x); } x = -1; p = 0; }
      out[j] = x; sh[j] = p;
    }
  }
  bool order_all(int l, const volatile float* z, int T) {
    std::vector<int> u, miss; wanted.resize(T * 8); guests.clear(); for (int t = 0; t < T; t++) choose(l, t, z + t * EXPERTS, &wanted[t * 8], say + t * 8, true);
    u = wanted; uniq(u); ++*clock; stat[0] += u.size(); for (int e : u) { int s = where[l * EXPERTS + e]; if (s >= 0) stamp[s] = *clock; else miss.push_back(e); }
    if (!miss.empty()) bring(l, miss); if (!guests.empty() && invite > 0) { uniq(guests); std::vector<int> g; for (int e : guests) if (where[l * EXPERTS + e] < 0) g.push_back(e); if (!g.empty()) bring(l, g, true); } return here(l);
  }
  bool here(int l) { for (int e : wanted) if (e >= 0) { int s = where[l * EXPERTS + e]; if (s < 0) { bad = 1; return false; } if (pending[s].load(std::memory_order_acquire) > 0) return false; } return true; }   // no slot: fewer of this size than one pass wants
  float say[TM * 8];   // the shares that go with `wanted`
  // every expert once, by its number: its slot, a bit for each token that wants it, its share for each. Who is not here keeps the place in the list, without a bit
  void list_up(int l, const std::vector<int>& want, const float* sh, uint32_t* list, float* share) {
    std::pair<int, int> v[TM * 8]; int n = 0, k = -1, last = -1; bool in = false; for (size_t i = 0; i < want.size(); i++) if (want[i] >= 0) v[n++] = {want[i], int(i)}; std::sort(v, v + n);
    for (int i = 0; i < n; i++) { int t = v[i].second / 8; if (v[i].first != last) { last = v[i].first; k++; int x = where[l * EXPERTS + last]; in = x >= 0 && !pending[x].load(std::memory_order_acquire); list[2 * k] = in ? paged ? page[x] : x : NOBODY; list[2 * k + 1] = 0; } if (in) { list[2 * k + 1] |= 1u << t; share[k * 8 + t] = sh[v[i].second]; } }
    for (k++; k < int(want.size()); k++) { list[2 * k] = NOBODY; list[2 * k + 1] = 0; }
  }
  void place(int l) {
    uint32_t *all = (uint32_t*)(slots.p() + l * LIST), *todo = (uint32_t*)(rest.p() + l * LIST), *had = (uint32_t*)(slots2.p() + l * DEEP * LIST); list_up(l, wanted, say, all, (float*)(share.p() + l * SHARES));
    for (size_t k = 0; k < wanted.size(); k++) { bool done = begun[l] && had[2 * k + 1]; todo[2 * k] = all[2 * k]; todo[2 * k + 1] = done ? 0 : all[2 * k + 1]; }
  }
  void call_off(int l, bool begun_) { size_t from = begun_ ? stay * 12 : 0, all = DEEP * ARGS * 12; memset(args.p() + l * all + from, 0, all - from); }   // the GPU runs ahead no further
  // the run ahead from layer i, stage s: what it needs to go on, with empty chairs for all who are not here, and leave to do so
  void send(int i, int s, const std::vector<int>& want, const float* sh) {
    int at = i * DEEP + s; auto& p = plan[at]; uint32_t* arg = (uint32_t*)args.p() + at * ARGS * 3; list_up(i + s, want, sh, (uint32_t*)(slots2.p() + at * LIST), (float*)(share2.p() + at * SHARES));   // the GPU must not look at a slot that the SSD is filling: it would remember old bytes
    for (size_t k = 0; k < p.size(); k++) { arg[3 * k] = uint32_t(p[k].width); arg[3 * k + 1] = uint32_t(p[k].height); arg[3 * k + 2] = uint32_t(p[k].depth); }
  }
  // what a run ahead has named for layer l is ordered; false: numbers that make no sense
  bool look_ahead(int l, const volatile float* z, int T, std::vector<int>& u, float* sh) {
    u.resize(T * 8); for (int k = 0; k < T * EXPERTS; k++) if (!std::isfinite(z[k])) return false; for (int t = 0; t < T; t++) choose(l, t, z + t * EXPERTS, &u[t * 8], sh + t * 8, false); std::vector<int> v = u, miss; uniq(v);
    for (int e : v) { int s = where[l * EXPERTS + e]; if (s >= 0) stamp[s] = *clock; else miss.push_back(e); } if (!miss.empty()) { bring(l, miss); stat[3] += miss.size(); } return true;
  }
  // The commands of the next pass are written while the GPU still finishes this one.
  struct { id<MTLCommandBuffer> cb = nil; int T = 0, par = 0; uint32_t tag = 0; } ready;
  id<MTLCommandBuffer> write_down(int T, uint32_t tag) { id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; later = true; encode(T, tag); later = false; [enc endEncoding]; enc = nil; return cb; }
  int step(const int* ids, int T, uint32_t keep) {
    @autoreleasepool {
      // what is left of the last block: its first `keep` tokens
      L += keep; ring += keep; pring += keep; kept = keep; par = 1 - par; if (L + T > cap) { error = "the state has no room"; return 1; }
      if (ring + TM > RING) { for (auto& l : layer) if (l.lin) memmove(l.hist.p(), l.hist.p() + size_t(ring - 3) * H * 2, 3 * H * 2); ring = 3; }
      if (pring + TM > RING) { memmove(phist.p(), phist.p() + size_t(pring - 9) * H * 2, 9 * H * 2); pring = 9; }
      for (uint32_t t = 0; t < keep; t++) { before[0] = before[1]; before[1] = last_ids[t]; } last_ids.assign(ids, ids + T);
      { __fp16 e[TM * D]; embed(ids, T, e); for (int t = 0; t < T; t++) for (int s = 0; s < 4; s++) memcpy(h.p() + (t * H + s * D) * 2, e + t * D, D * 2); }
      if (fresh) { [home commit]; [home requestResidency]; fresh = false; } uint32_t tag = uint32_t(++serial * 64); double t0 = now_ms(); busy_till = t0 + 100; look_up(ids, T, tag); id<MTLCommandBuffer> cb = nil; for (uint32_t k = 0; k < 3; k++) { Pass P = {uint32_t(T), L, kept, uint32_t(cap), L / 4, k, ring, pring}; memcpy(pass_at(k).p(), &P, sizeof P); }
      if (prof) { cb = [queue commandBufferWithUnretainedReferences]; pcb = cb; stages.clear(); names.clear(); if (!marks) { MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new]; for (id<MTLCounterSet> s in dev.counterSets) if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) d.counterSet = s; d.sampleCount = 2000; d.storageMode = MTLStorageModeShared; marks = [dev newCounterSampleBufferWithDescriptor:d error:nil]; } open_stage(); encode(T, tag); [enc endEncoding]; enc = nil; }
      else cb = ready.cb && ready.T == T && ready.par == par && ready.tag == tag ? ready.cb : write_down(T, tag); ready.cb = nil; [cb commit]; double t1 = now_ms(); stat[5] += t1 - t0;
      { const float half[3] = {2, 20, 200}; for (int k = 0; k < 3; k++) { float q = std::exp2(-float(std::max(1u, keep)) / half[k]); float* u = use_ + k * LAYERS * EXPERTS; for (int e = 0; e < LAYERS * EXPERTS; e++) u[e] *= q; } }
      auto seq = [](Arg f) { return (std::atomic<uint32_t>*)f.p(); };
      int from = -1, seen = 0; std::vector<int> want; float sh[TM * 8]; auto tell = [&](Arg f, int i) { seq(f)->store(tag + i, std::memory_order_seq_cst); };
      auto follow = [&](bool on) {   // the run ahead from layer `from` has come one layer further
        if (from < 0 || seen >= deep || from + seen + 1 >= LAYERS || seq(fpeek.at(seen * 4))->load(std::memory_order_acquire) != tag + from) return; int l = from + ++seen;
        if (look_ahead(l, (float*)opeek.p() + size_t(l) * TM * EXPERTS, T, want, sh) && on && seen < deep && l + 1 < LAYERS) { send(from, seen, want, sh); tell(fanswer.at(seen * 4), from); }
      };
      for (int i = 0; i < LAYERS; i++) {
        bool ok = until([&] { follow(false); return seq(frouter)->load(std::memory_order_acquire) == tag + i; });
        if (ok && order_all(i, (float*)orouter.p() + size_t(i) * TM * EXPERTS, T)) { if (begun[i]) { begun[i] = false; call_off(i, false); } place(i); tell(fready, i); for (int s = 0; s < deep; s++) tell(fanswer.at(s * 4), i); continue; }
        if (ok) {
          double t = now_ms(); stat[2]++; begun[i] = deep && i && i + 1 < LAYERS; if (begun[i]) { from = i; seen = 0; send(i, 0, wanted, say); tell(fanswer, i); }
          ok = until([&] { if (from == i) follow(true); return here(i); }); call_off(i, begun[i]);   // it is here: what is left of the run ahead is not needed
          place(i); tell(fready, i); for (int s = 0; s < deep; s++) tell(fanswer.at(s * 4), i); stat[4] += now_ms() - t;
        }
        if (!ok) { *(volatile uint32_t*)lost.p() = 1; [cb waitUntilCompleted]; error = str("layer ") + std::to_string(i) + ": the GPU or the SSD did not answer; " + (cb.error ? cb.error.localizedDescription.UTF8String : ""); return 1; }
      }
      if (!prof && T < 4) { par = 1 - par; uint32_t next = uint32_t((serial + 1) * 64); ready = {write_down(T, next), T, par, next}; par = 1 - par; }
      [cb waitUntilCompleted]; double t2 = now_ms(); busy_till = t2 + 20; stat[6] += t2 - t1; stat[7] += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (cb.error || *(uint32_t*)lost.p()) { error = cb.error ? cb.error.localizedDescription.UTF8String : "the GPU gave up waiting"; return 1; }
      if (prof) { NSData* q = [marks resolveCounterRange:NSMakeRange(0, stages.size() * 2)]; auto* s = (const MTLCounterResultTimestamp*)q.bytes; for (size_t i = 0; i < stages.size(); i++) spent[stages[i]] += (s[2 * i + 1].timestamp - s[2 * i].timestamp) / 1e6; }
      { const __fp16* z = (__fp16*)logits.p(); for (int t = 0; t < T; t++) for (int k = 0; k < 64; k++) if (!std::isfinite(float(z[size_t(t) * 248320 + k * 3880]))) { error = "NaN in the output"; return 1; } }
      return 0;
    }
  }
  int flush(int keep) {
    @autoreleasepool {
      L += keep; ring += keep; pring += keep; kept = keep; Pass P = {0, L, kept, uint32_t(cap), L / 4, 0, ring, pring}; id<MTLCommandBuffer> cb = [queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; last = nil; use(p_scan);
      for (auto& l : layer) if (l.lin) { bind({l.S, l.y2[par], l.a2[par], l.b2[par], l.y2[par], l.a2[par], l.b2[par], l.A, l.dt, atto}); [enc setBytes:&P length:sizeof P atIndex:10]; go(1, 32, 32, 32, 4); }
      [enc endEncoding]; enc = nil; [cb commit]; [cb waitUntilCompleted]; kept = 0; if (cb.error) { error = cb.error.localizedDescription.UTF8String; return 1; } return 0;
    }
  }
  // What attention keeps of the talk lies in MLX's memory, with room for `size` tokens; it is lent for one answer
  void lend(Layer& l, void* K, void* V, void* BK, size_t size) {
    give_back(l); l.K = wrap(K, size * 1024); l.V = wrap(V, size * 1024); l.BK = wrap(BK, size * 64); if (size != cap) { leave(score); score = make(size * TM); cap = size; }
  }
  void give_back(Layer& l) { ready.cb = nil; for (Arg* a : {&l.K, &l.V, &l.BK}) { leave(*a); *a = {}; } }
};

extern "C" {
Core* core_new(const char* source, const char* mlxlib) {
  @autoreleasepool {
    Core* c = new Core; c->dev = MTLCreateSystemDefaultDevice(); c->queue = [c->dev newCommandQueue]; NSError* e = nil; MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new]; rd.initialCapacity = 512; c->home = [c->dev newResidencySetWithDescriptor:rd error:&e]; [c->queue addResidencySet:c->home]; MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion3_2;
    c->own = [c->dev newLibraryWithSource:@(source) options:o error:&e]; if (!c->own) { c->error = e.localizedDescription.UTF8String; return c; }
    c->mlx = [c->dev newLibraryWithURL:[NSURL fileURLWithPath:@(mlxlib)] error:&e]; if (!c->mlx) c->error = "no MLX kernels"; return c;
  }
}
void core_note() {   // before MLX makes its arrays
  @autoreleasepool { if (plain_new) return; id<MTLDevice> d = MTLCreateSystemDefaultDevice(); SEL op = @selector(newBufferWithLength:options:); Method m = class_getInstanceMethod(object_getClass(d), op); if (!m) return; plain_new = (NewBuffer)method_getImplementation(m); if (!class_addMethod(object_getClass(d), op, (IMP)noted_new, method_getTypeEncoding(m))) method_setImplementation(m, (IMP)noted_new); }
}
int core_strangers(Core* c) { return c->strangers; }
void core_free(Core* c) { @autoreleasepool { { std::lock_guard<std::mutex> k(c->mu); c->stop = true; } { std::lock_guard<std::mutex> k(c->lmu); } c->cv.notify_all(); c->lcv.notify_all(); for (auto& t : c->threads) t.join(); [c->queue removeResidencySet:c->home]; [c->home endResidency]; [c->home removeAllAllocations]; [c->home commit]; delete[] c->pending; delete c; } }
const char* core_error(Core* c) { return c->error.c_str(); }
void core_memory(Core* c, const char* names, void* p, size_t n, const size_t* offs) {   // one block of memory with many weights: names separated by newlines
  @autoreleasepool { Arg b = c->wrap(p, n); str s(names); size_t at = 0, i = 0; while (at < s.size()) { size_t e = s.find('\n', at); if (e == str::npos) e = s.size(); c->weights[s.substr(at, e - at)] = b.at(offs[i++]); at = e + 1; } }
}
void core_pool(Core* c, int slots, void** mem, const size_t* bytes, int32_t* where, int32_t* owner, int64_t* stamp, int64_t* clock, float* use_, const int* fds, double* stat, int threads) {
  @autoreleasepool {
    c->ready.cb = nil; c->expert = 0; delete[] c->pending; c->nslots = slots; for (int i = 0; i < 9; i++) { c->bytes[i] = bytes[i]; c->pool[i] = c->wrap(mem[i], bytes[i] * slots); } for (int i = 0; i < 9; i++) c->expert += bytes[i];
    c->where = where; c->owner = owner; c->stamp = stamp; c->clock = clock; c->use_ = use_; c->stat = stat; memcpy(c->fds, fds, sizeof c->fds); c->pending = new std::atomic<int>[slots](); for (int i = 0; i < threads; i++) c->threads.emplace_back([c, i] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); c->worker(i < AWAKE); });
  }
}
// The same for a pool in pages: one block of memory, slots of several sizes; made: for each layer the bytes of an expert, the bits of gate and up, of down
void core_pages(Core* c, int slots, void* mem, size_t bytes, const uint32_t* page, const uint8_t* sort, const uint8_t* kind, const uint32_t* made, int32_t* where, int32_t* owner, int64_t* stamp, int64_t* clock, float* use_, const int* fds, double* stat, int threads) {
  @autoreleasepool {
    c->ready.cb = nil; c->paged = true; delete[] c->pending; c->nslots = slots; c->pool[0] = c->wrap(mem, bytes); c->page = page; c->sort = sort; c->kind = kind; memcpy(c->made, made, sizeof c->made);
    c->where = where; c->owner = owner; c->stamp = stamp; c->clock = clock; c->use_ = use_; c->stat = stat; memcpy(c->fds, fds, sizeof c->fds); c->pending = new std::atomic<int>[slots](); for (int i = 0; i < threads; i++) c->threads.emplace_back([c, i] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); c->worker(i < AWAKE); });
    if (c->p_page[0][4][1]) return; for (uint32_t b = 1; b < 5; b++) for (uint32_t n = 1; n < 5; n++) { c->p_page[0][b][n] = c->special("small_in", false, false, 0, false, false, n, b); c->p_page[1][b][n] = c->special("small_out", false, false, 0, false, false, n, b); }
  }
}
// Give the pool's memory back, between two passes; core_pool() puts in another one, with 0 threads
void core_rest(Core* c) { @autoreleasepool { for (bool busy = true; busy;) { busy = false; for (int s = 0; s < c->nslots; s++) busy |= c->pending[s].load() != 0; if (busy) usleep(200); } c->ready.cb = nil; for (auto& a : c->pool) { c->leave(a); a = {}; } [c->home commit]; } }
void core_tables(Core* c, const void* rows, const void* ew, const void* es, const void* eb, const int64_t* mult, const int64_t* size, const int64_t* at, int64_t eos, int fine) {
  auto& t = c->tab; t.fine = fine; t.rows = (const uint8_t*)rows; t.ew = (const uint8_t*)ew; t.es = (const __fp16*)es; t.eb = (const __fp16*)eb; memcpy(t.mult, mult, 24); memcpy(t.size, size, 128); memcpy(t.at, at, 128); t.eos = eos; for (int i = 0; i < 16; i++) c->threads.emplace_back([c] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0); c->reader(); });
}
int core_ready(Core* c) {
  @autoreleasepool {
    auto arg = [&](const str& k) { auto i = c->weights.find(k); if (i == c->weights.end()) { c->error += "no weight " + k + "\n"; return Arg{}; } return i->second; };
    auto mat = [&](const str& k, int K, int N) { return Mat{arg(k + ".weight"), arg(k + ".scales"), arg(k + ".biases"), K, N, c->eight.count(k) ? 8 : 4}; };
    auto hc = [&](const str& k, bool inj) { return Hc{arg(k + ".hc_norm.weight"), mat(k + ".input_mix_weight_down", H, 256), mat(k + ".input_mix_weight_up", 256, H), inj ? mat(k + ".block_inject_weight", H, 4) : Mat{}}; };
    for (int i = 0; i < LAYERS; i++) {
      Layer& l = c->layer[i]; str p = "model.layers." + std::to_string(i) + "."; l.lin = i % 4 != 3; l.a = hc(p + "attn_hyper_connection", true); l.m = hc(p + "mlp_hyper_connection", true);
      l.gate = mat(p + "mlp.gate", D, EXPERTS); l.sgate = mat(p + "mlp.shared_expert_gate", D, 1); l.sg = mat(p + "mlp.shared_expert.gate_proj", D, 512); l.sup = mat(p + "mlp.shared_expert.up_proj", D, 512); l.sdown = mat(p + "mlp.shared_expert.down_proj", 512, D);
      if (l.lin) {
        str r = p + "linear_attn."; l.qkv = mat(r + "in_proj_qkv", D, H); l.z = mat(r + "in_proj_z", D, 4096); l.beta = mat(r + "in_proj_b", D, 32); l.alpha = mat(r + "in_proj_a", D, 32); l.out = mat(r + "out_proj", 4096, D); l.A = arg(r + "A_log"); l.dt = arg(r + "dt_bias"); l.conv = arg(r + "conv1d.weight"); l.rnorm = arg(r + "norm.weight");
        l.S = c->make(32 * 128 * 128 * 4); l.hist = c->make(size_t(RING) * H * 2); for (int k = 0; k < 2; k++) { l.y2[k] = c->make(TM * H * 2); l.a2[k] = c->make(TM * 64); l.b2[k] = c->make(TM * 64); }
      } else { str r = p + "self_attn."; l.q = mat(r + "q_proj", D, H); l.k = mat(r + "k_proj", D, 512); l.v = mat(r + "v_proj", D, 512); l.o = mat(r + "o_proj", 4096, D); l.ix = mat(r + "indexer.index_qk_proj", D, 640); l.qn = arg(r + "q_norm.weight"); l.kn = arg(r + "k_norm.weight"); l.iqn = arg(r + "indexer.q_layernorm.weight"); l.ikn = arg(r + "indexer.k_layernorm.weight"); l.IK = c->make(OPEN * 256); }
    }
    c->mixer = hc("model.hyper_connection_mixer", false); c->head = mat("lm_head", D, 248320); str p = "model.layers.1.ple."; c->pkey = mat(p + "key_proj", D, H); c->pval = mat(p + "value_proj", D, D); c->pconv = arg(p + "conv1d.weight"); c->pnk = arg(p + "norm_key.weight"); c->pnq = arg(p + "norm_query.weight"); c->pnc = arg(p + "norm_conv.weight");
    if (c->weights.count("mtp.map")) {
      auto& g = c->g; Layer& l = g.l; str p = "mtp.layers.0.", r = p + "self_attn."; g.on = true; l.lin = false; l.a = hc(p + "attn_hyper_connection", true); l.m = hc(p + "mlp_hyper_connection", true); g.mix = hc("mtp.hyper_connection_mixer", false); g.fe = mat("mtp.fc_embedding", D, D); g.fh = mat("mtp.fc_hidden", D, D); g.ne = arg("mtp.pre_fc_norm_embedding.weight"); g.nh = arg("mtp.pre_fc_norm_hidden.weight"); g.map = arg("mtp.map");
      l.gate = mat(p + "mlp.gate", D, EXPERTS); l.sgate = mat(p + "mlp.shared_expert_gate", D, 1); l.sg = mat(p + "mlp.shared_expert.gate_proj", D, 512); l.sup = mat(p + "mlp.shared_expert.up_proj", D, 512); l.sdown = mat(p + "mlp.shared_expert.down_proj", 512, D);
      l.q = mat(r + "q_proj", D, H); l.k = mat(r + "k_proj", D, 512); l.v = mat(r + "v_proj", D, 512); l.o = mat(r + "o_proj", 4096, D); l.ix = mat(r + "indexer.index_qk_proj", D, 640); l.qn = arg(r + "q_norm.weight"); l.kn = arg(r + "k_norm.weight"); l.iqn = arg(r + "indexer.q_layernorm.weight"); l.ikn = arg(r + "indexer.k_layernorm.weight");
      int k = 0; for (const char* q : {"gate_proj", "up_proj", "down_proj"}) for (const char* t : {".weight", ".scales", ".biases"}) g.pool[k++] = arg(str("mtp.pool.") + q + t);
      l.K = c->make(size_t(g.cap) * 1024); l.V = c->make(size_t(g.cap) * 1024); l.IK = c->make(OPEN * 256); l.BK = c->make(size_t(g.cap) * 64); g.emb = c->make(TM * D * 2); g.four = c->make(TM * H * 2); g.hid = c->make(D * 2); g.logits = c->make(248320 * 2); g.words = mat("mtp.words", D, int(g.name.size())); g.slots = c->make(LIST); g.share = c->make(SHARES); g.w = {c->make(TM * H * 2), c->make(TM * D * 2), c->make(TM * 8), c->make(TM * EXPERTS * 2)};
    }
    c->passes = c->make(8 * 256); c->ftable = c->make(4); size_t R = TM * 2; c->raw = c->make(R * H); c->n = c->make(R * H); c->d = c->make(R * 256); c->h = c->make(R * H); c->inj = c->make(R * 4); c->x = c->make(R * D); c->branch = c->make(R * D); c->rl = c->make(R * EXPERTS); c->a = c->make(R * 64 * 512); c->said = c->make(TM * 64 * 2048 * 4); c->one = c->make(R * D); c->a1 = c->make(R * 512); c->sgv = c->make(R);
    c->z = c->make(R * 4096); c->bigq = c->make(R * H); c->attz = c->make(R * 4096); c->IQ = c->make(R * 512); c->list = c->make(TM * BUDGET * 4); c->atto = c->make(R * 4096); c->hidden = c->make(R * D); c->logits = c->make(R * 248320); c->key = c->make(R * H); c->val = c->make(R * D); c->ngram = c->make(R * D); c->gv = c->make(R * H); c->phist = c->make(size_t(RING) * H * 2);
    c->frouter = c->make(4); c->fready = c->make(4); c->fanswer = c->make(4); c->fpeek = c->make(4); c->opeek = c->make(size_t(LAYERS) * TM * EXPERTS * 4); c->slots2 = c->make(LAYERS * DEEP * LIST); c->share2 = c->make(LAYERS * DEEP * SHARES); c->args = c->make(LAYERS * DEEP * ARGS * 12); c->real = {c->h, c->x, c->inj, c->rl, c->a1, c->sgv, c->a, c->said}; c->draft = {c->make(R * H), c->make(R * D), c->make(R * 4), c->make(R * EXPERTS), c->make(R * 512), c->make(R), c->make(R * 64 * 512), c->make(TM * 64 * 2048 * 4)}; c->g.w.a1 = c->a1; c->g.w.sgv = c->sgv; c->g.w.a = c->a; c->g.w.said = c->said; c->lost = c->make(4); c->orouter = c->make(size_t(LAYERS) * TM * EXPERTS * 4); c->slots = c->make(LAYERS * LIST); c->rest = c->make(LAYERS * LIST); c->share = c->make(LAYERS * SHARES);
    for (int a = 0; a < 2; a++) c->p_hc[a] = c->special("hc_in", a, false, 0, false, false); for (int a = 0; a < 4; a++) c->p_few[a / 2][a % 2] = c->special("few_rows", false, false, a % 2 ? H : D, a / 2, false); for (int n = 1; n < 5; n++) { c->p_one[n] = c->special("exp_in", false, false, 0, false, true, n); c->p_in[n] = c->special("exp_in", false, false, 0, false, false, n); for (int a = 0; a < 2; a++) c->p_mix[a][n] = c->special("hc_mix", false, false, 0, a, false, n); c->p_out[n] = c->special("exp_out", false, false, 0, false, false, n); } c->p_sum = c->P("exp_sum"); c->p_pub = c->P("publish"); c->p_hold = c->P("hold"); c->p_prep = c->P("rec_prep"); c->p_scan = c->P("rec_scan"); c->p_rout = c->P("rec_out"); c->p_aprep = c->P("att_prep"); c->p_ablk = c->P("att_blocks"); c->p_pick = c->P("att_pick"); c->p_att = c->P("att"); c->p_pg = c->P("ple_gate"); c->p_pa = c->P("ple_add");
    for (auto p : {c->p_pick}) if (p && p.maxTotalThreadsPerThreadgroup < 1024) c->error += "att_pick: fewer than 1024 threads\n"; return c->error.empty() ? 0 : 1;
  }
}
void core_eight(Core* c, const char* names) { std::istringstream s(names); for (str k; std::getline(s, k);) c->eight.insert(k); }   // which matrices have 8 bits; before core_ready
void core_words(Core* c, const uint32_t* name, int n) { c->g.name.assign(name, name + n); }   // before core_ready
void core_ahead(Core* c, int deep) { c->deep = std::min<int>(deep, DEEP); c->ready.cb = nil; }
void core_home(Core* c, const float* d, float invite) { memcpy(c->slack, d, sizeof c->slack); c->invite = invite; }
void core_ease(Core* c, const float* e) { memcpy(c->ease, e, sizeof c->ease); }
int core_guess(Core* c, const int* ids, int T, int name, float* sure) { return c->guess(ids, T, name, sure); }
int core_past(Core* c, const u16* streams, const u16* emb, int N) { return c->past(streams, emb, N); }
void core_prof(Core* c, int on) { c->prof = on; c->spent.clear(); }
const char* core_spent(Core* c) { static str s; s.clear(); std::vector<std::pair<double, str>> v; for (auto& q : c->spent) v.push_back({q.second, q.first}); std::sort(v.rbegin(), v.rend()); for (auto& q : v) s += std::to_string(q.first) + " " + q.second + "\n"; return s.c_str(); }
// the state: where to copy from and to
void* core_part(Core* c, const char* what, int i) {
  str w(what); Layer& l = c->layer[i < 0 ? 0 : i]; Arg a{}; if (w == "S") a = l.S; else if (w == "conv") a = l.hist.at(size_t(c->ring - 3) * H * 2); else if (w == "K") a = l.K; else if (w == "V") a = l.V; else if (w == "IK") a = l.IK; else if (w == "BK") a = l.BK; else if (w == "ple") a = c->phist.at(size_t(c->pring - 9) * H * 2);
  else if (w == "logits") a = c->logits; else if (w == "lost") a = c->lost; else if (w == "guess") a = c->g.logits; else if (w == "hidden") a = c->hidden; else if (w == "h") a = c->h; else if (w == "x") a = c->x; else if (w == "branch") a = c->branch; else if (w == "slots") a = c->slots; else if (w == "orouter") a = c->orouter; else if (w == "share") a = c->share; else return nullptr; return a.p();
}
void core_begin(Core* c, int length, const int64_t* before) { @autoreleasepool { c->ready.cb = nil; *(volatile uint32_t*)c->lost.p() = 0;   // one pass that gave up must not stop all the later ones
  c->last_ids.clear(); c->before[0] = before[0]; c->before[1] = before[1]; c->L = length; c->kept = 0; c->ring = 3; c->pring = 9; } }
void core_lend(Core* c, int i, void* K, void* V, void* BK, size_t size) { @autoreleasepool { c->lend(c->layer[i], K, V, BK, size); } }
// The state goes back to MLX, and so does the memory: the pool and the common layers are known to the GPU twice, and while both hold them, 7 GB count as 13 and other programs find no graphics memory (measure/neighbours.py)
void core_return(Core* c) { @autoreleasepool { for (auto& l : c->layer) if (!l.lin) c->give_back(l); [c->home commit]; [c->home endResidency]; c->fresh = true; } }
int core_flush(Core* c, int keep) { return c->flush(keep); }
int core_step(Core* c, const int* ids, int T, int keep) { return c->step(ids, T, keep); }
}
