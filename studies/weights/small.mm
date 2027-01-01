// small SOURCE FOLDER: the experts of one layer after another, 40 layers, 8 experts a token, from a pool of 1.5 GB so that the cache does not help: 4 bits (exp_in, exp_out) against 4, 2 and 3 from a pool in pages (small_in, small_out).
// FOLDER (written by small_test.py) holds x.bin, four tokens, and KIND.bin, one expert in each kind; the first answers go to KIND.out
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <random>
#include <string>
#include <vector>
int main(int c, char** v) { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError* e = nil; MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion3_2;
  id<MTLLibrary> L = [d newLibraryWithSource:[NSString stringWithContentsOfFile:@(v[1]) encoding:NSUTF8StringEncoding error:nil] options:o error:&e]; if (!L) { puts(e.localizedDescription.UTF8String); return 1; }
  std::string dir = v[2]; auto mk = [&](size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked]; };
  struct Kind { const char* name; uint32_t gate, down; size_t size; }; std::vector<Kind> kinds = {{"444", 4, 4, 1769472}, {"4p4", 4, 4, 1769472}, {"222", 2, 2, 1032192}, {"223", 2, 3, 1138688}, {"333", 3, 3, 1351680}, {"332", 3, 2, 1245184}, {"113", 1, 3, 1040384}, {"112", 1, 2, 933888}, {"331", 3, 1, 1196032}};
  const int ROOM = 840; id<MTLBuffer> P = mk(size_t(ROOM) * 1769472), X = mk(4 * 4096), A = mk(64 * 1024 * 4), Y = mk(64 * 8192 * 4), I = mk(40 * 64 * 8); NSData* x = [NSData dataWithContentsOfFile:@((dir + "/x.bin").c_str())]; memcpy(X.contents, x.bytes, 4 * 4096);
  printf("kinds of gate and up, down     T=1    T=2    T=3    T=4   ms for 40 layers (T tokens, 8 experts each, none shared)\n");
  for (auto& k : kinds) { bool old = k.name[1] == '4'; NSData* b = [NSData dataWithContentsOfFile:@((dir + "/" + (old ? "4p4" : k.name) + ".bin").c_str())]; if (b.length != k.size) { printf("%s: %zu bytes\n", k.name, size_t(b.length)); return 1; } uint32_t skip = k.gate == 4 ? 288 : k.gate == 3 ? 220 : k.gate == 2 ? 168 : 144;
    // 4 bits: nine arrays one after another, each with all slots, as in the pool of today
    size_t part[9] = {524288, 32768, 32768, 524288, 32768, 32768, 524288, 32768, 32768}, at[9], from[9], s = 0, f = 0; for (int i = 0; i < 9; i++) { at[i] = s; from[i] = f; s += part[i] * ROOM; f += part[i]; }
    for (int n = 0; n < ROOM; n++) if (old) for (int i = 0; i < 9; i++) memcpy((char*)P.contents + at[i] + n * part[i], (char*)b.bytes + from[i], part[i]); else memcpy((char*)P.contents + n * k.size, b.bytes, k.size);
    printf("%s                        ", k.name); std::mt19937 rnd(1); uint32_t* list = (uint32_t*)I.contents;
    for (uint32_t T = 1; T <= 4; T++) {
      auto pipe = [&](const char* fn, uint32_t bits) { MTLFunctionConstantValues* C = [MTLFunctionConstantValues new]; bool no = false; uint32_t zero = 0; [C setConstantValue:&no type:MTLDataTypeBool atIndex:0]; [C setConstantValue:&no type:MTLDataTypeBool atIndex:1]; [C setConstantValue:&zero type:MTLDataTypeUInt atIndex:2]; [C setConstantValue:&no type:MTLDataTypeBool atIndex:3]; [C setConstantValue:&no type:MTLDataTypeBool atIndex:4]; [C setConstantValue:&T type:MTLDataTypeUInt atIndex:5]; [C setConstantValue:&bits type:MTLDataTypeUInt atIndex:6];
        id<MTLFunction> F = [L newFunctionWithName:@(fn) constantValues:C error:&e]; id<MTLComputePipelineState> p = F ? [d newComputePipelineStateWithFunction:F error:&e] : nil; if (!p) { puts(e.localizedDescription.UTF8String); exit(1); } return p; };
      id<MTLComputePipelineState> in = pipe(old ? "exp_in" : "small_in", k.gate), out = pipe(old ? "exp_out" : "small_out", k.down); double best = 1e9;
      for (int it = 0; it < 8; it++) {
        for (int l = 0; l < 40; l++) for (uint32_t i = 0; i < 8 * T; i++) { uint32_t s = rnd() % ROOM; list[(l * 64 + i) * 2] = old ? s : uint32_t(s * (k.size / 4096)); list[(l * 64 + i) * 2 + 1] = 1u << (i / 8); }
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; uint32_t zero = 0;
        for (int l = 0; l < 40; l++) { size_t li = l * 64 * 8; [en setComputePipelineState:in]; if (old) for (int i = 0; i < 6; i++) [en setBuffer:P offset:at[i] atIndex:i]; else [en setBuffer:P offset:0 atIndex:0]; [en setBuffer:X offset:0 atIndex:6]; [en setBuffer:I offset:li atIndex:7]; [en setBuffer:A offset:0 atIndex:8]; [en setBytes:&zero length:4 atIndex:9]; [en dispatchThreadgroups:MTLSizeMake(32, 8 * T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [en setComputePipelineState:out]; if (old) for (int i = 0; i < 3; i++) [en setBuffer:P offset:at[6 + i] atIndex:i]; else [en setBuffer:P offset:0 atIndex:0]; [en setBuffer:A offset:0 atIndex:3]; [en setBuffer:I offset:li atIndex:4]; [en setBuffer:Y offset:0 atIndex:5]; [en setBytes:&zero length:4 atIndex:6]; [en setBytes:&skip length:4 atIndex:7]; [en dispatchThreadgroups:MTLSizeMake(128, 8 * T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { puts(cb.error.localizedDescription.UTF8String); return 1; } best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e3); usleep(20000); }
      printf(" %6.2f", best); if (T == 4) { NSMutableData* y = [NSMutableData data]; for (int t = 0; t < 4; t++) [y appendBytes:(char*)Y.contents + (size_t(t * 8) * 8 + t) * 2048 * 4 length:8192]; [y writeToFile:@((dir + "/" + k.name + ".out").c_str()) atomically:NO]; } }
    printf("\n"); fflush(stdout); } } }
