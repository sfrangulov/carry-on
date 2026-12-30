import Metal
import Foundation
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const uint4* w [[buffer(0)]], device float4* o [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  float4 s=0; device const uint4* p=w+ulong(i)*n;
  for(uint k=0;k<n;k++){ uint4 v=p[k]; s+=float4(v&0xF)*0.5f+float4((v>>4)&0xF)+float4((v>>8)&0xF)*0.25f+float4((v>>12)&0xF)*1.5f; }
  o[i]=s; }
"""
let d=MTLCreateSystemDefaultDevice()!, q=d.makeCommandQueue()!
let ps=try! d.makeComputePipelineState(function: d.makeLibrary(source:src,options:nil).makeFunction(name:"rd")!)
let size=2<<30; let b=d.makeBuffer(length:size,options:.storageModeShared)!; memset(b.contents(),0x5A,size)
let row=4096; var n=UInt32(row/16); let o=d.makeBuffer(length:size/row*16,options:.storageModePrivate)!
func pass(_ bytes:Double)->Double{ var left=Int(bytes); let c=q.makeCommandBuffer()!, e=c.makeComputeCommandEncoder()!
 e.setComputePipelineState(ps); e.setBuffer(b,offset:0,index:0); e.setBuffer(o,offset:0,index:1); e.setBytes(&n,length:4,index:2)
 while left>0 { let t=min(left,size); e.dispatchThreads(MTLSize(width:t/row,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:64,height:1,depth:1)); left-=t }
 e.endEncoding(); c.commit(); c.waitUntilCompleted(); return c.gpuEndTime-c.gpuStartTime }
// heat BYTES_PER_PASS PASSES_PER_SECOND(0 = no pause) SECONDS
let v=CommandLine.arguments.dropFirst().map{Double($0)!}
let s0=Date(); var g=0.0,c=0
while Date().timeIntervalSince(s0)<v[2] { let t=Date(); g+=pass(v[0]); c+=1
  if v[1]>0 { let z=1/v[1]-Date().timeIntervalSince(t); if z>0 {usleep(UInt32(z*1e6))} } }
let e=Date().timeIntervalSince(s0)
print(String(format:"%.1f passes/s, %.1f ms each, %.0f GB/s, GPU busy %.0f%%",Double(c)/e,g/Double(c)*1000,v[0]*Double(c)/g/1e9,g/e*100))
