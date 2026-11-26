#include <metal_stdlib>
using namespace metal;

struct CustomParams {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  float param_a;
  float param_b;
  float time_sec;
  uint flags;
};

kernel void CSMain(
  texture2d<float, access::sample> srcTex [[texture(0)]],
  texture2d<float, access::write> dstTex [[texture(1)]],
  constant CustomParams &P [[buffer(0)]],
  uint2 gid [[thread_position_in_grid]]
) {
  if (gid.x >= P.dst_w || gid.y >= P.dst_h) return;
  constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
  float2 uv = (float2(gid) + 0.5f) / float2(P.dst_w, P.dst_h);
  float3 col = srcTex.sample(linSamp, uv).rgb;

  float luma = dot(col, float3(0.2126f, 0.7152f, 0.0722f));
  float mx = max(col.r, max(col.g, col.b));
  float mn = min(col.r, min(col.g, col.b));
  float sat = mx - mn;
  float vib = mix(0.0f, 0.45f, clamp(P.param_a, 0.0f, 1.0f)) * (1.0f - sat);
  col = mix(float3(luma), col, 1.0f + vib);

  float scan = 1.0f - clamp(P.param_b, 0.0f, 1.0f) * 0.18f * (0.5f - 0.5f * cos((float)gid.y * 3.14159265f));
  dstTex.write(float4(clamp(col * scan, 0.0f, 1.0f), 1.0f), gid);
}
