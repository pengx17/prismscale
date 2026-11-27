Texture2D<float4> srcTex : register(t0);
RWTexture2D<float4> dstTex : register(u0);
SamplerState linSamp : register(s0);

cbuffer CustomParams : register(b0) {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  float param_a;
  float param_b;
  float time_sec;
  uint flags;
};

[numthreads(16, 16, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
  if (id.x >= dst_w || id.y >= dst_h) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(dst_w, dst_h);
  float3 col = srcTex.SampleLevel(linSamp, uv, 0).rgb;

  float luma = dot(col, float3(0.2126, 0.7152, 0.0722));
  float mx = max(col.r, max(col.g, col.b));
  float mn = min(col.r, min(col.g, col.b));
  float sat = (mx - mn) / max(mx, 1e-4);
  float vib = lerp(0.0, 0.45, saturate(param_a)) * (1.0 - sat);
  col = lerp(float3(luma, luma, luma), col, 1.0 + vib);

  float scan = 1.0 - saturate(param_b) * 0.18 * (0.5 - 0.5 * cos((float)id.y * 3.14159265));
  dstTex[id.xy] = float4(max(col * scan, 0.0), 1.0);
}
