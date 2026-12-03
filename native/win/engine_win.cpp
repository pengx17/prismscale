#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11_4.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <dcomp.h>
#include <dwmapi.h>
#include <wincodec.h>
#include <roapi.h>
#include <wrl.h>
#include <wrl/event.h>
#include <wrl/wrappers/corewrappers.h>
#include <windows.foundation.h>
#include <windows.graphics.capture.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "../moonbit.h"
#include "../artcnn_hlsl.h"
#include "nvof/nvOpticalFlowD3D11.h"
#include "beauty_win.h"
#include "hud_overlay_win.h"
#include "rtx_vsr_win.h"
#include "rife_dml_win.h"

extern "C" void ps_tell_json(const char *json);
extern "C" double ps_now_ms(void);

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::Wrappers::HStringReference;

namespace {

struct ScaleConstants {
  uint32_t src_w;
  uint32_t src_h;
  uint32_t dst_w;
  uint32_t dst_h;
  float sharpness;
  float split_pos;
  uint32_t split_on;
  uint32_t algo_mode;
  float hdr_scale;
  uint32_t crop_x;
  uint32_t crop_y;
  uint32_t crop_w;
  uint32_t crop_h;
  uint32_t out_x;
  uint32_t out_y;
  uint32_t out_w;
  uint32_t out_h;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};

struct CustomConstants {
  uint32_t src_w;
  uint32_t src_h;
  uint32_t dst_w;
  uint32_t dst_h;
  float param_a;
  float param_b;
  float time_sec;
  uint32_t flags;
};

struct HdrConstants {
  uint32_t width;
  uint32_t height;
  uint32_t mode;
  float white_scale;
  uint32_t hud_x;
  uint32_t hud_y;
  uint32_t hud_w;
  uint32_t hud_h;
  uint32_t hud_on;
  float hud_alpha;
  uint32_t pad0;
  uint32_t pad1;
};

struct FlowConstants {
  uint32_t width;
  uint32_t height;
  uint32_t prev_w;
  uint32_t prev_h;
  float phase;
  float split_pos;
  uint32_t hud_protect;
  uint32_t vis_mode;
};

struct StageSpec {
  std::string kind;
  float param_a;
  float param_b;
  std::string custom_path;
};

struct LiveConfig {
  std::vector<StageSpec> stages;
  std::string scaling_mode = "auto";
  std::string fit_mode = "aspect";
  float scale_factor = 1.5f;
  std::string content_restore = "off";
  std::string fg_engine = "auto_of";
  std::string fg_mode = "adaptive";
  int fg_multiplier = 2;
  int fg_target_fps = 120;
  int fg_flow_scale = 50;
  std::string fg_quality = "balanced";
  bool fg_hud_protect = true;
  std::string capture_api = "wgc";
  std::string hdr_mode = "auto";
  std::string sync_mode = "vrr";
  int max_latency = 1;
  int delay_ms = 0;
  bool vrr_support = true;
  bool cursor_clip = false;
  bool cursor_scale = false;
  bool cursor_hide = false;
  bool cursor_decouple = true;
  int gpu_index = -1;
  int display_index = -1;
  bool crop_enabled = false;
  int crop_left = 0;
  int crop_top = 0;
  int crop_right = 0;
  int crop_bottom = 0;
  bool split_compare = false;
  float split_pos = 0.5f;
  bool draw_hud = true;
  int hud_style = 1;
  int hud_corner = 0;
  bool rtx_truehdr = false;
  bool lang_en = false;
  ps_beauty::BeautySettings beauty;
};

static const char *kHlslUpscaleSource = R"HLSL(
Texture2D<float4> srcTex : register(t0);
RWTexture2D<float4> dstTex : register(u0);
SamplerState linSamp : register(s0);

cbuffer Params : register(b0) {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  float sharpness;
  float split_pos;
  uint split_on;
  uint algo_mode;
  float hdr_scale;
  uint crop_x;
  uint crop_y;
  uint crop_w;
  uint crop_h;
  uint out_x;
  uint out_y;
  uint out_w;
  uint out_h;
  uint pad0;
  uint pad1;
  uint pad2;
};

uint eff_sw() { return (crop_w > 0u) ? crop_w : src_w; }
uint eff_sh() { return (crop_h > 0u) ? crop_h : src_h; }

float luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

float3 to_perc(float3 c) {
  float3 sdr = saturate(c);
  float3 hdr = sqrt(saturate(max(c, 0.0) / max(hdr_scale, 1.0)));
  return (hdr_scale > 1.01) ? hdr : sdr;
}

float3 from_perc(float3 s, float3 orig) {
  float3 sdr = saturate(s);
  // Preserve out-of-Rec.709 negative scRGB components and HDR highlights above SDR white.
  float3 hdr = sdr * sdr * hdr_scale + max(orig - hdr_scale, 0.0) + min(orig, 0.0);
  return (hdr_scale > 1.01) ? hdr : sdr;
}

float3 fetch_src(int2 p) {
  int2 lim = int2((int)eff_sw() - 1, (int)eff_sh() - 1);
  p = clamp(p, int2(0, 0), max(lim, int2(0, 0)));
  int2 full_p = clamp(int2((int)crop_x, (int)crop_y) + p, int2(0, 0), int2((int)src_w - 1, (int)src_h - 1));
  return srcTex.Load(int3(full_p, 0)).rgb;
}

float3 sample_src_lin(float2 uv) {
  float2 es = float2(eff_sw(), eff_sh());
  float2 inv_full = 1.0 / float2(src_w, src_h);
  float2 uv_min = (float2(crop_x, crop_y) + 0.5) * inv_full;
  float2 uv_max = (float2(crop_x, crop_y) + es - 0.5) * inv_full;
  float2 mapped = (float2(crop_x, crop_y) + uv * es) * inv_full;
  return srcTex.SampleLevel(linSamp, clamp(mapped, uv_min, max(uv_min, uv_max)), 0).rgb;
}

float3 sample_nearest(float2 uv) {
  int2 p = int2(floor(uv * float2(eff_sw(), eff_sh())));
  return fetch_src(p);
}

float3 sample_integer(uint2 dst_xy) {
  uint sw0 = eff_sw();
  uint sh0 = eff_sh();
  uint ow = (out_w > 0u) ? out_w : dst_w;
  uint oh = (out_h > 0u) ? out_h : dst_h;
  uint kx = max(1u, ow / max(1u, sw0));
  uint ky = max(1u, oh / max(1u, sh0));
  uint k = min(kx, ky);
  uint rw = sw0 * k;
  uint rh = sh0 * k;
  uint ox = out_x + ((ow > rw) ? (ow - rw) / 2 : 0);
  uint oy = out_y + ((oh > rh) ? (oh - rh) / 2 : 0);
  if (dst_xy.x < ox || dst_xy.y < oy || dst_xy.x >= ox + rw || dst_xy.y >= oy + rh) {
    return float3(0.0, 0.0, 0.0);
  }
  return fetch_src(int2((dst_xy.x - ox) / k, (dst_xy.y - oy) / k));
}

float catmull_w(float x) {
  x = abs(x);
  if (x <= 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
  if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

float3 sample_bicubic(float2 uv) {
  float2 pos = uv * float2(eff_sw(), eff_sh()) - 0.5;
  int2 base = int2(floor(pos));
  float2 f = pos - float2(base);
  float3 acc = 0.0;
  float wsum = 0.0;
  float3 cmin = float3(1e9, 1e9, 1e9);
  float3 cmax = float3(-1e9, -1e9, -1e9);
  [unroll]
  for (int y = -1; y <= 2; y++) {
    float wy = catmull_w((float)y - f.y);
    [unroll]
    for (int x = -1; x <= 2; x++) {
      float w = catmull_w((float)x - f.x) * wy;
      float3 c = fetch_src(base + int2(x, y));
      acc += c * w;
      wsum += w;
      if (x >= 0 && x <= 1 && y >= 0 && y <= 1) {
        cmin = min(cmin, c);
        cmax = max(cmax, c);
      }
    }
  }
  return clamp(acc / max(wsum, 1e-5), cmin, cmax);
}

float3 apply_cas_neighborhood(float3 center, float3 n, float3 s, float3 e, float3 w, float amount) {
  float3 cp = to_perc(center);
  float3 np = to_perc(n), sp = to_perc(s), ep = to_perc(e), wp = to_perc(w);
  float3 mn = min(cp, min(min(np, sp), min(ep, wp)));
  float3 mx = max(cp, max(max(np, sp), max(ep, wp)));
  float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
  float sh = saturate(amount);
  float peak = -lerp(0.10, 0.24, sh);
  float3 weight = amp * peak;
  float3 rcas = clamp((cp + (np + sp + ep + wp) * weight) / (1.0 + 4.0 * weight), mn, mx);
  float3 avg = 0.25 * (np + sp + ep + wp);
  float3 out_p = clamp(rcas + (rcas - avg) * (0.34 * sh), max(0.0, mn - 0.035 * sh), min(1.0, mx + 0.035 * sh));
  return from_perc(out_p, center);
}

float3 sample_fsr1(float2 uv) {
  float2 pos = uv * float2(eff_sw(), eff_sh()) - 0.5;
  int2 p = int2(floor(pos));
  float2 f = pos - float2(p);

  float3 b = fetch_src(p + int2(0, -1));
  float3 c = fetch_src(p + int2(1, -1));
  float3 e = fetch_src(p + int2(-1, 0));
  float3 f0 = fetch_src(p + int2(0, 0));
  float3 g = fetch_src(p + int2(1, 0));
  float3 h = fetch_src(p + int2(2, 0));
  float3 i = fetch_src(p + int2(-1, 1));
  float3 j = fetch_src(p + int2(0, 1));
  float3 k = fetch_src(p + int2(1, 1));
  float3 l = fetch_src(p + int2(2, 1));
  float3 n = fetch_src(p + int2(0, 2));
  float3 o = fetch_src(p + int2(1, 2));

  float lf = luma(f0), lg = luma(g), lj = luma(j), lk = luma(k);
  float gx = (lg - luma(e)) + (luma(h) - lf) + (lk - luma(i)) + (luma(l) - lj);
  float gy = (lj - luma(b)) + (luma(n) - lf) + (lk - luma(c)) + (luma(o) - lg);
  float2 dir = float2(gx, gy);
  float len = length(dir);
  float2 ndir = (len > 1e-4) ? (dir / len) : float2(1.0, 0.0);
  float aniso = saturate(len * 2.0);
  float2 stretch = float2(1.0 + aniso * 0.65, 1.0 / (1.0 + aniso * 0.65));

  float3 acc = 0.0;
  float wsum = 0.0;
  float3 mn = min(min(f0, g), min(j, k));
  float3 mx = max(max(f0, g), max(j, k));

  int2 offs[12] = {
    int2(0,-1), int2(1,-1), int2(-1,0), int2(0,0), int2(1,0), int2(2,0),
    int2(-1,1), int2(0,1), int2(1,1), int2(2,1), int2(0,2), int2(1,2)
  };
  float3 cols[12] = { b, c, e, f0, g, h, i, j, k, l, n, o };

  [unroll]
  for (int t = 0; t < 12; t++) {
    float2 d = float2(offs[t]) - f;
    float2 rot = float2(d.x * ndir.x + d.y * ndir.y, -d.x * ndir.y + d.y * ndir.x) * stretch;
    float r2 = dot(rot, rot);
    float w = exp(-1.65 * r2) * (1.0 - saturate(r2 * 0.22));
    acc += cols[t] * w;
    wsum += w;
  }
  float3 easu = clamp(acc / max(wsum, 1e-5), mn, mx);
  return apply_cas_neighborhood(easu, (b + c) * 0.5, (n + o) * 0.5, (g + k) * 0.5, (f0 + j) * 0.5, sharpness);
}

float3 sample_nis(float2 uv) {
  float2 texel = 1.0 / float2(eff_sw(), eff_sh());
  float3 base = sample_bicubic(uv);
  float3 n = sample_src_lin(uv + float2(0, -texel.y));
  float3 s = sample_src_lin(uv + float2(0,  texel.y));
  float3 e = sample_src_lin(uv + float2( texel.x, 0));
  float3 w = sample_src_lin(uv + float2(-texel.x, 0));
  float3 ne = sample_src_lin(uv + float2( texel.x, -texel.y));
  float3 sw = sample_src_lin(uv + float2(-texel.x,  texel.y));
  float3 nw = sample_src_lin(uv + float2(-texel.x, -texel.y));
  float3 se = sample_src_lin(uv + float2( texel.x,  texel.y));

  float3 bp = to_perc(base);
  float3 np = to_perc(n), sp = to_perc(s), ep = to_perc(e), wp = to_perc(w);
  float3 nep = to_perc(ne), swp = to_perc(sw), nwp = to_perc(nw), sep = to_perc(se);
  float edge_h = abs(luma(ep) - luma(wp));
  float edge_v = abs(luma(np) - luma(sp));
  float edge_d1 = abs(luma(nep) - luma(swp));
  float edge_d2 = abs(luma(nwp) - luma(sep));

  float3 dir_blur = (edge_h > edge_v) ? (ep + wp) * 0.5 : (np + sp) * 0.5;
  if (max(edge_d1, edge_d2) > max(edge_h, edge_v)) {
    dir_blur = (edge_d1 > edge_d2) ? (nep + swp) * 0.5 : (nwp + sep) * 0.5;
  }
  float3 mn = min(bp, min(min(np, sp), min(ep, wp)));
  float3 mx = max(bp, max(max(np, sp), max(ep, wp)));
  float sh = saturate(sharpness);
  float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
  float3 w_rcas = amp * (-lerp(0.10, 0.23, sh));
  float3 rcas = clamp((bp + (np + sp + ep + wp) * w_rcas) / (1.0 + 4.0 * w_rcas), mn, mx);
  float3 detail = rcas - dir_blur;
  float gain = lerp(0.22, 0.72, sh);
  float3 out_p = clamp(rcas + detail * gain, max(0.0, mn - 0.045 * sh), min(1.0, mx + 0.045 * sh));
  return from_perc(out_p, base);
}

float3 sample_sgsr(float2 uv) {
  float2 pos = uv * float2(eff_sw(), eff_sh()) - 0.5;
  int2 p = int2(floor(pos));
  float2 f = pos - float2(p);
  float3 c00 = fetch_src(p);
  float3 c10 = fetch_src(p + int2(1, 0));
  float3 c01 = fetch_src(p + int2(0, 1));
  float3 c11 = fetch_src(p + int2(1, 1));
  float l00 = luma(c00), l10 = luma(c10), l01 = luma(c01), l11 = luma(c11);
  float d_main = abs(l00 - l11);
  float d_anti = abs(l10 - l01);
  float bias = saturate((d_anti - d_main) * 4.0) - 0.5;
  float2 wf = saturate(f + bias * 0.12 * (f - 0.5));
  float3 interp = lerp(lerp(c00, c10, wf.x), lerp(c01, c11, wf.x), wf.y);
  float3 n = fetch_src(p + int2(0, -1));
  float3 s = fetch_src(p + int2(0, 2));
  float3 e = fetch_src(p + int2(2, 0));
  float3 w = fetch_src(p + int2(-1, 0));
  return apply_cas_neighborhood(interp, n, s, e, w, sharpness * 0.9);
}

float3 sample_anime4k(float2 uv) {
  float2 texel = 1.0 / float2(eff_sw(), eff_sh());
  float3 c = sample_bicubic(uv);
  float3 n = sample_src_lin(uv + float2(0, -texel.y));
  float3 s = sample_src_lin(uv + float2(0,  texel.y));
  float3 e = sample_src_lin(uv + float2( texel.x, 0));
  float3 w = sample_src_lin(uv + float2(-texel.x, 0));

  float lc = luma(c), ln = luma(n), ls = luma(s), le = luma(e), lw = luma(w);
  float gx = le - lw;
  float gy = ls - ln;
  float grad = sqrt(gx * gx + gy * gy);

  float3 darkest = min(c, min(min(n, s), min(e, w)));
  float3 lightest = max(c, max(max(n, s), max(e, w)));
  float line_mask = saturate(grad * 3.5);
  float strength = lerp(0.18, 0.58, saturate(sharpness));
  float3 pushed = (lc < 0.5 * (luma(darkest) + luma(lightest)))
    ? lerp(c, darkest, line_mask * strength)
    : lerp(c, lightest, line_mask * strength * 0.65);
  return apply_cas_neighborhood(pushed, n, s, e, w, sharpness * 0.55);
}

float3 sample_xbr(float2 uv) {
  float2 pos = uv * float2(eff_sw(), eff_sh());
  int2 p = int2(floor(pos));
  float2 f = frac(pos);

  float3 e = fetch_src(p);
  float3 b = fetch_src(p + int2(0, -1));
  float3 d = fetch_src(p + int2(-1, 0));
  float3 f1 = fetch_src(p + int2(1, 0));
  float3 h = fetch_src(p + int2(0, 1));

  float3 outc = e;
  float dist_bf = length(b - f1);
  float dist_bd = length(b - d);
  float dist_hf = length(h - f1);
  float dist_hd = length(h - d);
  float thresh = lerp(0.18, 0.08, saturate(sharpness));

  if (f.x > 0.5 && f.y < 0.5 && dist_bf < thresh && length(e - b) > thresh * 0.6) {
    if ((f.x - 0.5) + (0.5 - f.y) > 0.5) outc = lerp(e, 0.5 * (b + f1), 0.85);
  } else if (f.x < 0.5 && f.y < 0.5 && dist_bd < thresh && length(e - b) > thresh * 0.6) {
    if ((0.5 - f.x) + (0.5 - f.y) > 0.5) outc = lerp(e, 0.5 * (b + d), 0.85);
  } else if (f.x > 0.5 && f.y > 0.5 && dist_hf < thresh && length(e - h) > thresh * 0.6) {
    if ((f.x - 0.5) + (f.y - 0.5) > 0.5) outc = lerp(e, 0.5 * (h + f1), 0.85);
  } else if (f.x < 0.5 && f.y > 0.5 && dist_hd < thresh && length(e - h) > thresh * 0.6) {
    if ((0.5 - f.x) + (f.y - 0.5) > 0.5) outc = lerp(e, 0.5 * (h + d), 0.85);
  }
  return outc;
}

float3 sample_cas_only(float2 uv) {
  float2 texel = 1.0 / float2(eff_sw(), eff_sh());
  float3 c = sample_src_lin(uv);
  float3 n = sample_src_lin(uv + float2(0, -texel.y));
  float3 s = sample_src_lin(uv + float2(0,  texel.y));
  float3 e = sample_src_lin(uv + float2( texel.x, 0));
  float3 w = sample_src_lin(uv + float2(-texel.x, 0));
  return apply_cas_neighborhood(c, n, s, e, w, sharpness);
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= dst_w || id.y >= dst_h) return;
  uint mode = algo_mode & 0xFFu;
  bool stretch = (algo_mode & 0x100u) != 0u;
  uint ox = out_x;
  uint oy = out_y;
  uint ow = (out_w > 0u) ? out_w : dst_w;
  uint oh = (out_h > 0u) ? out_h : dst_h;
  if (id.x < ox || id.y < oy || id.x >= ox + ow || id.y >= oy + oh) {
    dstTex[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
    return;
  }
  float2 uv = (float2(id.x - ox, id.y - oy) + 0.5) / float2(ow, oh);
  if (out_w == 0u && mode != 1u && !stretch) {
    float src_ar = (float)eff_sw() / max(1.0, (float)eff_sh());
    float dst_ar = (float)dst_w / max(1.0, (float)dst_h);
    if (abs(src_ar - dst_ar) > 0.02) {
      float2 fit_scale = (src_ar > dst_ar) ? float2(1.0, src_ar / dst_ar) : float2(dst_ar / src_ar, 1.0);
      uv = (uv - 0.5) * fit_scale + 0.5;
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        dstTex[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
      }
    }
  }

  if (split_on != 0) {
    int sx = (int)(split_pos * (float)dst_w);
    if (abs((int)id.x - sx) <= 1) {
      dstTex[id.xy] = float4(0.22, 0.74, 0.97, 1.0);
      return;
    }
    if ((int)id.x < sx) {
      dstTex[id.xy] = float4(sample_nearest(uv), 1.0);
      return;
    }
  }

  float3 col;
  [branch]
  switch (mode) {
    case 0u: col = sample_nearest(uv); break;
    case 1u: col = sample_integer(id.xy); break;
    case 2u: {
      float2 texel = 1.0 / float2(eff_sw(), eff_sh());
      float3 bc = sample_bicubic(uv);
      float3 n = sample_src_lin(uv + float2(0, -texel.y));
      float3 s = sample_src_lin(uv + float2(0,  texel.y));
      float3 e = sample_src_lin(uv + float2( texel.x, 0));
      float3 w = sample_src_lin(uv + float2(-texel.x, 0));
      col = apply_cas_neighborhood(bc, n, s, e, w, sharpness);
      break;
    }
    case 3u: col = sample_fsr1(uv); break;
    case 4u: col = sample_nis(uv); break;
    case 5u: col = sample_sgsr(uv); break;
    case 6u: col = sample_anime4k(uv); break;
    case 7u: col = sample_xbr(uv); break;
    case 9u:
      col = (eff_sw() == ow && eff_sh() == oh) ? fetch_src(int2(id.x - ox, id.y - oy)) : sample_src_lin(uv);
      break;
    default: col = sample_cas_only(uv); break;
  }

  dstTex[id.xy] = float4(col, 1.0);
}
)HLSL";

static const char *kHlslProbeSource = R"HLSL(
Texture2D<float4> texA : register(t0);
Texture2D<float4> texB : register(t1);
RWTexture2D<float4> outA : register(u0);
RWTexture2D<float4> outB : register(u1);
SamplerState linSamp : register(s0);

cbuffer ProbeParams : register(b0) {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  float hdr_scale;
  uint has_prev;
  float split_pos;
  uint split_on;
  uint crop_x;
  uint crop_y;
  uint crop_w;
  uint crop_h;
};

uint eff_w() { return (crop_w > 0u) ? crop_w : src_w; }
uint eff_h() { return (crop_h > 0u) ? crop_h : src_h; }

float3 probe_rgb(int2 p) {
  int2 lim = int2((int)eff_w() - 1, (int)eff_h() - 1);
  p = clamp(p, int2(0, 0), max(lim, int2(0, 0)));
  int2 fp = clamp(int2((int)crop_x, (int)crop_y) + p, int2(0, 0), int2((int)src_w - 1, (int)src_h - 1));
  float3 c = texA.Load(int3(fp, 0)).rgb;
  if (hdr_scale > 1.01) {
    float3 cn = max(c, 0.0) / max(hdr_scale, 1.0);
    return sqrt(saturate(cn / (1.0 + cn * 0.25)));
  }
  return saturate(c);
}

float3 sample_crop_lin(float2 uv) {
  float2 es = float2(eff_w(), eff_h());
  float2 inv_full = 1.0 / float2(src_w, src_h);
  float2 uv_min = (float2(crop_x, crop_y) + 0.5) * inv_full;
  float2 uv_max = (float2(crop_x, crop_y) + es - 0.5) * inv_full;
  float2 mapped = (float2(crop_x, crop_y) + uv * es) * inv_full;
  return texA.SampleLevel(linSamp, clamp(mapped, uv_min, max(uv_min, uv_max)), 0).rgb;
}

float probe_y_lin(float2 uv) {
  float3 c = sample_crop_lin(uv);
  float y = dot(max(c, 0.0), float3(0.2126, 0.7152, 0.0722));
  if (hdr_scale > 1.01 && (has_prev & 4u) == 0u) {
    float yn = y / max(hdr_scale, 1.0);
    return sqrt(saturate(yn / (1.0 + yn * 0.25)));
  }
  return saturate(y);
}

groupshared float4 g_acc[256];

[numthreads(16, 16, 1)]
void CSDedupTile(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
  float2 tile_sz = 1.0 / 16.0;
  float2 base_uv = float2(gtid.xy) * tile_sz;
  float2 sub = tile_sz * 0.5;
  float2 es = float2(eff_w(), eff_h());
  float tile_max = 0.0;
  float tile_ch = 0.0;
  float tile_sum = 0.0;

  [unroll]
  for (int sy = 0; sy < 2; sy++) {
    [unroll]
    for (int sx = 0; sx < 2; sx++) {
      float2 uv = base_uv + (float2((float)sx, (float)sy) + 0.5) * sub;
      int2 p = int2(uv * es);
      float3 cur = probe_rgb(p);
      uint2 tc = uint2(gtid.x * 2u + (uint)sx, gtid.y * 2u + (uint)sy);
      outA[tc] = float4(cur, 1.0);
      if (has_prev != 0) {
        float3 prev = texB.Load(int3(tc, 0)).rgb;
        float d = length(cur - prev);
        tile_max = max(tile_max, d);
        if (d > 0.015) tile_ch += 1.0;
        tile_sum += d;
      }
    }
  }
  g_acc[gidx] = float4(tile_max, tile_ch, tile_sum, 0.0);
  GroupMemoryBarrierWithGroupSync();

  if (gidx == 0) {
    float max_d = 0.0, tot_ch = 0.0, tot_sum = 0.0;
    for (uint i = 0; i < 256; i++) {
      float4 v = g_acc[i];
      max_d = max(max_d, v.x);
      tot_ch += v.y;
      tot_sum += v.z;
    }
    outB[uint2(0, 0)] = float4(max_d, tot_ch / 1024.0, tot_sum / 1024.0, 0.0);
  }
}

[numthreads(16, 16, 1)]
void CSPreDown(uint3 id : SV_DispatchThreadID) {
  if (id.x >= dst_w || id.y >= dst_h) return;
  float3 c;
  if (eff_w() == dst_w && eff_h() == dst_h) {
    int2 p = clamp(int2((int)crop_x + (int)id.x, (int)crop_y + (int)id.y), int2(0, 0), int2((int)src_w - 1, (int)src_h - 1));
    c = texA.Load(int3(p, 0)).rgb;
  } else {
    float2 inv = 1.0 / float2(dst_w, dst_h);
    float2 uv = (float2(id.xy) + 0.5) * inv;
    float2 q = inv * 0.25;
    c = 0.25 * (
      sample_crop_lin(saturate(uv + float2(-q.x, -q.y))) +
      sample_crop_lin(saturate(uv + float2( q.x, -q.y))) +
      sample_crop_lin(saturate(uv + float2(-q.x,  q.y))) +
      sample_crop_lin(saturate(uv + float2( q.x,  q.y))));
  }
  if (has_prev != 0u) {
    c = pow(saturate(max(c, 0.0) / max(hdr_scale, 1.0)), 1.0 / 2.2);
  }
  outA[id.xy] = float4(c, 1.0);
}

[numthreads(16, 16, 1)]
void CSNativeDetailMerge(uint3 id : SV_DispatchThreadID) {
  if (id.x >= dst_w || id.y >= dst_h) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(dst_w, dst_h);
  float3 orig = sample_crop_lin(uv);
  bool orig_to_hdr = ((has_prev & 4u) != 0u);
  float3 orig_out = orig_to_hdr ? (pow(saturate(orig), 2.2) * max(hdr_scale, 1.0)) : orig;
  if (split_on != 0) {
    int sx = (int)(split_pos * (float)dst_w);
    if (abs((int)id.x - sx) <= 1) {
      float3 bar = orig_to_hdr ? (pow(float3(0.22, 0.74, 0.97), 2.2) * max(hdr_scale, 1.0)) : float3(0.22, 0.74, 0.97);
      outA[id.xy] = float4(bar, 1.0);
      return;
    }
    if ((int)id.x < sx) { outA[id.xy] = float4(orig_out, 1.0); return; }
  }
  float3 up = texB.Load(int3(id.xy, 0)).rgb;
  float native_m = 0.0;
  if ((has_prev & 2u) == 0u) {
    float2 texel = 1.0 / float2(eff_w(), eff_h());
    float yc = probe_y_lin(uv);
    float yl = probe_y_lin(uv + float2(-texel.x, 0.0)), yr = probe_y_lin(uv + float2(texel.x, 0.0));
    float yu = probe_y_lin(uv + float2(0.0, -texel.y)), yd = probe_y_lin(uv + float2(0.0, texel.y));
    float g1 = max(max(abs(yr - yc), abs(yc - yl)), max(abs(yd - yc), abs(yc - yu)));
    float g4x = abs(probe_y_lin(uv + float2(2.0 * texel.x, 0.0)) - probe_y_lin(uv + float2(-2.0 * texel.x, 0.0)));
    float g4y = abs(probe_y_lin(uv + float2(0.0, 2.0 * texel.y)) - probe_y_lin(uv + float2(0.0, -2.0 * texel.y)));
    float g4 = max(g4x, g4y);
    float r14 = g1 / max(g4, 1e-4);
    native_m = smoothstep(0.055, 0.12, g1) * smoothstep(0.56, 0.78, r14);
  }
  outA[id.xy] = float4(lerp(up, orig_out, native_m), 1.0);
}

groupshared float4 g_vp0[256];
groupshared float4 g_vp1[256];

[numthreads(16, 16, 1)]
void CSVideoPeriodicity(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
  int ew = (int)eff_w();
  int eh = (int)eff_h();
  int x_start = (int)((0.12 + 0.76 * ((float)gtid.x + 0.5) / 16.0) * (float)ew);
  int y_start = (int)((0.12 + 0.76 * ((float)gtid.y + 0.5) / 16.0) * (float)eh);
  x_start = max(6, min(ew - 26, (x_start / 6) * 6));
  y_start = max(6, min(eh - 26, (y_start / 6) * 6));

  float yv[22];
  float d2[20];
  float d3e = 0.0, d3o = 0.0, p3_0 = 0.0, p3_1 = 0.0, p3_2 = 0.0, act = 0.0;

  // Evaluate both horizontal and vertical 18-px strips aligned to multiple of 6.
  [unroll]
  for (int axis = 0; axis < 2; axis++) {
    float ymin = 1e9, ymax = -1e9;
    [unroll]
    for (int i = 0; i < 22; i++) {
      int2 pos = (axis == 0) ? int2(x_start + i - 1, y_start) : int2(x_start, y_start + i - 1);
      float3 c = probe_rgb(pos);
      float y = dot(c, float3(0.2126, 0.7152, 0.0722));
      yv[i] = y;
      ymin = min(ymin, y);
      ymax = max(ymax, y);
    }
    if (ymax - ymin > 0.025) {
      act += 18.0;
      // d2[k] corresponds to coordinate (start + k), which is even for k=0,2,4... and mod-3 aligned for k=0,3,6...
      [unroll]
      for (int k = 0; k < 20; k++) {
        d2[k] = yv[k + 2] - 2.0 * yv[k + 1] + yv[k];
      }
      // For 2x half-pixel bilinear/bicubic/lanczos: d2[2m+1] == d2[2m] => |d2[2m+1]-d2[2m]| ~= 0 (d3e << d3o).
      [unroll]
      for (int k = 0; k < 18; k++) {
        float ad3 = abs(d2[k + 1] - d2[k]);
        if ((k & 1) == 0) d3e += ad3; else d3o += ad3;
        float ad2 = abs(d2[k]);
        int m3 = k % 3;
        if (m3 == 0) p3_0 += ad2;
        else if (m3 == 1) p3_1 += ad2;
        else p3_2 += ad2;
      }
    }
  }

  g_vp0[gidx] = float4(d3e, d3o, act, 0.0);
  g_vp1[gidx] = float4(p3_0, p3_1, p3_2, 0.0);
  GroupMemoryBarrierWithGroupSync();

  if (gidx == 0) {
    float td3e = 0.0, td3o = 0.0, tact = 0.0, t0 = 0.0, t1 = 0.0, t2 = 0.0;
    for (uint i = 0; i < 256u; i++) {
      float4 a = g_vp0[i];
      float4 b = g_vp1[i];
      td3e += a.x; td3o += a.y; tact += a.z;
      t0 += b.x; t1 += b.y; t2 += b.z;
    }
    float mean_d3 = (td3e + td3o) / max(tact, 1.0);
    float d3_p2 = (td3o - td3e) / max(0.5 * (td3o + td3e), 1e-4);
    float mean_d2 = (t0 + t1 + t2) / 3.0;
    float d2_p3 = (max(t0, max(t1, t2)) - min(t0, min(t1, t2))) / max(mean_d2, 1e-4);
    outB[uint2(0, 0)] = float4(d3_p2, d2_p3, mean_d3, tact);
  }
}
)HLSL";

struct ProbeResult {
  float max_tile_diff = 1.0f;
  float changed_ratio = 1.0f;
  float mean_diff = 1.0f;
  bool valid = false;
};

struct FrameProbePipeline {
  static constexpr int kRingSize = 3;
  struct ProbeCB {
    uint32_t src_w, src_h, dst_w, dst_h;
    float hdr_scale;
    uint32_t has_prev;
    float split_pos;
    uint32_t split_on;
    uint32_t crop_x, crop_y, crop_w, crop_h;
  };

  ComPtr<ID3D11ComputeShader> cs_dedup, cs_predown, cs_merge, cs_vidper;
  ComPtr<ID3D11Buffer> cb;
  ComPtr<ID3D11Texture2D> thumb_prev_tex, thumb_curr_tex, stats_tex, stats_stage[kRingSize], vidper_stage;
  ComPtr<ID3D11ShaderResourceView> thumb_prev_srv;
  ComPtr<ID3D11UnorderedAccessView> thumb_curr_uav, stats_uav;
  ComPtr<ID3D11Texture2D> down_tex;
  ComPtr<ID3D11ShaderResourceView> down_srv;
  ComPtr<ID3D11UnorderedAccessView> down_uav;
  uint32_t down_w = 0, down_h = 0;
  DXGI_FORMAT down_fmt = DXGI_FORMAT_UNKNOWN;
  int ring_idx = 0;
  bool ready = false;
  bool has_prev_thumb = false;

  bool init(ID3D11Device *dev) {
    if (ready) return true;
    static std::mutex mu;
    static std::vector<std::vector<uint8_t>> mem_blobs;
    std::vector<std::vector<uint8_t>> blobs;
    auto cache_path = []() -> std::wstring {
      wchar_t base[MAX_PATH] = {};
      DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
      if (n == 0 || n >= MAX_PATH) return L"";
      std::wstring dir = std::wstring(base) + L"\\PrismScale";
      CreateDirectoryW(dir.c_str(), nullptr);
      return dir + L"\\prism_probe_v6.cso";
    };
    {
      std::lock_guard<std::mutex> lk(mu);
      if (mem_blobs.size() == 4u) {
        blobs = mem_blobs;
      } else {
        std::wstring p = cache_path();
        FILE *f = p.empty() ? nullptr : _wfopen(p.c_str(), L"rb");
        if (f) {
          uint32_t magic = 0, cnt = 0;
          bool ok = (fread(&magic, 4, 1, f) == 1 && magic == 0x36425250u && fread(&cnt, 4, 1, f) == 1 && cnt == 4u);
          if (ok) {
            blobs.resize(4u);
            for (int i = 0; i < 4; i++) {
              uint32_t sz = 0;
              if (fread(&sz, 4, 1, f) != 1 || sz == 0 || sz > 2u * 1024u * 1024u) { ok = false; break; }
              blobs[i].resize(sz);
              if (fread(blobs[i].data(), 1, sz, f) != sz) { ok = false; break; }
            }
          }
          fclose(f);
          if (ok) mem_blobs = blobs; else blobs.clear();
        }
      }
    }
    if (blobs.size() != 4u) {
      const char *entries[4] = { "CSDedupTile", "CSPreDown", "CSNativeDetailMerge", "CSVideoPeriodicity" };
      blobs.resize(4u);
      for (int i = 0; i < 4; i++) {
        ComPtr<ID3DBlob> b, err;
        if (FAILED(D3DCompile(kHlslProbeSource, strlen(kHlslProbeSource), "prism_probe.hlsl", nullptr, nullptr, entries[i], "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &b, &err))) {
          if (err && err->GetBufferPointer()) fprintf(stderr, "Probe D3DCompile(%s): %.*s\n", entries[i], (int)err->GetBufferSize(), (const char *)err->GetBufferPointer());
          return false;
        }
        const uint8_t *bp = (const uint8_t *)b->GetBufferPointer();
        blobs[i].assign(bp, bp + b->GetBufferSize());
      }
      std::lock_guard<std::mutex> lk(mu);
      mem_blobs = blobs;
      std::wstring p = cache_path();
      if (!p.empty()) {
        std::wstring tmp = p + L".tmp";
        FILE *f = _wfopen(tmp.c_str(), L"wb");
        if (f) {
          uint32_t magic = 0x36425250u, cnt = 4u;
          fwrite(&magic, 4, 1, f);
          fwrite(&cnt, 4, 1, f);
          for (int i = 0; i < 4; i++) {
            uint32_t sz = (uint32_t)blobs[i].size();
            fwrite(&sz, 4, 1, f);
            fwrite(blobs[i].data(), 1, sz, f);
          }
          fclose(f);
          MoveFileExW(tmp.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING);
        }
      }
    }
    if (FAILED(dev->CreateComputeShader(blobs[0].data(), blobs[0].size(), nullptr, &cs_dedup))) return false;
    if (FAILED(dev->CreateComputeShader(blobs[1].data(), blobs[1].size(), nullptr, &cs_predown))) return false;
    if (FAILED(dev->CreateComputeShader(blobs[2].data(), blobs[2].size(), nullptr, &cs_merge))) return false;
    if (FAILED(dev->CreateComputeShader(blobs[3].data(), blobs[3].size(), nullptr, &cs_vidper))) return false;

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(ProbeCB);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb))) return false;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = 32; td.Height = 32; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &thumb_prev_tex))) return false;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &thumb_curr_tex))) return false;
    if (FAILED(dev->CreateShaderResourceView(thumb_prev_tex.Get(), nullptr, &thumb_prev_srv))) return false;
    if (FAILED(dev->CreateUnorderedAccessView(thumb_curr_tex.Get(), nullptr, &thumb_curr_uav))) return false;

    td.Width = 1; td.Height = 1;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &stats_tex))) return false;
    if (FAILED(dev->CreateUnorderedAccessView(stats_tex.Get(), nullptr, &stats_uav))) return false;
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    for (int i = 0; i < kRingSize; i++) {
      if (FAILED(dev->CreateTexture2D(&td, nullptr, &stats_stage[i]))) return false;
    }
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &vidper_stage))) return false;

    ready = true;
    return true;
  }

  int submit_dedup(
    ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *src_srv,
    uint32_t sw, uint32_t sh, uint32_t cx, uint32_t cy, uint32_t cw, uint32_t ch, float hscale
  ) {
    if (!ready || !src_srv) return -1;
    int slot = ring_idx;
    ring_idx = (ring_idx + 1) % kRingSize;
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      ProbeCB p = { sw, sh, 32u, 32u, hscale, has_prev_thumb ? 1u : 0u, 0.5f, 0u, cx, cy, cw, ch };
      memcpy(m.pData, &p, sizeof p);
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetShader(cs_dedup.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ID3D11ShaderResourceView *srvs[2] = { src_srv, thumb_prev_srv.Get() };
    ID3D11UnorderedAccessView *uavs[2] = { thumb_curr_uav.Get(), stats_uav.Get() };
    ctx->CSSetShaderResources(0, 2, srvs);
    ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    ctx->Dispatch(1, 1, 1);
    ID3D11ShaderResourceView *ns[2] = { nullptr, nullptr };
    ID3D11UnorderedAccessView *nu[2] = { nullptr, nullptr };
    ctx->CSSetShaderResources(0, 2, ns);
    ctx->CSSetUnorderedAccessViews(0, 2, nu, nullptr);
    ctx->CopyResource(stats_stage[slot].Get(), stats_tex.Get());
    return slot;
  }

  bool poll_dedup(ID3D11DeviceContext *ctx, int slot, ProbeResult &out) {
    if (!ready || slot < 0 || slot >= kRingSize) return false;
    D3D11_MAPPED_SUBRESOURCE sm = {};
    HRESULT hr = ctx->Map(stats_stage[slot].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &sm);
    if (hr == DXGI_ERROR_WAS_STILL_DRAWING || FAILED(hr)) return false;
    const float *fp = (const float *)sm.pData;
    out.max_tile_diff = has_prev_thumb ? fp[0] : 1.0f;
    out.changed_ratio = has_prev_thumb ? fp[1] : 1.0f;
    out.mean_diff = has_prev_thumb ? fp[2] : 1.0f;
    out.valid = true;
    ctx->Unmap(stats_stage[slot].Get(), 0);
    return true;
  }

  void accept_thumb(ID3D11DeviceContext *ctx) {
    if (!ready) return;
    ctx->CopyResource(thumb_prev_tex.Get(), thumb_curr_tex.Get());
    has_prev_thumb = true;
  }

  ID3D11ShaderResourceView *run_predown(
    ID3D11Device *dev, ID3D11DeviceContext *ctx, ID3D11SamplerState *samp,
    ID3D11ShaderResourceView *src_srv, uint32_t sw, uint32_t sh,
    uint32_t cx, uint32_t cy, uint32_t cw, uint32_t ch,
    uint32_t ew, uint32_t eh, DXGI_FORMAT fmt,
    float hdr_scale = 1.0f, bool encode_g22 = false
  ) {
    if (!ready || !src_srv) return nullptr;
    if (down_w != ew || down_h != eh || down_fmt != fmt || !down_tex) {
      down_tex.Reset(); down_srv.Reset(); down_uav.Reset();
      D3D11_TEXTURE2D_DESC td = {};
      td.Width = ew; td.Height = eh; td.MipLevels = 1; td.ArraySize = 1;
      td.Format = fmt; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_DEFAULT;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      if (FAILED(dev->CreateTexture2D(&td, nullptr, &down_tex))) return nullptr;
      if (FAILED(dev->CreateShaderResourceView(down_tex.Get(), nullptr, &down_srv))) return nullptr;
      if (FAILED(dev->CreateUnorderedAccessView(down_tex.Get(), nullptr, &down_uav))) return nullptr;
      down_w = ew; down_h = eh; down_fmt = fmt;
    }
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      ProbeCB p = { sw, sh, ew, eh, hdr_scale, encode_g22 ? 1u : 0u, 0.5f, 0u, cx, cy, cw, ch };
      memcpy(m.pData, &p, sizeof p);
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetShader(cs_predown.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, &samp);
    ctx->CSSetShaderResources(0, 1, &src_srv);
    ctx->CSSetUnorderedAccessViews(0, 1, down_uav.GetAddressOf(), nullptr);
    ctx->Dispatch((ew + 15) / 16, (eh + 15) / 16, 1);
    ID3D11ShaderResourceView *ns = nullptr;
    ID3D11UnorderedAccessView *nu = nullptr;
    ctx->CSSetShaderResources(0, 1, &ns);
    ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
    return down_srv.Get();
  }

  void run_native_merge(
    ID3D11DeviceContext *ctx, ID3D11SamplerState *samp,
    ID3D11ShaderResourceView *orig_srv, ID3D11ShaderResourceView *up_srv, ID3D11UnorderedAccessView *out_uav,
    uint32_t sw, uint32_t sh, uint32_t cx, uint32_t cy, uint32_t cw, uint32_t ch,
    uint32_t dw, uint32_t dh, float hscale, bool split_on, float split_pos, bool pure_split = false, bool orig_sdr_to_hdr = false
  ) {
    if (!ready || !orig_srv || !up_srv || !out_uav) return;
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      uint32_t flags = (pure_split ? 2u : 0u) | (orig_sdr_to_hdr ? 4u : 0u);
      ProbeCB p = { sw, sh, dw, dh, hscale, flags, split_pos, split_on ? 1u : 0u, cx, cy, cw, ch };
      memcpy(m.pData, &p, sizeof p);
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetShader(cs_merge.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, &samp);
    ID3D11ShaderResourceView *srvs[2] = { orig_srv, up_srv };
    ctx->CSSetShaderResources(0, 2, srvs);
    ctx->CSSetUnorderedAccessViews(0, 1, &out_uav, nullptr);
    ctx->Dispatch((dw + 15) / 16, (dh + 15) / 16, 1);
    ID3D11ShaderResourceView *ns[2] = { nullptr, nullptr };
    ID3D11UnorderedAccessView *nu = nullptr;
    ctx->CSSetShaderResources(0, 2, ns);
    ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
  }

  int probe_video_periodicity_tier(
    ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *src_srv,
    uint32_t sw, uint32_t sh, uint32_t cx, uint32_t cy, uint32_t cw, uint32_t ch,
    float hscale, float *out_g1p2 = nullptr, float *out_d2p3 = nullptr
  ) {
    if (out_g1p2) *out_g1p2 = 0.0f;
    if (out_d2p3) *out_d2p3 = 0.0f;
    if (!ready || !cs_vidper || !src_srv || cw < 1280u || ch < 720u) return 0;
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      ProbeCB p = { sw, sh, 1u, 1u, hscale, 0u, 0.5f, 0u, cx, cy, cw, ch };
      memcpy(m.pData, &p, sizeof p);
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetShader(cs_vidper.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetShaderResources(0, 1, &src_srv);
    ID3D11UnorderedAccessView *uavs[2] = { nullptr, stats_uav.Get() };
    ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    ctx->Dispatch(1, 1, 1);
    ID3D11ShaderResourceView *ns = nullptr;
    ID3D11UnorderedAccessView *nu[2] = { nullptr, nullptr };
    ctx->CSSetShaderResources(0, 1, &ns);
    ctx->CSSetUnorderedAccessViews(0, 2, nu, nullptr);
    ctx->CopyResource(vidper_stage.Get(), stats_tex.Get());
    D3D11_MAPPED_SUBRESOURCE sm = {};
    if (FAILED(ctx->Map(vidper_stage.Get(), 0, D3D11_MAP_READ, 0, &sm))) return 0;
    const float *fp = (const float *)sm.pData;
    float d3_p2 = fp[0], d2_p3 = fp[1], mean_d3 = fp[2], tact = fp[3];
    ctx->Unmap(vidper_stage.Get(), 0);
    if (out_g1p2) *out_g1p2 = d3_p2;
    if (out_d2p3) *out_d2p3 = d2_p3;
    if (tact < 512.0f || mean_d3 < 0.002f) return 0;
    if (d2_p3 >= 0.38f) return 2;
    if (d3_p2 >= 0.35f) return 1;
    return 0;
  }
};

static const char *kHlslHdrNormalizeSource = R"HLSL(
Texture2D<float4> srcTex : register(t0);
Texture2D<float4> hudTex : register(t1);
RWTexture2D<float4> dstTex : register(u0);

cbuffer HdrParams : register(b0) {
  uint width;
  uint height;
  uint mode;
  float white_scale;
  uint hud_x;
  uint hud_y;
  uint hud_w;
  uint hud_h;
  uint hud_on;
  float hud_alpha;
  uint pad0;
  uint pad1;
};

float3 srgb_to_linear(float3 c) {
  c = max(c, 0.0);
  float3 lo = c / 12.92;
  float3 hi = pow((c + 0.055) / 1.055, 2.4);
  return (c <= 0.04045) ? lo : hi;
}

float4 apply_hdr_norm(float3 col) {
  if (mode == 3) {
    return float4(clamp(col, -2.0, 100.0), 1.0);
  }
  if (mode == 2) {
    return float4(saturate(col), 1.0);
  }
  float3 lin = srgb_to_linear(saturate(col));
  float3 scrgb = lin * max(white_scale, 1.0);
  if (mode == 1) {
    scrgb = scrgb / (1.0 + 0.06 * scrgb);
  }
  return float4(scrgb, 1.0);
}

float4 composite_gpu_hud(float4 base_col, uint2 xy) {
  if (hud_on == 0u || xy.x < hud_x || xy.y < hud_y || xy.x >= hud_x + hud_w || xy.y >= hud_y + hud_h) {
    return base_col;
  }
  float4 h = hudTex.Load(int3(xy.x - hud_x, xy.y - hud_y, 0));
  float a = saturate(h.a * hud_alpha);
  if (a <= 0.001) return base_col;
  float3 h_rgb = h.rgb / max(h.a, 1e-4);
  if (mode != 2u) {
    h_rgb = srgb_to_linear(saturate(h_rgb)) * max(white_scale, 1.0) * 0.72;
  }
  return float4(base_col.rgb * (1.0 - a) + h_rgb * a, 1.0);
}

[numthreads(16, 16, 1)]
void CSHdrNorm(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float4 c = apply_hdr_norm(srcTex.Load(int3(id.xy, 0)).rgb);
  dstTex[id.xy] = composite_gpu_hud(c, id.xy);
}

struct VsOut {
  float4 pos : SV_Position;
};

VsOut VSFullScreen(uint vid : SV_VertexID) {
  VsOut o;
  float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
  o.pos = float4(p, 0.0, 1.0);
  return o;
}

float4 PSPresent(VsOut inp) : SV_Target {
  uint2 xy = uint2(inp.pos.xy);
  float4 c = apply_hdr_norm(srcTex.Load(int3(xy, 0)).rgb);
  return composite_gpu_hud(c, xy);
}

RWTexture2D<float> lumaOut : register(u1);

[numthreads(1, 1, 1)]
void CSHudLuma(uint3 id : SV_DispatchThreadID) {
  if (hud_on == 0u || hud_w == 0u || hud_h == 0u) return;
  float acc = 0.0;
  [unroll]
  for (uint iy = 0u; iy < 4u; iy++) {
    uint sy = min(height - 1u, hud_y + (hud_h * (iy * 2u + 1u)) / 8u);
    [unroll]
    for (uint ix = 0u; ix < 8u; ix++) {
      uint sx = min(width - 1u, hud_x + (hud_w * (ix * 2u + 1u)) / 16u);
      float3 rgb = srcTex.Load(int3(sx, sy, 0)).rgb;
      float3 sdr = (mode == 3u) ? pow(saturate(max(rgb, 0.0) / max(white_scale, 1.0)), 1.0 / 2.2) : saturate(rgb);
      acc += dot(sdr, float3(0.2126, 0.7152, 0.0722));
    }
  }
  lumaOut[uint2(0, 0)] = acc * (1.0 / 32.0);
}
)HLSL";

struct PresentBlitPipeline {
  ComPtr<ID3D11VertexShader> vs;
  ComPtr<ID3D11PixelShader> ps;
  ComPtr<ID3D11ComputeShader> cs_luma;
  ComPtr<ID3D11Texture2D> luma_tex, luma_stage[2];
  ComPtr<ID3D11UnorderedAccessView> luma_uav;
  ComPtr<ID3D11RasterizerState> rs;
  ComPtr<ID3D11BlendState> bs;
  int luma_slot = 0;
  bool luma_primed = false;
  float last_luma = 0.15f;
  bool dark_ink = false;
  bool ready = false;

  bool init(ID3D11Device *dev) {
    if (ready) return true;
    ComPtr<ID3DBlob> vb, pb, lb, err;
    if (FAILED(D3DCompile(kHlslHdrNormalizeSource, strlen(kHlslHdrNormalizeSource), "present_blit.hlsl", nullptr, nullptr, "VSFullScreen", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &vb, &err))) return false;
    if (FAILED(D3DCompile(kHlslHdrNormalizeSource, strlen(kHlslHdrNormalizeSource), "present_blit.hlsl", nullptr, nullptr, "PSPresent", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &pb, &err))) return false;
    if (FAILED(dev->CreateVertexShader(vb->GetBufferPointer(), vb->GetBufferSize(), nullptr, &vs))) return false;
    if (FAILED(dev->CreatePixelShader(pb->GetBufferPointer(), pb->GetBufferSize(), nullptr, &ps))) return false;
    if (SUCCEEDED(D3DCompile(kHlslHdrNormalizeSource, strlen(kHlslHdrNormalizeSource), "present_blit.hlsl", nullptr, nullptr, "CSHudLuma", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &lb, &err))) {
      if (SUCCEEDED(dev->CreateComputeShader(lb->GetBufferPointer(), lb->GetBufferSize(), nullptr, &cs_luma))) {
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = 1; td.Height = 1; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R32_FLOAT; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        if (SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &luma_tex))) {
          dev->CreateUnorderedAccessView(luma_tex.Get(), nullptr, &luma_uav);
        }
        td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        dev->CreateTexture2D(&td, nullptr, &luma_stage[0]);
        dev->CreateTexture2D(&td, nullptr, &luma_stage[1]);
      }
    }
    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = FALSE;
    dev->CreateRasterizerState(&rd, &rs);
    D3D11_BLEND_DESC bd = {};
    bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev->CreateBlendState(&bd, &bs);
    ready = true;
    return true;
  }

  void sample_hud_luma(ID3D11DeviceContext *ctx, ID3D11Buffer *cb_hdr, ID3D11ShaderResourceView *src_s) {
    if (!cs_luma || !luma_uav || !luma_stage[0] || !luma_stage[1] || !src_s) return;
    int wi = luma_slot;
    int ri = 1 - luma_slot;
    ctx->CSSetShader(cs_luma.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, &cb_hdr);
    ctx->CSSetShaderResources(0, 1, &src_s);
    ID3D11UnorderedAccessView *uavs[2] = { nullptr, luma_uav.Get() };
    ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    ctx->Dispatch(1, 1, 1);
    ID3D11UnorderedAccessView *nu[2] = { nullptr, nullptr };
    ID3D11ShaderResourceView *ns = nullptr;
    ctx->CSSetUnorderedAccessViews(0, 2, nu, nullptr);
    ctx->CSSetShaderResources(0, 1, &ns);
    ctx->CopyResource(luma_stage[wi].Get(), luma_tex.Get());
    luma_slot = ri;
    if (!luma_primed) {
      luma_primed = true;
      return;
    }
    D3D11_MAPPED_SUBRESOURCE rm = {};
    if (SUCCEEDED(ctx->Map(luma_stage[ri].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &rm))) {
      float lv = *(const float *)rm.pData;
      ctx->Unmap(luma_stage[ri].Get(), 0);
      if (lv >= 0.0f && lv <= 1.0f) {
        last_luma = lv;
        if (!dark_ink && lv > 0.60f) dark_ink = true;
        else if (dark_ink && lv < 0.46f) dark_ink = false;
      }
    }
  }

  void draw_to_backbuffer(
    ID3D11DeviceContext *ctx, ID3D11RenderTargetView *rtv,
    ID3D11Buffer *cb_hdr, ID3D11ShaderResourceView *src_s,
    ID3D11ShaderResourceView *hud_s,
    uint32_t dst_w, uint32_t dst_h
  ) {
    if (!ready || !rtv || !src_s) return;
    D3D11_VIEWPORT vp = { 0.0f, 0.0f, (float)dst_w, (float)dst_h, 0.0f, 1.0f };
    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->RSSetState(rs.Get());
    ctx->RSSetViewports(1, &vp);
    float bf[4] = { 0, 0, 0, 0 };
    ctx->OMSetBlendState(bs.Get(), bf, 0xFFFFFFFFu);
    ctx->OMSetRenderTargets(1, &rtv, nullptr);
    ctx->VSSetShader(vs.Get(), nullptr, 0);
    ctx->PSSetShader(ps.Get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, &cb_hdr);
    ID3D11ShaderResourceView *srvs[2] = { src_s, hud_s };
    ctx->PSSetShaderResources(0, 2, srvs);
    ctx->Draw(3, 0);
    ID3D11ShaderResourceView *ns[2] = { nullptr, nullptr };
    ID3D11RenderTargetView *nr = nullptr;
    ctx->PSSetShaderResources(0, 2, ns);
    ctx->OMSetRenderTargets(1, &nr, nullptr);
  }
};

static const char *kHlslQaRecSource = R"HLSL(
Texture2D<float4> origTex : register(t0);
Texture2D<float4> outTex  : register(t1);
RWTexture2D<float4> recTex : register(u0);
SamplerState linSamp : register(s0);

cbuffer QaRecParams : register(b0) {
  uint rec_w; uint rec_h; uint src_w; uint src_h;
  uint dst_w; uint dst_h; uint flags; float inv_white;
  float crop_u0; float crop_v0; float crop_u1; float crop_v1;
};

float3 rec_to_srgb(float3 c, bool is_fp16) {
  if (!is_fp16) return saturate(c);
  return pow(saturate(max(c, 0.0) * inv_white), 1.0 / 2.2);
}

[numthreads(16, 16, 1)]
void CSQaRec(uint3 id : SV_DispatchThreadID) {
  if (id.x >= rec_w || id.y >= rec_h) return;
  uint hw = rec_w >> 1;
  bool wipe = (flags & 8u) != 0u;
  if (abs((int)id.x - (int)hw) <= 1) {
    recTex[id.xy] = float4(0.24, 0.80, 1.0, 1.0);
    return;
  }
  bool is_right = (id.x >= hw);
  float2 luv = wipe
    ? float2(((float)id.x + 0.5) / (float)rec_w, ((float)id.y + 0.5) / (float)rec_h)
    : float2(((float)(is_right ? (id.x - hw) : id.x) + 0.5) / (float)hw, ((float)id.y + 0.5) / (float)rec_h);
  float2 duv = float2(lerp(crop_u0, crop_u1, luv.x), lerp(crop_v0, crop_v1, luv.y));
  if (is_right) {
    float3 c = outTex.SampleLevel(linSamp, duv, 0).rgb;
    recTex[id.xy] = float4(rec_to_srgb(c, (flags & 2u) != 0u), 1.0);
    return;
  }
  float2 suv = duv;
  if ((flags & 4u) == 0u) {
    float src_ar = (float)src_w / max(1.0, (float)src_h);
    float dst_ar = (float)dst_w / max(1.0, (float)dst_h);
    if (abs(src_ar - dst_ar) > 0.02) {
      float2 fit_scale = (src_ar > dst_ar) ? float2(1.0, src_ar / dst_ar) : float2(dst_ar / src_ar, 1.0);
      suv = (suv - 0.5) * fit_scale + 0.5;
      if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        recTex[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
      }
    }
  }
  float3 c = origTex.SampleLevel(linSamp, suv, 0).rgb;
  recTex[id.xy] = float4(rec_to_srgb(c, (flags & 1u) != 0u), 1.0);
}
)HLSL";

static const char *kHlslFlowSource = R"HLSL(
Texture2D<float4> tex0 : register(t0);
Texture2D<float4> tex1 : register(t1);
Texture2D<float4> tex2 : register(t2);
Texture2D<float4> tex3 : register(t3);
Texture2D<float4> tex4 : register(t4);
Texture2D<float4> tex5 : register(t5);
Texture2D<uint> utex0 : register(t6);
Texture2D<uint> utex1 : register(t7);
RWTexture2D<float4> outTex : register(u0);
RWTexture2D<float4> outAux : register(u1);
RWTexture2D<uint> outU0 : register(u2);
RWTexture2D<uint> outU1 : register(u3);
SamplerState linSamp : register(s0);

cbuffer FlowParams : register(b0) {
  uint width;
  uint height;
  uint prev_w;
  uint prev_h;
  float phase;
  float split_pos;
  uint hud_protect;
  uint vis_mode;
};

float luma3(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

float3 load_clamped(Texture2D<float4> t, int2 p, uint w, uint h) {
  p = clamp(p, int2(0, 0), int2((int)w - 1, (int)h - 1));
  return t.Load(int3(p, 0)).rgb;
}

[numthreads(16, 16, 1)]
void CSLumaGrad(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 inv = 1.0 / float2(width, height);
  float2 uv = (float2(id.xy) + 0.5) * inv;
  float3 c = tex0.SampleLevel(linSamp, uv, 0).rgb;
  float lx = luma3(tex0.SampleLevel(linSamp, saturate(uv + float2(inv.x, 0.0)), 0).rgb) -
             luma3(tex0.SampleLevel(linSamp, saturate(uv - float2(inv.x, 0.0)), 0).rgb);
  float ly = luma3(tex0.SampleLevel(linSamp, saturate(uv + float2(0.0, inv.y)), 0).rgb) -
             luma3(tex0.SampleLevel(linSamp, saturate(uv - float2(0.0, inv.y)), 0).rgb);
  outTex[id.xy] = float4(luma3(c), sqrt(lx * lx + ly * ly), c.r - c.b, c.g - c.r);
}

[numthreads(16, 16, 1)]
void CSDown2(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  int2 base = int2(id.xy) * 2;
  int2 lim = int2((int)prev_w - 1, (int)prev_h - 1);
  float4 s00 = tex0.Load(int3(clamp(base + int2(0, 0), int2(0, 0), lim), 0));
  float4 s10 = tex0.Load(int3(clamp(base + int2(1, 0), int2(0, 0), lim), 0));
  float4 s01 = tex0.Load(int3(clamp(base + int2(0, 1), int2(0, 0), lim), 0));
  float4 s11 = tex0.Load(int3(clamp(base + int2(1, 1), int2(0, 0), lim), 0));
  outTex[id.xy] = 0.25 * (s00 + s10 + s01 + s11);
}

float patch_cost(Texture2D<float4> a, Texture2D<float4> b, int2 pa, int2 pb, int w, int h) {
  float cost = 0.0;
  [unroll]
  for (int dy = -1; dy <= 1; dy++) {
    [unroll]
    for (int dx = -1; dx <= 1; dx++) {
      int2 qa = clamp(pa + int2(dx, dy), int2(0, 0), int2(w - 1, h - 1));
      int2 qb = clamp(pb + int2(dx, dy), int2(0, 0), int2(w - 1, h - 1));
      float4 va = a.Load(int3(qa, 0));
      float4 vb = b.Load(int3(qb, 0));
      float4 d = abs(va - vb);
      cost += d.x + 0.55 * d.y + 0.45 * (d.z + d.w);
    }
  }
  return cost;
}

float patch_cost_wide(Texture2D<float4> a, Texture2D<float4> b, int2 pa, int2 pb, int w, int h, int stride) {
  float cost = 0.0;
  [unroll]
  for (int dy = -2; dy <= 2; dy++) {
    [unroll]
    for (int dx = -2; dx <= 2; dx++) {
      int2 qa = clamp(pa + int2(dx * stride, dy * stride), int2(0, 0), int2(w - 1, h - 1));
      int2 qb = clamp(pb + int2(dx * stride, dy * stride), int2(0, 0), int2(w - 1, h - 1));
      float4 va = a.Load(int3(qa, 0));
      float4 vb = b.Load(int3(qb, 0));
      float4 d = abs(va - vb);
      cost += d.x + 0.55 * d.y + 0.45 * (d.z + d.w);
    }
  }
  return cost;
}

[numthreads(16, 16, 1)]
void CSFlowCoarse(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  int2 p = int2(id.xy);
  int w = (int)width, h = (int)height;

  float2 best_fwd = float2(0.0, 0.0);
  float c0_fwd = patch_cost_wide(tex0, tex1, p, p, w, h, 2);
  float min_fwd = c0_fwd;
  for (int dy = -5; dy <= 5; dy++) {
    for (int dx = -5; dx <= 5; dx++) {
      if (dx == 0 && dy == 0) continue;
      float c = patch_cost_wide(tex0, tex1, p, p + int2(dx, dy), w, h, 2) + 0.012 * sqrt((float)(dx * dx + dy * dy));
      if (c < min_fwd) {
        min_fwd = c;
        best_fwd = float2((float)dx, (float)dy);
      }
    }
  }
  if (c0_fwd < 0.20 && (c0_fwd - min_fwd) < 0.12) best_fwd = float2(0.0, 0.0);

  float2 best_bwd = float2(0.0, 0.0);
  float c0_bwd = patch_cost_wide(tex1, tex0, p, p, w, h, 2);
  float min_bwd = c0_bwd;
  for (int dy = -5; dy <= 5; dy++) {
    for (int dx = -5; dx <= 5; dx++) {
      if (dx == 0 && dy == 0) continue;
      float c = patch_cost_wide(tex1, tex0, p, p + int2(dx, dy), w, h, 2) + 0.012 * sqrt((float)(dx * dx + dy * dy));
      if (c < min_bwd) {
        min_bwd = c;
        best_bwd = float2((float)dx, (float)dy);
      }
    }
  }
  if (c0_bwd < 0.20 && (c0_bwd - min_bwd) < 0.12) best_bwd = float2(0.0, 0.0);

  outTex[id.xy] = float4(best_fwd, best_bwd);
}

[numthreads(16, 16, 1)]
void CSFlowRefine(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  int2 p = int2(id.xy);
  int w = (int)width, h = (int)height;
  float2 uv = (float2(id.xy) + 0.5) / float2(width, height);
  float2 cinv = 1.0 / float2(prev_w, prev_h);

  float4 seeds[5];
  seeds[0] = tex2.SampleLevel(linSamp, uv, 0) * 2.0;
  seeds[1] = tex2.SampleLevel(linSamp, uv + float2(-2.0, 0.0) * cinv, 0) * 2.0;
  seeds[2] = tex2.SampleLevel(linSamp, uv + float2( 2.0, 0.0) * cinv, 0) * 2.0;
  seeds[3] = tex2.SampleLevel(linSamp, uv + float2(0.0, -2.0) * cinv, 0) * 2.0;
  seeds[4] = tex2.SampleLevel(linSamp, uv + float2(0.0,  2.0) * cinv, 0) * 2.0;

  int2 pf = int2(round(seeds[0].xy));
  float best_sf = 1e9;
  int2 pb = int2(round(seeds[0].zw));
  float best_sb = 1e9;
  [unroll]
  for (int s = 0; s < 5; s++) {
    int2 cf = int2(round(seeds[s].xy));
    float kf = patch_cost(tex0, tex1, p, p + cf, w, h) + ((s == 0) ? 0.0 : 0.03);
    if (kf < best_sf) { best_sf = kf; pf = cf; }
    int2 cb_cand = int2(round(seeds[s].zw));
    float kb = patch_cost(tex1, tex0, p, p + cb_cand, w, h) + ((s == 0) ? 0.0 : 0.03);
    if (kb < best_sb) { best_sb = kb; pb = cb_cand; }
  }

  float2 best_fwd = float2(pf);
  float min_fwd = 1e9;
  float c_grid_f[3][3];
  [unroll]
  for (int dy = -1; dy <= 1; dy++) {
    [unroll]
    for (int dx = -1; dx <= 1; dx++) {
      int2 cand = pf + int2(dx, dy);
      float c = patch_cost(tex0, tex1, p, p + cand, w, h) + 0.002 * sqrt((float)(dx * dx + dy * dy));
      c_grid_f[dy + 1][dx + 1] = c;
      if (c < min_fwd) {
        min_fwd = c;
        best_fwd = float2(cand);
      }
    }
  }
  if (int(best_fwd.x) == pf.x && int(best_fwd.y) == pf.y) {
    float cxm = c_grid_f[1][0], cx0 = c_grid_f[1][1], cxp = c_grid_f[1][2];
    float cym = c_grid_f[0][1], cy0 = c_grid_f[1][1], cyp = c_grid_f[2][1];
    float dx_sub = clamp(0.5 * (cxm - cxp) / max(cxm - 2.0 * cx0 + cxp, 1e-4), -0.5, 0.5);
    float dy_sub = clamp(0.5 * (cym - cyp) / max(cym - 2.0 * cy0 + cyp, 1e-4), -0.5, 0.5);
    best_fwd += float2(dx_sub, dy_sub);
  }

  float2 best_bwd = float2(pb);
  float min_bwd = 1e9;
  float c_grid_b[3][3];
  [unroll]
  for (int dy = -1; dy <= 1; dy++) {
    [unroll]
    for (int dx = -1; dx <= 1; dx++) {
      int2 cand = pb + int2(dx, dy);
      float c = patch_cost(tex1, tex0, p, p + cand, w, h) + 0.002 * sqrt((float)(dx * dx + dy * dy));
      c_grid_b[dy + 1][dx + 1] = c;
      if (c < min_bwd) {
        min_bwd = c;
        best_bwd = float2(cand);
      }
    }
  }
  if (int(best_bwd.x) == pb.x && int(best_bwd.y) == pb.y) {
    float cxm = c_grid_b[1][0], cx0 = c_grid_b[1][1], cxp = c_grid_b[1][2];
    float cym = c_grid_b[0][1], cy0 = c_grid_b[1][1], cyp = c_grid_b[2][1];
    float dx_sub = clamp(0.5 * (cxm - cxp) / max(cxm - 2.0 * cx0 + cxp, 1e-4), -0.5, 0.5);
    float dy_sub = clamp(0.5 * (cym - cyp) / max(cym - 2.0 * cy0 + cyp, 1e-4), -0.5, 0.5);
    best_bwd += float2(dx_sub, dy_sub);
  }

  outTex[id.xy] = float4(best_fwd, best_bwd);
}

float3 flow_tm(float3 c) {
  float3 p = max(c, 0.0);
  return p / (1.0 + p * 0.35);
}

[numthreads(16, 16, 1)]
void CSFlowDownRgb(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 inv = 1.0 / float2(width, height);
  float2 uv = (float2(id.xy) + 0.5) * inv;
  float2 q = inv * 0.25;
  float3 c = 0.25 * (
    max(tex0.SampleLevel(linSamp, saturate(uv + float2(-q.x, -q.y)), 0).rgb, 0.0) +
    max(tex0.SampleLevel(linSamp, saturate(uv + float2( q.x, -q.y)), 0).rgb, 0.0) +
    max(tex0.SampleLevel(linSamp, saturate(uv + float2(-q.x,  q.y)), 0).rgb, 0.0) +
    max(tex0.SampleLevel(linSamp, saturate(uv + float2( q.x,  q.y)), 0).rgb, 0.0));
  if (split_pos > 1.01) {
    c = pow(saturate(c / split_pos), 1.0 / 2.2);
  } else {
    c = saturate(c);
  }
  outTex[id.xy] = float4(c, 1.0);
}

void accum_flow_tap(int2 p, int2 off, int w, int h, float3 c0, float4 f_ref, float sw, float color_sigma, inout float4 acc, inout float wsum) {
  int2 q = clamp(p + off, int2(0, 0), int2(w - 1, h - 1));
  float3 qc0 = tex0.Load(int3(q, 0)).rgb;
  float4 qf = tex2.Load(int3(q, 0));
  float cdist = length(qc0 - c0);
  float fdiff = length(qf.xy - f_ref.xy) + length(qf.zw - f_ref.zw);
  float wt = sw * exp(-cdist * color_sigma) * exp(-fdiff * 0.06);
  acc += qf * wt;
  wsum += wt;
}

[numthreads(16, 16, 1)]
void CSFlowFilterHud(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  int2 p = int2(id.xy);
  int w = (int)width, h = (int)height;

  float3 c0 = tex0.Load(int3(p, 0)).rgb;
  float3 c1 = tex1.Load(int3(p, 0)).rgb;
  float tdiff = length(c1 - c0);
  float4 f_here = tex2.Load(int3(p, 0));
  float h_prev = (vis_mode != 0) ? tex3.Load(int3(p, 0)).a : 0.0;

  if (tdiff < 0.008 && dot(f_here.xy, f_here.xy) < 0.16 && dot(f_here.zw, f_here.zw) < 0.16) {
    float h_new = (vis_mode != 0) ? min(1.0, h_prev + 0.40) : 0.0;
    outTex[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
    outAux[id.xy] = float4(1.0, 0.0, 0.0, h_new);
    return;
  }

  float4 acc = f_here * 1.25;
  float wsum = 1.25;
  float color_sigma = (hud_protect != 0) ? 14.0 : 4.0;
  accum_flow_tap(p, int2(-1,  0), w, h, c0, f_here, 0.88, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 1,  0), w, h, c0, f_here, 0.88, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 0, -1), w, h, c0, f_here, 0.88, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 0,  1), w, h, c0, f_here, 0.88, color_sigma, acc, wsum);
  accum_flow_tap(p, int2(-1, -1), w, h, c0, f_here, 0.65, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 1, -1), w, h, c0, f_here, 0.65, color_sigma, acc, wsum);
  accum_flow_tap(p, int2(-1,  1), w, h, c0, f_here, 0.65, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 1,  1), w, h, c0, f_here, 0.65, color_sigma, acc, wsum);
  accum_flow_tap(p, int2(-2,  0), w, h, c0, f_here, 0.45, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 2,  0), w, h, c0, f_here, 0.45, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 0, -2), w, h, c0, f_here, 0.45, color_sigma, acc, wsum);
  accum_flow_tap(p, int2( 0,  2), w, h, c0, f_here, 0.45, color_sigma, acc, wsum);
  float4 fl = acc / max(wsum, 1e-4);

  float static_edge_score = 0.0;
  if (tdiff < 0.032) {
    float max_se = 0.0;
    const int2 eo[5] = { int2(0, 0), int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    [unroll]
    for (int k = 0; k < 5; k++) {
      int2 q = clamp(p + eo[k], int2(0, 0), int2(w - 1, h - 1));
      float3 qc0 = tex0.Load(int3(q, 0)).rgb;
      float3 qc1 = tex1.Load(int3(q, 0)).rgb;
      if (length(qc1 - qc0) < 0.032) {
        float3 gx0 = tex0.Load(int3(clamp(q + int2(1, 0), int2(0, 0), int2(w - 1, h - 1)), 0)).rgb - qc0;
        float3 gy0 = tex0.Load(int3(clamp(q + int2(0, 1), int2(0, 0), int2(w - 1, h - 1)), 0)).rgb - qc0;
        float3 gx1 = tex1.Load(int3(clamp(q + int2(1, 0), int2(0, 0), int2(w - 1, h - 1)), 0)).rgb - qc1;
        float3 gy1 = tex1.Load(int3(clamp(q + int2(0, 1), int2(0, 0), int2(w - 1, h - 1)), 0)).rgb - qc1;
        float gmag = length(gx0) + length(gy0);
        float gdiff = length(gx0 - gx1) + length(gy0 - gy1);
        float se = smoothstep(0.06, 0.20, gmag) * (1.0 - smoothstep(0.015, 0.055, gdiff));
        max_se = max(max_se, se);
      }
    }
    static_edge_score = max_se;
  }

  float occ_thr = max(1.1, (float)width * 0.0028);
  float occ_span = max(3.0, (float)width * 0.0075);
  int2 pf = clamp(p + int2(round(fl.xy)), int2(0, 0), int2(w - 1, h - 1));
  float2 bwd_at_f = tex2.Load(int3(pf, 0)).zw;
  float occ_fwd = saturate((length(fl.xy + bwd_at_f) - occ_thr) / occ_span);

  int2 pb = clamp(p + int2(round(fl.zw)), int2(0, 0), int2(w - 1, h - 1));
  float2 fwd_at_b = tex2.Load(int3(pb, 0)).xy;
  float occ_bwd = saturate((length(fl.zw + fwd_at_b) - occ_thr) / occ_span);

  float flow_mag = max(length(fl.xy), length(fl.zw));
  float static_pix = 1.0 - smoothstep(0.008, 0.032, tdiff);
  float flow_near_zero = 1.0 - smoothstep(0.45, 1.5, flow_mag);
  bool is_static_now = (tdiff < 0.032) && (static_edge_score > 0.22 || flow_mag < 1.25);
  float h_new = (vis_mode != 0) ? (is_static_now ? min(1.0, h_prev + 0.36) : (h_prev * 0.14)) : 0.0;
  float inst_hud = static_pix * max(static_edge_score, (1.0 - smoothstep(0.003, 0.014, tdiff)) * flow_near_zero);
  float persist_hud = (vis_mode != 0) ? (smoothstep(0.55, 0.88, h_new) * (1.0 - smoothstep(0.018, 0.060, tdiff))) : 0.0;
  float hud_mask = max(inst_hud, persist_hud);

  if (hud_protect != 0) {
    fl *= (1.0 - hud_mask);
  }
  outTex[id.xy] = fl;
  outAux[id.xy] = float4(hud_mask, occ_fwd, occ_bwd, h_new);
}

groupshared float gs_diff[256];
groupshared float gs_hi[256];
groupshared float gs_occ[256];

[numthreads(16, 16, 1)]
void CSSceneCheck(uint3 id : SV_DispatchThreadID) {
  uint tid = id.y * 16u + id.x;
  float2 uv = (float2(id.xy) + 0.5) / 16.0;
  float3 c0 = tex0.SampleLevel(linSamp, uv, 0).rgb;
  float3 c1 = tex1.SampleLevel(linSamp, uv, 0).rgb;
  float d = length(c1 - c0);
  float4 aux = tex3.SampleLevel(linSamp, uv, 0);
  gs_diff[tid] = d;
  gs_hi[tid] = (d > 0.16) ? 1.0 : 0.0;
  gs_occ[tid] = max(aux.g, aux.b);
  GroupMemoryBarrierWithGroupSync();
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      gs_diff[tid] += gs_diff[tid + s];
      gs_hi[tid] += gs_hi[tid + s];
      gs_occ[tid] += gs_occ[tid + s];
    }
    GroupMemoryBarrierWithGroupSync();
  }
  if (tid == 0u) {
    float md = gs_diff[0] * (1.0 / 256.0);
    float hf = gs_hi[0] * (1.0 / 256.0);
    float mo = gs_occ[0] * (1.0 / 256.0);
    float is_cut = ((md > 0.34 && hf > 0.72) || (md > 0.26 && mo > 0.52 && hf > 0.62) || (hf > 0.88 && md > 0.28)) ? 1.0 : 0.0;
    outTex[uint2(0, 0)] = float4(md, hf, mo, is_cut);
  }
}

[numthreads(16, 16, 1)]
void CSFlowSplat(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  int2 p = int2(id.xy);
  int2 lim = int2((int)width - 1, (int)height - 1);
  float2 inv = 1.0 / float2(width, height);
  float4 fl = tex2.Load(int3(p, 0));
  float4 aux = tex3.Load(int3(p, 0));

  float hud_dil = aux.r;
  if (hud_protect != 0) {
    [unroll]
    for (int dy = -1; dy <= 1; dy++) {
      [unroll]
      for (int dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0) continue;
        hud_dil = max(hud_dil, tex3.Load(int3(clamp(p + int2(dx, dy), int2(0, 0), lim), 0)).r);
      }
    }
    if (hud_dil > 0.45) {
      uint pack_hud = (255u << 24) | ((id.y & 0xFFFu) << 12) | (id.x & 0xFFFu);
      InterlockedMax(outU0[id.xy], pack_hud);
      InterlockedMax(outU1[id.xy], pack_hud);
      return;
    }
  }

  float2 vf = fl.xy;
  float mf = length(vf);
  if (mf < 160.0) {
    float3 c0 = tex0.Load(int3(p, 0)).rgb;
    float2 p1_uv = (float2(p) + 0.5 + vf) * inv;
    float in_b = (p1_uv.x >= 0.0 && p1_uv.x <= 1.0 && p1_uv.y >= 0.0 && p1_uv.y <= 1.0) ? 1.0 : 0.0;
    float3 c1 = tex1.SampleLevel(linSamp, saturate(p1_uv), 0).rgb;
    float match_f = in_b * saturate(1.0 - length(c0 - c1) * 2.4);
    float cons_f = 1.0 - aux.g;
    float pf = (cons_f > 0.35 && match_f > 0.35 && mf < 110.0)
      ? (88.0 + cons_f * 72.0 + match_f * 58.0 + clamp(mf * 1.4, 0.0, 26.0))
      : (4.0 + match_f * 46.0);
    uint prio_f = (uint)clamp(round(pf), 1.0, 244.0);
    uint pack_f = (prio_f << 24) | ((id.y & 0xFFFu) << 12) | (id.x & 0xFFFu);
    float2 qf = float2(id.xy) + vf * phase;
    int2 bf = int2(floor(qf));
    [unroll]
    for (int dy = 0; dy <= 1; dy++) {
      [unroll]
      for (int dx = 0; dx <= 1; dx++) {
        int2 d = bf + int2(dx, dy);
        if (d.x >= 0 && d.y >= 0 && d.x < (int)width && d.y < (int)height) {
          InterlockedMax(outU0[uint2(d)], pack_f);
        }
      }
    }
  }

  float2 vb = fl.zw;
  float mb = length(vb);
  if (mb < 160.0) {
    float3 c1 = tex1.Load(int3(p, 0)).rgb;
    float2 p0_uv = (float2(p) + 0.5 + vb) * inv;
    float in_b = (p0_uv.x >= 0.0 && p0_uv.x <= 1.0 && p0_uv.y >= 0.0 && p0_uv.y <= 1.0) ? 1.0 : 0.0;
    float3 c0 = tex0.SampleLevel(linSamp, saturate(p0_uv), 0).rgb;
    float match_b = in_b * saturate(1.0 - length(c1 - c0) * 2.4);
    float cons_b = 1.0 - aux.b;
    float pb = (cons_b > 0.35 && match_b > 0.35 && mb < 110.0)
      ? (88.0 + cons_b * 72.0 + match_b * 58.0 + clamp(mb * 1.4, 0.0, 26.0))
      : (4.0 + match_b * 46.0);
    uint prio_b = (uint)clamp(round(pb), 1.0, 244.0);
    uint pack_b = (prio_b << 24) | ((id.y & 0xFFFu) << 12) | (id.x & 0xFFFu);
    float2 qb = float2(id.xy) + vb * (1.0 - phase);
    int2 bb = int2(floor(qb));
    [unroll]
    for (int dy = 0; dy <= 1; dy++) {
      [unroll]
      for (int dx = 0; dx <= 1; dx++) {
        int2 d = bb + int2(dx, dy);
        if (d.x >= 0 && d.y >= 0 && d.x < (int)width && d.y < (int)height) {
          InterlockedMax(outU1[uint2(d)], pack_b);
        }
      }
    }
  }
}

int2 decode_splat_xy(uint pk, int2 lim) {
  return clamp(int2((int)(pk & 0xFFFu), (int)((pk >> 12) & 0xFFFu)), int2(0, 0), lim);
}

[numthreads(16, 16, 1)]
void CSFlowSplatResolve(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  int2 p = int2(id.xy);
  int2 lim = int2((int)width - 1, (int)height - 1);

  static const int2 dirs[8] = {
    int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
    int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)
  };
  static const int radii[4] = { 1, 2, 4, 8 };

  uint pk_f = utex0.Load(int3(p, 0));
  uint pk_b = utex1.Load(int3(p, 0));
  float hud_here = tex3.Load(int3(p, 0)).r;

  if (hud_protect != 0 && ((pk_f >> 24) == 255u || (pk_b >> 24) == 255u || hud_here > 0.65)) {
    outTex[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
    outAux[id.xy] = float4(1.0, 0.0, 0.0, 1.0);
    return;
  }

  float2 vf = float2(0.0, 0.0);
  float occ0 = 0.0;
  if (pk_f != 0u) {
    int2 sf = decode_splat_xy(pk_f, lim);
    vf = tex2.Load(int3(sf, 0)).xy;
    occ0 = tex3.Load(int3(sf, 0)).g;
    float2 navg = float2(0.0, 0.0);
    int ncnt = 0;
    float min_nd = 1e9;
    [unroll]
    for (int di = 0; di < 4; di++) {
      uint npk = utex0.Load(int3(clamp(p + dirs[di], int2(0, 0), lim), 0));
      if (npk != 0u && (npk >> 24) != 255u) {
        float2 nv = tex2.Load(int3(decode_splat_xy(npk, lim), 0)).xy;
        min_nd = min(min_nd, length(vf - nv));
        navg += nv;
        ncnt++;
      }
    }
    if (ncnt >= 3 && min_nd > 10.0) {
      vf = navg / (float)ncnt;
      occ0 = max(occ0, 0.5);
    }
  } else {
    float best_m = 1e9;
    bool found = false;
    [unroll]
    for (int ri = 0; ri < 4; ri++) {
      if (found) break;
      int rad = radii[ri];
      [unroll]
      for (int di = 0; di < 8; di++) {
        uint pk = utex0.Load(int3(clamp(p + dirs[di] * rad, int2(0, 0), lim), 0));
        if (pk != 0u && (pk >> 24) != 255u) {
          float2 cand = tex2.Load(int3(decode_splat_xy(pk, lim), 0)).xy;
          float m = dot(cand, cand);
          if (m < best_m) { best_m = m; vf = cand; found = true; }
        }
      }
    }
    if (!found) vf = tex2.Load(int3(p, 0)).xy;
    occ0 = 0.96;
  }

  float2 vb = float2(0.0, 0.0);
  float occ1 = 0.0;
  if (pk_b != 0u) {
    int2 sb = decode_splat_xy(pk_b, lim);
    vb = -tex2.Load(int3(sb, 0)).zw;
    occ1 = tex3.Load(int3(sb, 0)).b;
    float2 navg = float2(0.0, 0.0);
    int ncnt = 0;
    float min_nd = 1e9;
    [unroll]
    for (int di = 0; di < 4; di++) {
      uint npk = utex1.Load(int3(clamp(p + dirs[di], int2(0, 0), lim), 0));
      if (npk != 0u && (npk >> 24) != 255u) {
        float2 nv = -tex2.Load(int3(decode_splat_xy(npk, lim), 0)).zw;
        min_nd = min(min_nd, length(vb - nv));
        navg += nv;
        ncnt++;
      }
    }
    if (ncnt >= 3 && min_nd > 10.0) {
      vb = navg / (float)ncnt;
      occ1 = max(occ1, 0.5);
    }
  } else {
    float best_m = 1e9;
    bool found = false;
    [unroll]
    for (int ri = 0; ri < 4; ri++) {
      if (found) break;
      int rad = radii[ri];
      [unroll]
      for (int di = 0; di < 8; di++) {
        uint pk = utex1.Load(int3(clamp(p + dirs[di] * rad, int2(0, 0), lim), 0));
        if (pk != 0u && (pk >> 24) != 255u) {
          float2 cand = -tex2.Load(int3(decode_splat_xy(pk, lim), 0)).zw;
          float m = dot(cand, cand);
          if (m < best_m) { best_m = m; vb = cand; found = true; }
        }
      }
    }
    if (!found) vb = -tex2.Load(int3(p, 0)).zw;
    occ1 = 0.96;
  }

  outTex[id.xy] = float4(vf, vb);
  outAux[id.xy] = float4(hud_here, occ0, occ1, 1.0);
}

[numthreads(16, 16, 1)]
void CSFlowSplatSmooth(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  int2 p = int2(id.xy);
  int2 lim = int2((int)width - 1, (int)height - 1);
  float4 fc = tex2.Load(int3(p, 0));
  float4 ac = tex3.Load(int3(p, 0));
  if (hud_protect != 0 && ac.r > 0.75) {
    outTex[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
    outAux[id.xy] = float4(1.0, 0.0, 0.0, 1.0);
    return;
  }
  float3 cc = tex0.Load(int3(p, 0)).rgb;
  float4 facc = fc * 2.2;
  float4 aacc = ac * 2.2;
  float wsum = 2.2;
  const int2 offs[8] = {
    int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
    int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
  };
  [unroll]
  for (int k = 0; k < 8; k++) {
    int2 q = clamp(p + offs[k], int2(0, 0), lim);
    float4 fq = tex2.Load(int3(q, 0));
    float4 aq = tex3.Load(int3(q, 0));
    if (hud_protect != 0 && aq.r > 0.75) continue;
    float3 cq = tex0.Load(int3(q, 0)).rgb;
    float dc = length(cq - cc);
    float df = length(fq.xy - fc.xy) + length(fq.zw - fc.zw);
    float sw = (k < 4) ? 1.0 : 0.60;
    float wt = sw * exp(-dc * 10.0 - df * 0.28);
    facc += fq * wt;
    aacc += aq * wt;
    wsum += wt;
  }
  float4 fout = facc / wsum;
  float4 aout = aacc / wsum;
  aout.r = ac.r;
  outTex[id.xy] = fout;
  outAux[id.xy] = aout;
}

[numthreads(16, 16, 1)]
void CSSynthesize(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 inv = 1.0 / float2(width, height);
  float2 inv_f = 1.0 / float2(prev_w, prev_h);
  float2 uv = (float2(id.xy) + 0.5) * inv;
  float t = phase;

  float3 c0_here = tex0.Load(int3(id.xy, 0)).rgb;
  float3 c1_here = tex1.Load(int3(id.xy, 0)).rgb;

  if (tex5.Load(int3(0, 0, 0)).w > 0.5) {
    outTex[id.xy] = float4((t < 0.5) ? c0_here : c1_here, 1.0);
    return;
  }

  float4 sf = tex2.SampleLevel(linSamp, uv, 0);
  float4 sa = tex3.SampleLevel(linSamp, uv, 0);
  float hud_m = (hud_protect != 0) ? sa.r : 0.0;
  if (hud_m > 0.85) {
    outTex[id.xy] = float4(lerp(c0_here, c1_here, t), 1.0);
    return;
  }

  float2 vf = sf.xy;
  float2 vb = sf.zw;
  float occ0 = sa.g;
  float occ1 = sa.b;

  int2 lim_f = int2((int)prev_w - 1, (int)prev_h - 1);
  float2 fpos = uv * float2(prev_w, prev_h) - 0.5;
  int2 fc = clamp(int2(round(fpos)), int2(0, 0), lim_f);
  float4 sf_c = tex2.Load(int3(fc, 0));
  float edge_jump = max(length(sf.xy - sf_c.xy), length(sf.zw - sf_c.zw));
  if (edge_jump >= 0.45 || max(occ0, occ1) > 0.35) {
    float best_e = 1e9;
    [unroll]
    for (int dy = -1; dy <= 1; dy++) {
      [unroll]
      for (int dx = -1; dx <= 1; dx++) {
        int2 q = clamp(fc + int2(dx, dy), int2(0, 0), lim_f);
        float4 qf = tex2.Load(int3(q, 0));
        float4 qa = tex3.Load(int3(q, 0));
        float2 qp0 = uv - qf.xy * t * inv_f;
        float2 qp1 = uv + qf.zw * (1.0 - t) * inv_f;
        float3 qw0 = tex0.SampleLevel(linSamp, saturate(qp0), 0).rgb;
        float3 qw1 = tex1.SampleLevel(linSamp, saturate(qp1), 0).rgb;
        float e = length(flow_tm(qw0) - flow_tm(qw1)) + 0.14 * min(qa.g, qa.b) + 0.015 * (float)(abs(dx) + abs(dy));
        if (e < best_e) {
          best_e = e;
          vf = qf.xy;
          vb = qf.zw;
          occ0 = qa.g;
          occ1 = qa.b;
          if (hud_protect != 0) hud_m = max(hud_m, qa.r);
        }
      }
    }
    if (hud_m > 0.85) {
      outTex[id.xy] = float4(lerp(c0_here, c1_here, t), 1.0);
      return;
    }
  }

  float2 p0 = uv - vf * t * inv_f;
  float2 p1 = uv + vb * (1.0 - t) * inv_f;
  bool oob0 = (p0.x < 0.0 || p0.x > 1.0 || p0.y < 0.0 || p0.y > 1.0);
  bool oob1 = (p1.x < 0.0 || p1.x > 1.0 || p1.y < 0.0 || p1.y > 1.0);
  float3 w0 = tex0.SampleLevel(linSamp, saturate(p0), 0).rgb;
  float3 w1 = tex1.SampleLevel(linSamp, saturate(p1), 0).rgb;

  float wt0 = oob0 ? 0.0 : (1.0 - t) * (1.0 - 0.96 * occ0);
  float wt1 = oob1 ? 0.0 : t * (1.0 - 0.96 * occ1);

  float col_err = length(flow_tm(w0) - flow_tm(w1));
  if (!oob0 && !oob1) {
    if (occ0 > occ1 + 0.22) {
      wt0 *= 0.03;
    } else if (occ1 > occ0 + 0.22) {
      wt1 *= 0.03;
    } else if (col_err > 0.10) {
      float m_str = smoothstep(0.10, 0.28, col_err);
      if (occ0 > occ1 + 0.06) {
        wt0 *= lerp(1.0, 0.03, m_str);
      } else if (occ1 > occ0 + 0.06) {
        wt1 *= lerp(1.0, 0.03, m_str);
      }
    }
  }

  float wsum = wt0 + wt1;
  float3 syn = (wsum > 1e-4) ? ((w0 * wt0 + w1 * wt1) / wsum) : lerp(w0, w1, t);
  if (hud_m > 0.02) {
    syn = lerp(syn, lerp(c0_here, c1_here, t), hud_m);
  }
  outTex[id.xy] = float4(syn, 1.0);
}

float3 hsv_to_rgb(float h, float s, float v) {
  float3 k = float3(1.0, 2.0 / 3.0, 1.0 / 3.0);
  float3 p = abs(frac(float3(h, h, h) + k) * 6.0 - 3.0);
  return v * lerp(float3(1.0, 1.0, 1.0), clamp(p - 1.0, 0.0, 1.0), s);
}

[numthreads(16, 16, 1)]
void CSVisualize(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(width, height);

  if (vis_mode == 0) {
    int sx = (int)(split_pos * (float)width);
    if (abs((int)id.x - sx) <= 1) {
      outTex[id.xy] = float4(0.22, 0.74, 0.97, 1.0);
      return;
    }
    if ((int)id.x < sx) {
      float3 b = 0.5 * (tex0.SampleLevel(linSamp, uv, 0).rgb + tex1.SampleLevel(linSamp, uv, 0).rgb);
      outTex[id.xy] = float4(b, 1.0);
    } else {
      outTex[id.xy] = tex2.SampleLevel(linSamp, uv, 0);
    }
    return;
  }

  if (vis_mode == 1) {
    float2 v = tex2.SampleLevel(linSamp, uv, 0).xy;
    float mag = saturate(length(v) / 20.0);
    float ang = atan2(v.y, v.x) / 6.2831853 + 0.5;
    float3 base = tex0.SampleLevel(linSamp, uv, 0).rgb * 0.22;
    float3 flowc = hsv_to_rgb(ang, 0.92, mag);
    outTex[id.xy] = float4(saturate(base + flowc * 0.95), 1.0);
    return;
  }

  if (vis_mode == 2) {
    float3 base = tex0.SampleLevel(linSamp, uv, 0).rgb * 0.35;
    float4 aux = tex3.SampleLevel(linSamp, uv, 0);
    float3 hudc = float3(0.18, 0.92, 0.62) * aux.r;
    float3 occc = float3(0.98, 0.68, 0.16) * max(aux.g, aux.b) * (1.0 - aux.r);
    outTex[id.xy] = float4(saturate(base + hudc * 0.85 + occc * 0.85), 1.0);
    return;
  }

  if (vis_mode == 3) {
    uint hx = width / 2, hy = height / 2;
    if (abs((int)id.x - (int)hx) <= 1 || abs((int)id.y - (int)hy) <= 1) {
      outTex[id.xy] = float4(0.22, 0.74, 0.97, 1.0);
      return;
    }
    float2 quv = float2((float)(id.x % hx) / (float)hx, (float)(id.y % hy) / (float)hy);
    if (id.x < hx && id.y < hy) {
      float3 b = 0.5 * (tex0.SampleLevel(linSamp, quv, 0).rgb + tex1.SampleLevel(linSamp, quv, 0).rgb);
      outTex[id.xy] = float4(b, 1.0);
    } else if (id.x >= hx && id.y < hy) {
      outTex[id.xy] = tex2.SampleLevel(linSamp, quv, 0);
    } else if (id.x < hx && id.y >= hy) {
      float2 v = tex3.SampleLevel(linSamp, quv, 0).xy;
      float mag = saturate(length(v) / 20.0);
      float ang = atan2(v.y, v.x) / 6.2831853 + 0.5;
      float3 base = tex0.SampleLevel(linSamp, quv, 0).rgb * 0.22;
      outTex[id.xy] = float4(saturate(base + hsv_to_rgb(ang, 0.92, mag) * 0.95), 1.0);
    } else {
      float3 base = tex0.SampleLevel(linSamp, quv, 0).rgb * 0.35;
      float4 aux = tex4.SampleLevel(linSamp, quv, 0);
      float3 hudc = float3(0.18, 0.92, 0.62) * aux.r;
      float3 occc = float3(0.98, 0.68, 0.16) * max(aux.g, aux.b) * (1.0 - aux.r);
      outTex[id.xy] = float4(saturate(base + hudc * 0.85 + occc * 0.85), 1.0);
    }
    return;
  }

  // vis_mode == 4: 3x zoomed HUD comparison (tex0 = HUD OFF, tex1 = HUD ON)
  int sx = (int)(split_pos * (float)width);
  if (abs((int)id.x - sx) <= 1) {
    outTex[id.xy] = float4(0.22, 0.74, 0.97, 1.0);
    return;
  }
  float2 crop_uv = float2(0.32 + uv.x * 0.36, 0.32 + uv.y * 0.36);
  if ((int)id.x < sx) {
    outTex[id.xy] = tex0.SampleLevel(linSamp, crop_uv, 0);
  } else {
    outTex[id.xy] = tex1.SampleLevel(linSamp, crop_uv, 0);
  }
}
)HLSL";

static const char *kDefaultCustomHlsl = R"HLSL(
Texture2D<float4> srcTex : register(t0);
RWTexture2D<float4> dstTex : register(u0);
SamplerState linSamp : register(s0);
cbuffer CustomParams : register(b0) {
  uint src_w; uint src_h; uint dst_w; uint dst_h;
  float param_a; float param_b; float time_sec; uint flags;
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
  col = lerp(float3(luma, luma, luma), col, 1.0 + lerp(0.0, 0.45, saturate(param_a)) * (1.0 - sat));
  dstTex[id.xy] = float4(max(col, 0.0), 1.0);
}
)HLSL";

static const char *kHlslNvOfHelperSource = R"HLSL(
Texture2D<float4> srcRgb : register(t0);
Texture2D<int2> fwdFlow : register(t0);
Texture2D<int2> bwdFlow : register(t1);
RWTexture2D<unorm float> outGray : register(u0);
RWTexture2D<float4> outFlow4 : register(u0);
SamplerState linSamp : register(s0);

cbuffer NvOfCb : register(b0) {
  uint in_w;
  uint in_h;
  uint out_w;
  uint out_h;
  float scale_x;
  float scale_y;
  uint hdr_on;
  float hdr_scale;
};

[numthreads(16, 16, 1)]
void CSNvOfPrepGray(uint3 id : SV_DispatchThreadID) {
  if (id.x >= out_w || id.y >= out_h) return;
  float2 inv = 1.0 / float2(out_w, out_h);
  float2 uv = (float2(id.xy) + 0.5) * inv;
  float2 q = inv * 0.25;
  float3 c = 0.25 * (
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2(-q.x, -q.y)), 0).rgb, 0.0) +
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2( q.x, -q.y)), 0).rgb, 0.0) +
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2(-q.x,  q.y)), 0).rgb, 0.0) +
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2( q.x,  q.y)), 0).rgb, 0.0));
  float y = dot(c, float3(0.2126, 0.7152, 0.0722));
  if (hdr_on != 0) {
    float hs = max(hdr_scale, 1.0);
    float yn = y / hs;
    y = pow(yn / (1.0 + yn * 0.25), 1.0 / 2.2);
  }
  outGray[id.xy] = saturate(y);
}

[numthreads(16, 16, 1)]
void CSNvOfPrepBgra(uint3 id : SV_DispatchThreadID) {
  if (id.x >= out_w || id.y >= out_h) return;
  float2 inv = 1.0 / float2(out_w, out_h);
  float2 uv = (float2(id.xy) + 0.5) * inv;
  float2 q = inv * 0.25;
  float3 c = 0.25 * (
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2(-q.x, -q.y)), 0).rgb, 0.0) +
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2( q.x, -q.y)), 0).rgb, 0.0) +
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2(-q.x,  q.y)), 0).rgb, 0.0) +
    max(srcRgb.SampleLevel(linSamp, saturate(uv + float2( q.x,  q.y)), 0).rgb, 0.0));
  if (hdr_on != 0) {
    float hs = max(hdr_scale, 1.0);
    float3 cn = c / hs;
    c = pow(cn / (1.0 + cn * 0.25), 1.0 / 2.2);
  }
  outFlow4[id.xy] = float4(saturate(c), 1.0);
}

float2 sample_s10_5(Texture2D<int2> t, float2 uv) {
  float2 pos = uv * float2(in_w, in_h) - 0.5;
  int2 b = int2(floor(pos));
  float2 f = pos - float2(b);
  int2 lim = int2((int)in_w - 1, (int)in_h - 1);
  float2 v00 = float2(t.Load(int3(clamp(b + int2(0, 0), int2(0, 0), lim), 0))) * (1.0 / 32.0);
  float2 v10 = float2(t.Load(int3(clamp(b + int2(1, 0), int2(0, 0), lim), 0))) * (1.0 / 32.0);
  float2 v01 = float2(t.Load(int3(clamp(b + int2(0, 1), int2(0, 0), lim), 0))) * (1.0 / 32.0);
  float2 v11 = float2(t.Load(int3(clamp(b + int2(1, 1), int2(0, 0), lim), 0))) * (1.0 / 32.0);
  return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

[numthreads(16, 16, 1)]
void CSNvOfUnpack(uint3 id : SV_DispatchThreadID) {
  if (id.x >= out_w || id.y >= out_h) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(out_w, out_h);
  float2 vf = sample_s10_5(fwdFlow, uv) * float2(scale_x, scale_y);
  float2 vb = sample_s10_5(bwdFlow, uv) * float2(scale_x, scale_y);
  outFlow4[id.xy] = float4(vf, vb);
}
)HLSL";

struct ArtCnnParams {
  uint32_t src_w;
  uint32_t src_h;
  uint32_t dst_w;
  uint32_t dst_h;
  float sharpness;
  float split_pos;
  uint32_t split_on;
  float hdr_scale;
};

struct ArtCnnPipeline {
  ComPtr<ID3D11ComputeShader> cs[7];
  ComPtr<ID3D11ComputeShader> cs_out;
  ComPtr<ID3D11ComputeShader> cs_down;
  ComPtr<ID3D11Buffer> cb;
  ComPtr<ID3D11SamplerState> samp;
  uint32_t sw = 0, sh = 0;
  ComPtr<ID3D11Texture2D> down_tex, feat_skip, feat_a, feat_b, sub_tex;
  ComPtr<ID3D11ShaderResourceView> down_srv, skip_srv, a_srv, b_srv, sub_srv;
  ComPtr<ID3D11UnorderedAccessView> down_uav, skip_uav, a_uav, b_uav, sub_uav;
  bool ready = false;
  double init_ms = 0.0;

  static std::vector<std::vector<uint8_t>> &cached_blobs() {
    static std::vector<std::vector<uint8_t>> blobs;
    return blobs;
  }

  static std::mutex &cache_mutex() {
    static std::mutex mu;
    return mu;
  }

  static std::wstring cache_file_path() {
    wchar_t base[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L"";
    std::wstring dir = std::wstring(base) + L"\\PrismScale";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir + L"\\artcnn_c4f16_v3.cso";
  }

  static bool load_disk_cache(std::vector<std::vector<uint8_t>> &out) {
    std::wstring p = cache_file_path();
    if (p.empty()) return false;
    FILE *f = _wfopen(p.c_str(), L"rb");
    if (!f) return false;
    uint32_t magic = 0, count = 0;
    bool ok = (fread(&magic, 4, 1, f) == 1 && magic == 0x31435241u && fread(&count, 4, 1, f) == 1 && count == 9u);
    if (ok) {
      out.resize(count);
      for (uint32_t i = 0; i < count; i++) {
        uint32_t sz = 0;
        if (fread(&sz, 4, 1, f) != 1 || sz == 0 || sz > 8u * 1024u * 1024u) { ok = false; break; }
        out[i].resize(sz);
        if (fread(out[i].data(), 1, sz, f) != sz) { ok = false; break; }
      }
    }
    fclose(f);
    if (!ok) out.clear();
    return ok;
  }

  static void save_disk_cache(const std::vector<std::vector<uint8_t>> &blobs) {
    if (blobs.size() != 9u) return;
    std::wstring p = cache_file_path();
    if (p.empty()) return;
    std::wstring tmp = p + L".tmp";
    FILE *f = _wfopen(tmp.c_str(), L"wb");
    if (!f) return;
    uint32_t magic = 0x31435241u, count = 9u;
    fwrite(&magic, 4, 1, f);
    fwrite(&count, 4, 1, f);
    for (uint32_t i = 0; i < count; i++) {
      uint32_t sz = (uint32_t)blobs[i].size();
      fwrite(&sz, 4, 1, f);
      fwrite(blobs[i].data(), 1, sz, f);
    }
    fclose(f);
    MoveFileExW(tmp.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING);
  }

  bool init(ID3D11Device *dev, std::atomic<bool> *keep_running = nullptr) {
    if (ready) return true;
    double t0 = ps_now_ms();
    std::vector<std::vector<uint8_t>> blobs;
    {
      std::lock_guard<std::mutex> lk(cache_mutex());
      if (cached_blobs().size() == 9u) {
        blobs = cached_blobs();
      } else if (load_disk_cache(blobs)) {
        cached_blobs() = blobs;
      }
    }
    if (blobs.size() != 9u) {
      std::string src = kHlslArtCnn_source();
      const char *entries[9] = { "CSArt0", "CSArt1", "CSArt2", "CSArt3", "CSArt4", "CSArt5", "CSArt6", "CSArtOut", "CSArtDown" };
      blobs.resize(9u);
      std::atomic<bool> failed{false};
      std::vector<std::thread> workers;
      workers.reserve(9u);
      for (int i = 0; i < 9; i++) {
        workers.emplace_back([&, i]() {
          if ((keep_running && !keep_running->load()) || failed.load()) return;
          ComPtr<ID3DBlob> blob, err;
          if (FAILED(D3DCompile(src.data(), src.size(), "artcnn_c4f16.hlsl", nullptr, nullptr, entries[i], "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &blob, &err))) {
            failed.store(true);
            return;
          }
          const uint8_t *bp = (const uint8_t *)blob->GetBufferPointer();
          blobs[i].assign(bp, bp + blob->GetBufferSize());
        });
      }
      for (auto &t : workers) t.join();
      if (failed.load() || (keep_running && !keep_running->load())) return false;
      for (int i = 0; i < 9; i++) if (blobs[i].empty()) return false;
      std::lock_guard<std::mutex> lk(cache_mutex());
      cached_blobs() = blobs;
      save_disk_cache(blobs);
    }

    for (int i = 0; i < 7; i++) {
      if (keep_running && !keep_running->load()) return false;
      if (FAILED(dev->CreateComputeShader(blobs[i].data(), blobs[i].size(), nullptr, &cs[i]))) return false;
    }
    if (keep_running && !keep_running->load()) return false;
    if (FAILED(dev->CreateComputeShader(blobs[7].data(), blobs[7].size(), nullptr, &cs_out))) return false;
    if (FAILED(dev->CreateComputeShader(blobs[8].data(), blobs[8].size(), nullptr, &cs_down))) return false;

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(ArtCnnParams);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb))) return false;

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    if (FAILED(dev->CreateSamplerState(&sd, &samp))) return false;
    init_ms = ps_now_ms() - t0;
    ready = true;
    return true;
  }

  bool ensure_src(ID3D11Device *dev, uint32_t nsw, uint32_t nsh) {
    if (sw == nsw && sh == nsh && feat_skip) return true;
    sw = nsw; sh = nsh;
    down_tex.Reset(); down_srv.Reset(); down_uav.Reset();
    feat_skip.Reset(); skip_srv.Reset(); skip_uav.Reset();
    feat_a.Reset(); a_srv.Reset(); a_uav.Reset();
    feat_b.Reset(); b_srv.Reset(); b_uav.Reset();
    sub_tex.Reset(); sub_srv.Reset(); sub_uav.Reset();
    auto mk = [&](uint32_t tw, uint32_t th, ComPtr<ID3D11Texture2D> &t,
                  ComPtr<ID3D11ShaderResourceView> &s, ComPtr<ID3D11UnorderedAccessView> &u) -> bool {
      D3D11_TEXTURE2D_DESC td = {};
      td.Width = tw; td.Height = th; td.MipLevels = 1; td.ArraySize = 1;
      td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; td.SampleDesc.Count = 1;
      td.Usage = D3D11_USAGE_DEFAULT;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      if (FAILED(dev->CreateTexture2D(&td, nullptr, &t))) return false;
      if (FAILED(dev->CreateShaderResourceView(t.Get(), nullptr, &s))) return false;
      if (FAILED(dev->CreateUnorderedAccessView(t.Get(), nullptr, &u))) return false;
      return true;
    };
    if (!mk(sw, sh, down_tex, down_srv, down_uav)) return false;
    if (!mk(sw * 2, sh * 2, feat_skip, skip_srv, skip_uav)) return false;
    if (!mk(sw * 2, sh * 2, feat_a, a_srv, a_uav)) return false;
    if (!mk(sw * 2, sh * 2, feat_b, b_srv, b_uav)) return false;
    if (!mk(sw, sh, sub_tex, sub_srv, sub_uav)) return false;
    return true;
  }

  void unbind(ID3D11DeviceContext *ctx) {
    ID3D11UnorderedAccessView *nu = nullptr;
    ID3D11ShaderResourceView *ns[2] = { nullptr, nullptr };
    ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
    ctx->CSSetShaderResources(0, 2, ns);
  }

  bool dispatch(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                ID3D11ShaderResourceView *src_srv, ID3D11UnorderedAccessView *dst_uav,
                uint32_t raw_sw, uint32_t raw_sh, uint32_t dw, uint32_t dh,
                float sharpness, bool split_on, float split_pos, float hdr_scale,
                uint32_t max_in_w = 0u, uint32_t max_in_h = 0u) {
    if (!ready && !init(dev)) return false;
    uint32_t nsw = raw_sw, nsh = raw_sh;
    bool need_down = false;
    if (max_in_w > 0 && max_in_h > 0 && (nsw > max_in_w || nsh > max_in_h)) {
      double sx = (double)max_in_w / (double)nsw;
      double sy = (double)max_in_h / (double)nsh;
      double sc = (sx < sy) ? sx : sy;
      nsw = max(64u, ((uint32_t)(nsw * sc)) & ~1u);
      nsh = max(64u, ((uint32_t)(nsh * sc)) & ~1u);
      need_down = true;
    }
    if (nsw * 2u > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION || nsh * 2u > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) {
      return false;
    }
    if (!ensure_src(dev, nsw, nsh)) return false;

    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      ArtCnnParams ap = { nsw, nsh, dw, dh, sharpness, split_pos, split_on ? 1u : 0u, hdr_scale };
      memcpy(m.pData, &ap, sizeof ap);
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());

    ID3D11ShaderResourceView *in_srv = src_srv;
    if (need_down) {
      ctx->CSSetShader(cs_down.Get(), nullptr, 0);
      ctx->CSSetShaderResources(0, 1, &src_srv);
      ctx->CSSetUnorderedAccessViews(0, 1, down_uav.GetAddressOf(), nullptr);
      ctx->Dispatch((nsw + 15) / 16, (nsh + 15) / 16, 1);
      unbind(ctx);
      in_srv = down_srv.Get();
    }

    UINT gx = (nsw + 7) / 8;
    UINT gy = (nsh + 7) / 8;

    auto run1 = [&](int idx, ID3D11ShaderResourceView *in0, ID3D11ShaderResourceView *in1, ID3D11UnorderedAccessView *out0) {
      ctx->CSSetShader(cs[idx].Get(), nullptr, 0);
      ID3D11ShaderResourceView *srvs[2] = { in0, in1 };
      ctx->CSSetShaderResources(0, 2, srvs);
      ctx->CSSetUnorderedAccessViews(0, 1, &out0, nullptr);
      ctx->Dispatch(gx, gy, 1);
      unbind(ctx);
    };

    run1(0, in_srv, nullptr, skip_uav.Get());
    run1(1, skip_srv.Get(), nullptr, a_uav.Get());
    run1(2, a_srv.Get(), nullptr, b_uav.Get());
    run1(3, b_srv.Get(), nullptr, a_uav.Get());
    run1(4, a_srv.Get(), nullptr, b_uav.Get());
    run1(5, b_srv.Get(), nullptr, a_uav.Get());
    run1(6, a_srv.Get(), skip_srv.Get(), sub_uav.Get());

    ctx->CSSetShader(cs_out.Get(), nullptr, 0);
    ID3D11ShaderResourceView *osrvs[2] = { in_srv, sub_srv.Get() };
    ctx->CSSetShaderResources(0, 2, osrvs);
    ctx->CSSetUnorderedAccessViews(0, 1, &dst_uav, nullptr);
    ctx->Dispatch((dw + 15) / 16, (dh + 15) / 16, 1);
    unbind(ctx);
    return true;
  }
};

struct NvOfHelperConstants {
  uint32_t in_w;
  uint32_t in_h;
  uint32_t out_w;
  uint32_t out_h;
  float scale_x;
  float scale_y;
  uint32_t hdr_on;
  float hdr_scale;
};

struct NvOfaD3D11Pipeline {
  HMODULE dll = nullptr;
  NV_OF_D3D11_API_FUNCTION_LIST fn = {};
  NvOFHandle h_of = nullptr;
  NvOFGPUBufferHandle h_in0 = nullptr, h_in1 = nullptr, h_fwd = nullptr, h_bwd = nullptr;

  ComPtr<ID3D11ComputeShader> cs_prep_gray, cs_prep_bgra, cs_unpack;
  ComPtr<ID3D11Buffer> cb;
  ComPtr<ID3D11SamplerState> samp;

  ComPtr<ID3D11Texture2D> prep0_tex, prep1_tex, reg_in0_tex, reg_in1_tex, fwd_tex, bwd_tex;
  ComPtr<ID3D11UnorderedAccessView> prep0_uav, prep1_uav;
  ComPtr<ID3D11ShaderResourceView> fwd_srv, bwd_srv;

  uint32_t of_w = 0, of_h = 0, grid_w = 0, grid_h = 0;
  uint32_t grid_size = 4;
  uint32_t max_api_ver = 0;
  bool use_gray8 = true;
  bool use_direct_reg = false;
  bool bidirectional_native = false;
  bool ready = false;
  std::string last_err;

  ~NvOfaD3D11Pipeline() { shutdown(); }

  void release_buffers() {
    if (fn.nvOFUnregisterResourceD3D11) {
      if (h_in0) { fn.nvOFUnregisterResourceD3D11(h_in0); h_in0 = nullptr; }
      if (h_in1) { fn.nvOFUnregisterResourceD3D11(h_in1); h_in1 = nullptr; }
      if (h_fwd) { fn.nvOFUnregisterResourceD3D11(h_fwd); h_fwd = nullptr; }
      if (h_bwd) { fn.nvOFUnregisterResourceD3D11(h_bwd); h_bwd = nullptr; }
    }
    prep0_uav.Reset(); prep1_uav.Reset();
    prep0_tex.Reset(); prep1_tex.Reset();
    reg_in0_tex.Reset(); reg_in1_tex.Reset();
    fwd_srv.Reset(); bwd_srv.Reset();
    fwd_tex.Reset(); bwd_tex.Reset();
  }

  void shutdown() {
    ready = false;
    release_buffers();
    if (h_of && fn.nvOFDestroy) {
      fn.nvOFDestroy(h_of);
      h_of = nullptr;
    }
    if (dll) {
      FreeLibrary(dll);
      dll = nullptr;
    }
  }

  bool init_helpers(ID3D11Device *dev) {
    if (cs_prep_gray) return true;
    auto comp = [&](const char *entry, ComPtr<ID3D11ComputeShader> &out) -> bool {
      ComPtr<ID3DBlob> blob, err;
      if (FAILED(D3DCompile(kHlslNvOfHelperSource, strlen(kHlslNvOfHelperSource), "nvof_help.hlsl", nullptr, nullptr, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err))) {
        return false;
      }
      return SUCCEEDED(dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &out));
    };
    if (!comp("CSNvOfPrepGray", cs_prep_gray)) return false;
    if (!comp("CSNvOfPrepBgra", cs_prep_bgra)) return false;
    if (!comp("CSNvOfUnpack", cs_unpack)) return false;

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(NvOfHelperConstants);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb))) return false;

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    return SUCCEEDED(dev->CreateSamplerState(&sd, &samp));
  }

  bool init(ID3D11Device *dev, ID3D11DeviceContext *ctx, uint32_t w, uint32_t h, NV_OF_PERF_LEVEL perf_level, bool prefer_grid4 = false) {
    if (ready && of_w == w && of_h == h) return true;
    shutdown();
    last_err.clear();
    if (!init_helpers(dev)) { last_err = "helper shader compile failed"; return false; }

    dll = LoadLibraryExW(L"nvOFAPI64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) { last_err = "nvOFAPI64.dll load failed"; return false; }

    typedef NV_OF_STATUS (NVOFAPI *PFN_GetMaxVer)(uint32_t *);
    typedef NV_OF_STATUS (NVOFAPI *PFN_CreateInstD3D11)(uint32_t, NV_OF_D3D11_API_FUNCTION_LIST *);
    auto pGetMax = (PFN_GetMaxVer)GetProcAddress(dll, "NvOFGetMaxSupportedApiVersion");
    auto pCreate = (PFN_CreateInstD3D11)GetProcAddress(dll, "NvOFAPICreateInstanceD3D11");
    if (!pCreate) { last_err = "NvOFAPICreateInstanceD3D11 missing"; shutdown(); return false; }
    if (pGetMax) pGetMax(&max_api_ver);

    NV_OF_STATUS st = pCreate(NV_OF_API_VERSION, &fn);
    if (st != NV_OF_SUCCESS) {
      char eb[128];
      snprintf(eb, sizeof eb, "NvOFAPICreateInstanceD3D11 status=%d maxVer=0x%x", (int)st, max_api_ver);
      last_err = eb;
      shutdown();
      return false;
    }

    st = fn.nvCreateOpticalFlowD3D11(dev, ctx, &h_of);
    if (st != NV_OF_SUCCESS || !h_of) {
      char eb[96];
      snprintf(eb, sizeof eb, "nvCreateOpticalFlowD3D11 status=%d", (int)st);
      last_err = eb;
      shutdown();
      return false;
    }

    // Query supported output grid sizes (4x4 for high-FPS live 4K, 2x2 when max precision requested)
    grid_size = 4;
    uint32_t gcnt = 0;
    if (fn.nvOFGetCaps && fn.nvOFGetCaps(h_of, NV_OF_CAPS_SUPPORTED_OUTPUT_GRID_SIZES, nullptr, &gcnt) == NV_OF_SUCCESS && gcnt > 0) {
      std::vector<uint32_t> grids(gcnt, 0);
      if (fn.nvOFGetCaps(h_of, NV_OF_CAPS_SUPPORTED_OUTPUT_GRID_SIZES, grids.data(), &gcnt) == NV_OF_SUCCESS) {
        bool has2 = false, has4 = false;
        for (uint32_t g : grids) {
          if (g == NV_OF_OUTPUT_VECTOR_GRID_SIZE_2) has2 = true;
          if (g == NV_OF_OUTPUT_VECTOR_GRID_SIZE_4) has4 = true;
        }
        if (prefer_grid4) {
          grid_size = has4 ? 4 : (has2 ? 2 : 4);
        } else {
          grid_size = has2 ? 2 : (has4 ? 4 : 4);
        }
      }
    }

    // Query supported input DXGI formats (prefer R8_UNORM grayscale8 for 1/4 bandwidth + HDR safety)
    use_gray8 = false;
    bool has_bgra8 = false;
    uint32_t fcnt = 0;
    if (fn.nvOFGetSurfaceFormatCountD3D11 &&
        fn.nvOFGetSurfaceFormatCountD3D11(h_of, NV_OF_BUFFER_USAGE_INPUT, NV_OF_MODE_OPTICALFLOW, &fcnt) == NV_OF_SUCCESS && fcnt > 0) {
      std::vector<DXGI_FORMAT> fmts(fcnt);
      if (fn.nvOFGetSurfaceFormatD3D11(h_of, NV_OF_BUFFER_USAGE_INPUT, NV_OF_MODE_OPTICALFLOW, fmts.data()) == NV_OF_SUCCESS) {
        for (DXGI_FORMAT f : fmts) {
          if (f == DXGI_FORMAT_R8_UNORM) use_gray8 = true;
          if (f == DXGI_FORMAT_B8G8R8A8_UNORM) has_bgra8 = true;
        }
      }
    } else {
      use_gray8 = true;
    }
    if (!use_gray8 && !has_bgra8) use_gray8 = true;

    of_w = (w + 31u) & ~31u;
    of_h = (h + 15u) & ~15u;
    if (of_w < 64) of_w = 64;
    if (of_h < 64) of_h = 64;

    NV_OF_INIT_PARAMS ip = {};
    ip.width = of_w;
    ip.height = of_h;
    ip.outGridSize = (grid_size == 2) ? NV_OF_OUTPUT_VECTOR_GRID_SIZE_2 : NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
    ip.hintGridSize = NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED;
    ip.mode = NV_OF_MODE_OPTICALFLOW;
    ip.perfLevel = perf_level;
    ip.enableExternalHints = NV_OF_FALSE;
    ip.enableOutputCost = NV_OF_FALSE;
    ip.enableRoi = NV_OF_FALSE;
    ip.predDirection = NV_OF_PRED_DIRECTION_BOTH;
    ip.enableGlobalFlow = NV_OF_FALSE;
    ip.inputBufferFormat = use_gray8 ? NV_OF_BUFFER_FORMAT_GRAYSCALE8 : NV_OF_BUFFER_FORMAT_ABGR8;

    st = fn.nvOFInit(h_of, &ip);
    if (st == NV_OF_SUCCESS) {
      bidirectional_native = true;
    } else {
      ip.predDirection = NV_OF_PRED_DIRECTION_FORWARD;
      st = fn.nvOFInit(h_of, &ip);
      if (st != NV_OF_SUCCESS && grid_size == 2) {
        grid_size = 4;
        ip.outGridSize = NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
        st = fn.nvOFInit(h_of, &ip);
      }
      if (st != NV_OF_SUCCESS) {
        char eb[128];
        snprintf(eb, sizeof eb, "nvOFInit status=%d (%ux%u grid=%u gray=%d)", (int)st, of_w, of_h, grid_size, (int)use_gray8);
        last_err = eb;
        shutdown();
        return false;
      }
      bidirectional_native = false;
    }

    DXGI_FORMAT in_fmt = use_gray8 ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_B8G8R8A8_UNORM;
    D3D11_TEXTURE2D_DESC itd = {};
    itd.Width = of_w; itd.Height = of_h; itd.MipLevels = 1; itd.ArraySize = 1;
    itd.Format = in_fmt; itd.SampleDesc.Count = 1; itd.Usage = D3D11_USAGE_DEFAULT;
    itd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    bool direct_ok = SUCCEEDED(dev->CreateTexture2D(&itd, nullptr, &prep0_tex)) &&
                     SUCCEEDED(dev->CreateTexture2D(&itd, nullptr, &prep1_tex)) &&
                     SUCCEEDED(dev->CreateUnorderedAccessView(prep0_tex.Get(), nullptr, &prep0_uav)) &&
                     SUCCEEDED(dev->CreateUnorderedAccessView(prep1_tex.Get(), nullptr, &prep1_uav));

    if (direct_ok &&
        fn.nvOFRegisterResourceD3D11(h_of, prep0_tex.Get(), &h_in0) == NV_OF_SUCCESS &&
        fn.nvOFRegisterResourceD3D11(h_of, prep1_tex.Get(), &h_in1) == NV_OF_SUCCESS) {
      use_direct_reg = true;
    } else {
      if (h_in0) { fn.nvOFUnregisterResourceD3D11(h_in0); h_in0 = nullptr; }
      if (h_in1) { fn.nvOFUnregisterResourceD3D11(h_in1); h_in1 = nullptr; }
      use_direct_reg = false;
      if (!direct_ok) {
        prep0_tex.Reset(); prep1_tex.Reset(); prep0_uav.Reset(); prep1_uav.Reset();
        D3D11_TEXTURE2D_DESC ptd = itd;
        ptd.Format = use_gray8 ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
        if (FAILED(dev->CreateTexture2D(&ptd, nullptr, &prep0_tex)) ||
            FAILED(dev->CreateTexture2D(&ptd, nullptr, &prep1_tex)) ||
            FAILED(dev->CreateUnorderedAccessView(prep0_tex.Get(), nullptr, &prep0_uav)) ||
            FAILED(dev->CreateUnorderedAccessView(prep1_tex.Get(), nullptr, &prep1_uav))) {
          last_err = "prep texture creation failed";
          shutdown();
          return false;
        }
      }
      D3D11_TEXTURE2D_DESC rtd = itd;
      rtd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      if (FAILED(dev->CreateTexture2D(&rtd, nullptr, &reg_in0_tex)) ||
          FAILED(dev->CreateTexture2D(&rtd, nullptr, &reg_in1_tex)) ||
          fn.nvOFRegisterResourceD3D11(h_of, reg_in0_tex.Get(), &h_in0) != NV_OF_SUCCESS ||
          fn.nvOFRegisterResourceD3D11(h_of, reg_in1_tex.Get(), &h_in1) != NV_OF_SUCCESS) {
        last_err = "nvOFRegisterResourceD3D11 input failed";
        shutdown();
        return false;
      }
    }

    grid_w = (of_w + grid_size - 1) / grid_size;
    grid_h = (of_h + grid_size - 1) / grid_size;
    D3D11_TEXTURE2D_DESC ftd = {};
    ftd.Width = grid_w; ftd.Height = grid_h; ftd.MipLevels = 1; ftd.ArraySize = 1;
    ftd.Format = DXGI_FORMAT_R16G16_SINT; ftd.SampleDesc.Count = 1;
    ftd.Usage = D3D11_USAGE_DEFAULT;
    ftd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&ftd, nullptr, &fwd_tex)) ||
        FAILED(dev->CreateTexture2D(&ftd, nullptr, &bwd_tex))) {
      ftd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      if (FAILED(dev->CreateTexture2D(&ftd, nullptr, &fwd_tex)) ||
          FAILED(dev->CreateTexture2D(&ftd, nullptr, &bwd_tex))) {
        last_err = "flow output texture creation failed";
        shutdown();
        return false;
      }
    }
    if (FAILED(dev->CreateShaderResourceView(fwd_tex.Get(), nullptr, &fwd_srv)) ||
        FAILED(dev->CreateShaderResourceView(bwd_tex.Get(), nullptr, &bwd_srv)) ||
        fn.nvOFRegisterResourceD3D11(h_of, fwd_tex.Get(), &h_fwd) != NV_OF_SUCCESS ||
        fn.nvOFRegisterResourceD3D11(h_of, bwd_tex.Get(), &h_bwd) != NV_OF_SUCCESS) {
      last_err = "nvOFRegisterResourceD3D11 output failed";
      shutdown();
      return false;
    }

    ready = true;
    return true;
  }

  bool execute_into_flow0(ID3D11DeviceContext *ctx,
                          ID3D11ShaderResourceView *i0_srv, ID3D11ShaderResourceView *i1_srv,
                          ID3D11UnorderedAccessView *flow0_uav,
                          uint32_t full_w, uint32_t full_h,
                          bool is_hdr, bool disable_temporal_hints,
                          float hdr_scale = 1.0f) {
    if (!ready) return false;
    auto set_cb = [&](uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh, float sx, float sy) {
      D3D11_MAPPED_SUBRESOURCE m = {};
      if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        NvOfHelperConstants c = { iw, ih, ow, oh, sx, sy, is_hdr ? 1u : 0u, hdr_scale };
        memcpy(m.pData, &c, sizeof c);
        ctx->Unmap(cb.Get(), 0);
      }
    };
    auto unbind = [&]() {
      ID3D11UnorderedAccessView *nu = nullptr;
      ID3D11ShaderResourceView *ns[2] = { nullptr, nullptr };
      ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
      ctx->CSSetShaderResources(0, 2, ns);
    };

    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
    set_cb(full_w, full_h, of_w, of_h, 1.0f, 1.0f);
    ctx->CSSetShader(use_gray8 ? cs_prep_gray.Get() : cs_prep_bgra.Get(), nullptr, 0);

    ctx->CSSetShaderResources(0, 1, &i0_srv);
    ctx->CSSetUnorderedAccessViews(0, 1, prep0_uav.GetAddressOf(), nullptr);
    ctx->Dispatch((of_w + 15) / 16, (of_h + 15) / 16, 1);
    unbind();

    ctx->CSSetShaderResources(0, 1, &i1_srv);
    ctx->CSSetUnorderedAccessViews(0, 1, prep1_uav.GetAddressOf(), nullptr);
    ctx->Dispatch((of_w + 15) / 16, (of_h + 15) / 16, 1);
    unbind();

    if (!use_direct_reg) {
      ctx->CopyResource(reg_in0_tex.Get(), prep0_tex.Get());
      ctx->CopyResource(reg_in1_tex.Get(), prep1_tex.Get());
    }

    NV_OF_EXECUTE_INPUT_PARAMS ein = {};
    ein.inputFrame = h_in0;
    ein.referenceFrame = h_in1;
    ein.disableTemporalHints = disable_temporal_hints ? NV_OF_TRUE : NV_OF_FALSE;

    NV_OF_EXECUTE_OUTPUT_PARAMS eout = {};
    eout.outputBuffer = h_fwd;
    if (bidirectional_native) {
      eout.bwdOutputBuffer = h_bwd;
    }
    NV_OF_STATUS st = fn.nvOFExecute(h_of, &ein, &eout);
    if (st != NV_OF_SUCCESS) {
      char eb[96];
      snprintf(eb, sizeof eb, "nvOFExecute fwd status=%d", (int)st);
      last_err = eb;
      return false;
    }
    if (!bidirectional_native) {
      NV_OF_EXECUTE_INPUT_PARAMS bin = {};
      bin.inputFrame = h_in1;
      bin.referenceFrame = h_in0;
      bin.disableTemporalHints = NV_OF_TRUE;
      NV_OF_EXECUTE_OUTPUT_PARAMS bout = {};
      bout.outputBuffer = h_bwd;
      st = fn.nvOFExecute(h_of, &bin, &bout);
      if (st != NV_OF_SUCCESS) {
        char eb[96];
        snprintf(eb, sizeof eb, "nvOFExecute bwd status=%d", (int)st);
        last_err = eb;
        return false;
      }
    }

    set_cb(grid_w, grid_h, full_w, full_h, (float)full_w / (float)of_w, (float)full_h / (float)of_h);
    ctx->CSSetShader(cs_unpack.Get(), nullptr, 0);
    ID3D11ShaderResourceView *srvs[2] = { fwd_srv.Get(), bwd_srv.Get() };
    ctx->CSSetShaderResources(0, 2, srvs);
    ctx->CSSetUnorderedAccessViews(0, 1, &flow0_uav, nullptr);
    ctx->Dispatch((full_w + 15) / 16, (full_h + 15) / 16, 1);
    unbind();
    return true;
  }
};

static uint32_t algo_code_of(const std::string &algo) {
  if (algo == "nearest") return 0;
  if (algo == "integer") return 1;
  if (algo == "bcas") return 2;
  if (algo == "fsr1" || algo == "metalfx") return 3;
  if (algo == "nis") return 4;
  if (algo == "sgsr") return 5;
  if (algo == "anime4k") return 6;
  if (algo == "xbr") return 7;
  if (algo == "cas") return 8;
  if (algo == "passthrough") return 9;
  return 3;
}

static moonbit_bytes_t make_mb_bytes(const void *p, size_t n) {
  moonbit_bytes_t b = moonbit_make_bytes((int32_t)n, 0);
  if (n > 0 && p) memcpy(b, p, n);
  return b;
}

static std::string str_from_mb(moonbit_bytes_t b) {
  int n = Moonbit_array_length(b);
  if (n <= 0) return "";
  return std::string((const char *)b, (size_t)n);
}

static std::string json_escape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if ((unsigned char)c >= 0x20) out.push_back(c);
  }
  return out;
}

static uint64_t query_free_vram_mb(ID3D11Device *dev) {
  const char *sim = getenv("PRISMSCALE_SIMULATE_FREE_VRAM_MB");
  if (sim && sim[0]) {
    long long v = atoll(sim);
    if (v >= 0) return (uint64_t)v;
  }
  if (!dev) return UINT64_MAX;
  ComPtr<IDXGIDevice> ddev;
  ComPtr<IDXGIAdapter> adap;
  ComPtr<IDXGIAdapter3> adap3;
  if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&ddev)))) return UINT64_MAX;
  if (FAILED(ddev->GetAdapter(&adap))) return UINT64_MAX;
  if (FAILED(adap.As(&adap3))) return UINT64_MAX;
  DXGI_QUERY_VIDEO_MEMORY_INFO vmi = {};
  if (FAILED(adap3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi))) return UINT64_MAX;
  if (vmi.Budget <= vmi.CurrentUsage) return 0ull;
  return (vmi.Budget - vmi.CurrentUsage) / (1024ull * 1024ull);
}

static uint64_t estimate_pipeline_vram_mb(
  uint32_t src_w, uint32_t src_h, uint32_t dst_w, uint32_t dst_h,
  bool use_hdr, bool wants_artcnn, bool fg_enabled, int fg_flow_scale, int fg_multiplier,
  bool beauty_enabled
) {
  uint64_t bpp = use_hdr ? 8ull : 4ull;
  uint64_t dst_px = (uint64_t)dst_w * (uint64_t)dst_h;
  uint64_t src_px = (uint64_t)src_w * (uint64_t)src_h;
  uint64_t bytes = dst_px * bpp * 6ull;
  if (wants_artcnn) {
    bytes += src_px * 20ull + (src_px * 4ull) * 16ull;
  }
  if (fg_enabled) {
    bytes += dst_px * bpp * 3ull;
    uint64_t fscale = (uint64_t)max(35, min(100, fg_flow_scale));
    uint64_t of_px = (dst_px * fscale * fscale) / 10000ull;
    bytes += of_px * 28ull + 128ull * 1024ull * 1024ull;
    if (fg_multiplier >= 3) bytes += 64ull * 1024ull * 1024ull;
  }
  if (beauty_enabled) {
    bytes += 220ull * 1024ull * 1024ull;
  }
  return (bytes + 1024ull * 1024ull - 1ull) / (1024ull * 1024ull);
}

static std::string describe_vram_features_zh(bool wants_artcnn, bool fg_enabled, int fg_mult, const std::string &fg_mode, bool beauty_enabled, bool use_hdr) {
  std::string s;
  auto add = [&](const char *p) { if (!s.empty()) s += " + "; s += p; };
  if (wants_artcnn) add("ArtCNN 神经超分");
  if (fg_enabled) {
    if (fg_mode == "adaptive") add("自适应补帧");
    else if (fg_mult >= 4) add("4× 补帧");
    else if (fg_mult == 3) add("3× 补帧");
    else add("2× 补帧");
  }
  if (beauty_enabled) add("AI 美颜");
  if (use_hdr) add("FP16 HDR");
  return s.empty() ? "画面增强管线" : s;
}

static std::string describe_vram_features_en(bool wants_artcnn, bool fg_enabled, int fg_mult, const std::string &fg_mode, bool beauty_enabled, bool use_hdr) {
  std::string s;
  auto add = [&](const char *p) { if (!s.empty()) s += " + "; s += p; };
  if (wants_artcnn) add("ArtCNN");
  if (fg_enabled) {
    if (fg_mode == "adaptive") add("Adaptive FG");
    else if (fg_mult >= 4) add("4x FG");
    else if (fg_mult == 3) add("3x FG");
    else add("2x FG");
  }
  if (beauty_enabled) add("AI Beauty");
  if (use_hdr) add("FP16 HDR");
  return s.empty() ? "GPU scaling pipeline" : s;
}

static void emit_engine_notice(const char *level, const std::string &msg_zh, const std::string &msg_en) {
  std::string msg = "{\"do\":\"engine_notice\",\"level\":\"";
  msg += json_escape(level ? level : "info");
  msg += "\",\"msg_zh\":\"";
  msg += json_escape(msg_zh);
  msg += "\",\"msg_en\":\"";
  msg += json_escape(msg_en);
  msg += "\"}";
  ps_tell_json(msg.c_str());
}

static bool probe_nvofa_dll(std::string &detail) {
  wchar_t sysdir[MAX_PATH] = {};
  UINT n = GetSystemDirectoryW(sysdir, MAX_PATH);
  if (n == 0 || n >= MAX_PATH - 20) {
    detail = "nvOFAPI64.dll not present";
    return false;
  }
  std::wstring full(sysdir, n);
  full += L"\\nvOFAPI64.dll";
  DWORD attr = GetFileAttributesW(full.c_str());
  if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY)) {
    detail = "nvOFAPI64.dll not present";
    return false;
  }
  detail = "NVIDIA NVOFA HW (nvOFAPI64.dll)";
  return true;
}

static double query_sdr_white_nits(bool &out_hdr_active, HMONITOR target_mon = nullptr) {
  out_hdr_active = false;
  double nits = 240.0;
  wchar_t target_dev[CCHDEVICENAME] = {};
  if (target_mon) {
    MONITORINFOEXW mi = {};
    mi.cbSize = sizeof(mi);
    if (GetMonitorInfoW(target_mon, &mi)) {
      wcsncpy(target_dev, mi.szDevice, CCHDEVICENAME - 1);
    }
  }
  ComPtr<IDXGIFactory6> fac;
  if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) {
    ComPtr<IDXGIAdapter1> ad;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
      ComPtr<IDXGIOutput> out;
      for (UINT j = 0; ad->EnumOutputs(j, &out) != DXGI_ERROR_NOT_FOUND; j++) {
        ComPtr<IDXGIOutput6> o6;
        if (SUCCEEDED(out.As(&o6))) {
          DXGI_OUTPUT_DESC1 d1 = {};
          if (SUCCEEDED(o6->GetDesc1(&d1))) {
            if (!target_mon || d1.Monitor == target_mon) {
              if (d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) {
                out_hdr_active = true;
              }
            }
          }
        }
        out.Reset();
      }
      ad.Reset();
    }
  }
  UINT32 path_cnt = 0, mode_cnt = 0;
  if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &path_cnt, &mode_cnt) == ERROR_SUCCESS && path_cnt > 0) {
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(path_cnt);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(mode_cnt);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &path_cnt, paths.data(), &mode_cnt, modes.data(), nullptr) == ERROR_SUCCESS) {
      size_t pick = 0;
      if (target_dev[0]) {
        for (size_t i = 0; i < paths.size(); i++) {
          DISPLAYCONFIG_SOURCE_DEVICE_NAME sdn = {};
          sdn.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
          sdn.header.size = sizeof(sdn);
          sdn.header.adapterId = paths[i].sourceInfo.adapterId;
          sdn.header.id = paths[i].sourceInfo.id;
          if (DisplayConfigGetDeviceInfo(&sdn.header) == ERROR_SUCCESS &&
              wcscmp(sdn.viewGdiDeviceName, target_dev) == 0) {
            pick = i;
            break;
          }
        }
      }
      DISPLAYCONFIG_SDR_WHITE_LEVEL wl = {};
      wl.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
      wl.header.size = sizeof(wl);
      wl.header.adapterId = paths[pick].targetInfo.adapterId;
      wl.header.id = paths[pick].targetInfo.id;
      if (DisplayConfigGetDeviceInfo(&wl.header) == ERROR_SUCCESS && wl.SDRWhiteLevel > 0) {
        nits = (double)wl.SDRWhiteLevel * 80.0 / 1000.0;
      }
    }
  }
  return nits;
}

static HMONITOR select_monitor_by_index(int display_index) {
  if (display_index < 0) return nullptr;
  ComPtr<IDXGIFactory6> fac;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) return nullptr;
  int idx = 0;
  ComPtr<IDXGIAdapter1> ad;
  for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
    ComPtr<IDXGIOutput> out;
    for (UINT j = 0; ad->EnumOutputs(j, &out) != DXGI_ERROR_NOT_FOUND; j++) {
      DXGI_OUTPUT_DESC desc = {};
      if (SUCCEEDED(out->GetDesc(&desc))) {
        if (idx == display_index) return desc.Monitor;
        idx++;
      }
      out.Reset();
    }
    ad.Reset();
  }
  return nullptr;
}

static bool encode_rgba_png(const uint8_t *rgba, uint32_t w, uint32_t h, std::vector<uint8_t> &out_png) {
  out_png.clear();
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  ComPtr<IWICImagingFactory> fac;
  if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac)))) return false;
  ComPtr<IStream> memStream;
  if (FAILED(CreateStreamOnHGlobal(nullptr, TRUE, &memStream))) return false;
  ComPtr<IWICBitmapEncoder> enc;
  if (FAILED(fac->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc))) return false;
  if (FAILED(enc->Initialize(memStream.Get(), WICBitmapEncoderNoCache))) return false;
  ComPtr<IWICBitmapFrameEncode> frame;
  if (FAILED(enc->CreateNewFrame(&frame, nullptr))) return false;
  if (FAILED(frame->Initialize(nullptr))) return false;
  if (FAILED(frame->SetSize(w, h))) return false;
  WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
  if (FAILED(frame->SetPixelFormat(&fmt))) return false;
  std::vector<uint8_t> bgra((size_t)w * h * 4);
  for (size_t i = 0; i < (size_t)w * h; i++) {
    bgra[i * 4 + 0] = rgba[i * 4 + 2];
    bgra[i * 4 + 1] = rgba[i * 4 + 1];
    bgra[i * 4 + 2] = rgba[i * 4 + 0];
    bgra[i * 4 + 3] = rgba[i * 4 + 3];
  }
  if (FAILED(frame->WritePixels(h, w * 4, w * h * 4, bgra.data()))) return false;
  if (FAILED(frame->Commit())) return false;
  if (FAILED(enc->Commit())) return false;

  HGLOBAL hg = nullptr;
  if (FAILED(GetHGlobalFromStream(memStream.Get(), &hg)) || !hg) return false;
  SIZE_T sz = GlobalSize(hg);
  void *ptr = GlobalLock(hg);
  if (!ptr || sz == 0) return false;
  out_png.assign((const uint8_t *)ptr, (const uint8_t *)ptr + sz);
  GlobalUnlock(hg);
  return true;
}

static bool encode_rgba_jpeg(const uint8_t *rgba, uint32_t w, uint32_t h, std::vector<uint8_t> &out_jpg, float quality = 0.92f) {
  out_jpg.clear();
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  ComPtr<IWICImagingFactory> fac;
  if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac)))) return false;
  ComPtr<IStream> memStream;
  if (FAILED(CreateStreamOnHGlobal(nullptr, TRUE, &memStream))) return false;
  ComPtr<IWICBitmapEncoder> enc;
  if (FAILED(fac->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &enc))) return false;
  if (FAILED(enc->Initialize(memStream.Get(), WICBitmapEncoderNoCache))) return false;
  ComPtr<IWICBitmapFrameEncode> frame;
  ComPtr<IPropertyBag2> props;
  if (FAILED(enc->CreateNewFrame(&frame, &props))) return false;
  if (props) {
    PROPBAG2 opt = {};
    opt.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
    VARIANT var;
    VariantInit(&var);
    var.vt = VT_R4;
    var.fltVal = quality;
    props->Write(1, &opt, &var);
  }
  if (FAILED(frame->Initialize(props.Get()))) return false;
  if (FAILED(frame->SetSize(w, h))) return false;
  WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
  if (FAILED(frame->SetPixelFormat(&fmt))) return false;
  UINT stride = ((w * 3u) + 3u) & ~3u;
  std::vector<uint8_t> bgr((size_t)stride * h);
  for (uint32_t y = 0; y < h; y++) {
    const uint8_t *src = rgba + (size_t)y * w * 4;
    uint8_t *dst = bgr.data() + (size_t)y * stride;
    for (uint32_t x = 0; x < w; x++) {
      dst[x * 3 + 0] = src[x * 4 + 2];
      dst[x * 3 + 1] = src[x * 4 + 1];
      dst[x * 3 + 2] = src[x * 4 + 0];
    }
  }
  if (FAILED(frame->WritePixels(h, stride, (UINT)bgr.size(), bgr.data()))) return false;
  if (FAILED(frame->Commit())) return false;
  if (FAILED(enc->Commit())) return false;

  HGLOBAL hg = nullptr;
  if (FAILED(GetHGlobalFromStream(memStream.Get(), &hg)) || !hg) return false;
  SIZE_T sz = GlobalSize(hg);
  void *ptr = GlobalLock(hg);
  if (!ptr || sz == 0) return false;
  out_jpg.assign((const uint8_t *)ptr, (const uint8_t *)ptr + sz);
  GlobalUnlock(hg);
  return true;
}

static bool save_png_file(const std::string &path, const uint8_t *rgba, uint32_t w, uint32_t h) {
  std::vector<uint8_t> png;
  if (!encode_rgba_png(rgba, w, h, png)) return false;
  FILE *f = fopen(path.c_str(), "wb");
  if (!f) return false;
  fwrite(png.data(), 1, png.size(), f);
  fclose(f);
  return true;
}

static bool decode_image_file_rgba(const std::string &path, std::vector<uint8_t> &out_rgba, uint32_t &out_w, uint32_t &out_h) {
  out_rgba.clear();
  out_w = 0; out_h = 0;
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wn <= 0) return false;
  std::wstring wpath((size_t)wn, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wn);
  ComPtr<IWICImagingFactory> fac;
  if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac)))) return false;
  ComPtr<IWICBitmapDecoder> dec;
  if (FAILED(fac->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad, &dec))) return false;
  ComPtr<IWICBitmapFrameDecode> frame;
  if (FAILED(dec->GetFrame(0, &frame))) return false;
  ComPtr<IWICFormatConverter> conv;
  if (FAILED(fac->CreateFormatConverter(&conv))) return false;
  if (FAILED(conv->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) return false;
  UINT w = 0, h = 0;
  if (FAILED(conv->GetSize(&w, &h)) || w < 32 || h < 32) return false;
  out_rgba.resize((size_t)w * h * 4);
  if (FAILED(conv->CopyPixels(nullptr, w * 4, (UINT)out_rgba.size(), out_rgba.data()))) return false;
  out_w = w;
  out_h = h;
  return true;
}

static void fill_synthetic_scene(std::vector<uint8_t> &rgba, uint32_t w, uint32_t h) {
  rgba.resize((size_t)w * h * 4);
  for (uint32_t y = 0; y < h; y++) {
    float v = (float)y / (float)h;
    for (uint32_t x = 0; x < w; x++) {
      float u = (float)x / (float)w;
      float r = 0.08f + 0.25f * (1.0f - v) + 0.15f * sinf(u * 12.0f + v * 4.0f);
      float g = 0.10f + 0.30f * (1.0f - v) + 0.10f * cosf(u * 8.0f - v * 6.0f);
      float b = 0.18f + 0.45f * (1.0f - v);
      if (fabsf((u * 1.4f - v) - 0.15f) < 0.0045f) { r = 0.96f; g = 0.85f; b = 0.32f; }
      if (fabsf((u * 0.7f + v) - 1.05f) < 0.005f) { r = 0.24f; g = 0.86f; b = 0.98f; }
      float cx = u - 0.34f, cy = (v - 0.46f) * ((float)h / (float)w);
      float rad = sqrtf(cx * cx + cy * cy);
      if (rad < 0.18f) {
        if (fabsf(sinf(rad * 140.0f)) < 0.18f) { r = 0.05f; g = 0.06f; b = 0.09f; }
        else { r = 0.92f; g = 0.56f; b = 0.42f; }
      }
      if (u > 0.58f && u < 0.90f && v > 0.16f && v < 0.72f) {
        uint32_t gx = (x / 4) & 1u, gy = (y / 4) & 1u;
        float chk = (gx ^ gy) ? 0.86f : 0.16f;
        r = chk * 0.85f; g = chk * 0.95f; b = chk;
        float spx = (u - 0.74f) * 14.0f, spy = (v - 0.44f) * 14.0f;
        if (fabsf(spx) + fabsf(spy) < 1.8f) { r = 0.95f; g = 0.28f; b = 0.36f; }
      }
      if (v > 0.84f && v < 0.90f && u > 0.08f && u < 0.48f) { r = 0.20f; g = 0.84f; b = 0.58f; }
      size_t idx = ((size_t)y * w + x) * 4;
      rgba[idx + 0] = (uint8_t)(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f);
      rgba[idx + 1] = (uint8_t)(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f);
      rgba[idx + 2] = (uint8_t)(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f);
      rgba[idx + 3] = 255;
    }
  }
}

static bool is_static_hud_pixel(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
  int cx = (int)(w / 2), cy = (int)(h / 2);
  int dx = (int)x - cx, dy = (int)y - cy;
  if ((abs(dy) <= 1 && abs(dx) >= 5 && abs(dx) <= 22) || (abs(dx) <= 1 && abs(dy) >= 5 && abs(dy) <= 22)) return true;
  if (abs(dx) <= 2 && abs(dy) <= 2) return true;
  int hx0 = (int)(w * 0.06f), hx1 = (int)(w * 0.36f);
  int hy0 = (int)(h * 0.82f), hy1 = (int)(h * 0.92f);
  if ((int)x >= hx0 && (int)x <= hx1 && (int)y >= hy0 && (int)y <= hy1) return true;
  int mx0 = (int)(w * 0.80f), mx1 = (int)(w * 0.95f);
  int my0 = (int)(h * 0.06f), my1 = (int)(h * 0.28f);
  if ((int)x >= mx0 && (int)x <= mx1 && (int)y >= my0 && (int)y <= my1) return true;
  int sx0 = (int)(w * 0.36f), sx1 = (int)(w * 0.64f);
  int sy0 = (int)(h * 0.56f), sy1 = (int)(h * 0.61f);
  if ((int)x >= sx0 && (int)x <= sx1 && (int)y >= sy0 && (int)y <= sy1) return true;
  return false;
}

static void fill_motion_scene(std::vector<uint8_t> &rgba, uint32_t w, uint32_t h, float t) {
  rgba.resize((size_t)w * h * 4);
  float bg_dx = 6.0f * t;
  float obj_dx = 18.0f * t, obj_dy = 8.0f * t;
  float spr_dx = -14.0f * t, spr_dy = 10.0f * t;

  for (uint32_t y = 0; y < h; y++) {
    float v = (float)y / (float)h;
    for (uint32_t x = 0; x < w; x++) {
      float u = (float)x / (float)w;
      float ub = ((float)x - bg_dx) / (float)w;
      float r = 0.07f + 0.20f * (1.0f - v) + 0.12f * sinf(ub * 18.0f + v * 5.0f);
      float g = 0.10f + 0.24f * (1.0f - v) + 0.09f * cosf(ub * 14.0f - v * 6.0f);
      float b = 0.17f + 0.36f * (1.0f - v);

      // Moving textured anime rings & object crossing directly behind center crosshair + subtitle bar
      float ox = ((float)x - obj_dx) / (float)w;
      float oy = ((float)y - obj_dy) / (float)h;
      float rcx = ox - 0.47f, rcy = (oy - 0.48f) * ((float)h / (float)w);
      float rad = sqrtf(rcx * rcx + rcy * rcy);
      if (rad < 0.19f) {
        float ring = fabsf(sinf(rad * 125.0f));
        if (ring < 0.22f) { r = 0.08f; g = 0.11f; b = 0.18f; }
        else { r = 0.92f; g = 0.54f; b = 0.32f; }
      }

      // Moving diagonal energy beams crossing behind HUD
      float d1 = fabsf((ox * 1.35f - oy) - 0.12f);
      if (d1 < 0.012f) { r = 0.96f; g = 0.84f; b = 0.28f; }
      float d2 = fabsf((ox * 0.72f + oy) - 1.02f);
      if (d2 < 0.012f) { r = 0.22f; g = 0.82f; b = 0.98f; }

      // Moving textured block on right crossing behind minimap
      float bx = ((float)x - spr_dx) / (float)w;
      float by = ((float)y - spr_dy) / (float)h;
      if (bx > 0.64f && bx < 0.86f && by > 0.16f && by < 0.44f) {
        int gx = ((int)((float)x - spr_dx) / 8) & 1;
        int gy = ((int)((float)y - spr_dy) / 8) & 1;
        float chk = (gx ^ gy) ? 0.84f : 0.22f;
        r = chk * 0.92f; g = chk * 0.46f; b = chk * 0.52f;
      }

      // Static HUD overlays (0 motion)
      int cx = (int)(w / 2), cy = (int)(h / 2);
      int dx = (int)x - cx, dy = (int)y - cy;
      if ((abs(dy) <= 1 && abs(dx) >= 5 && abs(dx) <= 22) || (abs(dx) <= 1 && abs(dy) >= 5 && abs(dy) <= 22)) {
        r = 0.98f; g = 0.99f; b = 1.0f;
      } else if (abs(dx) <= 2 && abs(dy) <= 2) {
        r = 0.18f; g = 0.95f; b = 0.72f;
      }

      int hx0 = (int)(w * 0.06f), hx1 = (int)(w * 0.36f);
      int hy0 = (int)(h * 0.82f), hy1 = (int)(h * 0.92f);
      if ((int)x >= hx0 && (int)x <= hx1 && (int)y >= hy0 && (int)y <= hy1) {
        bool border = ((int)x <= hx0 + 2 || (int)x >= hx1 - 2 || (int)y <= hy0 + 2 || (int)y >= hy1 - 2);
        if (border) { r = 0.86f; g = 0.92f; b = 0.98f; }
        else {
          float fu = (float)((int)x - hx0) / (float)(hx1 - hx0);
          float fv = (float)((int)y - hy0) / (float)(hy1 - hy0);
          r = 0.08f; g = 0.10f; b = 0.15f;
          if (fv > 0.22f && fv < 0.54f && fu > 0.05f && fu < 0.78f) { r = 0.18f; g = 0.88f; b = 0.56f; }
          if (fv > 0.66f && fv < 0.82f && fu > 0.05f && fu < 0.62f) { r = 0.96f; g = 0.74f; b = 0.20f; }
        }
      }

      int mx0 = (int)(w * 0.80f), mx1 = (int)(w * 0.95f);
      int my0 = (int)(h * 0.06f), my1 = (int)(h * 0.28f);
      if ((int)x >= mx0 && (int)x <= mx1 && (int)y >= my0 && (int)y <= my1) {
        bool border = ((int)x <= mx0 + 2 || (int)x >= mx1 - 2 || (int)y <= my0 + 2 || (int)y >= my1 - 2);
        if (border) { r = 0.34f; g = 0.84f; b = 0.98f; }
        else {
          r = 0.07f; g = 0.11f; b = 0.16f;
          int mcx = (mx0 + mx1) / 2, mcy = (my0 + my1) / 2;
          if (abs((int)x - mcx) + abs((int)y - mcy) <= 6) { r = 0.98f; g = 0.34f; b = 0.42f; }
        }
      }

      // Crisp static subtitle/caption HUD bar directly over moving rings
      int sx0 = (int)(w * 0.36f), sx1 = (int)(w * 0.64f);
      int sy0 = (int)(h * 0.56f), sy1 = (int)(h * 0.61f);
      if ((int)x >= sx0 && (int)x <= sx1 && (int)y >= sy0 && (int)y <= sy1) {
        bool border = ((int)x <= sx0 + 1 || (int)x >= sx1 - 1 || (int)y <= sy0 + 1 || (int)y >= sy1 - 1);
        if (border) { r = 0.78f; g = 0.88f; b = 0.98f; }
        else {
          r = 0.06f; g = 0.08f; b = 0.13f;
          int lx = (int)x - sx0, ly = (int)y - sy0;
          int sh = sy1 - sy0;
          if (ly > sh / 4 && ly < (sh * 3) / 4 && ((lx / 6) % 2 == 1) && (lx > 10 && lx < (sx1 - sx0) - 10)) {
            r = 0.96f; g = 0.98f; b = 1.0f;
          }
        }
      }

      size_t idx = ((size_t)y * w + x) * 4;
      rgba[idx + 0] = (uint8_t)(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f);
      rgba[idx + 1] = (uint8_t)(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f);
      rgba[idx + 2] = (uint8_t)(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f);
      rgba[idx + 3] = 255;
    }
  }
}

static double compute_psnr(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double mse = 0.0;
  size_t count = a.size() / 4;
  for (size_t i = 0; i < count; i++) {
    for (int c = 0; c < 3; c++) {
      double d = (double)a[i * 4 + c] - (double)b[i * 4 + c];
      mse += d * d;
    }
  }
  mse /= (double)(count * 3);
  if (mse < 1e-6) return 60.0;
  return 10.0 * log10((255.0 * 255.0) / mse);
}

static void compute_fg_region_psnr(
  const std::vector<uint8_t> &pred,
  const std::vector<uint8_t> &gt,
  const std::vector<uint8_t> &i0,
  const std::vector<uint8_t> &i1,
  uint32_t w, uint32_t h,
  double &out_all, double &out_motion, double &out_hud
) {
  double mse_all = 0.0, mse_mot = 0.0, mse_hud = 0.0;
  size_t n_all = 0, n_mot = 0, n_hud = 0;
  for (uint32_t y = 0; y < h; y++) {
    for (uint32_t x = 0; x < w; x++) {
      size_t idx = ((size_t)y * w + x) * 4;
      double err = 0.0;
      double tdiff = 0.0;
      for (int c = 0; c < 3; c++) {
        double d = (double)pred[idx + c] - (double)gt[idx + c];
        err += d * d;
        tdiff += fabs((double)i1[idx + c] - (double)i0[idx + c]);
      }
      mse_all += err;
      n_all++;
      if (is_static_hud_pixel(x, y, w, h)) {
        mse_hud += err;
        n_hud++;
      } else if (tdiff > 18.0) {
        mse_mot += err;
        n_mot++;
      }
    }
  }
  auto to_db = [](double sum, size_t n) -> double {
    if (n == 0) return 60.0;
    double m = sum / (double)(n * 3);
    if (m < 1e-4) return 60.0;
    return 10.0 * log10((255.0 * 255.0) / m);
  };
  out_all = to_db(mse_all, n_all);
  out_motion = to_db(mse_mot, n_mot);
  out_hud = to_db(mse_hud, n_hud);
}

struct FlowGpuPipeline {
  ComPtr<ID3D11ComputeShader> cs_luma, cs_down, cs_coarse, cs_refine, cs_down_rgb, cs_filter, cs_scene, cs_splat, cs_splat_res, cs_splat_smooth, cs_synth, cs_vis;
  ComPtr<ID3D11Buffer> cb;
  ComPtr<ID3D11SamplerState> samp;

  uint32_t w = 0, h = 0, fw = 0, fh = 0;
  bool pyr_allocated = false;
  uint32_t aux_slot = 0;
  uint32_t lw[4] = {}, lh[4] = {};
  ComPtr<ID3D11Texture2D> pyr0[4], pyr1[4], flow[4], flow_i0, flow_i1, flow_filt, aux_mask[2], splat_fwd_id, splat_bwd_id, splat_flow, splat_aux, splat_flow2, splat_aux2, scene_tex, synth_tex, vis_tex, stage_rgba;
  ComPtr<ID3D11ShaderResourceView> pyr0_srv[4], pyr1_srv[4], flow_srv[4], flow_i0_srv, flow_i1_srv, flow_filt_srv, aux_srv[2], splat_fwd_srv, splat_bwd_srv, splat_flow_srv, splat_aux_srv, splat_flow2_srv, splat_aux2_srv, scene_srv, synth_srv;
  ComPtr<ID3D11UnorderedAccessView> pyr0_uav[4], pyr1_uav[4], flow_uav[4], flow_i0_uav, flow_i1_uav, flow_filt_uav, aux_uav[2], splat_fwd_uav, splat_bwd_uav, splat_flow_uav, splat_aux_uav, splat_flow2_uav, splat_aux2_uav, scene_uav, synth_uav, vis_uav;

  ID3D11ShaderResourceView *cur_aux_srv() const { return aux_srv[aux_slot].Get(); }

  static std::vector<std::vector<uint8_t>> &cached_synth_blobs() {
    static std::vector<std::vector<uint8_t>> blobs;
    return blobs;
  }

  static std::vector<std::vector<uint8_t>> &cached_pyr_blobs() {
    static std::vector<std::vector<uint8_t>> blobs;
    return blobs;
  }

  static std::mutex &cache_mutex() {
    static std::mutex mu;
    return mu;
  }

  static std::wstring cache_file_path(bool synth_only) {
    wchar_t base[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L"";
    std::wstring dir = std::wstring(base) + L"\\PrismScale";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir + (synth_only ? L"\\prismflow_synth_v11.cso" : L"\\prismflow_pyr_v10.cso");
  }

  static bool load_disk_cache(bool synth_only, uint32_t expected_count, std::vector<std::vector<uint8_t>> &out) {
    std::wstring p = cache_file_path(synth_only);
    if (p.empty()) return false;
    FILE *f = _wfopen(p.c_str(), L"rb");
    if (!f) return false;
    uint32_t magic = 0, count = 0;
    bool ok = (fread(&magic, 4, 1, f) == 1 && magic == 0x32465350u && fread(&count, 4, 1, f) == 1 && count == expected_count);
    if (ok) {
      out.resize(count);
      for (uint32_t i = 0; i < count; i++) {
        uint32_t sz = 0;
        if (fread(&sz, 4, 1, f) != 1 || sz == 0 || sz > 8u * 1024u * 1024u) { ok = false; break; }
        out[i].resize(sz);
        if (fread(out[i].data(), 1, sz, f) != sz) { ok = false; break; }
      }
    }
    fclose(f);
    if (!ok) out.clear();
    return ok;
  }

  static void save_disk_cache(bool synth_only, const std::vector<std::vector<uint8_t>> &blobs) {
    if (blobs.empty()) return;
    std::wstring p = cache_file_path(synth_only);
    if (p.empty()) return;
    std::wstring tmp = p + L".tmp";
    FILE *f = _wfopen(tmp.c_str(), L"wb");
    if (!f) return;
    uint32_t magic = 0x32465350u, count = (uint32_t)blobs.size();
    fwrite(&magic, 4, 1, f);
    fwrite(&count, 4, 1, f);
    for (uint32_t i = 0; i < count; i++) {
      uint32_t sz = (uint32_t)blobs[i].size();
      fwrite(&sz, 4, 1, f);
      fwrite(blobs[i].data(), 1, sz, f);
    }
    fclose(f);
    MoveFileExW(tmp.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING);
  }

  static bool load_or_compile_group(
    bool synth_only,
    const char *const *entries,
    const UINT *opt_flags,
    uint32_t count,
    std::vector<std::vector<uint8_t>> &mem_cache,
    std::atomic<bool> *keep_running,
    std::vector<std::vector<uint8_t>> &out_blobs
  ) {
    {
      std::lock_guard<std::mutex> lk(cache_mutex());
      if (mem_cache.size() == count) {
        out_blobs = mem_cache;
      } else if (load_disk_cache(synth_only, count, out_blobs)) {
        mem_cache = out_blobs;
      }
    }
    if (out_blobs.size() != count) {
      out_blobs.resize(count);
      size_t src_len = strlen(kHlslFlowSource);
      for (uint32_t i = 0; i < count; i++) {
        if (keep_running && !keep_running->load()) return false;
        ComPtr<ID3DBlob> blob, err;
        if (FAILED(D3DCompile(kHlslFlowSource, src_len, "prismflow.hlsl", nullptr, nullptr, entries[i], "cs_5_0", opt_flags[i], 0, &blob, &err))) {
          if (err && err->GetBufferPointer()) {
            fprintf(stderr, "PrismFlow D3DCompile(%s) failed: %.*s\n", entries[i], (int)err->GetBufferSize(), (const char *)err->GetBufferPointer());
          }
          return false;
        }
        const uint8_t *bp = (const uint8_t *)blob->GetBufferPointer();
        out_blobs[i].assign(bp, bp + blob->GetBufferSize());
      }
      std::lock_guard<std::mutex> lk(cache_mutex());
      mem_cache = out_blobs;
      save_disk_cache(synth_only, out_blobs);
    }
    return true;
  }

  bool init_shaders(ID3D11Device *dev, std::atomic<bool> *keep_running = nullptr, bool only_filter_synth = false) {
    if (only_filter_synth && cs_down_rgb && cs_filter && cs_scene && cs_splat && cs_splat_res && cs_splat_smooth && cs_synth && cb && samp) return true;
    if (!only_filter_synth && cs_luma && cs_down && cs_coarse && cs_refine && cs_down_rgb && cs_filter && cs_scene && cs_splat && cs_splat_res && cs_splat_smooth && cs_synth && cs_vis && cb && samp) return true;

    if (!cs_down_rgb || !cs_filter || !cs_scene || !cs_splat || !cs_splat_res || !cs_splat_smooth || !cs_synth) {
      const char *synth_entries[7] = { "CSFlowDownRgb", "CSFlowFilterHud", "CSSceneCheck", "CSFlowSplat", "CSFlowSplatResolve", "CSFlowSplatSmooth", "CSSynthesize" };
      const UINT synth_flags[7] = {
        D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCOMPILE_OPTIMIZATION_LEVEL1, D3DCOMPILE_OPTIMIZATION_LEVEL3,
        D3DCOMPILE_OPTIMIZATION_LEVEL1, D3DCOMPILE_OPTIMIZATION_LEVEL1, D3DCOMPILE_OPTIMIZATION_LEVEL3,
        D3DCOMPILE_OPTIMIZATION_LEVEL3
      };
      std::vector<std::vector<uint8_t>> sblobs;
      if (!load_or_compile_group(true, synth_entries, synth_flags, 7u, cached_synth_blobs(), keep_running, sblobs)) return false;
      ComPtr<ID3D11ComputeShader> *souts[7] = { &cs_down_rgb, &cs_filter, &cs_scene, &cs_splat, &cs_splat_res, &cs_splat_smooth, &cs_synth };
      for (int i = 0; i < 7; i++) {
        if (*souts[i]) continue;
        if (keep_running && !keep_running->load()) return false;
        if (FAILED(dev->CreateComputeShader(sblobs[i].data(), sblobs[i].size(), nullptr, &(*souts[i])))) return false;
      }
    }

    if (!only_filter_synth && (!cs_luma || !cs_down || !cs_coarse || !cs_refine || !cs_vis)) {
      const char *pyr_entries[5] = { "CSLumaGrad", "CSDown2", "CSFlowCoarse", "CSFlowRefine", "CSVisualize" };
      const UINT pyr_flags[5] = {
        D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCOMPILE_OPTIMIZATION_LEVEL3,
        D3DCOMPILE_OPTIMIZATION_LEVEL1, D3DCOMPILE_OPTIMIZATION_LEVEL1,
        D3DCOMPILE_OPTIMIZATION_LEVEL3
      };
      std::vector<std::vector<uint8_t>> pblobs;
      if (!load_or_compile_group(false, pyr_entries, pyr_flags, 5u, cached_pyr_blobs(), keep_running, pblobs)) return false;
      ComPtr<ID3D11ComputeShader> *pouts[5] = { &cs_luma, &cs_down, &cs_coarse, &cs_refine, &cs_vis };
      for (int i = 0; i < 5; i++) {
        if (*pouts[i]) continue;
        if (keep_running && !keep_running->load()) return false;
        if (FAILED(dev->CreateComputeShader(pblobs[i].data(), pblobs[i].size(), nullptr, &(*pouts[i])))) return false;
      }
    }

    if (!cb) {
      D3D11_BUFFER_DESC bd = {};
      bd.ByteWidth = sizeof(FlowConstants);
      bd.Usage = D3D11_USAGE_DYNAMIC;
      bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
      bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
      if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb))) return false;
    }

    if (!samp) {
      D3D11_SAMPLER_DESC sd = {};
      sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
      sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
      if (FAILED(dev->CreateSamplerState(&sd, &samp))) return false;
    }
    return true;
  }

  bool ensure_size(ID3D11Device *dev, uint32_t nw, uint32_t nh, DXGI_FORMAT synth_fmt = DXGI_FORMAT_R8G8B8A8_UNORM,
                   bool for_live = false, bool alloc_pyr = true, uint32_t nfw = 0u, uint32_t nfh = 0u) {
    uint32_t want_fw = (nfw >= 64u) ? nfw : ((nw > 1280u) ? min(960u, nw / 2u) : nw);
    uint32_t want_fh = (nfh >= 64u) ? nfh : ((nh > 720u) ? min(540u, nh / 2u) : nh);
    if (w == nw && h == nh && fw == want_fw && fh == want_fh && synth_tex && (!alloc_pyr || pyr_allocated)) return true;
    if (fw != want_fw || fh != want_fh) {
      for (int i = 0; i < 4; i++) {
        pyr0[i].Reset(); pyr0_srv[i].Reset(); pyr0_uav[i].Reset();
        pyr1[i].Reset(); pyr1_srv[i].Reset(); pyr1_uav[i].Reset();
        flow[i].Reset(); flow_srv[i].Reset(); flow_uav[i].Reset();
      }
      pyr_allocated = false;
      flow_i0.Reset(); flow_i0_srv.Reset(); flow_i0_uav.Reset();
      flow_i1.Reset(); flow_i1_srv.Reset(); flow_i1_uav.Reset();
      flow_filt.Reset(); flow_filt_srv.Reset(); flow_filt_uav.Reset();
      for (int i = 0; i < 2; i++) { aux_mask[i].Reset(); aux_srv[i].Reset(); aux_uav[i].Reset(); }
      splat_fwd_id.Reset(); splat_fwd_srv.Reset(); splat_fwd_uav.Reset();
      splat_bwd_id.Reset(); splat_bwd_srv.Reset(); splat_bwd_uav.Reset();
      splat_flow.Reset(); splat_flow_srv.Reset(); splat_flow_uav.Reset();
      splat_aux.Reset(); splat_aux_srv.Reset(); splat_aux_uav.Reset();
      splat_flow2.Reset(); splat_flow2_srv.Reset(); splat_flow2_uav.Reset();
      splat_aux2.Reset(); splat_aux2_srv.Reset(); splat_aux2_uav.Reset();
      aux_slot = 0;
    }
    if (w != nw || h != nh) {
      synth_tex.Reset(); synth_srv.Reset(); synth_uav.Reset();
      vis_tex.Reset(); vis_uav.Reset(); stage_rgba.Reset();
    }
    w = nw; h = nh; fw = want_fw; fh = want_fh;
    auto mk_rw = [&](uint32_t tw, uint32_t th, DXGI_FORMAT fmt, ComPtr<ID3D11Texture2D> &tex,
                     ComPtr<ID3D11ShaderResourceView> *srv, ComPtr<ID3D11UnorderedAccessView> *uav) -> bool {
      D3D11_TEXTURE2D_DESC td = {};
      td.Width = tw; td.Height = th; td.MipLevels = 1; td.ArraySize = 1;
      td.Format = fmt; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_DEFAULT;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex))) return false;
      if (srv && FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &(*srv)))) return false;
      if (uav && FAILED(dev->CreateUnorderedAccessView(tex.Get(), nullptr, &(*uav)))) return false;
      return true;
    };
    for (int i = 0; i < 4; i++) {
      lw[i] = (i == 0) ? fw : (lw[i - 1] + 1) / 2;
      lh[i] = (i == 0) ? fh : (lh[i - 1] + 1) / 2;
      if (lw[i] < 16) lw[i] = 16;
      if (lh[i] < 16) lh[i] = 16;
    }
    if (!flow[0] && !mk_rw(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, flow[0], &flow_srv[0], &flow_uav[0])) return false;
    if (alloc_pyr && !pyr_allocated) {
      for (int i = 0; i < 4; i++) {
        if (!mk_rw(lw[i], lh[i], DXGI_FORMAT_R16G16B16A16_FLOAT, pyr0[i], &pyr0_srv[i], &pyr0_uav[i])) return false;
        if (!mk_rw(lw[i], lh[i], DXGI_FORMAT_R16G16B16A16_FLOAT, pyr1[i], &pyr1_srv[i], &pyr1_uav[i])) return false;
        if (i > 0 && !mk_rw(lw[i], lh[i], DXGI_FORMAT_R16G16B16A16_FLOAT, flow[i], &flow_srv[i], &flow_uav[i])) return false;
      }
      pyr_allocated = true;
    }
    if (!flow_i0 && !mk_rw(fw, fh, DXGI_FORMAT_R8G8B8A8_UNORM, flow_i0, &flow_i0_srv, &flow_i0_uav)) return false;
    if (!flow_i1 && !mk_rw(fw, fh, DXGI_FORMAT_R8G8B8A8_UNORM, flow_i1, &flow_i1_srv, &flow_i1_uav)) return false;
    if (!flow_filt && !mk_rw(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, flow_filt, &flow_filt_srv, &flow_filt_uav)) return false;
    for (int i = 0; i < 2; i++) {
      if (!aux_mask[i] && !mk_rw(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, aux_mask[i], &aux_srv[i], &aux_uav[i])) return false;
    }
    if (!splat_fwd_id && !mk_rw(fw, fh, DXGI_FORMAT_R32_UINT, splat_fwd_id, &splat_fwd_srv, &splat_fwd_uav)) return false;
    if (!splat_bwd_id && !mk_rw(fw, fh, DXGI_FORMAT_R32_UINT, splat_bwd_id, &splat_bwd_srv, &splat_bwd_uav)) return false;
    if (!splat_flow && !mk_rw(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, splat_flow, &splat_flow_srv, &splat_flow_uav)) return false;
    if (!splat_aux && !mk_rw(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, splat_aux, &splat_aux_srv, &splat_aux_uav)) return false;
    if (!splat_flow2 && !mk_rw(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, splat_flow2, &splat_flow2_srv, &splat_flow2_uav)) return false;
    if (!splat_aux2 && !mk_rw(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT, splat_aux2, &splat_aux2_srv, &splat_aux2_uav)) return false;
    if (!scene_tex && !mk_rw(1u, 1u, DXGI_FORMAT_R16G16B16A16_FLOAT, scene_tex, &scene_srv, &scene_uav)) return false;
    if (!synth_tex && !mk_rw(w, h, synth_fmt, synth_tex, &synth_srv, &synth_uav)) return false;
    if (!for_live) {
      if (!vis_tex && !mk_rw(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, vis_tex, nullptr, &vis_uav)) return false;
      if (!stage_rgba) {
        D3D11_TEXTURE2D_DESC stg = {};
        stg.Width = w; stg.Height = h; stg.MipLevels = 1; stg.ArraySize = 1;
        stg.Format = DXGI_FORMAT_R8G8B8A8_UNORM; stg.SampleDesc.Count = 1;
        stg.Usage = D3D11_USAGE_STAGING; stg.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(dev->CreateTexture2D(&stg, nullptr, &stage_rgba))) return false;
      }
    }
    return true;
  }

  void set_cb(ID3D11DeviceContext *ctx, uint32_t cw, uint32_t ch, uint32_t pw, uint32_t ph,
              float phase, float split_pos, bool hud_protect, uint32_t vis_mode) {
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      FlowConstants fc = { cw, ch, pw, ph, phase, split_pos, hud_protect ? 1u : 0u, vis_mode };
      memcpy(m.pData, &fc, sizeof fc);
      ctx->Unmap(cb.Get(), 0);
    }
  }

  void unbind(ID3D11DeviceContext *ctx) {
    ID3D11UnorderedAccessView *nu[4] = { nullptr, nullptr, nullptr, nullptr };
    ID3D11ShaderResourceView *ns[8] = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    ctx->CSSetUnorderedAccessViews(0, 4, nu, nullptr);
    ctx->CSSetShaderResources(0, 8, ns);
  }

  void run_filter_and_synth(ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *i0_srv, ID3D11ShaderResourceView *i1_srv,
                            float phase, bool hud_protect, ID3D11UnorderedAccessView *target_uav, bool run_filter,
                            float hdr_scale = 1.0f, bool use_hud_hist = false) {
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
    if (run_filter) {
      set_cb(ctx, fw, fh, w, h, phase, hdr_scale, hud_protect, 0);
      ctx->CSSetShader(cs_down_rgb.Get(), nullptr, 0);
      ctx->CSSetShaderResources(0, 1, &i0_srv);
      ctx->CSSetUnorderedAccessViews(0, 1, flow_i0_uav.GetAddressOf(), nullptr);
      ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
      unbind(ctx);

      ctx->CSSetShaderResources(0, 1, &i1_srv);
      ctx->CSSetUnorderedAccessViews(0, 1, flow_i1_uav.GetAddressOf(), nullptr);
      ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
      unbind(ctx);

      uint32_t prev_slot = aux_slot;
      uint32_t next_slot = aux_slot ^ 1u;
      set_cb(ctx, fw, fh, fw, fh, phase, hdr_scale, hud_protect, use_hud_hist ? 1u : 0u);
      ctx->CSSetShader(cs_filter.Get(), nullptr, 0);
      ID3D11ShaderResourceView *fsrvs[4] = { flow_i0_srv.Get(), flow_i1_srv.Get(), flow_srv[0].Get(), aux_srv[prev_slot].Get() };
      ID3D11UnorderedAccessView *fuavs[2] = { flow_filt_uav.Get(), aux_uav[next_slot].Get() };
      ctx->CSSetShaderResources(0, 4, fsrvs);
      ctx->CSSetUnorderedAccessViews(0, 2, fuavs, nullptr);
      ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
      unbind(ctx);
      aux_slot = next_slot;

      set_cb(ctx, fw, fh, fw, fh, phase, hdr_scale, hud_protect, 0);
      ctx->CSSetShader(cs_scene.Get(), nullptr, 0);
      ID3D11ShaderResourceView *scsrvs[4] = { flow_i0_srv.Get(), flow_i1_srv.Get(), nullptr, aux_srv[aux_slot].Get() };
      ctx->CSSetShaderResources(0, 4, scsrvs);
      ctx->CSSetUnorderedAccessViews(0, 1, scene_uav.GetAddressOf(), nullptr);
      ctx->Dispatch(1, 1, 1);
      unbind(ctx);
    }

    const UINT zeros[4] = { 0u, 0u, 0u, 0u };
    ctx->ClearUnorderedAccessViewUint(splat_fwd_uav.Get(), zeros);
    ctx->ClearUnorderedAccessViewUint(splat_bwd_uav.Get(), zeros);

    set_cb(ctx, fw, fh, fw, fh, phase, hdr_scale, hud_protect, 0);
    ctx->CSSetShader(cs_splat.Get(), nullptr, 0);
    ID3D11ShaderResourceView *spssrvs[4] = { flow_i0_srv.Get(), flow_i1_srv.Get(), flow_filt_srv.Get(), aux_srv[aux_slot].Get() };
    ID3D11UnorderedAccessView *spuavs[4] = { nullptr, nullptr, splat_fwd_uav.Get(), splat_bwd_uav.Get() };
    ctx->CSSetShaderResources(0, 4, spssrvs);
    ctx->CSSetUnorderedAccessViews(0, 4, spuavs, nullptr);
    ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_splat_res.Get(), nullptr, 0);
    ID3D11ShaderResourceView *rsrvs[8] = {
      nullptr, nullptr, flow_filt_srv.Get(), aux_srv[aux_slot].Get(),
      nullptr, nullptr, splat_fwd_srv.Get(), splat_bwd_srv.Get()
    };
    ID3D11UnorderedAccessView *ruavs[2] = { splat_flow_uav.Get(), splat_aux_uav.Get() };
    ctx->CSSetShaderResources(0, 8, rsrvs);
    ctx->CSSetUnorderedAccessViews(0, 2, ruavs, nullptr);
    ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_splat_smooth.Get(), nullptr, 0);
    ID3D11ShaderResourceView *smsrvs[4] = { flow_i0_srv.Get(), nullptr, splat_flow_srv.Get(), splat_aux_srv.Get() };
    ID3D11UnorderedAccessView *smuavs[2] = { splat_flow2_uav.Get(), splat_aux2_uav.Get() };
    ctx->CSSetShaderResources(0, 4, smsrvs);
    ctx->CSSetUnorderedAccessViews(0, 2, smuavs, nullptr);
    ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
    unbind(ctx);

    set_cb(ctx, w, h, fw, fh, phase, hdr_scale, hud_protect, 0);
    ctx->CSSetShader(cs_synth.Get(), nullptr, 0);
    ID3D11ShaderResourceView *ssrvs[6] = {
      i0_srv, i1_srv, splat_flow2_srv.Get(), splat_aux2_srv.Get(), nullptr, scene_srv.Get()
    };
    ctx->CSSetShaderResources(0, 6, ssrvs);
    ctx->CSSetUnorderedAccessViews(0, 1, &target_uav, nullptr);
    ctx->Dispatch((w + 15) / 16, (h + 15) / 16, 1);
    unbind(ctx);
  }

  void run_compute_flow_only(ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *i0_srv, ID3D11ShaderResourceView *i1_srv,
                             bool hud_protect, float hdr_scale = 1.0f, bool use_hud_hist = false) {
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());

    set_cb(ctx, fw, fh, w, h, 0.5f, hdr_scale, hud_protect, 0);
    ctx->CSSetShader(cs_down_rgb.Get(), nullptr, 0);
    ctx->CSSetShaderResources(0, 1, &i0_srv);
    ctx->CSSetUnorderedAccessViews(0, 1, flow_i0_uav.GetAddressOf(), nullptr);
    ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
    unbind(ctx);

    ctx->CSSetShaderResources(0, 1, &i1_srv);
    ctx->CSSetUnorderedAccessViews(0, 1, flow_i1_uav.GetAddressOf(), nullptr);
    ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
    unbind(ctx);

    set_cb(ctx, lw[0], lh[0], lw[0], lh[0], 0.5f, hdr_scale, hud_protect, 0);
    ctx->CSSetShader(cs_luma.Get(), nullptr, 0);
    ID3D11ShaderResourceView *fi0 = flow_i0_srv.Get(), *fi1 = flow_i1_srv.Get();
    ctx->CSSetShaderResources(0, 1, &fi0);
    ctx->CSSetUnorderedAccessViews(0, 1, pyr0_uav[0].GetAddressOf(), nullptr);
    ctx->Dispatch((lw[0] + 15) / 16, (lh[0] + 15) / 16, 1);
    unbind(ctx);

    ctx->CSSetShaderResources(0, 1, &fi1);
    ctx->CSSetUnorderedAccessViews(0, 1, pyr1_uav[0].GetAddressOf(), nullptr);
    ctx->Dispatch((lw[0] + 15) / 16, (lh[0] + 15) / 16, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_down.Get(), nullptr, 0);
    for (int lv = 1; lv < 4; lv++) {
      set_cb(ctx, lw[lv], lh[lv], lw[lv - 1], lh[lv - 1], 0.5f, hdr_scale, hud_protect, 0);
      ctx->CSSetShaderResources(0, 1, pyr0_srv[lv - 1].GetAddressOf());
      ctx->CSSetUnorderedAccessViews(0, 1, pyr0_uav[lv].GetAddressOf(), nullptr);
      ctx->Dispatch((lw[lv] + 15) / 16, (lh[lv] + 15) / 16, 1);
      unbind(ctx);

      ctx->CSSetShaderResources(0, 1, pyr1_srv[lv - 1].GetAddressOf());
      ctx->CSSetUnorderedAccessViews(0, 1, pyr1_uav[lv].GetAddressOf(), nullptr);
      ctx->Dispatch((lw[lv] + 15) / 16, (lh[lv] + 15) / 16, 1);
      unbind(ctx);
    }

    set_cb(ctx, lw[3], lh[3], lw[3], lh[3], 0.5f, hdr_scale, hud_protect, 0);
    ctx->CSSetShader(cs_coarse.Get(), nullptr, 0);
    ID3D11ShaderResourceView *srvs2[2] = { pyr0_srv[3].Get(), pyr1_srv[3].Get() };
    ctx->CSSetShaderResources(0, 2, srvs2);
    ctx->CSSetUnorderedAccessViews(0, 1, flow_uav[3].GetAddressOf(), nullptr);
    ctx->Dispatch((lw[3] + 15) / 16, (lh[3] + 15) / 16, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_refine.Get(), nullptr, 0);
    for (int lv = 2; lv >= 0; lv--) {
      set_cb(ctx, lw[lv], lh[lv], lw[lv + 1], lh[lv + 1], 0.5f, hdr_scale, hud_protect, 0);
      ID3D11ShaderResourceView *srvs3[3] = { pyr0_srv[lv].Get(), pyr1_srv[lv].Get(), flow_srv[lv + 1].Get() };
      ctx->CSSetShaderResources(0, 3, srvs3);
      ctx->CSSetUnorderedAccessViews(0, 1, flow_uav[lv].GetAddressOf(), nullptr);
      ctx->Dispatch((lw[lv] + 15) / 16, (lh[lv] + 15) / 16, 1);
      unbind(ctx);
    }

    uint32_t prev_slot = aux_slot;
    uint32_t next_slot = aux_slot ^ 1u;
    set_cb(ctx, fw, fh, fw, fh, 0.5f, hdr_scale, hud_protect, use_hud_hist ? 1u : 0u);
    ctx->CSSetShader(cs_filter.Get(), nullptr, 0);
    ID3D11ShaderResourceView *fsrvs[4] = { flow_i0_srv.Get(), flow_i1_srv.Get(), flow_srv[0].Get(), aux_srv[prev_slot].Get() };
    ID3D11UnorderedAccessView *fuavs[2] = { flow_filt_uav.Get(), aux_uav[next_slot].Get() };
    ctx->CSSetShaderResources(0, 4, fsrvs);
    ctx->CSSetUnorderedAccessViews(0, 2, fuavs, nullptr);
    ctx->Dispatch((fw + 15) / 16, (fh + 15) / 16, 1);
    unbind(ctx);
    aux_slot = next_slot;

    set_cb(ctx, fw, fh, fw, fh, 0.5f, hdr_scale, hud_protect, 0);
    ctx->CSSetShader(cs_scene.Get(), nullptr, 0);
    ID3D11ShaderResourceView *scsrvs[4] = { flow_i0_srv.Get(), flow_i1_srv.Get(), nullptr, aux_srv[aux_slot].Get() };
    ctx->CSSetShaderResources(0, 4, scsrvs);
    ctx->CSSetUnorderedAccessViews(0, 1, scene_uav.GetAddressOf(), nullptr);
    ctx->Dispatch(1, 1, 1);
    unbind(ctx);
  }

  void run_flow_and_synth(ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *i0_srv, ID3D11ShaderResourceView *i1_srv,
                          float phase, bool hud_protect, ID3D11UnorderedAccessView *target_uav) {
    run_compute_flow_only(ctx, i0_srv, i1_srv, hud_protect, 1.0f, false);
    run_filter_and_synth(ctx, i0_srv, i1_srv, phase, hud_protect, target_uav, false, 1.0f, false);
  }

  void run_visualize(ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *s0, ID3D11ShaderResourceView *s1,
                     ID3D11ShaderResourceView *s2, ID3D11ShaderResourceView *s3,
                     ID3D11ShaderResourceView *s4,
                     uint32_t vis_mode, float split_pos) {
    set_cb(ctx, w, h, w, h, 0.5f, split_pos, true, vis_mode);
    ctx->CSSetShader(cs_vis.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
    ID3D11ShaderResourceView *srvs[5] = { s0, s1, s2, s3, s4 };
    ctx->CSSetShaderResources(0, 5, srvs);
    ctx->CSSetUnorderedAccessViews(0, 1, vis_uav.GetAddressOf(), nullptr);
    ctx->Dispatch((w + 15) / 16, (h + 15) / 16, 1);
    unbind(ctx);
  }

  bool readback_rgba(ID3D11DeviceContext *ctx, ID3D11Texture2D *tex, std::vector<uint8_t> &out) {
    ctx->CopyResource(stage_rgba.Get(), tex);
    D3D11_MAPPED_SUBRESOURCE sm = {};
    if (FAILED(ctx->Map(stage_rgba.Get(), 0, D3D11_MAP_READ, 0, &sm))) return false;
    out.resize((size_t)w * h * 4);
    for (uint32_t y = 0; y < h; y++) {
      memcpy(out.data() + (size_t)y * w * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)w * 4);
    }
    ctx->Unmap(stage_rgba.Get(), 0);
    return true;
  }
};

// Zero-copy Windows.Graphics.Capture (WGC) WinRT COM wrapper.
class WgcCaptureSession {
public:
  ~WgcCaptureSession() { stop(); }
  bool start_item(ID3D11Device *dev, ComPtr<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem> item, bool hdr_fp16, bool capture_cursor) {
    if (!dev || !item) return false;
    typedef HRESULT (WINAPI *PFN_CreateDirect3D11DeviceFromDXGIDevice)(IDXGIDevice *, IInspectable **);
    HMODULE d3d_mod = GetModuleHandleW(L"d3d11.dll");
    auto create_d3d_rt = d3d_mod ? (PFN_CreateDirect3D11DeviceFromDXGIDevice)GetProcAddress(d3d_mod, "CreateDirect3D11DeviceFromDXGIDevice") : nullptr;
    if (!create_d3d_rt) return false;

    ComPtr<IDXGIDevice> dxgi_dev;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&dxgi_dev)))) return false;
    ComPtr<IInspectable> insp;
    if (FAILED(create_d3d_rt(dxgi_dev.Get(), &insp))) return false;
    if (FAILED(insp.As(&rt_device_))) return false;

    item_ = item;
    ABI::Windows::Graphics::SizeInt32 sz = {};
    if (FAILED(item_->get_Size(&sz)) || sz.Width < 32 || sz.Height < 32) { stop(); return false; }
    width_ = (uint32_t)sz.Width;
    height_ = (uint32_t)sz.Height;

    ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFramePoolStatics2> pool_statics;
    if (FAILED(RoGetActivationFactory(HStringReference(RuntimeClass_Windows_Graphics_Capture_Direct3D11CaptureFramePool).Get(), IID_PPV_ARGS(&pool_statics)))) { stop(); return false; }

    fmt_ = hdr_fp16
      ? ABI::Windows::Graphics::DirectX::DirectXPixelFormat_R16G16B16A16Float
      : ABI::Windows::Graphics::DirectX::DirectXPixelFormat_B8G8R8A8UIntNormalized;
    if (FAILED(pool_statics->CreateFreeThreaded(rt_device_.Get(), fmt_, 3, sz, &pool_))) { stop(); return false; }
    if (!frame_ev_) frame_ev_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    arrived_seq_ = std::make_shared<std::atomic<uint64_t>>(0);
    acquired_seq_ = 0;
    if (frame_ev_) {
      ResetEvent(frame_ev_);
      auto seq = arrived_seq_;
      auto cb = Microsoft::WRL::Callback<ABI::Windows::Foundation::ITypedEventHandler<
        ABI::Windows::Graphics::Capture::Direct3D11CaptureFramePool *, IInspectable *>>(
        [ev = frame_ev_, seq](ABI::Windows::Graphics::Capture::IDirect3D11CaptureFramePool *, IInspectable *) -> HRESULT {
          seq->fetch_add(1, std::memory_order_release);
          SetEvent(ev);
          return S_OK;
        });
      if (SUCCEEDED(pool_->add_FrameArrived(cb.Get(), &frame_token_))) {
        has_token_ = true;
      }
    }
    if (FAILED(pool_->CreateCaptureSession(item_.Get(), &session_))) { stop(); return false; }

    ComPtr<ABI::Windows::Graphics::Capture::IGraphicsCaptureSession2> s2;
    if (SUCCEEDED(session_.As(&s2))) s2->put_IsCursorCaptureEnabled(capture_cursor ? TRUE : FALSE);
    ComPtr<ABI::Windows::Graphics::Capture::IGraphicsCaptureSession3> s3;
    if (SUCCEEDED(session_.As(&s3))) s3->put_IsBorderRequired(FALSE);

    if (FAILED(session_->StartCapture())) { stop(); return false; }
    active_ = true;
    return true;
  }

  bool start(ID3D11Device *dev, HWND target, bool hdr_fp16, bool capture_cursor) {
    stop();
    if (!dev || !target || !IsWindow(target)) return false;
    RoInitialize(RO_INIT_MULTITHREADED);
    ComPtr<IGraphicsCaptureItemInterop> item_interop;
    if (FAILED(RoGetActivationFactory(HStringReference(RuntimeClass_Windows_Graphics_Capture_GraphicsCaptureItem).Get(), IID_PPV_ARGS(&item_interop)))) return false;
    ComPtr<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem> item;
    if (FAILED(item_interop->CreateForWindow(target, IID_PPV_ARGS(&item)))) return false;
    return start_item(dev, item, hdr_fp16, capture_cursor);
  }

  bool start_monitor(ID3D11Device *dev, HMONITOR mon, bool hdr_fp16, bool capture_cursor) {
    stop();
    if (!dev || !mon) return false;
    RoInitialize(RO_INIT_MULTITHREADED);
    ComPtr<IGraphicsCaptureItemInterop> item_interop;
    if (FAILED(RoGetActivationFactory(HStringReference(RuntimeClass_Windows_Graphics_Capture_GraphicsCaptureItem).Get(), IID_PPV_ARGS(&item_interop)))) return false;
    ComPtr<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem> item;
    if (FAILED(item_interop->CreateForMonitor(mon, IID_PPV_ARGS(&item)))) return false;
    return start_item(dev, item, hdr_fp16, capture_cursor);
  }

  bool try_acquire(
    ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFrame> &out_frame,
    ComPtr<ID3D11Texture2D> &out_tex,
    uint32_t &out_w,
    uint32_t &out_h,
    double *out_ts_ms = nullptr
  ) {
    if (!active_ || !pool_) return false;
    if (FAILED(pool_->TryGetNextFrame(&out_frame)) || !out_frame) return false;
    acquired_seq_++;
    if (arrived_seq_ && acquired_seq_ > arrived_seq_->load(std::memory_order_acquire)) {
      acquired_seq_ = arrived_seq_->load(std::memory_order_acquire);
    }
    if (out_ts_ms) {
      ABI::Windows::Foundation::TimeSpan ts = {};
      if (SUCCEEDED(out_frame->get_SystemRelativeTime(&ts)) && ts.Duration > 0) {
        *out_ts_ms = (double)ts.Duration / 10000.0;
      } else {
        *out_ts_ms = -1.0;
      }
    }
    ABI::Windows::Graphics::SizeInt32 csz = {};
    if (SUCCEEDED(out_frame->get_ContentSize(&csz)) && csz.Width >= 32 && csz.Height >= 32) {
      if ((uint32_t)csz.Width != width_ || (uint32_t)csz.Height != height_) {
        if (SUCCEEDED(pool_->Recreate(rt_device_.Get(), fmt_, 3, csz))) {
          width_ = (uint32_t)csz.Width;
          height_ = (uint32_t)csz.Height;
        }
      }
    }
    ComPtr<ABI::Windows::Graphics::DirectX::Direct3D11::IDirect3DSurface> surf;
    if (FAILED(out_frame->get_Surface(&surf)) || !surf) { out_frame.Reset(); return false; }
    ComPtr<Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess> access;
    if (FAILED(surf.As(&access))) { out_frame.Reset(); return false; }
    if (FAILED(access->GetInterface(IID_PPV_ARGS(&out_tex))) || !out_tex) { out_frame.Reset(); return false; }
    D3D11_TEXTURE2D_DESC td = {};
    out_tex->GetDesc(&td);
    out_w = (csz.Width >= 32 && (uint32_t)csz.Width <= td.Width) ? (uint32_t)csz.Width : td.Width;
    out_h = (csz.Height >= 32 && (uint32_t)csz.Height <= td.Height) ? (uint32_t)csz.Height : td.Height;
    return true;
  }

  void wait_for_frame(DWORD timeout_ms) {
    if (frame_ev_) {
      MsgWaitForMultipleObjectsEx(1, &frame_ev_, timeout_ms, QS_ALLINPUT, MWMO_ALERTABLE);
    } else {
      Sleep(1);
    }
  }

  void stop() {
    active_ = false;
    if (pool_ && has_token_) {
      pool_->remove_FrameArrived(frame_token_);
      has_token_ = false;
    }
    if (session_) {
      ComPtr<ABI::Windows::Foundation::IClosable> c;
      if (SUCCEEDED(session_.As(&c))) c->Close();
      session_.Reset();
    }
    if (pool_) {
      ComPtr<ABI::Windows::Foundation::IClosable> c;
      if (SUCCEEDED(pool_.As(&c))) c->Close();
      pool_.Reset();
    }
    if (frame_ev_) {
      CloseHandle(frame_ev_);
      frame_ev_ = nullptr;
    }
    item_.Reset();
    rt_device_.Reset();
  }

  bool is_active() const { return active_; }
  bool has_pending() const { return arrived_seq_ && arrived_seq_->load(std::memory_order_acquire) > acquired_seq_; }
  const std::atomic<uint64_t> *arrived_seq_ptr() const { return arrived_seq_.get(); }
  uint64_t acquired_seq() const { return acquired_seq_; }

private:
  bool active_ = false;
  bool has_token_ = false;
  EventRegistrationToken frame_token_ = {};
  HANDLE frame_ev_ = nullptr;
  std::shared_ptr<std::atomic<uint64_t>> arrived_seq_;
  uint64_t acquired_seq_ = 0;
  uint32_t width_ = 0, height_ = 0;
  ABI::Windows::Graphics::DirectX::DirectXPixelFormat fmt_ =
    ABI::Windows::Graphics::DirectX::DirectXPixelFormat_B8G8R8A8UIntNormalized;
  ComPtr<ABI::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice> rt_device_;
  ComPtr<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem> item_;
  ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFramePool> pool_;
  ComPtr<ABI::Windows::Graphics::Capture::IGraphicsCaptureSession> session_;
};

static LiveConfig parse_live_config(const std::string &cfg_json) {
  LiveConfig cfg;
  auto extract_str = [&](const std::string &key, const std::string &fb) -> std::string {
    std::string pat = "\"" + key + "\":\"";
    size_t p = cfg_json.find(pat);
    if (p == std::string::npos) return fb;
    p += pat.size();
    size_t e = cfg_json.find('"', p);
    return (e != std::string::npos) ? cfg_json.substr(p, e - p) : fb;
  };
  auto extract_int = [&](const std::string &key, int fb) -> int {
    std::string pat = "\"" + key + "\":";
    size_t p = cfg_json.find(pat);
    if (p == std::string::npos) return fb;
    return atoi(cfg_json.c_str() + p + pat.size());
  };
  auto extract_bool = [&](const std::string &key, bool fb) -> bool {
    std::string pat = "\"" + key + "\":";
    size_t p = cfg_json.find(pat);
    if (p == std::string::npos) return fb;
    size_t v = p + pat.size();
    if (cfg_json.compare(v, 4, "true") == 0) return true;
    if (cfg_json.compare(v, 5, "false") == 0) return false;
    return fb;
  };

  auto extract_float = [&](const std::string &key, float fb) -> float {
    std::string pat = "\"" + key + "\":";
    size_t p = cfg_json.find(pat);
    if (p == std::string::npos) return fb;
    return (float)atof(cfg_json.c_str() + p + pat.size());
  };

  cfg.scaling_mode = extract_str("scaling_mode", "auto");
  cfg.fit_mode = extract_str("fit_mode", "aspect");
  cfg.scale_factor = max(0.5f, min(8.0f, extract_float("scale_factor", 1.5f)));
  cfg.content_restore = extract_str("content_restore", "off");
  cfg.fg_engine = extract_str("fg_engine", "auto_of");
  cfg.fg_mode = extract_str("fg_mode", "adaptive");
  cfg.fg_multiplier = extract_int("fg_multiplier", 2);
  cfg.fg_target_fps = extract_int("fg_target_fps", 120);
  cfg.fg_flow_scale = extract_int("fg_flow_scale", 50);
  cfg.fg_quality = extract_str("fg_quality", "balanced");
  cfg.fg_hud_protect = extract_bool("fg_hud_protect", true);
  cfg.capture_api = extract_str("capture_api", "wgc");
  cfg.hdr_mode = extract_str("hdr_mode", "auto");
  cfg.sync_mode = extract_str("sync_mode", "vrr");
  cfg.max_latency = extract_int("max_latency", 1);
  cfg.delay_ms = extract_int("delay_ms", 0);
  cfg.vrr_support = extract_bool("vrr_support", true);
  cfg.cursor_clip = extract_bool("cursor_clip", false);
  cfg.cursor_scale = extract_bool("cursor_scale", false);
  cfg.cursor_hide = extract_bool("cursor_hide", false);
  cfg.cursor_decouple = extract_bool("cursor_decouple", true);
  cfg.gpu_index = extract_int("gpu_index", -1);
  cfg.display_index = extract_int("display_index", -1);
  cfg.crop_enabled = extract_bool("crop_enabled", false);
  cfg.crop_left = max(0, extract_int("crop_left", 0));
  cfg.crop_top = max(0, extract_int("crop_top", 0));
  cfg.crop_right = max(0, extract_int("crop_right", 0));
  cfg.crop_bottom = max(0, extract_int("crop_bottom", 0));
  cfg.split_compare = extract_bool("split_compare", false);
  cfg.split_pos = max(0.05f, min(0.95f, extract_float("split_pos", 0.5f)));
  cfg.draw_hud = extract_bool("draw_hud", true);
  std::string hs = extract_str("hud_style", "minimal");
  if (hs == "off") cfg.hud_style = ps_hud::HUD_OFF;
  else if (hs == "pro" || hs == "detail") cfg.hud_style = ps_hud::HUD_DETAIL;
  else cfg.hud_style = ps_hud::HUD_MINIMAL;
  cfg.hud_corner = (extract_str("hud_corner", "top_left") == "top_right") ? 1 : 0;
  cfg.rtx_truehdr = extract_bool("rtx_truehdr", false);
  cfg.lang_en = (extract_str("lang", "zh") == "en");
  cfg.beauty = ps_beauty::BeautySettings::from_preset(extract_str("beauty_mode", "off"));
  if (cfg.beauty.mode != "off") {
    auto opt_f = [&](const char *k, float &dst) {
      float v = extract_float(k, -1.0f);
      if (v >= 0.0f) dst = v;
    };
    opt_f("beauty_smooth", cfg.beauty.smooth);
    opt_f("beauty_detail", cfg.beauty.detail);
    opt_f("beauty_bright", cfg.beauty.bright);
    opt_f("beauty_cool_pink", cfg.beauty.cool_pink);
    opt_f("beauty_dark_circle", cfg.beauty.dark_circle);
    opt_f("beauty_nasolabial", cfg.beauty.nasolabial);
    opt_f("beauty_slim", cfg.beauty.slim);
    opt_f("beauty_slim_cheek", cfg.beauty.slim_cheek);
    opt_f("beauty_slim_nose", cfg.beauty.slim_nose);
    opt_f("beauty_eye", cfg.beauty.eye);
    opt_f("beauty_aegyo_sal", cfg.beauty.aegyo_sal);
    opt_f("beauty_iris_bright", cfg.beauty.iris_bright);
    opt_f("beauty_lip_tint", cfg.beauty.lip_tint);
    opt_f("beauty_contour", cfg.beauty.contour);
    opt_f("beauty_clarity", cfg.beauty.clarity);
    opt_f("beauty_blush", cfg.beauty.blush);
    opt_f("beauty_blemish", cfg.beauty.blemish);
  }

  size_t sp = cfg_json.find("\"stages\":[");
  if (sp != std::string::npos) {
    size_t se = cfg_json.find("]", sp);
    if (se != std::string::npos) {
      std::string arr = cfg_json.substr(sp, se - sp);
      size_t pos = 0;
      while ((pos = arr.find('{', pos)) != std::string::npos) {
        size_t end = arr.find('}', pos);
        if (end == std::string::npos) break;
        std::string obj = arr.substr(pos, end - pos + 1);
        pos = end + 1;
        if (obj.find("\"enabled\":false") != std::string::npos) continue;
        StageSpec st;
        size_t kp = obj.find("\"kind\":\"");
        if (kp != std::string::npos) {
          kp += 8;
          size_t ke = obj.find('"', kp);
          if (ke != std::string::npos) st.kind = obj.substr(kp, ke - kp);
        }
        size_t ap = obj.find("\"param_a\":");
        st.param_a = (ap != std::string::npos) ? (float)atof(obj.c_str() + ap + 10) : 0.65f;
        size_t bp = obj.find("\"param_b\":");
        st.param_b = (bp != std::string::npos) ? (float)atof(obj.c_str() + bp + 10) : 0.0f;
        size_t cp = obj.find("\"custom_path\":\"");
        if (cp != std::string::npos) {
          cp += 15;
          size_t ce = obj.find('"', cp);
          if (ce != std::string::npos) st.custom_path = obj.substr(cp, ce - cp);
        }
        if (!st.kind.empty()) cfg.stages.push_back(st);
      }
    }
  }
  if (cfg.stages.empty()) cfg.stages.push_back({ "passthrough", 0.0f, 0.0f, "" });
  return cfg;
}

static bool compile_custom_shader_d3d11(
  ID3D11Device *dev,
  const std::string &path_or_src,
  ComPtr<ID3D11ComputeShader> &out_cs,
  double &out_ms,
  std::string &out_err
) {
  double t0 = ps_now_ms();
  std::string source = path_or_src;
  if (source.empty()) {
    source = kDefaultCustomHlsl;
  } else if (source.find("CSMain") == std::string::npos) {
    FILE *f = fopen(source.c_str(), "rb");
    if (f) {
      fseek(f, 0, SEEK_END);
      long sz = ftell(f);
      fseek(f, 0, SEEK_SET);
      if (sz > 0 && sz < 4 * 1024 * 1024) {
        source.resize((size_t)sz);
        fread(&source[0], 1, (size_t)sz, f);
      }
      fclose(f);
    } else {
      source = kDefaultCustomHlsl;
    }
  }

  ComPtr<ID3DBlob> blob, err;
  HRESULT hr = D3DCompile(source.data(), source.size(), "custom.hlsl", nullptr, nullptr, "CSMain", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err);
  out_ms = ps_now_ms() - t0;
  if (FAILED(hr)) {
    out_err = err ? std::string((const char *)err->GetBufferPointer(), err->GetBufferSize()) : "D3DCompile failed";
    return false;
  }
  if (FAILED(dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &out_cs))) {
    out_err = "CreateComputeShader failed";
    return false;
  }
  return true;
}

struct LiveEngine {
  std::atomic<bool> running{false};
  std::atomic<bool> split_on{false};
  std::atomic<float> split_pos{0.5f};
  std::atomic<int32_t> hud_style{ps_hud::HUD_MINIMAL};
  std::atomic<int32_t> hud_corner{0};
  std::atomic<bool> lang_en{false};
  std::atomic<int32_t> upscaler_cycle_req{0};
  std::mutex toast_mu;
  std::string toast_text;
  double toast_until_ms = 0.0;
  std::thread worker;
  std::mutex telemetry_mu;
  std::string telemetry_json = "{\"active\":false,\"vram_mb\":0.0,\"backend\":\"Idle (0 MB VRAM)\"}";
};

static LiveEngine g_engine;

static void set_live_toast(const std::string &text, double duration_ms = 1100.0) {
  std::lock_guard<std::mutex> lk(g_engine.toast_mu);
  g_engine.toast_text = text;
  g_engine.toast_until_ms = ps_now_ms() + duration_ms;
}

static std::string get_live_toast(double now_ms) {
  std::lock_guard<std::mutex> lk(g_engine.toast_mu);
  if (now_ms < g_engine.toast_until_ms && !g_engine.toast_text.empty()) {
    return g_engine.toast_text;
  }
  return "";
}

static bool load_or_compile_core_shaders(
  ID3D11Device *dev,
  ComPtr<ID3D11ComputeShader> &cs,
  ComPtr<ID3D11ComputeShader> &cs_hdr
) {
  static std::mutex mu;
  static std::vector<uint8_t> mem_up, mem_hdr;
  std::vector<uint8_t> b_up, b_hdr;
  auto cache_path = []() -> std::wstring {
    wchar_t base[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L"";
    std::wstring dir = std::wstring(base) + L"\\PrismScale";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir + L"\\upscale_core_v7.cso";
  };
  {
    std::lock_guard<std::mutex> lk(mu);
    if (!mem_up.empty() && !mem_hdr.empty()) {
      b_up = mem_up;
      b_hdr = mem_hdr;
    } else {
      std::wstring p = cache_path();
      if (!p.empty()) {
        FILE *f = _wfopen(p.c_str(), L"rb");
        if (f) {
          uint32_t magic = 0, s1 = 0, s2 = 0;
          bool ok = (fread(&magic, 4, 1, f) == 1 && magic == 0x31505553u &&
                     fread(&s1, 4, 1, f) == 1 && s1 > 0 && s1 < 4u * 1024u * 1024u &&
                     fread(&s2, 4, 1, f) == 1 && s2 > 0 && s2 < 4u * 1024u * 1024u);
          if (ok) {
            b_up.resize(s1);
            b_hdr.resize(s2);
            ok = (fread(b_up.data(), 1, s1, f) == s1 && fread(b_hdr.data(), 1, s2, f) == s2);
          }
          fclose(f);
          if (ok) {
            mem_up = b_up;
            mem_hdr = b_hdr;
          } else {
            b_up.clear();
            b_hdr.clear();
          }
        }
      }
    }
  }
  if (b_up.empty() || b_hdr.empty()) {
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3DCompile(kHlslUpscaleSource, strlen(kHlslUpscaleSource), "prismscale.hlsl", nullptr, nullptr, "main", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &blob, &err))) {
      if (err && err->GetBufferPointer()) fprintf(stderr, "Upscale D3DCompile failed: %.*s\n", (int)err->GetBufferSize(), (const char *)err->GetBufferPointer());
      return false;
    }
    b_up.assign((const uint8_t *)blob->GetBufferPointer(), (const uint8_t *)blob->GetBufferPointer() + blob->GetBufferSize());
    blob.Reset(); err.Reset();
    if (FAILED(D3DCompile(kHlslHdrNormalizeSource, strlen(kHlslHdrNormalizeSource), "hdrnorm.hlsl", nullptr, nullptr, "CSHdrNorm", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &blob, &err))) {
      if (err && err->GetBufferPointer()) fprintf(stderr, "HdrNorm D3DCompile failed: %.*s\n", (int)err->GetBufferSize(), (const char *)err->GetBufferPointer());
      return false;
    }
    b_hdr.assign((const uint8_t *)blob->GetBufferPointer(), (const uint8_t *)blob->GetBufferPointer() + blob->GetBufferSize());
    std::lock_guard<std::mutex> lk(mu);
    mem_up = b_up;
    mem_hdr = b_hdr;
    std::wstring p = cache_path();
    if (!p.empty()) {
      std::wstring tmp = p + L".tmp";
      FILE *f = _wfopen(tmp.c_str(), L"wb");
      if (f) {
        uint32_t magic = 0x31505553u;
        uint32_t s1 = (uint32_t)b_up.size(), s2 = (uint32_t)b_hdr.size();
        fwrite(&magic, 4, 1, f);
        fwrite(&s1, 4, 1, f);
        fwrite(&s2, 4, 1, f);
        fwrite(b_up.data(), 1, s1, f);
        fwrite(b_hdr.data(), 1, s2, f);
        fclose(f);
        MoveFileExW(tmp.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING);
      }
    }
  }
  if (FAILED(dev->CreateComputeShader(b_up.data(), b_up.size(), nullptr, &cs))) return false;
  if (FAILED(dev->CreateComputeShader(b_hdr.data(), b_hdr.size(), nullptr, &cs_hdr))) return false;
  return true;
}

static bool create_d3d11_compute(
  ComPtr<ID3D11Device> &dev,
  ComPtr<ID3D11DeviceContext> &ctx,
  ComPtr<ID3D11ComputeShader> &cs,
  ComPtr<ID3D11ComputeShader> &cs_hdr,
  ComPtr<ID3D11Buffer> &cb,
  ComPtr<ID3D11Buffer> &cb_custom,
  ComPtr<ID3D11Buffer> &cb_hdr,
  ComPtr<ID3D11SamplerState> &samp,
  std::string &gpu_name,
  int gpu_index = -1
) {
  D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
  UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT;
  ComPtr<IDXGIAdapter1> chosen_ad;
  if (gpu_index >= 0) {
    ComPtr<IDXGIFactory6> fac;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) {
      int hw_idx = 0;
      std::vector<LUID> seen;
      ComPtr<IDXGIAdapter1> ad;
      for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
        DXGI_ADAPTER_DESC1 desc = {};
        if (SUCCEEDED(ad->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
          bool dup = false;
          for (const auto &s : seen) {
            if (s.LowPart == desc.AdapterLuid.LowPart && s.HighPart == desc.AdapterLuid.HighPart) { dup = true; break; }
          }
          if (!dup) {
            seen.push_back(desc.AdapterLuid);
            if (hw_idx == gpu_index) { chosen_ad = ad; break; }
            hw_idx++;
          }
        }
        ad.Reset();
      }
    }
  }
  auto try_create = [&](UINT f) -> HRESULT {
    HRESULT r = chosen_ad
      ? D3D11CreateDevice(chosen_ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, f, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx)
      : D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, f, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    if (FAILED(r) && chosen_ad) {
      r = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, f, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    }
    return r;
  };
  HRESULT hr = try_create(flags);
  if (FAILED(hr)) {
    hr = try_create(D3D11_CREATE_DEVICE_BGRA_SUPPORT);
  }
  if (FAILED(hr)) {
    return false;
  }
  ComPtr<IDXGIDevice> dxgiDev;
  if (SUCCEEDED(dev.As(&dxgiDev))) {
    ComPtr<IDXGIAdapter> ad;
    if (SUCCEEDED(dxgiDev->GetAdapter(&ad))) {
      DXGI_ADAPTER_DESC desc;
      if (SUCCEEDED(ad->GetDesc(&desc))) {
        char buf[256];
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, buf, sizeof buf, nullptr, nullptr);
        gpu_name = buf;
      }
    }
  }

  if (!load_or_compile_core_shaders(dev.Get(), cs, cs_hdr)) return false;

  auto mk_cb = [&](UINT sz, ComPtr<ID3D11Buffer> &out_b) -> bool {
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sz;
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    return SUCCEEDED(dev->CreateBuffer(&bd, nullptr, &out_b));
  };
  if (!mk_cb(sizeof(ScaleConstants), cb)) return false;
  if (!mk_cb(sizeof(CustomConstants), cb_custom)) return false;
  if (!mk_cb(sizeof(HdrConstants), cb_hdr)) return false;

  D3D11_SAMPLER_DESC sd = {};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  return SUCCEEDED(dev->CreateSamplerState(&sd, &samp));
}

static bool dispatch_and_readback(
  ID3D11Device *dev,
  ID3D11DeviceContext *ctx,
  ID3D11ComputeShader *cs,
  ID3D11Buffer *cb,
  ID3D11SamplerState *samp,
  ID3D11ShaderResourceView *src_srv,
  ID3D11Texture2D *dst_tex,
  ID3D11UnorderedAccessView *dst_uav,
  ID3D11Texture2D *stage_tex,
  uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
  uint32_t algo_mode, float sharpness, bool split_on, float split_pos,
  int iters,
  double &out_gpu_ms,
  std::vector<uint8_t> *out_rgba
) {
  D3D11_MAPPED_SUBRESOURCE mapped = {};
  if (FAILED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
  ScaleConstants sc = { sw, sh, dw, dh, sharpness, split_pos, split_on ? 1u : 0u, algo_mode, 1.0f, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
  memcpy(mapped.pData, &sc, sizeof sc);
  ctx->Unmap(cb, 0);

  ctx->CSSetShader(cs, nullptr, 0);
  ctx->CSSetConstantBuffers(0, 1, &cb);
  ctx->CSSetSamplers(0, 1, &samp);
  ctx->CSSetShaderResources(0, 1, &src_srv);
  ctx->CSSetUnorderedAccessViews(0, 1, &dst_uav, nullptr);

  UINT gx = (dw + 15) / 16;
  UINT gy = (dh + 15) / 16;
  ctx->Dispatch(gx, gy, 1);
  ctx->Flush();

  D3D11_QUERY_DESC qd = {};
  qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
  ComPtr<ID3D11Query> qDisjoint, qStart, qEnd;
  dev->CreateQuery(&qd, &qDisjoint);
  qd.Query = D3D11_QUERY_TIMESTAMP;
  dev->CreateQuery(&qd, &qStart);
  dev->CreateQuery(&qd, &qEnd);

  ctx->Begin(qDisjoint.Get());
  ctx->End(qStart.Get());
  for (int i = 0; i < iters; i++) ctx->Dispatch(gx, gy, 1);
  ctx->End(qEnd.Get());
  ctx->End(qDisjoint.Get());
  ctx->Flush();

  D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
  uint64_t ts0 = 0, ts1 = 0;
  while (ctx->GetData(qDisjoint.Get(), &dj, sizeof dj, 0) == S_FALSE) Sleep(0);
  while (ctx->GetData(qStart.Get(), &ts0, sizeof ts0, 0) == S_FALSE) Sleep(0);
  while (ctx->GetData(qEnd.Get(), &ts1, sizeof ts1, 0) == S_FALSE) Sleep(0);
  out_gpu_ms = (!dj.Disjoint && dj.Frequency > 0 && ts1 > ts0)
    ? (((double)(ts1 - ts0) * 1000.0 / (double)dj.Frequency) / (double)iters)
    : 0.0;

  ID3D11UnorderedAccessView *null_uav = nullptr;
  ID3D11ShaderResourceView *null_srv = nullptr;
  ctx->CSSetUnorderedAccessViews(0, 1, &null_uav, nullptr);
  ctx->CSSetShaderResources(0, 1, &null_srv);

  if (out_rgba && stage_tex) {
    ctx->CopyResource(stage_tex, dst_tex);
    D3D11_MAPPED_SUBRESOURCE sm = {};
    if (SUCCEEDED(ctx->Map(stage_tex, 0, D3D11_MAP_READ, 0, &sm))) {
      out_rgba->resize((size_t)dw * dh * 4);
      for (uint32_t y = 0; y < dh; y++) {
        memcpy(out_rgba->data() + (size_t)y * dw * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)dw * 4);
      }
      ctx->Unmap(stage_tex, 0);
    }
  }
  return true;
}

struct ScopedHighResTimer {
  HMODULE winmm = nullptr;
  typedef UINT (WINAPI *PFN_TimePeriod)(UINT);
  PFN_TimePeriod pEnd = nullptr;
  HANDLE hTimer = nullptr;

  ScopedHighResTimer() {
    winmm = LoadLibraryW(L"winmm.dll");
    if (winmm) {
      auto pBegin = (PFN_TimePeriod)GetProcAddress(winmm, "timeBeginPeriod");
      pEnd = (PFN_TimePeriod)GetProcAddress(winmm, "timeEndPeriod");
      if (pBegin) pBegin(1);
    }
    hTimer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002u, TIMER_ALL_ACCESS);
    if (!hTimer) hTimer = CreateWaitableTimerW(nullptr, TRUE, nullptr);
  }
  ~ScopedHighResTimer() {
    if (hTimer) CloseHandle(hTimer);
    if (pEnd) pEnd(1);
    if (winmm) FreeLibrary(winmm);
  }
  void sleep_us(int64_t us) const {
    if (us <= 0) return;
    if (hTimer) {
      LARGE_INTEGER li;
      li.QuadPart = -(us * 10LL);
      if (SetWaitableTimer(hTimer, &li, 0, nullptr, nullptr, FALSE)) {
        WaitForSingleObject(hTimer, 50);
        return;
      }
    }
    Sleep(us >= 1000 ? (DWORD)(us / 1000) : 1u);
  }
};

static void qpc_pace_until(
  double target_ms,
  const ScopedHighResTimer *hrt = nullptr,
  const std::atomic<uint64_t> *wake_seq = nullptr,
  uint64_t wake_gt = 0
) {
  while (g_engine.running.load()) {
    if (wake_seq && wake_seq->load(std::memory_order_acquire) > wake_gt) break;
    double rem = target_ms - ps_now_ms();
    if (rem <= 0.0) break;
    if (rem > 1.5) {
      double slice = wake_seq ? min(rem - 1.0, 1.2) : (rem - 1.0);
      if (hrt) hrt->sleep_us((int64_t)(slice * 1000.0));
      else Sleep(1);
    } else {
      SwitchToThread();
    }
  }
}

static LRESULT CALLBACK overlay_wnd_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_ERASEBKGND) return 1;
  if (msg == WM_NCHITTEST) return HTTRANSPARENT;
  if (msg == WM_DESTROY) return 0;
  return DefWindowProcW(h, msg, wp, lp);
}

static void pump_thread_messages() {
  MSG msg;
  while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
    TranslateMessage(&msg);
    DispatchMessageW(&msg);
  }
}

struct TopWinPick {
  DWORD self_pid;
  HWND found;
};

static bool is_shell_or_desktop_hwnd(HWND h) {
  if (!h) return true;
  wchar_t cls[64] = {};
  if (GetClassNameW(h, cls, 63) > 0) {
    if (wcscmp(cls, L"Progman") == 0 || wcscmp(cls, L"WorkerW") == 0 ||
        wcscmp(cls, L"Shell_TrayWnd") == 0 || wcscmp(cls, L"Shell_SecondaryTrayWnd") == 0) {
      return true;
    }
  }
  return false;
}

static BOOL CALLBACK pick_top_window_cb(HWND h, LPARAM lp) {
  auto *p = (TopWinPick *)lp;
  if (!IsWindowVisible(h) || IsIconic(h)) return TRUE;
  if (is_shell_or_desktop_hwnd(h)) return TRUE;
  LONG_PTR ex = GetWindowLongPtrW(h, GWL_EXSTYLE);
  if (ex & WS_EX_TOOLWINDOW) return TRUE;
  BOOL cloaked = FALSE;
  DwmGetWindowAttribute(h, DWMWA_CLOAKED, &cloaked, sizeof cloaked);
  if (cloaked) return TRUE;
  DWORD pid = 0;
  GetWindowThreadProcessId(h, &pid);
  if (pid == p->self_pid) return TRUE;
  wchar_t wtitle[128];
  if (GetWindowTextW(h, wtitle, 127) <= 0) return TRUE;
  RECT r = {};
  if (!GetClientRect(h, &r)) return TRUE;
  if ((r.right - r.left) < 160 || (r.bottom - r.top) < 120) return TRUE;
  p->found = h;
  return FALSE;
}

static HWND resolve_active_target(int64_t target_id, bool &out_self_focused, bool &out_minimized) {
  out_self_focused = false;
  out_minimized = false;
  DWORD self_pid = GetCurrentProcessId();
  if (target_id > 0) {
    HWND h = (HWND)(uintptr_t)target_id;
    if (!h || !IsWindow(h)) return nullptr;
    DWORD pid = 0;
    GetWindowThreadProcessId(h, &pid);
    if (pid == self_pid) { out_self_focused = true; return nullptr; }
    if (IsIconic(h) || !IsWindowVisible(h)) { out_minimized = true; return nullptr; }
    return h;
  }
  HWND fg = GetForegroundWindow();
  if (fg && IsWindow(fg)) {
    DWORD pid = 0;
    GetWindowThreadProcessId(fg, &pid);
    if (pid == self_pid) {
      out_self_focused = true;
      return nullptr;
    }
    if (!is_shell_or_desktop_hwnd(fg) && IsWindowVisible(fg) && !IsIconic(fg)) {
      return fg;
    }
  }
  TopWinPick pick = { self_pid, nullptr };
  EnumWindows(pick_top_window_cb, (LPARAM)&pick);
  return pick.found;
}

static float half_bits_to_float(uint16_t h) {
  uint32_t s = (uint32_t)(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t f = 0;
  if (e == 0) {
    if (m == 0) f = s;
    else {
      e = 127 - 14;
      while ((m & 0x0400u) == 0) { m <<= 1; e--; }
      m &= 0x03FFu;
      f = s | (e << 23) | (m << 13);
    }
  } else if (e == 31) {
    f = s | 0x7F800000u | (m << 13);
  } else {
    f = s | ((e + (127 - 15)) << 23) | (m << 13);
  }
  float out = 0.0f;
  memcpy(&out, &f, sizeof out);
  return out;
}

struct ScopedMmcss {
  HMODULE avrt = nullptr;
  HANDLE h_task = nullptr;
  typedef HANDLE (WINAPI *PFN_SetTask)(LPCWSTR, LPDWORD);
  typedef BOOL (WINAPI *PFN_SetPrio)(HANDLE, int);
  typedef BOOL (WINAPI *PFN_Revert)(HANDLE);
  PFN_Revert pRevert = nullptr;

  ScopedMmcss() {
    avrt = LoadLibraryW(L"avrt.dll");
    if (avrt) {
      auto pSet = (PFN_SetTask)GetProcAddress(avrt, "AvSetMmThreadCharacteristicsW");
      auto pPrio = (PFN_SetPrio)GetProcAddress(avrt, "AvSetMmThreadPriority");
      pRevert = (PFN_Revert)GetProcAddress(avrt, "AvRevertMmThreadCharacteristics");
      if (pSet) {
        DWORD idx = 0;
        h_task = pSet(L"Games", &idx);
        if (h_task && pPrio) pPrio(h_task, 2);
      }
    }
  }
  ~ScopedMmcss() {
    if (h_task && pRevert) pRevert(h_task);
    if (avrt) FreeLibrary(avrt);
  }
};

struct ScopedCursorClip {
  bool active = false;
  RECT cur_rc = {};

  void update(bool want_clip, HWND target, const RECT &cli_rc) {
    bool ok = want_clip && target && IsWindow(target) && !IsIconic(target) &&
              GetForegroundWindow() == target &&
              (cli_rc.right - cli_rc.left) >= 32 && (cli_rc.bottom - cli_rc.top) >= 32;
    if (ok) {
      if (!active || cur_rc.left != cli_rc.left || cur_rc.top != cli_rc.top ||
          cur_rc.right != cli_rc.right || cur_rc.bottom != cli_rc.bottom) {
        if (ClipCursor(&cli_rc)) {
          cur_rc = cli_rc;
          active = true;
        }
      }
    } else if (active) {
      ClipCursor(nullptr);
      active = false;
    }
  }

  ~ScopedCursorClip() {
    if (active) ClipCursor(nullptr);
  }
};

struct GpuTimerRing {
  ComPtr<ID3D11Query> disjoint[2], start_q[2], end_q[2];
  bool armed[2] = { false, false };
  int slot = 0;
  double last_ms = 0.0;

  void init(ID3D11Device *dev) {
    D3D11_QUERY_DESC qd = {};
    for (int i = 0; i < 2; i++) {
      qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
      dev->CreateQuery(&qd, &disjoint[i]);
      qd.Query = D3D11_QUERY_TIMESTAMP;
      dev->CreateQuery(&qd, &start_q[i]);
      dev->CreateQuery(&qd, &end_q[i]);
    }
  }

  void begin(ID3D11DeviceContext *ctx) {
    int prev = slot ^ 1;
    if (armed[prev] && disjoint[prev] && start_q[prev] && end_q[prev]) {
      D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
      uint64_t t0 = 0, t1 = 0;
      if (ctx->GetData(disjoint[prev].Get(), &dj, sizeof dj, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
          ctx->GetData(start_q[prev].Get(), &t0, sizeof t0, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
          ctx->GetData(end_q[prev].Get(), &t1, sizeof t1, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
        if (!dj.Disjoint && dj.Frequency > 0 && t1 >= t0) {
          double ms = (double)(t1 - t0) * 1000.0 / (double)dj.Frequency;
          last_ms = (last_ms > 0.0) ? (last_ms * 0.75 + ms * 0.25) : ms;
        }
        armed[prev] = false;
      }
    }
    if (!armed[slot] && disjoint[slot] && start_q[slot]) {
      ctx->Begin(disjoint[slot].Get());
      ctx->End(start_q[slot].Get());
    }
  }

  void end(ID3D11DeviceContext *ctx) {
    if (!armed[slot] && disjoint[slot] && end_q[slot]) {
      ctx->End(end_q[slot].Get());
      ctx->End(disjoint[slot].Get());
      armed[slot] = true;
      slot ^= 1;
    }
  }
};

static bool is_browser_hwnd(HWND h) {
  if (!h || !IsWindow(h)) return false;
  DWORD pid = 0;
  GetWindowThreadProcessId(h, &pid);
  if (!pid) return false;
  HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (!proc) return false;
  wchar_t path[MAX_PATH] = {};
  DWORD len = MAX_PATH;
  bool hit = false;
  if (QueryFullProcessImageNameW(proc, 0, path, &len) && len > 0) {
    const wchar_t *base = wcsrchr(path, L'\\');
    base = base ? (base + 1) : path;
    const wchar_t *browsers[] = {
      L"chrome.exe", L"msedge.exe", L"firefox.exe", L"zen.exe",
      L"brave.exe", L"opera.exe", L"vivaldi.exe", L"arc.exe"
    };
    for (const wchar_t *b : browsers) {
      if (_wcsicmp(base, b) == 0) { hit = true; break; }
    }
  }
  CloseHandle(proc);
  return hit;
}

static void compute_crop_and_output_rect(
  bool monitor_mode, HWND target, uint32_t tex_w, uint32_t tex_h,
  uint32_t dst_w, uint32_t dst_h, const LiveConfig &cfg,
  uint32_t &cx, uint32_t &cy, uint32_t &cw, uint32_t &ch,
  uint32_t &ox, uint32_t &oy, uint32_t &ow, uint32_t &oh,
  RECT &client_screen_rc
) {
  cx = 0; cy = 0; cw = tex_w; ch = tex_h;
  client_screen_rc = { 0, 0, 0, 0 };

  if (!monitor_mode && target && IsWindow(target)) {
    RECT win_rc = {}, cli_rc = {};
    if (FAILED(DwmGetWindowAttribute(target, DWMWA_EXTENDED_FRAME_BOUNDS, &win_rc, sizeof win_rc))) {
      GetWindowRect(target, &win_rc);
    }
    if (GetClientRect(target, &cli_rc)) {
      POINT tl = { 0, 0 };
      ClientToScreen(target, &tl);
      int cli_w = cli_rc.right - cli_rc.left;
      int cli_h = cli_rc.bottom - cli_rc.top;
      client_screen_rc = { tl.x, tl.y, tl.x + cli_w, tl.y + cli_h };
      int off_x = tl.x - win_rc.left;
      int off_y = tl.y - win_rc.top;
      if (cli_w >= 64 && cli_h >= 64 && off_x >= 0 && off_y >= 0 &&
          (uint32_t)(off_x + cli_w) <= tex_w + 4u && (uint32_t)(off_y + cli_h) <= tex_h + 4u) {
        cx = (uint32_t)off_x;
        cy = (uint32_t)off_y;
        cw = min((uint32_t)cli_w, tex_w - cx);
        ch = min((uint32_t)cli_h, tex_h - cy);
      }
    }
  }

  if (cfg.crop_enabled) {
    uint32_t ml = min((uint32_t)cfg.crop_left, cw / 3u);
    uint32_t mt = min((uint32_t)cfg.crop_top, ch / 3u);
    uint32_t mr = min((uint32_t)cfg.crop_right, (cw - ml) / 2u);
    uint32_t mb = min((uint32_t)cfg.crop_bottom, (ch - mt) / 2u);
    cx += ml; cy += mt;
    cw = max(32u, cw - ml - mr);
    ch = max(32u, ch - mt - mb);
  }

  ox = 0; oy = 0; ow = dst_w; oh = dst_h;
  if (cfg.scaling_mode == "custom" && cfg.scale_factor > 0.1f) {
    ow = min(dst_w, max(64u, (uint32_t)llround((double)cw * (double)cfg.scale_factor)));
    oh = min(dst_h, max(64u, (uint32_t)llround((double)ch * (double)cfg.scale_factor)));
    ox = (dst_w > ow) ? (dst_w - ow) / 2u : 0u;
    oy = (dst_h > oh) ? (dst_h - oh) / 2u : 0u;
  } else if (cfg.fit_mode == "fullscreen") {
    ox = 0; oy = 0; ow = dst_w; oh = dst_h;
  } else if (cfg.fit_mode == "integer") {
    uint32_t k = max(1u, min(dst_w / max(1u, cw), dst_h / max(1u, ch)));
    ow = min(dst_w, cw * k);
    oh = min(dst_h, ch * k);
    ox = (dst_w > ow) ? (dst_w - ow) / 2u : 0u;
    oy = (dst_h > oh) ? (dst_h - oh) / 2u : 0u;
  } else {
    double src_ar = (double)cw / max(1.0, (double)ch);
    double dst_ar = (double)dst_w / max(1.0, (double)dst_h);
    if (fabs(src_ar - dst_ar) > 0.015) {
      if (src_ar > dst_ar) {
        ow = dst_w;
        oh = min(dst_h, max(64u, (uint32_t)llround((double)dst_w / src_ar)));
      } else {
        oh = dst_h;
        ow = min(dst_w, max(64u, (uint32_t)llround((double)dst_h * src_ar)));
      }
      ox = (dst_w > ow) ? (dst_w - ow) / 2u : 0u;
      oy = (dst_h > oh) ? (dst_h - oh) / 2u : 0u;
    }
  }
}

static void run_live_loop(int64_t target_id, std::string cfg_json) {
  SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
  ScopedHighResTimer hrt;
  ScopedMmcss mmcss;
  ScopedCursorClip cursor_clip_guard;
  LiveConfig cfg = parse_live_config(cfg_json);
  g_engine.split_on = cfg.split_compare;
  g_engine.split_pos = cfg.split_pos;
  g_engine.hud_style = cfg.draw_hud ? cfg.hud_style : ps_hud::HUD_OFF;
  g_engine.hud_corner = cfg.hud_corner;
  g_engine.lang_en = cfg.lang_en;
  g_engine.upscaler_cycle_req = 0;
  {
    std::lock_guard<std::mutex> lk(g_engine.toast_mu);
    g_engine.toast_text.clear();
    g_engine.toast_until_ms = 0.0;
  }

  if (cfg.delay_ms > 0) {
    int rem_ms = cfg.delay_ms;
    int last_sec = -1;
    while (rem_ms > 0 && g_engine.running.load()) {
      int sec = (rem_ms + 999) / 1000;
      if (sec != last_sec) {
        last_sec = sec;
        char cbuf[64];
        snprintf(cbuf, sizeof cbuf, "{\"do\":\"countdown\",\"secs\":%d}", sec);
        ps_tell_json(cbuf);
      }
      Sleep(50);
      rem_ms -= 50;
    }
    if (!g_engine.running.load()) {
      ps_tell_json("{\"do\":\"engine_stopped\"}");
      return;
    }
  }

  bool monitor_mode = (target_id < 0);
  HWND target = nullptr;
  HMONITOR mon = nullptr;
  if (monitor_mode) {
    mon = select_monitor_by_index(cfg.display_index);
    if (!mon) {
      POINT pt = { 0, 0 };
      GetCursorPos(&pt);
      mon = MonitorFromPoint(pt, MONITOR_DEFAULTTOPRIMARY);
    }
  } else {
    bool self_focused = false, target_min = false;
    target = resolve_active_target(target_id, self_focused, target_min);
    if (!target || !IsWindow(target)) {
      if (self_focused) {
        emit_engine_notice(
          "warn",
          "当前焦点仍在 PrismScale 自身，无法对自己开启单窗口增强。请在倒计时内切到目标游戏/视频窗口，或在目标窗口中按 Ctrl+Alt+S（也可改用「整个屏幕」）。",
          "PrismScale itself is focused and cannot enhance its own window. Switch to your game/video window during the countdown, press Ctrl+Alt+S inside it, or use Full Display."
        );
      } else if (target_min) {
        emit_engine_notice(
          "warn",
          "选中的目标窗口已最小化或不可见，请先恢复该窗口再开启单窗口增强。",
          "The selected target window is minimized or hidden. Restore it before starting single-window enhancement."
        );
      } else {
        emit_engine_notice(
          "warn",
          "未找到可增强的目标窗口。请切到目标应用后按 Ctrl+Alt+S，或改用「整个屏幕」。",
          "No valid target window found. Focus your target app and press Ctrl+Alt+S, or switch to Full Display."
        );
      }
      g_engine.running = false;
      ps_tell_json("{\"do\":\"engine_stopped\"}");
      return;
    }
    mon = MonitorFromWindow(target, MONITOR_DEFAULTTONEAREST);
  }
  if (cfg.delay_ms > 0) {
    ps_tell_json("{\"do\":\"countdown\",\"secs\":0}");
  }

  bool display_hdr = false;
  double sdr_white_nits = query_sdr_white_nits(display_hdr, mon);
  bool use_hdr = (cfg.hdr_mode == "force_hdr") || (cfg.hdr_mode == "auto" && display_hdr);

  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  ComPtr<ID3D11ComputeShader> cs, cs_hdr, cs_custom;
  ComPtr<ID3D11Buffer> cb, cb_custom, cb_hdr;
  ComPtr<ID3D11SamplerState> samp;
  std::string gpu_name = "D3D11 GPU";
  if (!create_d3d11_compute(dev, ctx, cs, cs_hdr, cb, cb_custom, cb_hdr, samp, gpu_name, cfg.gpu_index)) {
    emit_engine_notice("error", "D3D11 GPU 设备初始化失败，已停止缩放。", "D3D11 GPU device initialization failed; scaling stopped.");
    g_engine.running = false;
    ps_tell_json("{\"do\":\"engine_stopped\"}");
    return;
  }

  MONITORINFOEXW mi = {};
  mi.cbSize = sizeof(mi);
  GetMonitorInfoW(mon, &mi);
  char mon_dev_utf8[64] = "Display";
  WideCharToMultiByte(CP_UTF8, 0, mi.szDevice, -1, mon_dev_utf8, sizeof mon_dev_utf8, nullptr, nullptr);
  int mon_hz = 60;
  {
    DEVMODEW dm = {};
    dm.dmSize = sizeof(dm);
    if (EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency >= 30) {
      mon_hz = (int)dm.dmDisplayFrequency;
    }
  }
  uint32_t dst_w = (uint32_t)(mi.rcMonitor.right - mi.rcMonitor.left);
  uint32_t dst_h = (uint32_t)(mi.rcMonitor.bottom - mi.rcMonitor.top);
  if (dst_w < 320) dst_w = 1920;
  if (dst_h < 240) dst_h = 1080;

  uint32_t est_src_w = dst_w, est_src_h = dst_h;
  if (!monitor_mode && target && IsWindow(target)) {
    RECT tr = {};
    if (GetClientRect(target, &tr) && (tr.right - tr.left) >= 64 && (tr.bottom - tr.top) >= 64) {
      est_src_w = (uint32_t)(tr.right - tr.left);
      est_src_h = (uint32_t)(tr.bottom - tr.top);
    }
  }
  bool wants_artcnn_pre = false;
  for (const auto &st : cfg.stages) {
    if (st.kind == "artcnn") wants_artcnn_pre = true;
  }
  bool fg_want = (cfg.fg_mode != "off" && cfg.fg_engine != "off");
  bool beauty_want = cfg.beauty.enabled();
  uint64_t pre_needed_mb = estimate_pipeline_vram_mb(
    est_src_w, est_src_h, dst_w, dst_h, use_hdr,
    wants_artcnn_pre, fg_want, cfg.fg_flow_scale, cfg.fg_multiplier, beauty_want
  );
  uint64_t pre_avail_mb = query_free_vram_mb(dev.Get());
  const uint64_t kVramHeadroomMb = 384ull;
  if (pre_avail_mb != UINT64_MAX && pre_avail_mb < pre_needed_mb + kVramHeadroomMb) {
    std::string fzh = describe_vram_features_zh(wants_artcnn_pre, fg_want, cfg.fg_multiplier, cfg.fg_mode, beauty_want, use_hdr);
    std::string fen = describe_vram_features_en(wants_artcnn_pre, fg_want, cfg.fg_multiplier, cfg.fg_mode, beauty_want, use_hdr);
    char zh[512], en[512];
    snprintf(zh, sizeof zh,
      "显存不足，已阻止强开：%s（%ux%u）预计需约 %llu MB 显存，当前仅余 %llu MB（需预留 %llu MB 缓冲）。请先关闭补帧、降低光流比例或改用 NIS / FSR。",
      fzh.c_str(), dst_w, dst_h, (unsigned long long)pre_needed_mb, (unsigned long long)pre_avail_mb, (unsigned long long)kVramHeadroomMb);
    snprintf(en, sizeof en,
      "Insufficient VRAM (blocked): %s (%ux%u) needs ~%llu MB, only %llu MB free (+%llu MB headroom). Disable Frame Gen, lower flow scale, or switch to NIS / FSR.",
      fen.c_str(), dst_w, dst_h, (unsigned long long)pre_needed_mb, (unsigned long long)pre_avail_mb, (unsigned long long)kVramHeadroomMb);
    emit_engine_notice("error", zh, en);
    g_engine.running = false;
    ps_tell_json("{\"do\":\"engine_stopped\"}");
    return;
  }

  ArtCnnPipeline artcnn_pipe;
  bool wants_artcnn = false;
  for (const auto &st : cfg.stages) {
    if (!g_engine.running.load()) { ps_tell_json("{\"do\":\"engine_stopped\"}"); return; }
    if (st.kind == "custom") {
      double cms = 0.0; std::string cerr;
      compile_custom_shader_d3d11(dev.Get(), st.custom_path, cs_custom, cms, cerr);
    } else if (st.kind == "artcnn") {
      wants_artcnn = true;
      artcnn_pipe.init(dev.Get(), &g_engine.running);
    }
  }
  if (!g_engine.running.load()) { ps_tell_json("{\"do\":\"engine_stopped\"}"); return; }
  if (wants_artcnn && !artcnn_pipe.ready) {
    emit_engine_notice(
      "error",
      "ArtCNN 神经网络超分着色器初始化失败，已停止缩放（未降级回退）。",
      "ArtCNN neural upscaler failed to initialize; scaling stopped without fallback."
    );
    g_engine.running = false;
    ps_tell_json("{\"do\":\"engine_stopped\"}");
    return;
  }

  FlowGpuPipeline flow_pipe;
  NvOfaD3D11Pipeline nvofa_pipe;
  ps_rife::RifeDmlPipeline rife_pipe;
  ps_vsr::RtxVsrPipeline vsr_pipe;
  ps_hud::HudOverlayRenderer hud_ov;
  ps_beauty::BeautyGpuPipeline beauty_pipe;
  ps_beauty::AsyncFaceTracker face_tracker;
  vsr_pipe.init(dev.Get(), ctx.Get());
  hud_ov.init(dev.Get());
  bool fg_enabled = fg_want;
  bool use_nvofa = false;
  bool use_rife = false;
  bool beauty_enabled = beauty_want;
  if (beauty_enabled) {
    beauty_enabled = beauty_pipe.init(dev.Get(), &g_engine.running);
    if (beauty_enabled) {
      if (!face_tracker.start()) {
        beauty_enabled = false;
        emit_engine_notice(
          "warn",
          "AI 实时美颜模型或 DirectML 运行库未就绪（onnxruntime.dll / models），本次未启用美颜。",
          "AI Beauty models or DirectML runtime unavailable; beauty disabled for this session."
        );
      }
    } else if (g_engine.running.load()) {
      emit_engine_notice(
        "warn",
        "AI 实时美颜 GPU 着色器初始化失败，本次未启用美颜。",
        "AI Beauty GPU shader initialization failed; beauty disabled for this session."
      );
    }
  }
  if (!g_engine.running.load()) { face_tracker.stop(); ps_tell_json("{\"do\":\"engine_stopped\"}"); return; }

  WNDCLASSW wc = {};
  wc.lpfnWndProc = overlay_wnd_proc;
  wc.hInstance = GetModuleHandleW(nullptr);
  wc.lpszClassName = L"PrismScaleOverlay";
  RegisterClassW(&wc);

  bool excl_ok = true;
  auto apply_overlay_attrs = [&](HWND h) {
    if (!h) return;
    if (!SetWindowDisplayAffinity(h, WDA_EXCLUDEFROMCAPTURE)) {
      excl_ok = false;
    }
    const char *cloak_env = getenv("PRISMSCALE_TEST_CLOAKED");
    if (cloak_env && cloak_env[0] && cloak_env[0] != '0') {
      BOOL cloak = TRUE;
      DwmSetWindowAttribute(h, DWMWA_CLOAK, &cloak, sizeof cloak);
    }
  };

  HMODULE dcomp_dll = LoadLibraryW(L"dcomp.dll");
  typedef HRESULT (WINAPI *PFN_DCompCreate)(IDXGIDevice *, REFIID, void **);
  auto pDCompCreate = dcomp_dll ? (PFN_DCompCreate)GetProcAddress(dcomp_dll, "DCompositionCreateDevice") : nullptr;
  ComPtr<IDCompositionDevice> dcomp_dev;
  ComPtr<IDCompositionTarget> dcomp_target;
  ComPtr<IDCompositionVisual> dcomp_visual;
  bool using_dcomp = false;
  bool target_is_browser = (!monitor_mode && is_browser_hwnd(target));
  bool prefer_hwnd_vrr = ((cfg.sync_mode == "vrr" || cfg.sync_mode == "off") && cfg.vrr_support && !target_is_browser);

  HWND ov = nullptr;
  bool ov_shown = false;

  struct ScopedThreadPrio {
    int prev = THREAD_PRIORITY_NORMAL;
    ScopedThreadPrio() {
      prev = GetThreadPriority(GetCurrentThread());
      SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    ~ScopedThreadPrio() {
      SetThreadPriority(GetCurrentThread(), prev);
    }
  } thread_prio_guard;

  ComPtr<IDXGIDevice> dxgiDev;
  ComPtr<IDXGIAdapter> adapter;
  ComPtr<IDXGIFactory2> fac2;
  ComPtr<IDXGIFactory5> fac5;
  ComPtr<IDXGISwapChain1> sc1;
  ComPtr<IDXGISwapChain2> sc2;
  ComPtr<IDXGISwapChain3> sc3;
  HANDLE wait_obj = nullptr;
  BOOL allow_tearing = FALSE;
  HRESULT last_sc_hr = S_OK;
  UINT max_lat = (UINT)max(1, min(3, cfg.max_latency));
  UINT buf_cnt = max(3u, max_lat + 1u);
  DXGI_FORMAT sc_fmt = use_hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
  if (SUCCEEDED(dev.As(&dxgiDev)) && SUCCEEDED(dxgiDev->GetAdapter(&adapter)) &&
      SUCCEEDED(adapter->GetParent(IID_PPV_ARGS(&fac2)))) {
    if (FAILED(dxgiDev->SetGPUThreadPriority(5))) {
      dxgiDev->SetGPUThreadPriority(2);
    }
    if (SUCCEEDED(fac2.As(&fac5))) {
      fac5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow_tearing, sizeof allow_tearing);
    }

    auto make_hwnd_swapchain = [&]() -> bool {
      // Plain non-layered WS_POPUP is required for Hardware Independent Flip and VRR tearing.
      ov = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE,
        wc.lpszClassName, L"PrismScale Overlay", WS_POPUP,
        mi.rcMonitor.left, mi.rcMonitor.top, (int)dst_w, (int)dst_h,
        nullptr, nullptr, wc.hInstance, nullptr
      );
      apply_overlay_attrs(ov);
      if (!ov) return false;
      auto try_make_sc = [&](DXGI_FORMAT fmt, bool with_wait, bool with_tear) -> bool {
        DXGI_SWAP_CHAIN_DESC1 sd = {};
        sd.Width = dst_w;
        sd.Height = dst_h;
        sd.Format = fmt;
        sd.SampleDesc.Count = 1;
        sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sd.BufferCount = buf_cnt;
        sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        sd.Flags = (with_wait ? DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT : 0u) |
                   ((with_tear && allow_tearing) ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u);
        last_sc_hr = fac2->CreateSwapChainForHwnd(dev.Get(), ov, &sd, nullptr, nullptr, &sc1);
        return SUCCEEDED(last_sc_hr);
      };
      bool tear_enabled = (allow_tearing != FALSE);
      bool sc_ok = try_make_sc(sc_fmt, true, tear_enabled);
      if (!sc_ok && tear_enabled) { tear_enabled = false; sc_ok = try_make_sc(sc_fmt, true, false); }
      if (!sc_ok) sc_ok = try_make_sc(sc_fmt, false, false);
      if (sc_ok && use_hdr) {
        bool cs_ok = SUCCEEDED(sc1.As(&sc3)) && SUCCEEDED(sc3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709));
        if (!cs_ok) {
          sc3.Reset(); sc1.Reset();
          use_hdr = false;
          sc_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
          sc_ok = try_make_sc(sc_fmt, true, tear_enabled) || try_make_sc(sc_fmt, false, false);
        }
      }
      if (!sc_ok) {
        sc3.Reset(); sc1.Reset();
        DestroyWindow(ov);
        ov = nullptr;
        return false;
      }
      if (!tear_enabled) allow_tearing = FALSE;
      using_dcomp = false;
      return true;
    };

    auto make_dcomp_swapchain = [&]() -> bool {
      if (!pDCompCreate) return false;
      // WS_EX_LAYERED + WS_EX_NOREDIRECTIONBITMAP avoids browser occlusion throttling.
      ov = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_NOREDIRECTIONBITMAP,
        wc.lpszClassName, L"PrismScale Overlay", WS_POPUP,
        mi.rcMonitor.left, mi.rcMonitor.top, (int)dst_w, (int)dst_h,
        nullptr, nullptr, wc.hInstance, nullptr
      );
      apply_overlay_attrs(ov);
      if (!ov) return false;
      auto try_make_comp_sc = [&](DXGI_FORMAT fmt, bool with_wait) -> bool {
        DXGI_SWAP_CHAIN_DESC1 sd = {};
        sd.Width = dst_w;
        sd.Height = dst_h;
        sd.Format = fmt;
        sd.SampleDesc.Count = 1;
        sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sd.BufferCount = buf_cnt;
        sd.Scaling = DXGI_SCALING_STRETCH;
        sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
        sd.Flags = with_wait ? DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT : 0u;
        last_sc_hr = fac2->CreateSwapChainForComposition(dev.Get(), &sd, nullptr, &sc1);
        return SUCCEEDED(last_sc_hr);
      };
      bool comp_ok = try_make_comp_sc(sc_fmt, true) || try_make_comp_sc(sc_fmt, false);
      if (comp_ok && use_hdr) {
        bool cs_ok = SUCCEEDED(sc1.As(&sc3)) && SUCCEEDED(sc3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709));
        if (!cs_ok) {
          sc3.Reset(); sc1.Reset();
          use_hdr = false;
          sc_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
          comp_ok = try_make_comp_sc(sc_fmt, true) || try_make_comp_sc(sc_fmt, false);
        }
      }
      if (comp_ok &&
          SUCCEEDED(pDCompCreate(dxgiDev.Get(), __uuidof(IDCompositionDevice), (void **)&dcomp_dev)) &&
          SUCCEEDED(dcomp_dev->CreateTargetForHwnd(ov, TRUE, &dcomp_target)) &&
          SUCCEEDED(dcomp_dev->CreateVisual(&dcomp_visual)) &&
          SUCCEEDED(dcomp_visual->SetContent(sc1.Get())) &&
          SUCCEEDED(dcomp_target->SetRoot(dcomp_visual.Get())) &&
          SUCCEEDED(dcomp_dev->Commit())) {
        using_dcomp = true;
        allow_tearing = FALSE;
        return true;
      }
      dcomp_visual.Reset(); dcomp_target.Reset(); dcomp_dev.Reset();
      sc3.Reset(); sc1.Reset();
      DestroyWindow(ov);
      ov = nullptr;
      return false;
    };

    if (prefer_hwnd_vrr && allow_tearing) {
      if (!make_hwnd_swapchain()) make_dcomp_swapchain();
    } else {
      if (!make_dcomp_swapchain()) make_hwnd_swapchain();
    }
    if (sc1 && SUCCEEDED(sc1.As(&sc2))) {
      sc2->SetMaximumFrameLatency(max_lat);
      wait_obj = sc2->GetFrameLatencyWaitableObject();
    }
  }

  if (!sc1 || !ov) {
    char zh[320], en[320];
    snprintf(zh, sizeof zh, "叠加层交换链创建失败（%s %ux%u，HRESULT=0x%08lX），已停止缩放。", mon_dev_utf8, dst_w, dst_h, (unsigned long)last_sc_hr);
    snprintf(en, sizeof en, "Overlay swapchain creation failed (%s %ux%u, HRESULT=0x%08lX); scaling stopped.", mon_dev_utf8, dst_w, dst_h, (unsigned long)last_sc_hr);
    emit_engine_notice("error", zh, en);
    face_tracker.stop();
    if (wait_obj) CloseHandle(wait_obj);
    dcomp_visual.Reset(); dcomp_target.Reset(); dcomp_dev.Reset();
    sc3.Reset(); sc2.Reset(); sc1.Reset();
    if (ov) DestroyWindow(ov);
    if (dcomp_dll) FreeLibrary(dcomp_dll);
    g_engine.running = false;
    ps_tell_json("{\"do\":\"engine_stopped\"}");
    return;
  }
  if (!excl_ok && monitor_mode) {
    emit_engine_notice(
      "warn",
      "整屏叠加层未能设置 WDA_EXCLUDEFROMCAPTURE，可能发生画面递归，已继续监控。",
      "Display overlay failed SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE); capture feedback may occur."
    );
  }

  PresentBlitPipeline blit_pipe;
  blit_pipe.init(dev.Get());

  auto mk_rw_tex = [&](uint32_t tw, uint32_t th, DXGI_FORMAT fmt, ComPtr<ID3D11Texture2D> &t,
                       ComPtr<ID3D11ShaderResourceView> &s, ComPtr<ID3D11UnorderedAccessView> &u) -> bool {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = tw; td.Height = th; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = fmt; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &t))) return false;
    if (FAILED(dev->CreateShaderResourceView(t.Get(), nullptr, &s))) return false;
    if (FAILED(dev->CreateUnorderedAccessView(t.Get(), nullptr, &u))) return false;
    return true;
  };
  DXGI_FORMAT work_fmt = use_hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
  ComPtr<ID3D11Texture2D> ping_tex, pong_tex, prev_tex, curr_tex, present_tex, rife_out_tex;
  ComPtr<ID3D11ShaderResourceView> ping_srv, pong_srv, prev_srv, curr_srv, present_srv, rife_out_srv;
  ComPtr<ID3D11UnorderedAccessView> ping_uav, pong_uav, prev_uav, curr_uav, present_uav, rife_out_uav;
  bool alloc_ok = mk_rw_tex(dst_w, dst_h, work_fmt, ping_tex, ping_srv, ping_uav) &&
                  mk_rw_tex(dst_w, dst_h, work_fmt, pong_tex, pong_srv, pong_uav);
  if (alloc_ok && !blit_pipe.ready) {
    alloc_ok = mk_rw_tex(dst_w, dst_h, sc_fmt, present_tex, present_srv, present_uav);
  }
  if (alloc_ok && fg_enabled) {
    bool fg_tex_ok = mk_rw_tex(dst_w, dst_h, work_fmt, prev_tex, prev_srv, prev_uav) &&
                     mk_rw_tex(dst_w, dst_h, work_fmt, curr_tex, curr_srv, curr_uav);
    if (fg_tex_ok && (cfg.fg_engine == "dml_rife" || cfg.fg_engine == "rife")) {
      if (rife_pipe.init(dev.Get(), cfg.fg_flow_scale, max(0, cfg.gpu_index)) &&
          mk_rw_tex(dst_w, dst_h, work_fmt, rife_out_tex, rife_out_srv, rife_out_uav)) {
        use_rife = true;
      } else {
        char zh[320], en[320];
        snprintf(zh, sizeof zh, "RIFE DirectML 神经补帧初始化未就绪（%s），已自动回退到 NvOFA / PrismFlow 补帧。", rife_pipe.last_err.c_str());
        snprintf(en, sizeof en, "RIFE DirectML neural FG unavailable (%s); falling back to NvOFA / PrismFlow.", rife_pipe.last_err.c_str());
        emit_engine_notice("warn", zh, en);
      }
    }
    if (!use_rife) {
      if (fg_tex_ok && (cfg.fg_engine == "auto_of" || cfg.fg_engine == "nofa" || cfg.fg_engine == "dml_rife" || cfg.fg_engine == "rife")) {
        int fscale = max(25, min(100, cfg.fg_flow_scale));
        uint32_t ofw = min(dst_w, max(640u, (dst_w * (uint32_t)fscale) / 100u));
        uint32_t ofh = min(dst_h, max(360u, (dst_h * (uint32_t)fscale) / 100u));
        uint32_t max_ofw = (cfg.fg_quality == "quality") ? 2560u : ((cfg.fg_quality == "performance") ? 1440u : 2048u);
        if (ofw > max_ofw) { ofh = (uint32_t)((uint64_t)ofh * max_ofw / ofw); ofw = max_ofw; }
        NV_OF_PERF_LEVEL pl = (cfg.fg_quality == "performance") ? NV_OF_PERF_LEVEL_FAST : NV_OF_PERF_LEVEL_MEDIUM;
        bool pref_grid4 = false;
        use_nvofa = nvofa_pipe.init(dev.Get(), ctx.Get(), ofw, ofh, pl, pref_grid4);
      }
      uint32_t fg_fw = use_nvofa ? nvofa_pipe.grid_w : min(960u, dst_w / 2u);
      uint32_t fg_fh = use_nvofa ? nvofa_pipe.grid_h : min(540u, dst_h / 2u);
      bool fg_sh_ok = fg_tex_ok && flow_pipe.init_shaders(dev.Get(), &g_engine.running, use_nvofa);
      bool fg_sz_ok = fg_sh_ok && flow_pipe.ensure_size(dev.Get(), dst_w, dst_h, work_fmt, true, !use_nvofa, fg_fw, fg_fh);
      if (!fg_sz_ok && g_engine.running.load()) {
        uint64_t free_now = query_free_vram_mb(dev.Get());
        char zh[384], en[384];
        snprintf(zh, sizeof zh, "补帧显存分配失败（%ux%u，当前剩余显存 %llu MB），已停止缩放，请关闭补帧或降低光流分辨率。",
                 dst_w, dst_h, (unsigned long long)(free_now == UINT64_MAX ? 0ull : free_now));
        snprintf(en, sizeof en, "Frame Generation VRAM allocation failed (%ux%u, %llu MB free); scaling stopped. Disable FG or lower flow scale.",
                 dst_w, dst_h, (unsigned long long)(free_now == UINT64_MAX ? 0ull : free_now));
        emit_engine_notice("error", zh, en);
        g_engine.running = false;
      }
    }
  } else if (!alloc_ok && g_engine.running.load()) {
    emit_engine_notice(
      "error",
      "GPU 渲染缓冲显存分配失败，当前显存不足，已停止缩放。",
      "GPU render buffer VRAM allocation failed due to insufficient memory; scaling stopped."
    );
    g_engine.running = false;
  }
  if (!g_engine.running.load()) {
    face_tracker.stop();
    if (wait_obj) CloseHandle(wait_obj);
    dcomp_visual.Reset(); dcomp_target.Reset(); dcomp_dev.Reset();
    sc3.Reset(); sc2.Reset(); sc1.Reset();
    if (ov) DestroyWindow(ov);
    if (dcomp_dll) FreeLibrary(dcomp_dll);
    ps_tell_json("{\"do\":\"engine_stopped\"}");
    return;
  }

  bool capture_cursor = !cfg.cursor_hide && (cfg.cursor_scale || !cfg.cursor_decouple);
  WgcCaptureSession wgc;
  bool wgc_ok = false;
  bool wgc_is_fp16 = false;
  bool wgc_retried_sdr = !use_hdr;
  if (cfg.capture_api != "gdi") {
    wgc_ok = monitor_mode
      ? wgc.start_monitor(dev.Get(), mon, use_hdr, capture_cursor)
      : wgc.start(dev.Get(), target, use_hdr, capture_cursor);
    wgc_is_fp16 = wgc_ok && use_hdr;
    if (!wgc_ok && monitor_mode && use_hdr) {
      wgc_retried_sdr = true;
      wgc_ok = wgc.start_monitor(dev.Get(), mon, false, capture_cursor);
      wgc_is_fp16 = false;
    }
  }
  if (monitor_mode && !wgc_ok) {
    char zh[320], en[320];
    snprintf(zh, sizeof zh, "整屏 WGC 捕获启动失败（%s），已停止缩放（未空转）。请检查显卡驱动或改选目标窗口。", mon_dev_utf8);
    snprintf(en, sizeof en, "Full-display WGC capture failed to start on %s; scaling stopped cleanly.", mon_dev_utf8);
    emit_engine_notice("error", zh, en);
    face_tracker.stop();
    if (wait_obj) CloseHandle(wait_obj);
    dcomp_visual.Reset(); dcomp_target.Reset(); dcomp_dev.Reset();
    sc3.Reset(); sc2.Reset(); sc1.Reset();
    if (ov) DestroyWindow(ov);
    if (dcomp_dll) FreeLibrary(dcomp_dll);
    g_engine.running = false;
    ps_tell_json("{\"do\":\"engine_stopped\"}");
    return;
  }
  const char *pres_mode_str = using_dcomp
    ? ((cfg.sync_mode == "half") ? "DComp Half-VSync" : "DComp VSync")
    : (allow_tearing ? "HWND Flip VRR" : "HWND Flip VSync");
  auto build_cap_tag = [&](const char *base_tag) -> std::string {
    std::string tag = base_tag;
    tag += " · ";
    tag += pres_mode_str;
    if (fg_enabled) {
      char ofb[64];
      if (use_rife) {
        snprintf(ofb, sizeof ofb, " · RIFE DML %ux%u", rife_pipe.rw, rife_pipe.rh);
      } else if (use_nvofa) {
        snprintf(ofb, sizeof ofb, " · NvOFA %ux%u", nvofa_pipe.grid_w, nvofa_pipe.grid_h);
      } else {
        snprintf(ofb, sizeof ofb, " · PrismFlow %ux%u", flow_pipe.fw, flow_pipe.fh);
      }
      tag += ofb;
    }
    if (beauty_enabled) tag += face_tracker.is_dml() ? " · AI Beauty DirectML" : " · AI Beauty";
    return tag;
  };
  std::string active_cap_tag = build_cap_tag(
    wgc_ok
      ? (monitor_mode ? (wgc_is_fp16 ? "WGC Display FP16" : "WGC Display SDR")
                      : (wgc_is_fp16 ? "WGC Window FP16" : "WGC Window SDR"))
      : "GDI Fallback"
  );

  std::vector<uint8_t> track_rgba;
  std::vector<ps_beauty::DetectedFace> live_faces;

  double last_report = ps_now_ms();
  double last_cap_ts = last_report;
  double wgc_phase_start_ms = last_report;
  double last_wgc_ts = -1.0;
  double last_present_ms = last_report;
  double last_vram_check = last_report;
  bool vram_low_warned = false;
  bool artcnn_1to1_notified = false;
  bool vsr_fallback_notified = false;
  double ema_cap_dt = 16.6;
  double cad_ring[12] = {};
  int cad_ring_n = 0, cad_ring_pos = 0;
  int cap_frames = 0, out_frames = 0;
  uint64_t total_cap_frames = 0;
  bool has_prev = false;
  bool prev_is_linear_hdr = false;
  FrameProbePipeline probe_pipe;
  probe_pipe.init(dev.Get());
  bool auto_video_mode = (cfg.content_restore == "auto_video");
  int manual_restore_tier = (cfg.content_restore == "720p") ? 2 : ((cfg.content_restore == "1080p") ? 1 : 0);
  int auto_video_tier = 0, auto_video_cand = 0, auto_video_streak = 0;
  uint64_t last_vidper_cap = 0;
  std::string live_primary_kind = cfg.stages.empty() ? "passthrough" : cfg.stages[0].kind;
  if (live_primary_kind == "rtx_vsr" && !vsr_pipe.supported) {
    if (artcnn_pipe.init(dev.Get(), &g_engine.running)) {
      live_primary_kind = "artcnn";
    } else {
      live_primary_kind = "nis";
    }
  }
  double hud_cap_fps = 0.0, hud_out_fps = 0.0, hud_frame_ms = 0.0;
  std::string hud_badge = (!using_dcomp && allow_tearing) ? "VRR" : "VSync";
  bool truehdr_ran_frame = false;
  uint64_t dup_frames_seen = 0;
  double last_unique_wall_ms = last_report;
  double last_idle_present_ms = last_report;
  struct PendingWgc {
    ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFrame> holder;
    ComPtr<ID3D11Texture2D> frame;
    ComPtr<ID3D11ShaderResourceView> srv;
    uint32_t w = 0, h = 0;
    double ts_ms = -1.0, wall_ms = 0.0;
    int probe_slot = -1;
    bool active = false;
  } pend_wgc;
  ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFrame> stashed_holder;
  ComPtr<ID3D11Texture2D> stashed_frame;
  ComPtr<ID3D11ShaderResourceView> stashed_srv;
  uint32_t stashed_w = 0, stashed_h = 0;
  double stashed_ts_ms = -1.0, stashed_wall_ms = 0.0;
  bool has_stashed = false;
  ComPtr<ID3D11Texture2D> gdi_tex;
  ComPtr<ID3D11ShaderResourceView> gdi_srv;
  uint32_t cur_sw = 0, cur_sh = 0;
  uint32_t artcnn_checked_w = 0, artcnn_checked_h = 0;
  uint32_t last_algo_in_w = 0, last_algo_in_h = 0, last_crop_w = 0, last_crop_h = 0;
  GpuTimerRing gpu_scale_timer, gpu_flow_timer;
  gpu_scale_timer.init(dev.Get());
  gpu_flow_timer.init(dev.Get());
  LARGE_INTEGER qpc_freq = {};
  QueryPerformanceFrequency(&qpc_freq);
  DXGI_FRAME_STATISTICS prev_fs = {};
  bool has_prev_fs = false;
  double displayed_fps = 0.0;
  uint64_t total_dropped_presents = 0;
  double ema_present_ms = 0.0;
  double gap_ring[64] = {};
  int gap_ring_n = 0, gap_ring_pos = 0;
  double cont_disp_ms = -1.0;
  double adapt_anchor_ms = -1.0;

  ComPtr<ID3D11Query> gpu_fence[2];
  ComPtr<ID3D11Query> fg_sync_query;
  bool fence_armed[2] = { false, false };
  int fence_slot = 0;
  {
    D3D11_QUERY_DESC qd = {};
    qd.Query = D3D11_QUERY_EVENT;
    dev->CreateQuery(&qd, &gpu_fence[0]);
    dev->CreateQuery(&qd, &gpu_fence[1]);
    dev->CreateQuery(&qd, &fg_sync_query);
  }

  std::string qa_dump_dir;
  if (const char *de = getenv("PRISMSCALE_QA_DUMP_DIR")) {
    if (de[0]) {
      qa_dump_dir = de;
      for (size_t i = 0; i < qa_dump_dir.size(); i++) if (qa_dump_dir[i] == '\\') qa_dump_dir[i] = '/';
      CreateDirectoryA(qa_dump_dir.c_str(), nullptr);
    }
  }
  int qa_dump_count = 0;
  int qa_dump_max = 4;
  if (const char *dm = getenv("PRISMSCALE_QA_DUMP_MAX")) {
    int v = atoi(dm);
    if (v >= 1 && v <= 12) qa_dump_max = v;
  }
  struct QaSavedFrame {
    std::string fname;
    std::string meta;
    uint32_t w, h;
    bool is_fp16;
    float inv_w;
    std::vector<uint8_t> raw;
  };
  std::vector<QaSavedFrame> qa_saved;
  ComPtr<ID3D11Texture2D> qa_stage_tex;
  struct QaRecConstants {
    uint32_t rec_w, rec_h, src_w, src_h;
    uint32_t dst_w, dst_h, flags;
    float inv_white;
    float crop_u0, crop_v0, crop_u1, crop_v1;
  };
  std::string qa_rec_path;
  FILE *qa_rec_fp = nullptr;
  std::vector<uint8_t> qa_rec_iobuf;
  std::string qa_rec_meta;
  uint32_t qa_rec_w = 1920u, qa_rec_h = 1080u;
  int qa_rec_count = 0, qa_rec_max = 180;
  bool qa_rec_wipe = false;
  float qa_rec_u0 = 0.0f, qa_rec_v0 = 0.0f, qa_rec_u1 = 1.0f, qa_rec_v1 = 1.0f;
  ComPtr<ID3D11ComputeShader> qa_rec_cs;
  ComPtr<ID3D11Buffer> qa_rec_cb;
  ComPtr<ID3D11Texture2D> qa_rec_tex, qa_rec_stage, qa_orig_prev_tex, qa_orig_curr_tex;
  ComPtr<ID3D11UnorderedAccessView> qa_rec_uav;
  ComPtr<ID3D11ShaderResourceView> qa_orig_prev_srv, qa_orig_curr_srv;
  uint32_t qa_orig_w = 0u, qa_orig_h = 0u;
  DXGI_FORMAT qa_orig_fmt = DXGI_FORMAT_UNKNOWN;
  bool qa_orig_has_prev = false, qa_orig_has_curr = false;
  if (const char *rp = getenv("PRISMSCALE_QA_REC_FILE")) {
    if (rp[0]) {
      qa_rec_path = rp;
      if (const char *rw = getenv("PRISMSCALE_QA_REC_W")) { int v = atoi(rw); if (v >= 320 && v <= 3840) qa_rec_w = (uint32_t)(v & ~1); }
      if (const char *rh = getenv("PRISMSCALE_QA_REC_H")) { int v = atoi(rh); if (v >= 180 && v <= 2160) qa_rec_h = (uint32_t)(v & ~1); }
      if (const char *rm = getenv("PRISMSCALE_QA_REC_MAX")) { int v = atoi(rm); if (v >= 4 && v <= 400) qa_rec_max = v; }
      if (const char *wk = getenv("PRISMSCALE_QA_REC_WIPE")) { qa_rec_wipe = (wk[0] && wk[0] != '0'); }
      if (const char *rc = getenv("PRISMSCALE_QA_REC_CROP")) {
        float u0 = 0.0f, v0 = 0.0f, u1 = 1.0f, v1 = 1.0f;
        if (sscanf(rc, "%f,%f,%f,%f", &u0, &v0, &u1, &v1) == 4 && u1 > u0 + 0.02f && v1 > v0 + 0.02f) {
          qa_rec_u0 = max(0.0f, min(0.98f, u0));
          qa_rec_v0 = max(0.0f, min(0.98f, v0));
          qa_rec_u1 = max(qa_rec_u0 + 0.02f, min(1.0f, u1));
          qa_rec_v1 = max(qa_rec_v0 + 0.02f, min(1.0f, v1));
        }
      }
      ComPtr<ID3DBlob> rblob, rerr;
      if (SUCCEEDED(D3DCompile(kHlslQaRecSource, strlen(kHlslQaRecSource), "qarec.hlsl", nullptr, nullptr, "CSQaRec", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &rblob, &rerr)) &&
          SUCCEEDED(dev->CreateComputeShader(rblob->GetBufferPointer(), rblob->GetBufferSize(), nullptr, &qa_rec_cs))) {
        D3D11_BUFFER_DESC rbd = {};
        rbd.ByteWidth = sizeof(QaRecConstants);
        rbd.Usage = D3D11_USAGE_DYNAMIC;
        rbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        rbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        D3D11_TEXTURE2D_DESC rtd = {};
        rtd.Width = qa_rec_w; rtd.Height = qa_rec_h; rtd.MipLevels = 1; rtd.ArraySize = 1;
        rtd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; rtd.SampleDesc.Count = 1;
        rtd.Usage = D3D11_USAGE_DEFAULT; rtd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        D3D11_TEXTURE2D_DESC rsd = rtd;
        rsd.Usage = D3D11_USAGE_STAGING; rsd.BindFlags = 0; rsd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (SUCCEEDED(dev->CreateBuffer(&rbd, nullptr, &qa_rec_cb)) &&
            SUCCEEDED(dev->CreateTexture2D(&rtd, nullptr, &qa_rec_tex)) &&
            SUCCEEDED(dev->CreateUnorderedAccessView(qa_rec_tex.Get(), nullptr, &qa_rec_uav)) &&
            SUCCEEDED(dev->CreateTexture2D(&rsd, nullptr, &qa_rec_stage))) {
          qa_rec_fp = fopen(qa_rec_path.c_str(), "wb");
          if (qa_rec_fp) {
            qa_rec_iobuf.resize(4u * 1024u * 1024u);
            setvbuf(qa_rec_fp, (char *)qa_rec_iobuf.data(), _IOFBF, qa_rec_iobuf.size());
          }
        }
      }
    }
  }
  uint64_t total_synth_frames = 0, total_real_frames = 0;
  double min_gap_ms = 9999.0, sum_gap_ms = 0.0;
  uint64_t gap_count = 0;
  double prev_present_wall_ms = -1.0;
  uint32_t last_beauty_faces = 0;

  bool hk_esc_armed = false;
  double loop_start_ms = last_report;
  auto check_emergency_stop = [&]() -> bool {
    bool ctrl = (GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0;
    bool alt = (GetAsyncKeyState(VK_MENU) & 0x8000) != 0;
    bool esc = (GetAsyncKeyState(VK_ESCAPE) & 0x8000) != 0;
    bool skey = (GetAsyncKeyState('S') & 0x8000) != 0;
    if (ctrl && alt && esc) return true;
    if (ps_now_ms() - loop_start_ms > 450.0) {
      if (!(ctrl && alt && skey)) hk_esc_armed = true;
      else if (hk_esc_armed) return true;
    }
    return false;
  };

  while (g_engine.running.load() && (monitor_mode || IsWindow(target))) {
    pump_thread_messages();
    if (check_emergency_stop()) {
      g_engine.running = false;
      break;
    }
    if (!monitor_mode && IsIconic(target)) {
      cursor_clip_guard.update(false, target, {});
      Sleep(16);
      continue;
    }
    if (fence_armed[fence_slot] && gpu_fence[fence_slot]) {
      BOOL fdone = FALSE;
      double fw0 = ps_now_ms();
      while (g_engine.running.load() &&
             ctx->GetData(gpu_fence[fence_slot].Get(), &fdone, sizeof fdone, 0) == S_FALSE) {
        pump_thread_messages();
        if (check_emergency_stop()) { g_engine.running = false; break; }
        if (ps_now_ms() - fw0 < 2.0) SwitchToThread();
        else hrt.sleep_us(400);
      }
      fence_armed[fence_slot] = false;
      if (!g_engine.running.load()) break;
    }
    if (wait_obj && !fg_enabled) {
      MsgWaitForMultipleObjectsEx(1, &wait_obj, 8, QS_ALLINPUT, MWMO_ALERTABLE);
      pump_thread_messages();
    }
    double t0 = ps_now_ms();

    ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFrame> wgc_holder;
    ComPtr<ID3D11Texture2D> wgc_frame;
    ComPtr<ID3D11ShaderResourceView> frame_srv;
    uint32_t sw = 0, sh = 0;

    double wgc_ts_ms = -1.0;
    bool from_stash = false;
    bool skip_dedup = false;
    if (has_stashed && stashed_srv) {
      wgc_holder = stashed_holder;
      wgc_frame = stashed_frame;
      frame_srv = stashed_srv;
      sw = stashed_w;
      sh = stashed_h;
      wgc_ts_ms = stashed_ts_ms;
      stashed_holder.Reset();
      stashed_frame.Reset();
      stashed_srv.Reset();
      has_stashed = false;
      from_stash = true;
      skip_dedup = true;
    } else if (pend_wgc.active && pend_wgc.srv) {
      ProbeResult pr;
      if (probe_pipe.poll_dedup(ctx.Get(), pend_wgc.probe_slot, pr)) {
        bool is_dup = (probe_pipe.has_prev_thumb && pr.max_tile_diff < 0.016f && pr.changed_ratio < 0.002f && pr.mean_diff < 0.0018f);
        if (is_dup) {
          dup_frames_seen++;
          pend_wgc.holder.Reset(); pend_wgc.frame.Reset(); pend_wgc.srv.Reset();
          pend_wgc.active = false;
          if (ps_now_ms() - last_unique_wall_ms >= 260.0) has_prev = false;
          if (wgc_ok) wgc.wait_for_frame(2);
          else Sleep(1);
          pump_thread_messages();
          continue;
        }
        wgc_holder = pend_wgc.holder;
        wgc_frame = pend_wgc.frame;
        frame_srv = pend_wgc.srv;
        sw = pend_wgc.w;
        sh = pend_wgc.h;
        wgc_ts_ms = pend_wgc.ts_ms;
        pend_wgc.holder.Reset(); pend_wgc.frame.Reset(); pend_wgc.srv.Reset();
        pend_wgc.active = false;
        skip_dedup = true;
      } else {
        SwitchToThread();
        pump_thread_messages();
        continue;
      }
    } else if (wgc_ok && wgc.try_acquire(wgc_holder, wgc_frame, sw, sh, &wgc_ts_ms) && wgc_frame) {
      if (!fg_enabled) {
        for (int drain = 0; drain < 2; drain++) {
          ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFrame> nh;
          ComPtr<ID3D11Texture2D> nf;
          uint32_t nw = 0, nhh = 0;
          double nts = -1.0;
          if (wgc.try_acquire(nh, nf, nw, nhh, &nts) && nf) {
            wgc_holder = nh; wgc_frame = nf; sw = nw; sh = nhh; wgc_ts_ms = nts;
          } else {
            break;
          }
        }
      }
      dev->CreateShaderResourceView(wgc_frame.Get(), nullptr, &frame_srv);
    } else if (!wgc_ok && !monitor_mode) {
      RECT cr = {};
      if (!GetClientRect(target, &cr)) break;
      sw = (uint32_t)(cr.right - cr.left);
      sh = (uint32_t)(cr.bottom - cr.top);
      if (sw < 64 || sh < 64) { Sleep(16); continue; }
      if (sw != cur_sw || sh != cur_sh || !gdi_tex) {
        gdi_tex.Reset(); gdi_srv.Reset();
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = sw; td.Height = sh; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DYNAMIC; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &gdi_tex))) {
          dev->CreateShaderResourceView(gdi_tex.Get(), nullptr, &gdi_srv);
          cur_sw = sw; cur_sh = sh;
        }
      }
      HDC src_dc = GetDC(target);
      HDC mem_dc = CreateCompatibleDC(src_dc);
      BITMAPINFO bi = {};
      bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
      bi.bmiHeader.biWidth = (LONG)sw; bi.bmiHeader.biHeight = -(LONG)sh;
      bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32; bi.bmiHeader.biCompression = BI_RGB;
      void *bits = nullptr;
      HBITMAP bmp = CreateDIBSection(mem_dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
      if (bmp && bits && gdi_tex) {
        HGDIOBJ old = SelectObject(mem_dc, bmp);
        PrintWindow(target, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT);
        bool pw_black = true;
        const uint8_t *pxb = (const uint8_t *)bits;
        for (int py = 1; py <= 4 && pw_black; py++) {
          uint32_t sy = (sh * (uint32_t)py) / 5u;
          for (int px = 1; px <= 4; px++) {
            uint32_t sx = (sw * (uint32_t)px) / 5u;
            size_t off = ((size_t)sy * sw + sx) * 4u;
            if ((pxb[off] | pxb[off + 1] | pxb[off + 2]) != 0) { pw_black = false; break; }
          }
        }
        if (pw_black) {
          POINT pt = { 0, 0 };
          ClientToScreen(target, &pt);
          HDC desk_dc = GetDC(nullptr);
          if (desk_dc) {
            BitBlt(mem_dc, 0, 0, (int)sw, (int)sh, desk_dc, pt.x, pt.y, SRCCOPY);
            ReleaseDC(nullptr, desk_dc);
          }
        }
        D3D11_MAPPED_SUBRESOURCE m = {};
        if (SUCCEEDED(ctx->Map(gdi_tex.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
          for (uint32_t y = 0; y < sh; y++) {
            memcpy((uint8_t *)m.pData + (size_t)y * m.RowPitch, (const uint8_t *)bits + (size_t)y * sw * 4, (size_t)sw * 4);
          }
          ctx->Unmap(gdi_tex.Get(), 0);
        }
        SelectObject(mem_dc, old);
        DeleteObject(bmp);
      }
      DeleteDC(mem_dc);
      ReleaseDC(target, src_dc);
      frame_srv = gdi_srv;
    } else {
      double now_w = ps_now_ms();
      if (wgc_ok && monitor_mode) {
        if (total_cap_frames == 0 && (now_w - wgc_phase_start_ms) > 650.0) {
          if (!wgc_retried_sdr) {
            wgc_retried_sdr = true;
            wgc_ok = wgc.start_monitor(dev.Get(), mon, false, capture_cursor);
            wgc_is_fp16 = false;
            wgc_phase_start_ms = now_w;
            active_cap_tag = build_cap_tag(wgc_ok ? "WGC Display SDR" : "WGC Failed");
            if (wgc_ok) continue;
          }
          char zh[320], en[320];
          snprintf(zh, sizeof zh, "整屏捕获首帧超时（%s 未返回画面），已自动停止（未空转）。", mon_dev_utf8);
          snprintf(en, sizeof en, "Full-display capture timed out waiting for first frame on %s; scaling stopped cleanly.", mon_dev_utf8);
          emit_engine_notice("error", zh, en);
          g_engine.running = false;
          break;
        }
      } else if (wgc_ok && !monitor_mode) {
        if (total_cap_frames == 0 && (now_w - wgc_phase_start_ms) > 550.0) {
          if (!wgc_retried_sdr) {
            wgc_retried_sdr = true;
            wgc_ok = wgc.start(dev.Get(), target, false, capture_cursor);
            wgc_is_fp16 = false;
            wgc_phase_start_ms = now_w;
            active_cap_tag = build_cap_tag(wgc_ok ? "WGC Window SDR" : "GDI Auto-Fallback");
          } else {
            wgc.stop();
            wgc_ok = false;
            wgc_is_fp16 = false;
            active_cap_tag = build_cap_tag("GDI Auto-Fallback");
          }
          continue;
        } else if (total_cap_frames > 0 && total_cap_frames <= 3 && (now_w - last_cap_ts) > 1100.0) {
          wgc.stop();
          wgc_ok = false;
          wgc_is_fp16 = false;
          active_cap_tag = build_cap_tag("GDI Auto-Fallback");
          continue;
        }
      }
      if (wgc_ok) {
        wgc.wait_for_frame(4);
        pump_thread_messages();
      } else {
        Sleep(1);
      }
      continue;
    }

    if (!frame_srv || !sc1) continue;
    double now_cap = from_stash ? stashed_wall_ms : ps_now_ms();
    double t_cap = max(0.0, ps_now_ms() - t0);
    float frame_hscale = (use_hdr && wgc_is_fp16) ? max(1.0f, (float)(sdr_white_nits / 80.0)) : 1.0f;

    uint32_t crop_x = 0, crop_y = 0, crop_w = sw, crop_h = sh;
    uint32_t out_x = 0, out_y = 0, out_w = dst_w, out_h = dst_h;
    RECT client_screen_rc = {};
    compute_crop_and_output_rect(
      monitor_mode, target, sw, sh, dst_w, dst_h, cfg,
      crop_x, crop_y, crop_w, crop_h, out_x, out_y, out_w, out_h, client_screen_rc
    );
    cursor_clip_guard.update(!monitor_mode && cfg.cursor_clip, target, client_screen_rc);
    last_crop_w = crop_w;
    last_crop_h = crop_h;

    // Non-blocking async dedup when FG is active: never stall GPU mid-pipeline.
    bool is_idle_passthrough = false;
    if (fg_enabled && !skip_dedup && probe_pipe.ready && probe_pipe.has_prev_thumb) {
      int dslot = probe_pipe.submit_dedup(ctx.Get(), frame_srv.Get(), sw, sh, crop_x, crop_y, crop_w, crop_h, frame_hscale);
      ctx->Flush();
      ProbeResult pr;
      double poll_t0 = ps_now_ms();
      bool got = false;
      while (g_engine.running.load() && (ps_now_ms() - poll_t0) < 1.2) {
        if (probe_pipe.poll_dedup(ctx.Get(), dslot, pr)) { got = true; break; }
        SwitchToThread();
      }
      if (got && pr.max_tile_diff < 0.016f && pr.changed_ratio < 0.002f && pr.mean_diff < 0.0018f) {
        dup_frames_seen++;
        double idle_ms = now_cap - last_unique_wall_ms;
        if (idle_ms < 45.0) {
          if (wgc_ok) wgc.wait_for_frame(2);
          else Sleep(1);
          pump_thread_messages();
          continue;
        }
        if (idle_ms >= 260.0) has_prev = false;
        if (now_cap - last_idle_present_ms < 16.0) {
          if (wgc_ok) wgc.wait_for_frame(4);
          else Sleep(2);
          pump_thread_messages();
          continue;
        }
        last_idle_present_ms = now_cap;
        is_idle_passthrough = true;
      }
    } else if (fg_enabled && !skip_dedup && probe_pipe.ready && !probe_pipe.has_prev_thumb) {
      probe_pipe.submit_dedup(ctx.Get(), frame_srv.Get(), sw, sh, crop_x, crop_y, crop_w, crop_h, frame_hscale);
    }

    if (!is_idle_passthrough) {
      if (fg_enabled && probe_pipe.ready) probe_pipe.accept_thumb(ctx.Get());
      last_unique_wall_ms = now_cap;
      static thread_local int slow_streak = 0;
      if (total_cap_frames == 0) slow_streak = 0;
      double dt_cap = (wgc_ts_ms > 0.0 && last_wgc_ts > 0.0) ? (wgc_ts_ms - last_wgc_ts) : (now_cap - last_cap_ts);
      if (dt_cap > 2.0 && dt_cap < 150.0) {
        cad_ring[cad_ring_pos] = dt_cap;
        cad_ring_pos = (cad_ring_pos + 1) % 12;
        if (cad_ring_n < 12) cad_ring_n++;
        if (total_cap_frames <= 3) {
          ema_cap_dt = (total_cap_frames == 0) ? dt_cap : (ema_cap_dt * 0.5 + dt_cap * 0.5);
          slow_streak = 0;
        } else if (dt_cap > ema_cap_dt * 1.45) {
          slow_streak++;
          if (slow_streak >= 3) {
            ema_cap_dt = ema_cap_dt * 0.70 + min(ema_cap_dt * 2.1, dt_cap) * 0.30;
            slow_streak = 0;
          }
        } else {
          slow_streak = 0;
          double alpha = (dt_cap < ema_cap_dt) ? 0.30 : 0.15;
          double clamped_dt = max(ema_cap_dt * 0.60, dt_cap);
          ema_cap_dt = ema_cap_dt * (1.0 - alpha) + clamped_dt * alpha;
        }
      }
      if (wgc_ts_ms > 0.0) last_wgc_ts = wgc_ts_ms;
      last_cap_ts = now_cap;
      cap_frames++;
      total_cap_frames++;
    }

    if (qa_rec_fp) {
      ComPtr<ID3D11Resource> sres;
      ComPtr<ID3D11Texture2D> stex;
      frame_srv->GetResource(&sres);
      if (sres && SUCCEEDED(sres.As(&stex))) {
        D3D11_TEXTURE2D_DESC sdesc = {};
        stex->GetDesc(&sdesc);
        if (sdesc.Width != qa_orig_w || sdesc.Height != qa_orig_h || sdesc.Format != qa_orig_fmt || !qa_orig_curr_tex) {
          qa_orig_prev_tex.Reset(); qa_orig_curr_tex.Reset();
          qa_orig_prev_srv.Reset(); qa_orig_curr_srv.Reset();
          qa_orig_has_prev = false; qa_orig_has_curr = false;
          D3D11_TEXTURE2D_DESC otd = {};
          otd.Width = sdesc.Width; otd.Height = sdesc.Height; otd.MipLevels = 1; otd.ArraySize = 1;
          otd.Format = sdesc.Format; otd.SampleDesc.Count = 1;
          otd.Usage = D3D11_USAGE_DEFAULT; otd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
          if (SUCCEEDED(dev->CreateTexture2D(&otd, nullptr, &qa_orig_prev_tex)) &&
              SUCCEEDED(dev->CreateTexture2D(&otd, nullptr, &qa_orig_curr_tex)) &&
              SUCCEEDED(dev->CreateShaderResourceView(qa_orig_prev_tex.Get(), nullptr, &qa_orig_prev_srv)) &&
              SUCCEEDED(dev->CreateShaderResourceView(qa_orig_curr_tex.Get(), nullptr, &qa_orig_curr_srv))) {
            qa_orig_w = sdesc.Width; qa_orig_h = sdesc.Height; qa_orig_fmt = sdesc.Format;
          }
        }
        if (qa_orig_curr_tex && qa_orig_prev_tex) {
          if (qa_orig_has_curr) {
            ctx->CopyResource(qa_orig_prev_tex.Get(), qa_orig_curr_tex.Get());
            qa_orig_has_prev = true;
          }
          ctx->CopyResource(qa_orig_curr_tex.Get(), stex.Get());
          qa_orig_has_curr = true;
        }
      }
    }

    gpu_scale_timer.begin(ctx.Get());
    double t1 = ps_now_ms();
    ID3D11ShaderResourceView *cur_in = frame_srv.Get();
    uint32_t cur_in_w = sw, cur_in_h = sh;
    uint32_t stage_cx = crop_x, stage_cy = crop_y, stage_cw = crop_w, stage_ch = crop_h;
    bool use_ping = true;
    ID3D11Texture2D *final_tex = ping_tex.Get();
    ID3D11ShaderResourceView *final_srv = ping_srv.Get();
    ID3D11UnorderedAccessView *final_uav = ping_uav.Get();
    const float hdr_white_scale = max(1.0f, (float)(sdr_white_nits / 80.0));
    bool cur_is_linear_hdr = (use_hdr && wgc_is_fp16);

    int cyc_req = g_engine.upscaler_cycle_req.exchange(0);
    if (cyc_req > 0 && !cfg.stages.empty()) {
      static const char *kCycOrder[5] = { "rtx_vsr", "artcnn", "nis", "fsr1", "passthrough" };
      static const char *kCycNamesZh[5] = { "RTX VSR", "ArtCNN", "NIS", "FSR 1.0", "直通" };
      static const char *kCycNamesEn[5] = { "RTX VSR", "ArtCNN", "NIS", "FSR 1.0", "Off" };
      int cur_i = 2;
      for (int k = 0; k < 5; k++) if (live_primary_kind == kCycOrder[k]) { cur_i = k; break; }
      for (int step = 0; step < cyc_req; step++) {
        cur_i = (cur_i + 1) % 5;
        if (cur_i == 0 && !vsr_pipe.supported) cur_i = 1;
        if (cur_i == 1 && !artcnn_pipe.ready) {
          if (!artcnn_pipe.init(dev.Get(), &g_engine.running)) cur_i = 2;
        }
      }
      live_primary_kind = kCycOrder[cur_i];
      set_live_toast(g_engine.lang_en.load() ? kCycNamesEn[cur_i] : kCycNamesZh[cur_i]);
      char ujb[96];
      snprintf(ujb, sizeof ujb, "{\"do\":\"upscaler_changed\",\"kind\":\"%s\"}", kCycOrder[cur_i]);
      ps_tell_json(ujb);
    }

    if (auto_video_mode && probe_pipe.ready && crop_w >= 2000u && crop_h >= 1080u &&
        (total_cap_frames <= 2u || total_cap_frames - last_vidper_cap >= 24u)) {
      int det = probe_pipe.probe_video_periodicity_tier(ctx.Get(), frame_srv.Get(), sw, sh, crop_x, crop_y, crop_w, crop_h, frame_hscale);
      last_vidper_cap = total_cap_frames;
      if (det == auto_video_cand) auto_video_streak++;
      else { auto_video_cand = det; auto_video_streak = 1; }
      if (auto_video_streak >= 2 && auto_video_cand != auto_video_tier) {
        auto_video_tier = auto_video_cand;
      }
    }
    int eff_restore_tier = auto_video_mode ? auto_video_tier : manual_restore_tier;

    bool used_predown = false;
    bool vsr_ran_frame = false;
    truehdr_ran_frame = false;
    if (eff_restore_tier > 0 && probe_pipe.ready && !cfg.stages.empty() && crop_w >= 2000u && crop_h >= 1080u) {
      const std::string &k0 = live_primary_kind;
      bool eligible = (k0 == "rtx_vsr" || k0 == "artcnn" || k0 == "nis" || k0 == "fsr1" || k0 == "sgsr" || k0 == "anime4k" || k0 == "bcas");
      if (eligible) {
        uint32_t ew = (eff_restore_tier == 2) ? max(640u, (dst_w / 3u) & ~1u) : max(960u, (dst_w / 2u) & ~1u);
        uint32_t eh = (eff_restore_tier == 2) ? max(360u, (dst_h / 3u) & ~1u) : max(540u, (dst_h / 2u) & ~1u);
        DXGI_FORMAT down_fmt = (k0 == "rtx_vsr") ? DXGI_FORMAT_R8G8B8A8_UNORM : work_fmt;
        bool down_encode_g22 = cur_is_linear_hdr && (down_fmt != DXGI_FORMAT_R16G16B16A16_FLOAT);
        ID3D11ShaderResourceView *ds = probe_pipe.run_predown(
          dev.Get(), ctx.Get(), samp.Get(), frame_srv.Get(), sw, sh,
          crop_x, crop_y, crop_w, crop_h, ew, eh, down_fmt,
          down_encode_g22 ? hdr_white_scale : 1.0f, down_encode_g22
        );
        if (ds) {
          cur_in = ds;
          cur_in_w = ew;
          cur_in_h = eh;
          stage_cx = 0; stage_cy = 0; stage_cw = ew; stage_ch = eh;
          used_predown = true;
          if (down_encode_g22) cur_is_linear_hdr = false;
        }
      }
    }
    last_algo_in_w = stage_cw;
    last_algo_in_h = stage_ch;

    bool direct_to_curr = (fg_enabled && !is_idle_passthrough && curr_tex && !used_predown && cfg.stages.size() == 1u);
    bool stage_aborted = false;
    for (size_t si = 0; si < cfg.stages.size(); si++) {
      const auto &st = cfg.stages[si];
      bool is_last = (si + 1 == cfg.stages.size());
      ID3D11Texture2D *out_t = (direct_to_curr && is_last) ? curr_tex.Get() : (use_ping ? ping_tex.Get() : pong_tex.Get());
      ID3D11ShaderResourceView *out_s = (direct_to_curr && is_last) ? curr_srv.Get() : (use_ping ? ping_srv.Get() : pong_srv.Get());
      ID3D11UnorderedAccessView *out_u = (direct_to_curr && is_last) ? curr_uav.Get() : (use_ping ? ping_uav.Get() : pong_uav.Get());

      std::string eff_kind = (si == 0) ? live_primary_kind : st.kind;
      if (eff_kind == "rtx_vsr") {
        bool want_thdr = (cfg.rtx_truehdr && use_hdr);
        bool ran_vsr = false;
        if (vsr_pipe.supported && (stage_cw < dst_w || stage_ch < dst_h || want_thdr)) {
          ComPtr<ID3D11Resource> in_res;
          ComPtr<ID3D11Texture2D> in_tex;
          cur_in->GetResource(&in_res);
          if (in_res && SUCCEEDED(in_res.As(&in_tex))) {
            D3D11_TEXTURE2D_DESC in_desc = {};
            in_tex->GetDesc(&in_desc);
            ID3D11Texture2D *vsr_in_tex = in_tex.Get();
            uint32_t vcx = stage_cx, vcy = stage_cy, vcw = stage_cw, vch = stage_ch;
            // D3D11 VideoProcessor rejects FP16 input; convert 1:1 to G22 RGBA8 so VSR (G22->G10) round-trips exact scRGB.
            if (in_desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT && probe_pipe.ready) {
              ID3D11ShaderResourceView *conv = probe_pipe.run_predown(
                dev.Get(), ctx.Get(), samp.Get(), cur_in, cur_in_w, cur_in_h,
                stage_cx, stage_cy, stage_cw, stage_ch, stage_cw, stage_ch,
                DXGI_FORMAT_R8G8B8A8_UNORM, cur_is_linear_hdr ? hdr_white_scale : 1.0f, cur_is_linear_hdr
              );
              if (conv && probe_pipe.down_tex) {
                vsr_in_tex = probe_pipe.down_tex.Get();
                vcx = 0u; vcy = 0u; vcw = stage_cw; vch = stage_ch;
              }
            }
            ID3D11ShaderResourceView *vsr_s = vsr_pipe.process(
              vsr_in_tex, vcx, vcy, vcw, vch,
              (si == 0) ? out_x : 0u, (si == 0) ? out_y : 0u,
              (si == 0) ? out_w : dst_w, (si == 0) ? out_h : dst_h,
              dst_w, dst_h, work_fmt, true, want_thdr
            );
            if (vsr_s && vsr_pipe.output_tex()) {
              // VideoProcessorBlt outputs linear scRGB scaled by SDR white whenever out_fmt is FP16, even with TrueHDR off.
              bool vsr_out_linear_hdr = (work_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT);
              bool vsr_zero_copy = false;
              if (is_last && !used_predown && !beauty_enabled && g_engine.split_on.load() && probe_pipe.ready) {
                probe_pipe.run_native_merge(
                  ctx.Get(), samp.Get(), cur_in, vsr_s, out_u,
                  cur_in_w, cur_in_h, stage_cx, stage_cy, stage_cw, stage_ch,
                  dst_w, dst_h, vsr_out_linear_hdr ? hdr_white_scale : frame_hscale,
                  true, g_engine.split_pos.load(), true, vsr_out_linear_hdr && !cur_is_linear_hdr
                );
              } else if (is_last && !fg_enabled && !used_predown && !g_engine.split_on.load()) {
                vsr_zero_copy = true;
              } else {
                ctx->CopyResource(out_t, vsr_pipe.output_tex());
              }
              cur_is_linear_hdr = vsr_out_linear_hdr;
              ran_vsr = true;
              vsr_ran_frame = true;
              if (vsr_pipe.truehdr_active) truehdr_ran_frame = true;
              if (vsr_zero_copy) {
                cur_in = vsr_s;
                cur_in_w = dst_w;
                cur_in_h = dst_h;
                stage_cx = 0; stage_cy = 0; stage_cw = dst_w; stage_ch = dst_h;
                final_tex = vsr_pipe.output_tex();
                final_srv = vsr_s;
                final_uav = nullptr;
                continue;
              }
            }
          }
        }
        if (ran_vsr) {
          cur_in = out_s;
          cur_in_w = dst_w;
          cur_in_h = dst_h;
          stage_cx = 0; stage_cy = 0; stage_cw = dst_w; stage_ch = dst_h;
          final_tex = out_t;
          final_srv = out_s;
          final_uav = out_u;
          use_ping = !use_ping;
          continue;
        }
        eff_kind = "nis";
        if (!vsr_fallback_notified) {
          vsr_fallback_notified = true;
          emit_engine_notice(
            "info",
            "当前源画面已是原生 4K（1:1），RTX VSR 需低清输入（全屏视频可开启「自动视频还原」）；本次自动以 NIS 锐化透传。",
            "Source is already native 4K (1:1); RTX VSR requires sub-4K input (enable Auto Video Restore for stretched 4K video). Using NIS passthrough."
          );
        }
      }
      if (eff_kind == "artcnn" && stage_cw > 2560u && !used_predown) {
        // Native 4K 1:1 cannot run 2x ArtCNN without 8K 35ms blowup; fall back cleanly to 1:1 NIS sharpen and inform user once.
        eff_kind = "nis";
        if (!artcnn_1to1_notified) {
          artcnn_1to1_notified = true;
          emit_engine_notice(
            "info",
            "当前源画面已是原生 4K（1:1），ArtCNN 仅在低于 4K 的窗口或开启「低清全屏还原」时启用；本次以 1:1 锐化透传以保帧率。",
            "Source is already native 4K (1:1); ArtCNN runs on sub-4K windows or manual 720p/1080p restore. Using 1:1 sharpen passthrough."
          );
        }
      }

      if (eff_kind == "artcnn") {
        uint64_t needed_mb = ((uint64_t)stage_cw * (uint64_t)stage_ch * 104ull) / (1024ull * 1024ull) + 64ull;
        if (stage_cw != artcnn_checked_w || stage_ch != artcnn_checked_h) {
          if (stage_cw * 2u > 16384u || stage_ch * 2u > 16384u) {
            char zh[320], en[320];
            snprintf(zh, sizeof zh, "分辨率超出 D3D11 纹理上限：ArtCNN 2x（%ux%u -> %ux%u）超过 16384 限制，已停止缩放（未降级回退）。", stage_cw, stage_ch, stage_cw * 2u, stage_ch * 2u);
            snprintf(en, sizeof en, "Texture limit exceeded: ArtCNN 2x (%ux%u -> %ux%u) exceeds D3D11 16384 max; scaling stopped without fallback.", stage_cw, stage_ch, stage_cw * 2u, stage_ch * 2u);
            emit_engine_notice("error", zh, en);
            g_engine.running = false;
            stage_aborted = true;
            break;
          }
          uint64_t avail_mb = query_free_vram_mb(dev.Get());
          if (avail_mb != UINT64_MAX && avail_mb < needed_mb + 256ull) {
            char zh[384], en[384];
            snprintf(zh, sizeof zh, "显存不足：ArtCNN 原分辨率超分（%ux%u -> 内部 %ux%u）需约 %llu MB 显存，当前仅余 %llu MB。已停止缩放（未降级回退），请释放显存或改用 NIS / FSR1。",
              stage_cw, stage_ch, stage_cw * 2u, stage_ch * 2u, (unsigned long long)needed_mb, (unsigned long long)avail_mb);
            snprintf(en, sizeof en, "Insufficient VRAM: ArtCNN native-res (%ux%u -> internal %ux%u) needs ~%llu MB, only %llu MB free. Scaling stopped without fallback; free VRAM or switch to NIS / FSR1.",
              stage_cw, stage_ch, stage_cw * 2u, stage_ch * 2u, (unsigned long long)needed_mb, (unsigned long long)avail_mb);
            emit_engine_notice("error", zh, en);
            g_engine.running = false;
            stage_aborted = true;
            break;
          }
          artcnn_checked_w = stage_cw;
          artcnn_checked_h = stage_ch;
        }
        ID3D11ShaderResourceView *art_in = cur_in;
        uint32_t art_w = cur_in_w, art_h = cur_in_h;
        if ((stage_cx != 0 || stage_cy != 0 || stage_cw != cur_in_w || stage_ch != cur_in_h) && probe_pipe.ready) {
          ID3D11ShaderResourceView *cropped = probe_pipe.run_predown(
            dev.Get(), ctx.Get(), samp.Get(), cur_in, cur_in_w, cur_in_h,
            stage_cx, stage_cy, stage_cw, stage_ch, stage_cw, stage_ch, work_fmt
          );
          if (cropped) { art_in = cropped; art_w = stage_cw; art_h = stage_ch; }
        }
        float hscale = cur_is_linear_hdr ? hdr_white_scale : 1.0f;
        bool ok = artcnn_pipe.dispatch(
          dev.Get(), ctx.Get(), art_in, out_u,
          art_w, art_h, dst_w, dst_h, st.param_a,
          is_last && !used_predown && !beauty_enabled && g_engine.split_on.load(), g_engine.split_pos.load(), hscale,
          0u, 0u
        );
        if (!ok) {
          char zh[320], en[320];
          snprintf(zh, sizeof zh, "ArtCNN 显存纹理分配失败（%ux%u，约需 %llu MB 显存），已停止缩放（未降级回退）。", art_w, art_h, (unsigned long long)needed_mb);
          snprintf(en, sizeof en, "ArtCNN VRAM texture allocation failed (%ux%u, ~%llu MB needed); scaling stopped without fallback.", art_w, art_h, (unsigned long long)needed_mb);
          emit_engine_notice("error", zh, en);
          g_engine.running = false;
          stage_aborted = true;
          break;
        }
      } else if (eff_kind == "custom" && cs_custom) {
        D3D11_MAPPED_SUBRESOURCE cm = {};
        if (SUCCEEDED(ctx->Map(cb_custom.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &cm))) {
          CustomConstants cc = { cur_in_w, cur_in_h, dst_w, dst_h, st.param_a, st.param_b, (float)(now_cap * 0.001), 0u };
          memcpy(cm.pData, &cc, sizeof cc);
          ctx->Unmap(cb_custom.Get(), 0);
        }
        ctx->CSSetShader(cs_custom.Get(), nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, cb_custom.GetAddressOf());
        ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
        ctx->CSSetShaderResources(0, 1, &cur_in);
        ctx->CSSetUnorderedAccessViews(0, 1, &out_u, nullptr);
        ctx->Dispatch((dst_w + 15) / 16, (dst_h + 15) / 16, 1);
        ID3D11UnorderedAccessView *nu = nullptr;
        ID3D11ShaderResourceView *ns = nullptr;
        ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
        ctx->CSSetShaderResources(0, 1, &ns);
      } else {
        D3D11_MAPPED_SUBRESOURCE cm = {};
        if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &cm))) {
          uint32_t mode = algo_code_of(eff_kind) | ((cfg.fit_mode == "fullscreen") ? 0x100u : 0u);
          float sh = st.param_a;
          float s_hscale = cur_is_linear_hdr ? hdr_white_scale : 1.0f;
          ScaleConstants sc = {
            cur_in_w, cur_in_h, dst_w, dst_h, sh,
            g_engine.split_pos.load(), (is_last && !used_predown && !beauty_enabled && g_engine.split_on.load()) ? 1u : 0u, mode,
            s_hscale,
            stage_cx, stage_cy, stage_cw, stage_ch,
            (si == 0) ? out_x : 0u, (si == 0) ? out_y : 0u,
            (si == 0) ? out_w : dst_w, (si == 0) ? out_h : dst_h,
            0u, 0u, 0u
          };
          memcpy(cm.pData, &sc, sizeof sc);
          ctx->Unmap(cb.Get(), 0);
        }
        ctx->CSSetShader(cs.Get(), nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
        ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
        ctx->CSSetShaderResources(0, 1, &cur_in);
        ctx->CSSetUnorderedAccessViews(0, 1, &out_u, nullptr);
        ctx->Dispatch((dst_w + 15) / 16, (dst_h + 15) / 16, 1);
        ID3D11UnorderedAccessView *nu = nullptr;
        ID3D11ShaderResourceView *ns = nullptr;
        ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
        ctx->CSSetShaderResources(0, 1, &ns);
      }

      cur_in = out_s;
      cur_in_w = dst_w;
      cur_in_h = dst_h;
      stage_cx = 0; stage_cy = 0; stage_cw = dst_w; stage_ch = dst_h;
      final_tex = out_t;
      final_srv = out_s;
      final_uav = out_u;
      use_ping = !use_ping;
    }
    if (stage_aborted) break;

    if (used_predown && probe_pipe.ready) {
      bool merge_to_curr = (fg_enabled && !is_idle_passthrough && curr_tex && final_tex != curr_tex.Get());
      ID3D11Texture2D *mout_t = merge_to_curr ? curr_tex.Get() : (use_ping ? ping_tex.Get() : pong_tex.Get());
      ID3D11ShaderResourceView *mout_s = merge_to_curr ? curr_srv.Get() : (use_ping ? ping_srv.Get() : pong_srv.Get());
      ID3D11UnorderedAccessView *mout_u = merge_to_curr ? curr_uav.Get() : (use_ping ? ping_uav.Get() : pong_uav.Get());
      bool orig_sdr_to_hdr = cur_is_linear_hdr && !(use_hdr && wgc_is_fp16);
      probe_pipe.run_native_merge(
        ctx.Get(), samp.Get(), frame_srv.Get(), final_srv, mout_u,
        sw, sh, crop_x, crop_y, crop_w, crop_h, dst_w, dst_h,
        cur_is_linear_hdr ? hdr_white_scale : frame_hscale,
        !beauty_enabled && g_engine.split_on.load(), g_engine.split_pos.load(),
        false, orig_sdr_to_hdr
      );
      final_tex = mout_t;
      final_srv = mout_s;
      final_uav = mout_u;
      if (!merge_to_curr) use_ping = !use_ping;
    }

    if (beauty_enabled && beauty_pipe.ready) {
      float b_hscale = cur_is_linear_hdr ? hdr_white_scale : 1.0f;
      if (face_tracker.is_ready()) {
        if (beauty_pipe.capture_track_frame(ctx.Get(), final_srv, b_hscale, face_tracker.wants_frame(), track_rgba)) {
          face_tracker.submit_frame_move(track_rgba, ps_beauty::BeautyGpuPipeline::kTrackW, ps_beauty::BeautyGpuPipeline::kTrackH);
        }
      }
      face_tracker.get_latest_faces(live_faces);
      last_beauty_faces = (uint32_t)live_faces.size();
      if (!live_faces.empty()) {
        bool beauty_split = g_engine.split_on.load();
        bool in_place = (!beauty_split && final_uav != nullptr && (!fg_enabled || is_idle_passthrough || final_tex == curr_tex.Get()));
        bool direct_b_to_curr = (!in_place && fg_enabled && !is_idle_passthrough && curr_tex && final_tex != curr_tex.Get());
        ID3D11Texture2D *bout_t = in_place ? final_tex : (direct_b_to_curr ? curr_tex.Get() : (use_ping ? ping_tex.Get() : pong_tex.Get()));
        ID3D11ShaderResourceView *bout_s = in_place ? final_srv : (direct_b_to_curr ? curr_srv.Get() : (use_ping ? ping_srv.Get() : pong_srv.Get()));
        ID3D11UnorderedAccessView *bout_u = in_place ? final_uav : (direct_b_to_curr ? curr_uav.Get() : (use_ping ? ping_uav.Get() : pong_uav.Get()));
        beauty_pipe.dispatch(
          dev.Get(), ctx.Get(), final_srv, bout_u,
          dst_w, dst_h, work_fmt, cfg.beauty, live_faces,
          beauty_split, g_engine.split_pos.load(), b_hscale
        );
        final_tex = bout_t;
        final_srv = bout_s;
        final_uav = bout_u;
        if (!in_place && !direct_b_to_curr) use_ping = !use_ping;
      }
    }
    gpu_scale_timer.end(ctx.Get());
    double t_scale = (gpu_scale_timer.last_ms > 0.0) ? gpu_scale_timer.last_ms : (ps_now_ms() - t1);

    double t_flow = 0.0;
    auto maybe_dump_qa_frame = [&](bool is_synth, float phase, double wall_ms, double dt_ms) {
      if (qa_rec_fp && qa_rec_count < qa_rec_max && qa_rec_cs && present_srv && qa_orig_has_curr) {
        uint64_t rseen = total_synth_frames + total_real_frames;
        bool rready = (qa_rec_count > 0);
        if (!rready) {
          if (beauty_enabled) rready = (last_beauty_faces > 0 && rseen >= 4 && (!fg_enabled || !is_synth)) || (wall_ms >= 1400.0);
          else if (fg_enabled) rready = (rseen >= 8 && has_prev && !is_synth);
          else rready = (rseen >= 4);
        }
        if (rready) {
          ID3D11ShaderResourceView *left_srv = (is_synth && qa_orig_has_prev) ? qa_orig_prev_srv.Get() : qa_orig_curr_srv.Get();
          D3D11_MAPPED_SUBRESOURCE rm = {};
          if (SUCCEEDED(ctx->Map(qa_rec_cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &rm))) {
            uint32_t rflags = (wgc_is_fp16 ? 1u : 0u) |
                              ((sc_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 2u : 0u) |
                              ((cfg.fit_mode == "fullscreen") ? 4u : 0u) |
                              (qa_rec_wipe ? 8u : 0u);
            QaRecConstants rc = {
              qa_rec_w, qa_rec_h, qa_orig_w, qa_orig_h,
              dst_w, dst_h, rflags, 1.0f / max(1.0f, (float)(sdr_white_nits / 80.0)),
              qa_rec_u0, qa_rec_v0, qa_rec_u1, qa_rec_v1
            };
            memcpy(rm.pData, &rc, sizeof rc);
            ctx->Unmap(qa_rec_cb.Get(), 0);
          }
          ctx->CSSetShader(qa_rec_cs.Get(), nullptr, 0);
          ctx->CSSetConstantBuffers(0, 1, qa_rec_cb.GetAddressOf());
          ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
          ID3D11ShaderResourceView *rsrvs[2] = { left_srv, present_srv.Get() };
          ctx->CSSetShaderResources(0, 2, rsrvs);
          ctx->CSSetUnorderedAccessViews(0, 1, qa_rec_uav.GetAddressOf(), nullptr);
          ctx->Dispatch((qa_rec_w + 15) / 16, (qa_rec_h + 15) / 16, 1);
          ID3D11UnorderedAccessView *nu = nullptr;
          ID3D11ShaderResourceView *ns[2] = { nullptr, nullptr };
          ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
          ctx->CSSetShaderResources(0, 2, ns);
          ctx->CopyResource(qa_rec_stage.Get(), qa_rec_tex.Get());
          D3D11_MAPPED_SUBRESOURCE sm = {};
          if (SUCCEEDED(ctx->Map(qa_rec_stage.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
            for (uint32_t y = 0; y < qa_rec_h; y++) {
              fwrite((const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, 1, (size_t)qa_rec_w * 4u, qa_rec_fp);
            }
            ctx->Unmap(qa_rec_stage.Get(), 0);
            char row[256];
            snprintf(row, sizeof row, "{\"i\":%d,\"kind\":\"%s\",\"phase\":%.3f,\"wall_ms\":%.2f,\"dt_ms\":%.2f,\"faces\":%u}",
                     qa_rec_count, is_synth ? "synth" : "real", phase, wall_ms, dt_ms, last_beauty_faces);
            if (!qa_rec_meta.empty()) qa_rec_meta += ",";
            qa_rec_meta += row;
            qa_rec_count++;
          }
        }
      }
      if (qa_dump_dir.empty() || qa_dump_count >= qa_dump_max || !present_tex) return;
      uint64_t seen = total_synth_frames + total_real_frames;
      bool ready_to_dump = false;
      if (qa_dump_count > 0) {
        ready_to_dump = true;
      } else if (beauty_enabled) {
        ready_to_dump = (last_beauty_faces > 0 && seen >= 4 && (!fg_enabled || !is_synth)) || (wall_ms >= 1500.0);
      } else if (fg_enabled) {
        ready_to_dump = (seen >= 8 && has_prev && !is_synth);
      } else {
        ready_to_dump = (seen >= 4);
      }
      if (!ready_to_dump) return;
      if (!qa_stage_tex) {
        D3D11_TEXTURE2D_DESC sd = {};
        present_tex->GetDesc(&sd);
        sd.Usage = D3D11_USAGE_STAGING;
        sd.BindFlags = 0;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(dev->CreateTexture2D(&sd, nullptr, &qa_stage_tex))) return;
      }
      ctx->CopyResource(qa_stage_tex.Get(), present_tex.Get());
      D3D11_MAPPED_SUBRESOURCE sm = {};
      if (FAILED(ctx->Map(qa_stage_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) return;
      QaSavedFrame sf;
      sf.w = dst_w;
      sf.h = dst_h;
      sf.is_fp16 = (sc_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT);
      sf.inv_w = 1.0f / max(1.0f, (float)(sdr_white_nits / 80.0));
      size_t bpp = sf.is_fp16 ? 8u : 4u;
      sf.raw.resize((size_t)dst_w * dst_h * bpp);
      for (uint32_t y = 0; y < dst_h; y++) {
        memcpy(sf.raw.data() + (size_t)y * dst_w * bpp, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)dst_w * bpp);
      }
      ctx->Unmap(qa_stage_tex.Get(), 0);
      char fname[128];
      snprintf(fname, sizeof fname, "frame_%02d_%s.png", qa_dump_count, is_synth ? "synth" : "real");
      sf.fname = fname;
      char row[320];
      snprintf(row, sizeof row,
               "{\"file\":\"%s\",\"kind\":\"%s\",\"phase\":%.3f,\"wall_ms\":%.2f,\"dt_ms\":%.2f,\"src_w\":%u,\"src_h\":%u,\"dst_w\":%u,\"dst_h\":%u,\"beauty_faces\":%u}",
               fname, is_synth ? "synth" : "real", phase, wall_ms, dt_ms, crop_w, crop_h, dst_w, dst_h, last_beauty_faces);
      sf.meta = row;
      qa_saved.push_back(std::move(sf));
      qa_dump_count++;
    };

    uint64_t hud_luma_tick = 0;
    auto present_srv_to_swapchain = [&](ID3D11ShaderResourceView *src_s, bool is_synth, float phase) {
      if (wait_obj && fg_enabled) {
        MsgWaitForMultipleObjectsEx(1, &wait_obj, 6, QS_ALLINPUT, MWMO_ALERTABLE);
        pump_thread_messages();
      }
      ComPtr<ID3D11Texture2D> back;
      if (SUCCEEDED(sc1->GetBuffer(0, IID_PPV_ARGS(&back)))) {
        uint32_t hx = 0u, hy = 0u, hw = 0u, hh = 0u;
        bool hud_ok = false;
        if (hud_ov.ready) {
          ps_hud::HudState hst;
          hst.style = g_engine.hud_style.load();
          hst.corner = g_engine.hud_corner.load();
          hst.dark_ink = blit_pipe.dark_ink;
          hst.cap_fps = (int)llround(hud_cap_fps);
          hst.out_fps = (int)llround(hud_out_fps);
          hst.fg_on = fg_enabled;
          hst.frame_ms = hud_frame_ms;
          hst.dropped = (int)total_dropped_presents;
          hst.is_vrr = (!using_dcomp && allow_tearing);
          hst.badge = hud_badge;
          hst.toast = get_live_toast(ps_now_ms());
          hud_ok = hud_ov.update(ctx.Get(), hst, dst_w, dst_h, hx, hy, hw, hh);
        }
        D3D11_MAPPED_SUBRESOURCE hm = {};
        if (SUCCEEDED(ctx->Map(cb_hdr.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &hm))) {
          uint32_t hmode = !use_hdr ? 2u : (cur_is_linear_hdr ? 3u : 0u);
          HdrConstants hc = { dst_w, dst_h, hmode, hdr_white_scale, hx, hy, hw, hh, hud_ok ? 1u : 0u, 1.0f, 0u, 0u };
          memcpy(hm.pData, &hc, sizeof hc);
          ctx->Unmap(cb_hdr.Get(), 0);
        }
        if (hud_ok && blit_pipe.ready && ((hud_luma_tick++ % 6u) == 0u)) {
          blit_pipe.sample_hud_luma(ctx.Get(), cb_hdr.Get(), src_s);
        }
        bool need_qa_copy = (qa_rec_fp != nullptr || !qa_dump_dir.empty());
        if (need_qa_copy && !present_tex) {
          mk_rw_tex(dst_w, dst_h, sc_fmt, present_tex, present_srv, present_uav);
        }
        ID3D11ShaderResourceView *hud_s = hud_ok ? hud_ov.srv.Get() : nullptr;
        if (blit_pipe.ready && !need_qa_copy) {
          ComPtr<ID3D11RenderTargetView> back_rtv;
          if (SUCCEEDED(dev->CreateRenderTargetView(back.Get(), nullptr, &back_rtv))) {
            blit_pipe.draw_to_backbuffer(ctx.Get(), back_rtv.Get(), cb_hdr.Get(), src_s, hud_s, dst_w, dst_h);
          }
        } else if (present_tex && present_uav) {
          ctx->CSSetShader(cs_hdr.Get(), nullptr, 0);
          ctx->CSSetConstantBuffers(0, 1, cb_hdr.GetAddressOf());
          ID3D11ShaderResourceView *hsrvs[2] = { src_s, hud_s };
          ctx->CSSetShaderResources(0, 2, hsrvs);
          ctx->CSSetUnorderedAccessViews(0, 1, present_uav.GetAddressOf(), nullptr);
          ctx->Dispatch((dst_w + 15) / 16, (dst_h + 15) / 16, 1);
          ID3D11UnorderedAccessView *nu = nullptr;
          ID3D11ShaderResourceView *ns[2] = { nullptr, nullptr };
          ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
          ctx->CSSetShaderResources(0, 2, ns);
          ctx->CopyResource(back.Get(), present_tex.Get());
        }
        UINT sync_i = 1u;
        UINT pflags = 0u;
        if (using_dcomp) {
          // DComp has no tearing support; always lock to vblank so DWM does not drop/overwrite interval-0 submits.
          sync_i = (cfg.sync_mode == "half") ? 2u : 1u;
        } else if ((cfg.sync_mode == "vrr" || cfg.sync_mode == "off") && cfg.vrr_support && allow_tearing) {
          sync_i = 0u;
          pflags = DXGI_PRESENT_ALLOW_TEARING;
        } else {
          sync_i = (cfg.sync_mode == "half") ? 2u : 1u;
        }
        double p_t0 = ps_now_ms();
        HRESULT phr = sc1->Present(sync_i, pflags);
        if (FAILED(phr) && pflags != 0) {
          allow_tearing = FALSE;
          sync_i = 1u;
          phr = sc1->Present(1u, 0u);
        }
        double p_ms = max(0.0, ps_now_ms() - p_t0);
        if (phr == DXGI_ERROR_DEVICE_REMOVED || phr == DXGI_ERROR_DEVICE_RESET) {
          g_engine.running = false;
        } else if (SUCCEEDED(phr)) {
          if (!ov_shown && ov) {
            ShowWindow(ov, SW_SHOWNOACTIVATE);
            ov_shown = true;
            ps_tell_json("{\"do\":\"overlay_shown\"}");
          }
          ema_present_ms = (ema_present_ms > 0.0) ? (ema_present_ms * 0.8 + p_ms * 0.2) : p_ms;
          out_frames++;
          double now_p = ps_now_ms();
          double dt_p = (prev_present_wall_ms > 0.0) ? (now_p - prev_present_wall_ms) : 0.0;
          if (prev_present_wall_ms > 0.0 && total_real_frames >= 3 && dt_p > 0.05 && dt_p < 500.0) {
            if (dt_p < min_gap_ms) min_gap_ms = dt_p;
            sum_gap_ms += dt_p;
            gap_count++;
            gap_ring[gap_ring_pos] = dt_p;
            gap_ring_pos = (gap_ring_pos + 1) % 64;
            if (gap_ring_n < 64) gap_ring_n++;
          }
          prev_present_wall_ms = now_p;
          last_present_ms = now_p;
          if (is_synth) total_synth_frames++; else total_real_frames++;
          maybe_dump_qa_frame(is_synth, phase, now_p - loop_start_ms, dt_p);
        } else {
          total_dropped_presents++;
        }
      }
    };

    if (fg_enabled && !is_idle_passthrough && prev_tex && curr_tex) {
      if (final_tex != curr_tex.Get()) {
        ctx->CopyResource(curr_tex.Get(), final_tex);
      }
      if (has_prev && prev_is_linear_hdr != cur_is_linear_hdr) {
        has_prev = false;
      }
      if (has_prev) {
        auto pump_wgc_async = [&]() -> bool {
          if (!wgc_ok || has_stashed) return has_stashed;
          if (pend_wgc.active && pend_wgc.srv) {
            ProbeResult pr;
            if (probe_pipe.poll_dedup(ctx.Get(), pend_wgc.probe_slot, pr)) {
              bool is_dup = (probe_pipe.has_prev_thumb && pr.max_tile_diff < 0.016f && pr.changed_ratio < 0.002f && pr.mean_diff < 0.0018f);
              if (is_dup) {
                dup_frames_seen++;
                pend_wgc.holder.Reset(); pend_wgc.frame.Reset(); pend_wgc.srv.Reset();
                pend_wgc.active = false;
              } else {
                stashed_holder = pend_wgc.holder;
                stashed_frame = pend_wgc.frame;
                stashed_srv = pend_wgc.srv;
                stashed_w = pend_wgc.w;
                stashed_h = pend_wgc.h;
                stashed_ts_ms = pend_wgc.ts_ms;
                stashed_wall_ms = pend_wgc.wall_ms;
                pend_wgc.holder.Reset(); pend_wgc.frame.Reset(); pend_wgc.srv.Reset();
                pend_wgc.active = false;
                has_stashed = true;
                return true;
              }
            } else {
              return false;
            }
          }
          ComPtr<ABI::Windows::Graphics::Capture::IDirect3D11CaptureFrame> nh;
          ComPtr<ID3D11Texture2D> nf;
          uint32_t nw = 0, nhh = 0;
          double nts = -1.0;
          if (!wgc.try_acquire(nh, nf, nw, nhh, &nts) || !nf) return false;
          ComPtr<ID3D11ShaderResourceView> nsrv;
          if (FAILED(dev->CreateShaderResourceView(nf.Get(), nullptr, &nsrv)) || !nsrv) return false;
          if (probe_pipe.ready) {
            uint32_t ncx = 0, ncy = 0, ncw = nw, nch = nhh, nox = 0, noy = 0, now2 = dst_w, noh2 = dst_h;
            RECT ncr = {};
            compute_crop_and_output_rect(monitor_mode, target, nw, nhh, dst_w, dst_h, cfg, ncx, ncy, ncw, nch, nox, noy, now2, noh2, ncr);
            int pslot = probe_pipe.submit_dedup(ctx.Get(), nsrv.Get(), nw, nhh, ncx, ncy, ncw, nch, frame_hscale);
            pend_wgc.holder = nh;
            pend_wgc.frame = nf;
            pend_wgc.srv = nsrv;
            pend_wgc.w = nw;
            pend_wgc.h = nhh;
            pend_wgc.ts_ms = nts;
            pend_wgc.wall_ms = ps_now_ms();
            pend_wgc.probe_slot = pslot;
            pend_wgc.active = true;
            return false;
          }
          stashed_holder = nh;
          stashed_frame = nf;
          stashed_srv = nsrv;
          stashed_w = nw;
          stashed_h = nhh;
          stashed_ts_ms = nts;
          stashed_wall_ms = ps_now_ms();
          has_stashed = true;
          return true;
        };

        double src_span = max(3.0, min(100.0, ema_cap_dt));
        if (cad_ring_n >= 6) {
          double ctmp[12];
          for (int ci = 0; ci < cad_ring_n; ci++) ctmp[ci] = cad_ring[ci];
          std::sort(ctmp, ctmp + cad_ring_n);
          double med = ctmp[cad_ring_n / 2];
          static const double kCadences[4] = { 16.667, 33.333, 40.0, 41.667 };
          for (int ci = 0; ci < 4; ci++) {
            if (fabs(med - kCadences[ci]) < 2.2) {
              int in_band = 0;
              for (int cj = 0; cj < cad_ring_n; cj++) if (fabs(cad_ring[cj] - kCadences[ci]) < 3.8) in_band++;
              if (in_band * 3 >= cad_ring_n * 2) { src_span = kCadences[ci]; break; }
            }
          }
        }
        int eff_hz = (cfg.fg_mode == "adaptive" && cfg.fg_target_fps > 30) ? min(cfg.fg_target_fps, max(60, mon_hz)) : max(60, mon_hz);
        double disp_dt = 1000.0 / (double)max(60, min(360, eff_hz));
        bool high_fps_passthrough = (cfg.fg_mode == "adaptive" && src_span <= disp_dt * 1.12);

        if (high_fps_passthrough) {
          cont_disp_ms = ps_now_ms() + disp_dt;
          adapt_anchor_ms = ps_now_ms();
          present_srv_to_swapchain(curr_srv.Get(), false, 1.0f);
        } else {
          gpu_flow_timer.begin(ctx.Get());
          double tf0 = ps_now_ms();
          float of_hscale = cur_is_linear_hdr ? hdr_white_scale : 1.0f;
          bool flow_ready = false;
          if (!use_rife) {
            if (use_nvofa) {
              flow_ready = nvofa_pipe.execute_into_flow0(ctx.Get(), prev_srv.Get(), curr_srv.Get(), flow_pipe.flow_uav[0].Get(), flow_pipe.fw, flow_pipe.fh, cur_is_linear_hdr, false, of_hscale);
            }
            if (!flow_ready) {
              if (flow_pipe.init_shaders(dev.Get(), &g_engine.running, false)) {
                flow_pipe.ensure_size(dev.Get(), dst_w, dst_h, work_fmt, true, true, flow_pipe.fw, flow_pipe.fh);
                flow_pipe.run_compute_flow_only(ctx.Get(), prev_srv.Get(), curr_srv.Get(), cfg.fg_hud_protect, of_hscale, true);
              }
            }
          }
          double flow_work_ms = ps_now_ms() - tf0;

          bool vrr_tearing_now = (!using_dcomp && (cfg.sync_mode == "vrr" || cfg.sync_mode == "off") && cfg.vrr_support && allow_tearing);
          double vblank_ms = 1000.0 / (double)max(60, min(360, mon_hz));
          double dcomp_lead = using_dcomp ? (vblank_ms * 0.55) : 0.0;
          double pair_start_ms = (cfg.fg_mode == "adaptive" && adapt_anchor_ms > 0.0 && fabs(now_cap - adapt_anchor_ms) < src_span * 1.5)
            ? adapt_anchor_ms
            : ((last_present_ms > 0.0 && fabs(now_cap - last_present_ms) < src_span * 1.5) ? last_present_ms : now_cap);
          double pair_end_ms = pair_start_ms + src_span;

          std::vector<float> phases;
          std::vector<double> phase_times;
          double step_dt = disp_dt;
          bool emit_real_end = true;
          double real_slot_ms = pair_end_ms;
          if (cfg.fg_mode == "adaptive") {
            if (cont_disp_ms < pair_start_ms - disp_dt * 0.5 || cont_disp_ms > pair_end_ms + disp_dt) {
              cont_disp_ms = pair_start_ms + disp_dt;
            }
            while (cont_disp_ms < pair_end_ms - disp_dt * 0.35 && phases.size() < 9u) {
              float ph = (float)((cont_disp_ms - pair_start_ms) / max(1.0, src_span));
              phases.push_back(max(0.03f, min(0.97f, ph)));
              phase_times.push_back(cont_disp_ms);
              cont_disp_ms += disp_dt;
            }
            if (cont_disp_ms <= pair_end_ms + disp_dt * 0.35) {
              emit_real_end = true;
              real_slot_ms = cont_disp_ms;
              cont_disp_ms += disp_dt;
            } else {
              emit_real_end = phases.empty();
              if (emit_real_end) real_slot_ms = pair_end_ms;
            }
            adapt_anchor_ms = pair_end_ms;
          } else {
            int mult = max(2, min(4, cfg.fg_multiplier));
            step_dt = max(vrr_tearing_now ? (disp_dt * 0.96) : disp_dt, src_span / (double)mult);
            for (int k = 1; k < mult; k++) {
              phases.push_back((float)k / (float)mult);
              phase_times.push_back(pair_start_ms + step_dt * (double)k);
            }
            real_slot_ms = pair_start_ms + step_dt * (double)mult;
          }
          bool pace_now = vrr_tearing_now || (using_dcomp && step_dt > vblank_ms * 1.15);

          bool first_phase = true;
          for (size_t pi = 0; pi < phases.size() && g_engine.running.load(); pi++) {
            pump_wgc_async();
            double now_chk = ps_now_ms();
            if (has_stashed && (now_chk >= pair_end_ms - step_dt * 0.45 || now_chk > pair_start_ms + src_span * 1.05)) {
              break;
            }
            float ph = phases[pi];
            double ts0 = ps_now_ms();
            ID3D11ShaderResourceView *synth_out_s = nullptr;
            if (use_rife && rife_out_uav && rife_out_srv) {
              if (rife_pipe.synthesize(ctx.Get(), prev_srv.Get(), curr_srv.Get(), nullptr, rife_out_uav.Get(), dst_w, dst_h, ph, of_hscale, cfg.fg_hud_protect, first_phase)) {
                synth_out_s = rife_out_srv.Get();
              } else {
                synth_out_s = curr_srv.Get();
              }
            } else {
              flow_pipe.run_filter_and_synth(ctx.Get(), prev_srv.Get(), curr_srv.Get(), ph, cfg.fg_hud_protect, flow_pipe.synth_uav.Get(), first_phase && flow_ready, of_hscale, true);
              synth_out_s = flow_pipe.synth_srv.Get();
            }
            if (first_phase) {
              gpu_flow_timer.end(ctx.Get());
              first_phase = false;
            }
            ctx->Flush();
            flow_work_ms += ps_now_ms() - ts0;
            double slot_t = phase_times[pi] - dcomp_lead;
            if (pace_now && slot_t > ps_now_ms()) {
              while (g_engine.running.load() && slot_t > ps_now_ms()) {
                pump_wgc_async();
                double rem = slot_t - ps_now_ms();
                if (rem <= 0.0) break;
                if (rem > 1.4) hrt.sleep_us((int64_t)(min(rem - 0.9, 1.0) * 1000.0));
                else SwitchToThread();
                pump_thread_messages();
              }
            }
            if (!g_engine.running.load() || check_emergency_stop()) { g_engine.running = false; break; }
            present_srv_to_swapchain(synth_out_s, true, ph);
          }
          if (first_phase) gpu_flow_timer.end(ctx.Get());

          if (g_engine.running.load() && emit_real_end) {
            double slot_t = real_slot_ms - dcomp_lead;
            if (pace_now && slot_t > ps_now_ms()) {
              double min_real_t = last_present_ms + step_dt * 0.55;
              while (g_engine.running.load() && slot_t > ps_now_ms()) {
                double cur_t = ps_now_ms();
                if (cur_t >= min_real_t && pump_wgc_async()) break;
                double rem = slot_t - cur_t;
                if (rem <= 0.0) break;
                if (rem > 1.4) hrt.sleep_us((int64_t)(min(rem - 0.9, 1.0) * 1000.0));
                else SwitchToThread();
                pump_thread_messages();
              }
            }
            if (g_engine.running.load()) {
              present_srv_to_swapchain(curr_srv.Get(), false, 1.0f);
            }
          }
          t_flow = (gpu_flow_timer.last_ms > 0.0) ? gpu_flow_timer.last_ms : flow_work_ms;
        }
      } else {
        if (g_engine.running.load()) present_srv_to_swapchain(curr_srv.Get(), false, 1.0f);
      }
      std::swap(prev_tex, curr_tex);
      std::swap(prev_srv, curr_srv);
      std::swap(prev_uav, curr_uav);
      prev_is_linear_hdr = cur_is_linear_hdr;
      has_prev = true;
    } else {
      present_srv_to_swapchain(final_srv, false, 1.0f);
    }
    if (!fg_enabled && gpu_fence[fence_slot]) {
      ctx->End(gpu_fence[fence_slot].Get());
      fence_armed[fence_slot] = true;
      fence_slot ^= 1;
    }

    double now = ps_now_ms();
    if (total_real_frames == 1 || (out_frames >= 6 && now - last_report >= 200.0) || now - last_report >= 450.0) {
      double dt_s = max(0.05, (now - last_report) * 0.001);
      double cfps = (double)cap_frames / dt_s;
      double present_fps = (double)out_frames / dt_s;

      DXGI_FRAME_STATISTICS fs = {};
      if (sc1 && SUCCEEDED(sc1->GetFrameStatistics(&fs))) {
        if (has_prev_fs && fs.PresentCount > prev_fs.PresentCount &&
            fs.SyncRefreshCount > prev_fs.SyncRefreshCount &&
            fs.SyncQPCTime.QuadPart > prev_fs.SyncQPCTime.QuadPart && qpc_freq.QuadPart > 0) {
          uint64_t dp = (uint64_t)(fs.PresentCount - prev_fs.PresentCount);
          uint64_t dr = (uint64_t)(fs.SyncRefreshCount - prev_fs.SyncRefreshCount);
          double dt_qpc = (double)(fs.SyncQPCTime.QuadPart - prev_fs.SyncQPCTime.QuadPart) / (double)qpc_freq.QuadPart;
          if (dt_qpc > 0.05 && dt_qpc < 5.0) {
            if (dp > dr) total_dropped_presents += (dp - dr);
            uint64_t disp_n = (dp < dr) ? dp : dr;
            displayed_fps = (double)disp_n / dt_qpc;
          }
        }
        prev_fs = fs;
        has_prev_fs = true;
      }
      double reported_ofps = (displayed_fps > 1.0) ? displayed_fps : present_fps;
      hud_cap_fps = cfps;
      hud_out_fps = reported_ofps;
      hud_frame_ms = (reported_ofps > 0.1) ? (1000.0 / reported_ofps) : 0.0;
      {
        std::string b;
        if (vsr_ran_frame) b = truehdr_ran_frame ? "VSR+HDR" : "VSR";
        else if (live_primary_kind == "artcnn" && (last_algo_in_w <= 2560u || used_predown)) b = "ArtCNN";
        else if (live_primary_kind == "fsr1") b = "FSR";
        else if (live_primary_kind == "nis") b = "NIS";
        else b = (!using_dcomp && allow_tearing) ? "VRR" : "VSync";
        if (fg_enabled && use_rife) b += "+RIFE";
        hud_badge = b;
      }
      double vram_est = (fg_enabled ? 54.0 : 28.0) * (use_hdr ? 1.6 : 1.0);
      double avg_g = gap_count > 0 ? (sum_gap_ms / (double)gap_count) : 0.0;
      double min_g = gap_count > 0 ? min_gap_ms : 0.0;
      double p95_g = avg_g;
      if (gap_ring_n >= 4) {
        double tmp[64];
        for (int gi = 0; gi < gap_ring_n; gi++) tmp[gi] = gap_ring[gi];
        std::sort(tmp, tmp + gap_ring_n);
        int idx95 = min(gap_ring_n - 1, (int)((double)gap_ring_n * 0.95));
        p95_g = tmp[idx95];
      }
      std::string live_tag = active_cap_tag;
      if (vsr_ran_frame) live_tag += truehdr_ran_frame ? " · RTX VSR+TrueHDR" : " · RTX VSR";
      if (used_predown) {
        if (auto_video_mode) live_tag += (eff_restore_tier == 2) ? " · Auto 720p→4K" : " · Auto 1080p→4K";
        else live_tag += (eff_restore_tier == 2) ? " · Manual 720p→4K" : " · Manual 1080p→4K";
      } else if (last_algo_in_w == dst_w && last_algo_in_h == dst_h) {
        live_tag += " · 1:1 Sharpen";
      }
      if (dup_frames_seen >= 4) live_tag += " · Dedup";
      char jbuf[1152];
      snprintf(jbuf, sizeof jbuf,
               "{\"do\":\"telemetry\",\"active\":true,\"src_w\":%u,\"src_h\":%u,\"algo_in_w\":%u,\"algo_in_h\":%u,\"dst_w\":%u,\"dst_h\":%u,"
               "\"capture_fps\":%.1f,\"output_fps\":%.1f,\"present_fps\":%.1f,\"displayed_fps\":%.1f,"
               "\"frame_time_ms\":%.2f,\"capture_ms\":%.2f,\"upscale_ms\":%.2f,\"flow_ms\":%.2f,\"present_ms\":%.2f,"
               "\"vram_mb\":%.1f,\"mpo\":%s,\"hdr\":%s,\"dropped\":%llu,\"present_mode\":\"%s\","
               "\"flow_w\":%u,\"flow_h\":%u,\"synth_frames\":%llu,\"real_frames\":%llu,"
               "\"min_gap_ms\":%.2f,\"avg_gap_ms\":%.2f,\"p95_gap_ms\":%.2f,\"beauty_faces\":%u,\"dups\":%llu,\"eff_tier\":%d,\"backend\":\"%s · %s\"}",
               last_crop_w, last_crop_h, last_algo_in_w, last_algo_in_h, dst_w, dst_h,
               cfps, reported_ofps, present_fps, displayed_fps,
               reported_ofps > 0.1 ? 1000.0 / reported_ofps : 0.0, t_cap, t_scale, t_flow, ema_present_ms,
               vram_est, (!using_dcomp && allow_tearing) ? "true" : "false", use_hdr ? "true" : "false",
               (unsigned long long)total_dropped_presents, pres_mode_str,
               fg_enabled ? (use_rife ? rife_pipe.rw : (use_nvofa ? nvofa_pipe.grid_w : flow_pipe.fw)) : 0u,
               fg_enabled ? (use_rife ? rife_pipe.rh : (use_nvofa ? nvofa_pipe.grid_h : flow_pipe.fh)) : 0u,
               (unsigned long long)total_synth_frames, (unsigned long long)total_real_frames,
               min_g, avg_g, p95_g, last_beauty_faces,
               (unsigned long long)dup_frames_seen, eff_restore_tier,
               live_tag.c_str(), gpu_name.c_str());
      {
        std::lock_guard<std::mutex> lk(g_engine.telemetry_mu);
        g_engine.telemetry_json = jbuf;
      }
      ps_tell_json(jbuf);
      if (now - last_report >= 450.0) {
        cap_frames = 0; out_frames = 0;
        last_report = now;
      }
      if (!vram_low_warned && now - last_vram_check >= 2000.0) {
        last_vram_check = now;
        uint64_t cur_free = query_free_vram_mb(dev.Get());
        if (cur_free != UINT64_MAX && cur_free < 256ull) {
          vram_low_warned = true;
          char zh[320], en[320];
          snprintf(zh, sizeof zh, "运行中剩余显存偏低（仅余 %llu MB），如遇掉帧或卡顿建议关闭补帧或降低光流比例。", (unsigned long long)cur_free);
          snprintf(en, sizeof en, "Low free VRAM during scaling (%llu MB left); disable Frame Gen or lower flow scale if frame drops occur.", (unsigned long long)cur_free);
          emit_engine_notice("warn", zh, en);
        }
      }
    }
  }

  if (qa_rec_fp) {
    fclose(qa_rec_fp);
    qa_rec_fp = nullptr;
    FILE *rmf = fopen((qa_rec_path + ".json").c_str(), "wb");
    if (rmf) {
      char hdr[256];
      snprintf(hdr, sizeof hdr, "{\"w\":%u,\"h\":%u,\"count\":%d,\"frames\":[", qa_rec_w, qa_rec_h, qa_rec_count);
      fwrite(hdr, 1, strlen(hdr), rmf);
      fwrite(qa_rec_meta.data(), 1, qa_rec_meta.size(), rmf);
      fwrite("]}", 1, 2, rmf);
      fclose(rmf);
    }
  }
  if (!qa_dump_dir.empty()) {
    std::string meta_all;
    std::vector<uint8_t> rgba_buf;
    for (size_t i = 0; i < qa_saved.size(); i++) {
      const auto &sf = qa_saved[i];
      if (sf.is_fp16) {
        rgba_buf.resize((size_t)sf.w * sf.h * 4);
        const uint16_t *src = (const uint16_t *)sf.raw.data();
        size_t n = (size_t)sf.w * sf.h;
        for (size_t p = 0; p < n; p++) {
          for (int c = 0; c < 3; c++) {
            float v = max(0.0f, half_bits_to_float(src[p * 4 + c]) * sf.inv_w);
            float srgb = powf(min(1.0f, v), 1.0f / 2.2f);
            rgba_buf[p * 4 + c] = (uint8_t)(srgb * 255.0f + 0.5f);
          }
          rgba_buf[p * 4 + 3] = 255;
        }
        save_png_file(qa_dump_dir + "/" + sf.fname, rgba_buf.data(), sf.w, sf.h);
      } else {
        save_png_file(qa_dump_dir + "/" + sf.fname, sf.raw.data(), sf.w, sf.h);
      }
      if (i > 0) meta_all += ",";
      meta_all += sf.meta;
    }
    FILE *mf = fopen((qa_dump_dir + "/frames_meta.json").c_str(), "wb");
    if (mf) {
      std::string out = "[" + meta_all + "]";
      fwrite(out.data(), 1, out.size(), mf);
      fclose(mf);
    }
  }

  face_tracker.stop();
  wgc.stop();
  if (wait_obj) CloseHandle(wait_obj);
  dcomp_visual.Reset(); dcomp_target.Reset(); dcomp_dev.Reset();
  sc3.Reset(); sc2.Reset(); sc1.Reset();
  if (ov) DestroyWindow(ov);
  if (dcomp_dll) FreeLibrary(dcomp_dll);
  if (ctx) { ctx->ClearState(); ctx->Flush(); }
  ComPtr<IDXGIDevice3> dxgi3;
  if (dev && SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
  g_engine.running = false;
  {
    std::lock_guard<std::mutex> lk(g_engine.telemetry_mu);
    g_engine.telemetry_json = "{\"active\":false,\"vram_mb\":0.0,\"backend\":\"Idle (0 MB VRAM)\"}";
  }
  ps_tell_json("{\"do\":\"engine_stopped\"}");
}

}  // namespace

extern "C" int32_t ps_engine_start(int64_t target_hwnd, moonbit_bytes_t cfg_json) {
  if (g_engine.running.load()) return 1;
  std::string cfg = str_from_mb(cfg_json);
  g_engine.running = true;
  if (g_engine.worker.joinable()) g_engine.worker.join();
  g_engine.worker = std::thread(run_live_loop, target_hwnd, cfg);
  return 1;
}

extern "C" void ps_engine_stop(void) {
  g_engine.running = false;
  if (g_engine.worker.joinable()) g_engine.worker.join();
}

extern "C" void ps_engine_toggle_split(int32_t on, double pos) {
  g_engine.split_on = (on != 0);
  g_engine.split_pos = (float)pos;
}

extern "C" void ps_engine_set_hud_style(int32_t style) {
  int32_t clamped = max(0, min(2, style));
  g_engine.hud_style = clamped;
}

extern "C" void ps_engine_set_hud_corner(int32_t corner) {
  g_engine.hud_corner = (corner == 1) ? 1 : 0;
}

extern "C" void ps_engine_hot_action(int32_t action) {
  if (!g_engine.running.load()) return;
  bool en = g_engine.lang_en.load();
  if (action == 1) {
    bool next = !g_engine.split_on.load();
    g_engine.split_on = next;
    set_live_toast(en ? (next ? "Split: On" : "Split: Off") : (next ? "分屏：开" : "分屏：关"));
    char sjb[64];
    snprintf(sjb, sizeof sjb, "{\"do\":\"split_state\",\"on\":%s}", next ? "true" : "false");
    ps_tell_json(sjb);
  } else if (action == 2) {
    int cur = g_engine.hud_style.load();
    int next = (cur == ps_hud::HUD_MINIMAL) ? ps_hud::HUD_DETAIL
      : ((cur == ps_hud::HUD_DETAIL) ? ps_hud::HUD_OFF : ps_hud::HUD_MINIMAL);
    g_engine.hud_style = next;
    const char *names_zh[3] = { "帧率：关", "帧率：极简", "帧率：详情" };
    const char *names_en[3] = { "FPS: Off", "FPS: Minimal", "FPS: Detail" };
    const char *keys[3] = { "off", "minimal", "pro" };
    set_live_toast(en ? names_en[next] : names_zh[next]);
    char jb[96];
    snprintf(jb, sizeof jb, "{\"do\":\"hud_style\",\"style\":\"%s\"}", keys[next]);
    ps_tell_json(jb);
  } else if (action == 3) {
    g_engine.upscaler_cycle_req.fetch_add(1);
  }
}

extern "C" moonbit_bytes_t ps_engine_telemetry(void) {
  std::lock_guard<std::mutex> lk(g_engine.telemetry_mu);
  return make_mb_bytes(g_engine.telemetry_json.data(), g_engine.telemetry_json.size());
}

extern "C" moonbit_bytes_t ps_engine_vram_info(void) {
  uint64_t free_mb = 0, budget_mb = 0, usage_mb = 0, total_mb = 0;
  std::string gname = "GPU";
  bool ok = false;
  ComPtr<IDXGIFactory6> fac;
  if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) {
    ComPtr<IDXGIAdapter1> ad;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
      DXGI_ADAPTER_DESC1 desc = {};
      if (SUCCEEDED(ad->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
        char nb[256] = {};
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nb, sizeof nb, nullptr, nullptr);
        gname = nb;
        total_mb = (uint64_t)desc.DedicatedVideoMemory / (1024ull * 1024ull);
        ComPtr<IDXGIAdapter3> ad3;
        if (SUCCEEDED(ad.As(&ad3))) {
          DXGI_QUERY_VIDEO_MEMORY_INFO vmi = {};
          if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi))) {
            budget_mb = vmi.Budget / (1024ull * 1024ull);
            usage_mb = vmi.CurrentUsage / (1024ull * 1024ull);
            free_mb = (vmi.Budget > vmi.CurrentUsage) ? ((vmi.Budget - vmi.CurrentUsage) / (1024ull * 1024ull)) : 0ull;
            ok = true;
          }
        }
        break;
      }
      ad.Reset();
    }
  }
  const char *sim = getenv("PRISMSCALE_SIMULATE_FREE_VRAM_MB");
  if (sim && sim[0]) {
    long long v = atoll(sim);
    if (v >= 0) {
      free_mb = (uint64_t)v;
      if (budget_mb == 0) budget_mb = max((uint64_t)v, 4096ull);
      if (total_mb == 0) total_mb = budget_mb;
      usage_mb = (budget_mb > free_mb) ? (budget_mb - free_mb) : 0ull;
      ok = true;
    }
  }
  char buf[512];
  snprintf(buf, sizeof buf,
           "{\"ok\":%s,\"free_mb\":%llu,\"budget_mb\":%llu,\"usage_mb\":%llu,\"total_mb\":%llu,\"gpu\":\"%s\"}",
           ok ? "true" : "false",
           (unsigned long long)free_mb,
           (unsigned long long)budget_mb,
           (unsigned long long)usage_mb,
           (unsigned long long)total_mb,
           json_escape(gname).c_str());
  return make_mb_bytes(buf, strlen(buf));
}

extern "C" moonbit_bytes_t ps_engine_capabilities(void) {
  bool hdr = false;
  double nits = query_sdr_white_nits(hdr);
  std::string nvof_detail;
  bool nvof = probe_nvofa_dll(nvof_detail);
  char buf[768];
  snprintf(buf, sizeof buf,
           "{\"capture_zero_copy\":true,\"capture_label\":\"WGC Zero-Copy + DXGI Flip\","
           "\"hdr_scrgb\":%s,\"sdr_white_nits\":%.1f,"
           "\"hw_of_name\":\"%s\",\"hw_of_ready\":%s,"
           "\"custom_shader_ready\":true,\"multi_stage_pingpong\":true,"
           "\"summary\":\"WGC Zero-Copy · FP16 scRGB (%.0f nits) · %s + PrismFlow Compute OF\"}",
           hdr ? "true" : "false", nits,
           nvof ? "NVIDIA NVOFA (nvOFAPI64.dll)" : "PrismFlow Pyramidal Compute OF",
           nvof ? "true" : "false",
           nits, nvof ? "NVOFA Ready" : "Compute OF");
  return make_mb_bytes(buf, strlen(buf));
}

static bool warm_beauty_preview_cache();

extern "C" moonbit_bytes_t ps_engine_compile_custom_shader(moonbit_bytes_t path_or_src) {
  std::string inp = str_from_mb(path_or_src);
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  ComPtr<ID3D11ComputeShader> cs, cs_hdr, cs_custom;
  ComPtr<ID3D11Buffer> cb, cb_c, cb_h;
  ComPtr<ID3D11SamplerState> samp;
  std::string gname;
  if (!create_d3d11_compute(dev, ctx, cs, cs_hdr, cb, cb_c, cb_h, samp, gname)) {
    return make_mb_bytes("{\"ok\":false,\"error\":\"D3D11 init failed\"}", 38);
  }
  if (inp == "__warm_cache__") {
    double t0 = ps_now_ms();
    ArtCnnPipeline ac;
    bool ac_ok = ac.init(dev.Get());
    double t1 = ps_now_ms();
    FlowGpuPipeline fp_fast;
    bool fp_fast_ok = fp_fast.init_shaders(dev.Get(), nullptr, true);
    double t2 = ps_now_ms();
    FlowGpuPipeline fp;
    bool fp_ok = fp.init_shaders(dev.Get(), nullptr, false);
    double t3 = ps_now_ms();
    ps_beauty::BeautyGpuPipeline bp;
    bool bp_ok = bp.init(dev.Get());
    double t4 = ps_now_ms();
    bool lm_ok = warm_beauty_preview_cache();
    double t5 = ps_now_ms();
    ComPtr<IDXGIDevice3> dxgi3;
    if (SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
    char buf[640];
    snprintf(buf, sizeof buf, "{\"ok\":%s,\"entry\":\"warm_cache\",\"artcnn_ms\":%.1f,\"flow_nvofa_ms\":%.1f,\"flow_full_ms\":%.1f,\"beauty_ms\":%.1f,\"portrait_lm_ms\":%.1f,\"compile_ms\":%.1f,\"gpu\":\"%s\"}",
             (ac_ok && fp_fast_ok && fp_ok && bp_ok && lm_ok) ? "true" : "false", t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t4 - t0, json_escape(gname).c_str());
    return make_mb_bytes(buf, strlen(buf));
  }
  if (inp.rfind("__bench_beauty__:", 0) == 0) {
    std::string spec = inp.substr(17);
    size_t bar = spec.find('|');
    std::string img_path = (bar != std::string::npos) ? spec.substr(0, bar) : spec;
    std::string out_dir = (bar != std::string::npos) ? spec.substr(bar + 1) : ".";
    for (size_t i = 0; i < out_dir.size(); i++) if (out_dir[i] == '\\') out_dir[i] = '/';
    CreateDirectoryA(out_dir.c_str(), nullptr);

    std::vector<uint8_t> rgba;
    uint32_t iw = 0, ih = 0;
    if (!decode_image_file_rgba(img_path, rgba, iw, ih)) {
      return make_mb_bytes("{\"ok\":false,\"error\":\"decode portrait failed\"}", 44);
    }

    ps_beauty::FaceTrackerDml tracker;
    if (!tracker.init()) {
      char eb[512];
      snprintf(eb, sizeof eb, "{\"ok\":false,\"error\":\"tracker init: %s\"}", json_escape(tracker.last_err).c_str());
      return make_mb_bytes(eb, strlen(eb));
    }

    std::vector<ps_beauty::DetectedFace> faces;
    double disc_det_ms = 0.0, disc_lm_ms = 0.0;
    tracker.detect_and_landmarks(rgba.data(), iw, ih, faces, &disc_det_ms, &disc_lm_ms, true);
    double det_sum = 0.0, lm_sum = 0.0;
    const int inf_iters = 10;
    for (int i = 0; i < inf_iters; i++) {
      double d1 = 0.0, l1 = 0.0;
      tracker.detect_and_landmarks(rgba.data(), iw, ih, faces, &d1, &l1, false);
      det_sum += d1; lm_sum += l1;
    }
    double det_ms = det_sum / (double)inf_iters;
    double lm_ms = lm_sum / (double)inf_iters;

    std::vector<uint8_t> lm_vis = rgba;
    ps_beauty::draw_landmarks_overlay_rgba(lm_vis, iw, ih, faces);
    save_png_file(out_dir + "/win-beauty-landmarks.png", lm_vis.data(), iw, ih);

    ps_beauty::BeautyGpuPipeline bp;
    if (!bp.init(dev.Get())) {
      return make_mb_bytes("{\"ok\":false,\"error\":\"beauty shader init failed\"}", 47);
    }

    D3D11_TEXTURE2D_DESC stdsc = {};
    stdsc.Width = iw; stdsc.Height = ih; stdsc.MipLevels = 1; stdsc.ArraySize = 1;
    stdsc.Format = DXGI_FORMAT_R8G8B8A8_UNORM; stdsc.SampleDesc.Count = 1;
    stdsc.Usage = D3D11_USAGE_IMMUTABLE; stdsc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init = { rgba.data(), iw * 4, 0 };
    ComPtr<ID3D11Texture2D> src_tex, dst_tex, stg_tex;
    ComPtr<ID3D11ShaderResourceView> src_srv;
    ComPtr<ID3D11UnorderedAccessView> dst_uav;
    dev->CreateTexture2D(&stdsc, &init, &src_tex);
    dev->CreateShaderResourceView(src_tex.Get(), nullptr, &src_srv);

    D3D11_TEXTURE2D_DESC dtd = stdsc;
    dtd.Usage = D3D11_USAGE_DEFAULT; dtd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    dev->CreateTexture2D(&dtd, nullptr, &dst_tex);
    dev->CreateUnorderedAccessView(dst_tex.Get(), nullptr, &dst_uav);

    D3D11_TEXTURE2D_DESC stg = dtd;
    stg.Usage = D3D11_USAGE_STAGING; stg.BindFlags = 0; stg.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    dev->CreateTexture2D(&stg, nullptr, &stg_tex);

    auto read_out = [&](std::vector<uint8_t> &out) {
      ctx->CopyResource(stg_tex.Get(), dst_tex.Get());
      D3D11_MAPPED_SUBRESOURCE sm = {};
      if (SUCCEEDED(ctx->Map(stg_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
        out.resize((size_t)iw * ih * 4);
        for (uint32_t y = 0; y < ih; y++) {
          memcpy(out.data() + (size_t)y * iw * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)iw * 4);
        }
        ctx->Unmap(stg_tex.Get(), 0);
      }
    };

    ps_beauty::BeautySettings lv1 = ps_beauty::BeautySettings::from_preset("lv1");
    ps_beauty::BeautySettings lv2 = ps_beauty::BeautySettings::from_preset("lv2");
    ps_beauty::BeautySettings lv3 = ps_beauty::BeautySettings::from_preset("lv3");
    ps_beauty::BeautySettings lv4 = ps_beauty::BeautySettings::from_preset("lv4");

    std::vector<uint8_t> lv1_px, lv2_px, lv3_px, lv4_px, ab_px;
    bp.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM, lv1, faces, false, 0.5f, 1.0f);
    read_out(lv1_px);
    save_png_file(out_dir + "/win-beauty-lv1.png", lv1_px.data(), iw, ih);

    bp.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM, lv2, faces, false, 0.5f, 1.0f);
    read_out(lv2_px);
    save_png_file(out_dir + "/win-beauty-lv2.png", lv2_px.data(), iw, ih);
    save_png_file(out_dir + "/win-beauty-natural.png", lv2_px.data(), iw, ih);

    bp.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM, lv3, faces, false, 0.5f, 1.0f);
    read_out(lv3_px);
    save_png_file(out_dir + "/win-beauty-lv3.png", lv3_px.data(), iw, ih);

    bp.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM, lv4, faces, false, 0.5f, 1.0f);
    ctx->Flush();

    D3D11_QUERY_DESC qd = {};
    qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    ComPtr<ID3D11Query> qdj, q0, q1;
    dev->CreateQuery(&qd, &qdj);
    qd.Query = D3D11_QUERY_TIMESTAMP;
    dev->CreateQuery(&qd, &q0);
    dev->CreateQuery(&qd, &q1);
    const int gpu_iters = 20;
    ctx->Begin(qdj.Get());
    ctx->End(q0.Get());
    for (int i = 0; i < gpu_iters; i++) {
      bp.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM, lv4, faces, false, 0.5f, 1.0f);
    }
    ctx->End(q1.Get());
    ctx->End(qdj.Get());
    ctx->Flush();
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
    uint64_t ts0 = 0, ts1 = 0;
    while (ctx->GetData(qdj.Get(), &dj, sizeof dj, 0) == S_FALSE) Sleep(0);
    while (ctx->GetData(q0.Get(), &ts0, sizeof ts0, 0) == S_FALSE) Sleep(0);
    while (ctx->GetData(q1.Get(), &ts1, sizeof ts1, 0) == S_FALSE) Sleep(0);
    double gpu_ms = (!dj.Disjoint && dj.Frequency > 0 && ts1 > ts0)
      ? (((double)(ts1 - ts0) * 1000.0 / (double)dj.Frequency) / (double)gpu_iters)
      : 0.0;

    read_out(lv4_px);
    save_png_file(out_dir + "/win-beauty-lv4.png", lv4_px.data(), iw, ih);
    save_png_file(out_dir + "/win-beauty-studio.png", lv4_px.data(), iw, ih);

    bp.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM, lv4, faces, true, 0.5f, 1.0f);
    read_out(ab_px);
    save_png_file(out_dir + "/win-beauty-ab.png", ab_px.data(), iw, ih);

    uint32_t cmp_w = iw * 2 + 6;
    std::vector<uint8_t> cmp((size_t)cmp_w * ih * 4, 240);
    for (uint32_t y = 0; y < ih; y++) {
      memcpy(cmp.data() + (size_t)y * cmp_w * 4, rgba.data() + (size_t)y * iw * 4, (size_t)iw * 4);
      memcpy(cmp.data() + ((size_t)y * cmp_w + iw + 6) * 4, lv4_px.data() + (size_t)y * iw * 4, (size_t)iw * 4);
    }
    save_png_file(out_dir + "/win-beauty-compare.png", cmp.data(), cmp_w, ih);

    const uint32_t tw = 400u, th = 300u, gap = 4u;
    uint32_t sw_strip = tw * 5u + gap * 4u;
    std::vector<uint8_t> strip((size_t)sw_strip * th * 4, 255);
    const std::vector<uint8_t> *panels[5] = { &rgba, &lv1_px, &lv2_px, &lv3_px, &lv4_px };
    for (uint32_t pi = 0; pi < 5u; pi++) {
      const auto &srcp = *panels[pi];
      if (srcp.size() < (size_t)iw * ih * 4) continue;
      for (uint32_t y = 0; y < th; y++) {
        uint32_t sy = (uint32_t)((uint64_t)y * ih / th);
        for (uint32_t x = 0; x < tw; x++) {
          uint32_t sx = (uint32_t)((uint64_t)x * iw / tw);
          uint32_t dx = pi * (tw + gap) + x;
          memcpy(&strip[((size_t)y * sw_strip + dx) * 4], &srcp[((size_t)sy * iw + sx) * 4], 4);
        }
      }
    }
    save_png_file(out_dir + "/win-beauty-levels.png", strip.data(), sw_strip, th);

    double skin_diff = 0.0;
    if (!lv4_px.empty()) {
      for (size_t i = 0; i < (size_t)iw * ih; i++) {
        skin_diff += fabs((double)lv4_px[i * 4] - (double)rgba[i * 4]);
      }
      skin_diff /= (double)((size_t)iw * ih);
    }

    ComPtr<IDXGIDevice3> dxgi3;
    if (SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
    char buf[1024];
    snprintf(buf, sizeof buf,
             "{\"ok\":true,\"width\":%u,\"height\":%u,\"faces\":%zu,\"landmarks\":%d,\"using_dml\":%s,\"batched_lm\":%s,\"provider\":\"%s\","
             "\"discovery_ms\":%.2f,\"blazeface_ms\":%.2f,\"landmarker_ms\":%.2f,\"gpu_beauty_ms\":%.3f,\"mean_delta\":%.2f,\"gpu\":\"%s\"}",
             iw, ih, faces.size(), faces.empty() ? 0 : faces[0].lm_count,
             tracker.using_dml ? "true" : "false", tracker.batch_lm_supported ? "true" : "false",
             json_escape(tracker.provider_name).c_str(),
             disc_det_ms + disc_lm_ms, det_ms, lm_ms, gpu_ms, skin_diff, json_escape(gname).c_str());
    return make_mb_bytes(buf, strlen(buf));
  }
  if (inp.rfind("__bench_tracker__:", 0) == 0) {
    std::string img_path = inp.substr(18);
    std::vector<uint8_t> rgba;
    uint32_t iw = 0, ih = 0;
    if (!decode_image_file_rgba(img_path, rgba, iw, ih)) {
      return make_mb_bytes("{\"ok\":false,\"error\":\"decode failed\"}", 35);
    }
    // Downscale to 512x288 to mirror live tracking input exactly.
    const uint32_t tw = 512u, th = 288u;
    std::vector<uint8_t> tr_rgba((size_t)tw * th * 4u);
    for (uint32_t y = 0; y < th; y++) {
      uint32_t sy = (uint32_t)((uint64_t)y * ih / th);
      for (uint32_t x = 0; x < tw; x++) {
        uint32_t sx = (uint32_t)((uint64_t)x * iw / tw);
        memcpy(&tr_rgba[((size_t)y * tw + x) * 4u], &rgba[((size_t)sy * iw + sx) * 4u], 4u);
      }
    }
    auto run_mode = [&](bool allow_dml, bool lite_192) -> std::string {
      ps_beauty::FaceTrackerDml tr;
      if (!tr.init(allow_dml, lite_192)) return "{\"ok\":false}";
      std::vector<ps_beauty::DetectedFace> faces;
      double d0 = 0.0, l0 = 0.0;
      tr.detect_and_landmarks(tr_rgba.data(), tw, th, faces, &d0, &l0, true);
      double ds = 0.0, ls = 0.0;
      const int iters = 15;
      for (int i = 0; i < iters; i++) {
        double d1 = 0.0, l1 = 0.0;
        tr.detect_and_landmarks(tr_rgba.data(), tw, th, faces, &d1, &l1, false);
        ds += d1; ls += l1;
      }
      double avg_d = ds / (double)iters;
      double avg_l = ls / (double)iters;
      char b[384];
      snprintf(b, sizeof b,
               "{\"provider\":\"%s\",\"size\":%d,\"faces\":%zu,\"batched\":%s,\"disc_ms\":%.2f,\"track_det_ms\":%.2f,\"track_lm_ms\":%.2f,\"track_total_ms\":%.2f}",
               json_escape(tr.provider_name).c_str(), tr.landmarker_size, faces.size(),
               tr.batch_lm_supported ? "true" : "false", d0 + l0, avg_d, avg_l, avg_d + avg_l);
      return std::string(b);
    };
    std::string m_cpu256 = run_mode(false, false);
    std::string m_dml256 = run_mode(true, false);
    std::string m_cpu192 = run_mode(false, true);
    std::string m_dml192 = run_mode(true, true);
    std::string res = "{\"ok\":true,\"cpu_256\":" + m_cpu256 + ",\"dml_256\":" + m_dml256 +
                      ",\"cpu_192\":" + m_cpu192 + ",\"dml_192\":" + m_dml192 + "}";
    return make_mb_bytes(res.c_str(), res.size());
  }
  if (inp == "__v10_self_test__") {
    FrameProbePipeline pp;
    PresentBlitPipeline bp;
    bool probe_ok = pp.init(dev.Get());
    bool blit_ok = bp.init(dev.Get());
    const uint32_t tw = 256u, th = 256u;
    std::vector<uint8_t> imgA((size_t)tw * th * 4, 0), imgB((size_t)tw * th * 4, 0);
    for (size_t i = 0; i < (size_t)tw * th; i++) {
      imgA[i * 4 + 0] = 128; imgA[i * 4 + 1] = 64; imgA[i * 4 + 2] = 32; imgA[i * 4 + 3] = 255;
      imgB[i * 4 + 0] = 128; imgB[i * 4 + 1] = 64; imgB[i * 4 + 2] = 32; imgB[i * 4 + 3] = 255;
    }
    for (uint32_t y = 224; y < 256; y++) {
      for (uint32_t x = 224; x < 256; x++) {
        size_t p = ((size_t)y * tw + x) * 4;
        imgB[p + 0] = 250; imgB[p + 1] = 240; imgB[p + 2] = 230; imgB[p + 3] = 255;
      }
    }
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = tw; td.Height = th; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA sdA = { imgA.data(), tw * 4, 0 };
    D3D11_SUBRESOURCE_DATA sdB = { imgB.data(), tw * 4, 0 };
    ComPtr<ID3D11Texture2D> tA, tB, tOut, tRt, tRtStg;
    ComPtr<ID3D11ShaderResourceView> sA, sB;
    ComPtr<ID3D11UnorderedAccessView> uOut;
    ComPtr<ID3D11RenderTargetView> rtv;
    bool tex_ok = SUCCEEDED(dev->CreateTexture2D(&td, &sdA, &tA)) &&
                  SUCCEEDED(dev->CreateTexture2D(&td, &sdB, &tB)) &&
                  SUCCEEDED(dev->CreateShaderResourceView(tA.Get(), nullptr, &sA)) &&
                  SUCCEEDED(dev->CreateShaderResourceView(tB.Get(), nullptr, &sB));
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    tex_ok = tex_ok && SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &tOut)) &&
             SUCCEEDED(dev->CreateUnorderedAccessView(tOut.Get(), nullptr, &uOut));
    D3D11_TEXTURE2D_DESC rtd = td;
    rtd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    rtd.BindFlags = D3D11_BIND_RENDER_TARGET;
    tex_ok = tex_ok && SUCCEEDED(dev->CreateTexture2D(&rtd, nullptr, &tRt)) &&
             SUCCEEDED(dev->CreateRenderTargetView(tRt.Get(), nullptr, &rtv));
    rtd.Usage = D3D11_USAGE_STAGING; rtd.BindFlags = 0; rtd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    tex_ok = tex_ok && SUCCEEDED(dev->CreateTexture2D(&rtd, nullptr, &tRtStg));

    float same_max = -1.0f, diff_max = -1.0f, blit_r = -1.0f;
    bool predown_ok = false, merge_ok = false;
    if (probe_ok && blit_ok && tex_ok) {
      auto poll_sync = [&](int slot, ProbeResult &pr) {
        ctx->Flush();
        double t0 = ps_now_ms();
        while (ps_now_ms() - t0 < 200.0) {
          if (pp.poll_dedup(ctx.Get(), slot, pr)) return true;
          SwitchToThread();
        }
        return false;
      };
      pp.submit_dedup(ctx.Get(), sA.Get(), tw, th, 0, 0, tw, th, 1.0f);
      pp.accept_thumb(ctx.Get());
      ProbeResult pr_same, pr_diff;
      int sl1 = pp.submit_dedup(ctx.Get(), sA.Get(), tw, th, 0, 0, tw, th, 1.0f);
      if (poll_sync(sl1, pr_same)) same_max = pr_same.max_tile_diff;
      int sl2 = pp.submit_dedup(ctx.Get(), sB.Get(), tw, th, 0, 0, tw, th, 1.0f);
      if (poll_sync(sl2, pr_diff)) diff_max = pr_diff.max_tile_diff;

      ID3D11ShaderResourceView *ds = pp.run_predown(dev.Get(), ctx.Get(), samp.Get(), sA.Get(), tw, th, 16, 16, 224, 224, 128, 128, DXGI_FORMAT_R8G8B8A8_UNORM);
      predown_ok = (ds != nullptr);
      pp.run_native_merge(ctx.Get(), samp.Get(), sA.Get(), sB.Get(), uOut.Get(), tw, th, 16, 16, 224, 224, tw, th, 1.0f, false, 0.5f);
      merge_ok = true;

      D3D11_MAPPED_SUBRESOURCE hm = {};
      if (SUCCEEDED(ctx->Map(cb_h.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &hm))) {
        HdrConstants hc = { tw, th, 0u, 3.0f, 0u, 0u, 0u, 0u, 0u, 1.0f, 0u, 0u };
        memcpy(hm.pData, &hc, sizeof hc);
        ctx->Unmap(cb_h.Get(), 0);
      }
      bp.draw_to_backbuffer(ctx.Get(), rtv.Get(), cb_h.Get(), sA.Get(), nullptr, tw, th);
      ctx->CopyResource(tRtStg.Get(), tRt.Get());
      D3D11_MAPPED_SUBRESOURCE sm = {};
      if (SUCCEEDED(ctx->Map(tRtStg.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
        const uint16_t *hp = (const uint16_t *)sm.pData;
        blit_r = half_bits_to_float(hp[0]);
        ctx->Unmap(tRtStg.Get(), 0);
      }
    }
    bool mon_hdr = false;
    HMONITOR m0 = select_monitor_by_index(0);
    double white_nits = query_sdr_white_nits(mon_hdr, m0);
    bool all_ok = probe_ok && blit_ok && tex_ok && predown_ok && merge_ok &&
                  same_max >= 0.0f && same_max < 0.005f &&
                  diff_max > 0.30f && blit_r > 0.60f && blit_r < 0.70f;
    char buf[1024];
    snprintf(buf, sizeof buf,
             "{\"ok\":%s,\"probe\":%s,\"blit\":%s,\"predown\":%s,\"merge\":%s,"
             "\"dedup_same_max\":%.4f,\"dedup_diff_max\":%.4f,\"hdr_blit_r\":%.4f,"
             "\"mon0_hdr\":%s,\"mon0_white_nits\":%.1f,\"gpu\":\"%s\"}",
             all_ok ? "true" : "false",
             probe_ok ? "true" : "false", blit_ok ? "true" : "false",
             predown_ok ? "true" : "false", merge_ok ? "true" : "false",
             same_max, diff_max, blit_r,
             mon_hdr ? "true" : "false", white_nits, json_escape(gname).c_str());
    return make_mb_bytes(buf, strlen(buf));
  }
  if (inp.rfind("__v11_hud_preview__:", 0) == 0) {
    std::string out_p = inp.substr(20);
    ps_hud::HudOverlayRenderer hov;
    bool ok = hov.init(dev.Get()) && hov.render_preview_sheet(ps_hud::HudOverlayRenderer::to_wide(out_p));
    char buf[512];
    snprintf(buf, sizeof buf, "{\"ok\":%s,\"path\":\"%s\",\"gpu\":\"%s\"}", ok ? "true" : "false", json_escape(out_p).c_str(), json_escape(gname).c_str());
    return make_mb_bytes(buf, strlen(buf));
  }
  if (inp == "__v11_self_test__") {
    // 1. DirectWrite GPU HUD + PSPresent compositing (SDR + FP16 HDR)
    ps_hud::HudOverlayRenderer hov;
    PresentBlitPipeline bp;
    bool hud_init = hov.init(dev.Get()) && bp.init(dev.Get());
    uint32_t hx = 0, hy = 0, hw = 0, hh = 0;
    ps_hud::HudState hst;
    hst.style = ps_hud::HUD_DETAIL; hst.cap_fps = 60; hst.out_fps = 120; hst.fg_on = true;
    hst.frame_ms = 4.1; hst.is_vrr = true; hst.badge = "VSR";
    bool hud_upd = hud_init && hov.update(ctx.Get(), hst, 1920u, 1080u, hx, hy, hw, hh);
    hst.dark_ink = true;
    uint32_t hx2 = 0, hy2 = 0, hw2 = 0, hh2 = 0;
    hud_upd = hud_upd && hov.update(ctx.Get(), hst, 1920u, 1080u, hx2, hy2, hw2, hh2) && bp.cs_luma != nullptr;
    ps_beauty::BeautyGpuPipeline bp_chk;
    hud_upd = hud_upd && bp_chk.init(dev.Get());

    // 2. RTX VSR + TrueHDR D3D11 verification
    ps_vsr::RtxVsrPipeline vsr;
    bool vsr_init = vsr.init(dev.Get(), ctx.Get());
    bool vsr_ok = false, thdr_ok = false;
    double vsr_ms = 0.0;
    if (vsr_init) {
      std::vector<uint8_t> s960;
      fill_synthetic_scene(s960, 960u, 540u);
      D3D11_TEXTURE2D_DESC stdsc = {};
      stdsc.Width = 960u; stdsc.Height = 540u; stdsc.MipLevels = 1; stdsc.ArraySize = 1;
      stdsc.Format = DXGI_FORMAT_B8G8R8A8_UNORM; stdsc.SampleDesc.Count = 1;
      stdsc.Usage = D3D11_USAGE_DEFAULT; stdsc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      D3D11_SUBRESOURCE_DATA init = { s960.data(), 960u * 4u, 0 };
      ComPtr<ID3D11Texture2D> stex;
      if (SUCCEEDED(dev->CreateTexture2D(&stdsc, &init, &stex))) {
        if (vsr.process(stex.Get(), 0, 0, 960, 540, 0, 0, 1920, 1080, 1920, 1080, DXGI_FORMAT_B8G8R8A8_UNORM, true, false)) {
          vsr_ok = vsr.vsr_active;
          for (int w = 0; w < 3; w++) vsr.process(stex.Get(), 0, 0, 960, 540, 0, 0, 1920, 1080, 1920, 1080, DXGI_FORMAT_B8G8R8A8_UNORM, true, false);
          ctx->Flush();
          ComPtr<ID3D11Query> ev;
          D3D11_QUERY_DESC qd = {}; qd.Query = D3D11_QUERY_EVENT;
          dev->CreateQuery(&qd, &ev);
          ctx->End(ev.Get());
          BOOL done = FALSE;
          while (ctx->GetData(ev.Get(), &done, sizeof done, 0) == S_FALSE) Sleep(0);
          double t0 = ps_now_ms();
          for (int k = 0; k < 10; k++) {
            vsr.process(stex.Get(), 0, 0, 960, 540, 0, 0, 1920, 1080, 1920, 1080, DXGI_FORMAT_B8G8R8A8_UNORM, true, false);
          }
          ctx->Flush();
          ctx->End(ev.Get());
          done = FALSE;
          while (ctx->GetData(ev.Get(), &done, sizeof done, 0) == S_FALSE) Sleep(0);
          vsr_ms = (ps_now_ms() - t0) / 10.0;
        }
        if (vsr.process(stex.Get(), 0, 0, 960, 540, 0, 0, 1920, 1080, 1920, 1080, DXGI_FORMAT_R16G16B16A16_FLOAT, true, true)) {
          thdr_ok = vsr.truehdr_active;
        }
      }
    }

    // 3. CSVideoPeriodicity GPU verification (Native 4K vs 2x Bilinear 1080p->4K vs 3x Bilinear 720p->4K)
    FrameProbePipeline pp;
    bool pp_ok = pp.init(dev.Get());
    bool vsr_color_ok = !vsr_ok;
    bool vsr_fp16_in_ok = !vsr_ok;
    int vsr_skin_err = -1, vsr_fp16_err = -1;
    if (vsr_ok && pp_ok) {
      auto f16_to_f32 = [](uint16_t h) -> float {
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x03FFu;
        uint32_t bits = 0u;
        if (e == 0u) {
          if (m != 0u) {
            e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; e--; }
            m &= 0x03FFu;
            bits = s | (e << 23) | (m << 13);
          } else {
            bits = s;
          }
        } else if (e == 31u) {
          bits = s | 0x7F800000u | (m << 13);
        } else {
          bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
        float out = 0.0f;
        memcpy(&out, &bits, 4);
        return out;
      };
      auto f32_to_f16 = [](float v) -> uint16_t {
        uint32_t x = 0u;
        memcpy(&x, &v, 4);
        uint16_t s = (uint16_t)((x >> 16) & 0x8000u);
        int e = (int)((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t m = (x >> 13) & 0x03FFu;
        if (e <= 0) return s;
        if (e >= 31) return (uint16_t)(s | 0x7C00u);
        return (uint16_t)(s | ((uint16_t)e << 10) | (uint16_t)m);
      };
      auto read_fp16_rgb = [&](ID3D11Texture2D *tex, uint32_t px, uint32_t py, float out[3]) -> bool {
        D3D11_TEXTURE2D_DESC td = {};
        tex->GetDesc(&td);
        td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> st;
        if (FAILED(dev->CreateTexture2D(&td, nullptr, &st))) return false;
        ctx->CopyResource(st.Get(), tex);
        D3D11_MAPPED_SUBRESOURCE m = {};
        if (FAILED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) return false;
        const uint16_t *p = (const uint16_t *)((const uint8_t *)m.pData + (size_t)py * m.RowPitch + (size_t)px * 8u);
        out[0] = f16_to_f32(p[0]);
        out[1] = f16_to_f32(p[1]);
        out[2] = f16_to_f32(p[2]);
        ctx->Unmap(st.Get(), 0);
        return true;
      };

      const uint32_t cw = 320u, ch = 180u, ow = 640u, oh = 360u;
      const int exp_rgb[3] = { 160, 100, 80 };
      std::vector<uint8_t> patch((size_t)cw * ch * 4u, 255);
      for (uint32_t y = 0; y < ch; y++) {
        for (uint32_t x = 0; x < cw; x++) {
          size_t idx = ((size_t)y * cw + x) * 4u;
          bool right = (x >= cw / 2u);
          patch[idx + 0] = right ? 255 : (uint8_t)exp_rgb[0];
          patch[idx + 1] = right ? 255 : (uint8_t)exp_rgb[1];
          patch[idx + 2] = right ? 255 : (uint8_t)exp_rgb[2];
          patch[idx + 3] = 255;
        }
      }
      D3D11_TEXTURE2D_DESC ptd = {};
      ptd.Width = cw; ptd.Height = ch; ptd.MipLevels = 1; ptd.ArraySize = 1;
      ptd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; ptd.SampleDesc.Count = 1;
      ptd.Usage = D3D11_USAGE_DEFAULT; ptd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      D3D11_SUBRESOURCE_DATA pinit = { patch.data(), cw * 4u, 0 };
      ComPtr<ID3D11Texture2D> ptex;
      if (SUCCEEDED(dev->CreateTexture2D(&ptd, &pinit, &ptex)) &&
          vsr.process(ptex.Get(), 0, 0, cw, ch, 0, 0, ow, oh, ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, true, false) &&
          vsr.output_tex()) {
        float skin_f[3] = {}, white_f[3] = {};
        if (read_fp16_rgb(vsr.output_tex(), ow / 4u, oh / 2u, skin_f) &&
            read_fp16_rgb(vsr.output_tex(), (ow * 3u) / 4u, oh / 2u, white_f) &&
            white_f[0] > 0.5f) {
          float wscale = white_f[0];
          int merr = 0;
          for (int c = 0; c < 3; c++) {
            float v = powf(max(0.0f, min(1.0f, skin_f[c] / wscale)), 1.0f / 2.2f) * 255.0f;
            int d = abs((int)llround(v) - exp_rgb[c]);
            if (d > merr) merr = d;
          }
          vsr_skin_err = merr;
          vsr_color_ok = (merr <= 4);

          std::vector<uint16_t> fp16_in((size_t)ow * oh * 4u, 0);
          uint16_t sk_h[3] = {
            f32_to_f16(powf(exp_rgb[0] / 255.0f, 2.2f) * wscale),
            f32_to_f16(powf(exp_rgb[1] / 255.0f, 2.2f) * wscale),
            f32_to_f16(powf(exp_rgb[2] / 255.0f, 2.2f) * wscale)
          };
          uint16_t wh_h = f32_to_f16(wscale);
          uint16_t one_h = f32_to_f16(1.0f);
          for (uint32_t y = 0; y < oh; y++) {
            for (uint32_t x = 0; x < ow; x++) {
              size_t idx = ((size_t)y * ow + x) * 4u;
              bool right = (x >= ow / 2u);
              fp16_in[idx + 0] = right ? wh_h : sk_h[0];
              fp16_in[idx + 1] = right ? wh_h : sk_h[1];
              fp16_in[idx + 2] = right ? wh_h : sk_h[2];
              fp16_in[idx + 3] = one_h;
            }
          }
          D3D11_TEXTURE2D_DESC ftd = ptd;
          ftd.Width = ow; ftd.Height = oh; ftd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
          D3D11_SUBRESOURCE_DATA finit = { fp16_in.data(), ow * 8u, 0 };
          ComPtr<ID3D11Texture2D> ftex;
          ComPtr<ID3D11ShaderResourceView> fsrv;
          if (SUCCEEDED(dev->CreateTexture2D(&ftd, &finit, &ftex)) &&
              SUCCEEDED(dev->CreateShaderResourceView(ftex.Get(), nullptr, &fsrv))) {
            ID3D11ShaderResourceView *ds = pp.run_predown(
              dev.Get(), ctx.Get(), samp.Get(), fsrv.Get(), ow, oh, 0, 0, ow, oh, cw, ch,
              DXGI_FORMAT_R8G8B8A8_UNORM, wscale, true
            );
            if (ds && pp.down_tex &&
                vsr.process(pp.down_tex.Get(), 0, 0, cw, ch, 0, 0, ow, oh, ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, true, false) &&
                vsr.output_tex()) {
              float sk2[3] = {};
              if (read_fp16_rgb(vsr.output_tex(), ow / 4u, oh / 2u, sk2)) {
                int merr2 = 0;
                for (int c = 0; c < 3; c++) {
                  float v = powf(max(0.0f, min(1.0f, sk2[c] / wscale)), 1.0f / 2.2f) * 255.0f;
                  int d = abs((int)llround(v) - exp_rgb[c]);
                  if (d > merr2) merr2 = d;
                }
                vsr_fp16_err = merr2;
                vsr_fp16_in_ok = (merr2 <= 6);
              }
            }
          }
        }
      }
    }
    int t_nat = -1, t_1080 = -1, t_720 = -1;
    float nat_p2 = 0.0f, p1080_p2 = 0.0f, p720_p3 = 0.0f;
    if (pp_ok) {
      const uint32_t W = 1920u, H = 1080u;
      std::vector<uint8_t> nat, s2, s3;
      fill_synthetic_scene(nat, W, H);
      auto make_bilin = [&](uint32_t lw, uint32_t lh, std::vector<uint8_t> &dst) {
        std::vector<uint8_t> low;
        fill_synthetic_scene(low, lw, lh);
        dst.resize((size_t)W * H * 4);
        for (uint32_t y = 0; y < H; y++) {
          float fy = ((float)y + 0.5f) * (float)lh / (float)H - 0.5f;
          int y0 = max(0, min((int)lh - 1, (int)floorf(fy)));
          int y1 = min((int)lh - 1, y0 + 1);
          float ty = max(0.0f, min(1.0f, fy - (float)y0));
          for (uint32_t x = 0; x < W; x++) {
            float fx = ((float)x + 0.5f) * (float)lw / (float)W - 0.5f;
            int x0 = max(0, min((int)lw - 1, (int)floorf(fx)));
            int x1 = min((int)lw - 1, x0 + 1);
            float tx = max(0.0f, min(1.0f, fx - (float)x0));
            for (int c = 0; c < 4; c++) {
              float a = low[((size_t)y0 * lw + x0) * 4 + c] * (1.0f - tx) + low[((size_t)y0 * lw + x1) * 4 + c] * tx;
              float b = low[((size_t)y1 * lw + x0) * 4 + c] * (1.0f - tx) + low[((size_t)y1 * lw + x1) * 4 + c] * tx;
              dst[((size_t)y * W + x) * 4 + c] = (uint8_t)(a * (1.0f - ty) + b * ty + 0.5f);
            }
          }
        }
      };
      make_bilin(W / 2u, H / 2u, s2);
      make_bilin(W / 3u, H / 3u, s3);
      auto run_vp = [&](const std::vector<uint8_t> &px, float &g1p2, float &d2p3) -> int {
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = W; td.Height = H; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA init = { px.data(), W * 4, 0 };
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (FAILED(dev->CreateTexture2D(&td, &init, &t)) || FAILED(dev->CreateShaderResourceView(t.Get(), nullptr, &s))) return -1;
        return pp.probe_video_periodicity_tier(ctx.Get(), s.Get(), W, H, 0, 0, W, H, 1.0f, &g1p2, &d2p3);
      };
      float dummy = 0.0f;
      t_nat = run_vp(nat, nat_p2, dummy);
      t_1080 = run_vp(s2, p1080_p2, dummy);
      t_720 = run_vp(s3, dummy, p720_p3);
    }

    // 4. RIFE DirectML neural FG check (when rife_v4.25_lite.onnx is installed)
    ps_rife::RifeDmlPipeline rp;
    bool rife_model_present = !ps_rife::RifeDmlPipeline::find_model_path().empty();
    bool rife_ok = false;
    double rife_ms = 0.0;
    if (rife_model_present && rp.init(dev.Get(), 50, 0)) {
      std::vector<uint8_t> f0, f1;
      fill_motion_scene(f0, 1280u, 720u, 0.0f);
      fill_motion_scene(f1, 1280u, 720u, 1.0f);
      D3D11_TEXTURE2D_DESC td = {};
      td.Width = 1280u; td.Height = 720u; td.MipLevels = 1; td.ArraySize = 1;
      td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
      td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      D3D11_SUBRESOURCE_DATA d0 = { f0.data(), 1280u * 4u, 0 };
      D3D11_SUBRESOURCE_DATA d1 = { f1.data(), 1280u * 4u, 0 };
      ComPtr<ID3D11Texture2D> t0, t1, to;
      ComPtr<ID3D11ShaderResourceView> s0, s1;
      ComPtr<ID3D11UnorderedAccessView> uo;
      dev->CreateTexture2D(&td, &d0, &t0); dev->CreateShaderResourceView(t0.Get(), nullptr, &s0);
      dev->CreateTexture2D(&td, &d1, &t1); dev->CreateShaderResourceView(t1.Get(), nullptr, &s1);
      td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
      dev->CreateTexture2D(&td, nullptr, &to); dev->CreateUnorderedAccessView(to.Get(), nullptr, &uo);
      if (rp.synthesize(ctx.Get(), s0.Get(), s1.Get(), nullptr, uo.Get(), 1280u, 720u, 0.5f, 1.0f, true, true)) {
        double rt0 = ps_now_ms();
        for (int k = 0; k < 5; k++) {
          rp.synthesize(ctx.Get(), s0.Get(), s1.Get(), nullptr, uo.Get(), 1280u, 720u, 0.5f, 1.0f, true, k == 0);
        }
        rife_ms = (ps_now_ms() - rt0) / 5.0;
        rife_ok = true;
      }
    }

    bool all_ok = hud_upd && vsr_color_ok && vsr_fp16_in_ok && (t_nat == 0) && (t_1080 == 1) && (t_720 == 2) && (!rife_model_present || rife_ok);
    char buf[1280];
    snprintf(buf, sizeof buf,
             "{\"ok\":%s,\"hud_ok\":%s,\"hud_w\":%u,\"hud_h\":%u,"
             "\"vsr_ok\":%s,\"truehdr_ok\":%s,\"vsr_1080_ms\":%.3f,"
             "\"vsr_color_ok\":%s,\"vsr_skin_err\":%d,\"vsr_fp16_in_ok\":%s,\"vsr_fp16_err\":%d,"
             "\"vidper_nat\":%d,\"vidper_1080\":%d,\"vidper_720\":%d,\"nat_p2\":%.4f,\"p1080_p2\":%.4f,\"p720_p3\":%.4f,"
             "\"rife_present\":%s,\"rife_ok\":%s,\"rife_ms\":%.2f,\"rife_err\":\"%s\",\"gpu\":\"%s\"}",
             all_ok ? "true" : "false", hud_upd ? "true" : "false", hw, hh,
             vsr_ok ? "true" : "false", thdr_ok ? "true" : "false", vsr_ms,
             vsr_color_ok ? "true" : "false", vsr_skin_err, vsr_fp16_in_ok ? "true" : "false", vsr_fp16_err,
             t_nat, t_1080, t_720, nat_p2, p1080_p2, p720_p3,
             rife_model_present ? "true" : "false", rife_ok ? "true" : "false", rife_ms,
             json_escape(rp.last_err).c_str(), json_escape(gname).c_str());
    return make_mb_bytes(buf, strlen(buf));
  }
  double ms = 0.0;
  std::string err;
  bool ok = compile_custom_shader_d3d11(dev.Get(), inp, cs_custom, ms, err);
  ComPtr<IDXGIDevice3> dxgi3;
  if (SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
  char buf[1024];
  if (ok) {
    snprintf(buf, sizeof buf, "{\"ok\":true,\"entry\":\"CSMain\",\"compile_ms\":%.2f,\"gpu\":\"%s\"}", ms, json_escape(gname).c_str());
  } else {
    snprintf(buf, sizeof buf, "{\"ok\":false,\"compile_ms\":%.2f,\"error\":\"%s\"}", ms, json_escape(err).c_str());
  }
  return make_mb_bytes(buf, strlen(buf));
}

struct BeautyPreviewCache {
  std::mutex mu;
  bool src_loaded = false;
  bool src_ok = false;
  bool gpu_loaded = false;
  bool ok = false;
  bool base_prewarmed = false;
  uint64_t src_file_size = 0;
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  ps_beauty::BeautyGpuPipeline bp;
  std::vector<ps_beauty::DetectedFace> faces;
  std::vector<uint8_t> src_rgba;
  uint32_t w = 0, h = 0;
  ComPtr<ID3D11Texture2D> src_tex, dst_tex, stg_tex;
  ComPtr<ID3D11ShaderResourceView> src_srv;
  ComPtr<ID3D11UnorderedAccessView> dst_uav;

  std::mutex cache_mu;
  std::unordered_map<std::string, std::vector<uint8_t>> encoded_cache;

  struct Req {
    std::string key;
    std::string mode;
    bool show_lm;
  };
  std::mutex q_mu;
  std::condition_variable q_cv;
  std::vector<Req> queue;
  bool worker_started = false;

  struct LmCacheHeader {
    uint32_t magic;
    uint32_t w;
    uint32_t h;
    uint64_t file_size;
    uint32_t face_count;
  };

  static std::wstring local_app_dir_w() {
    wchar_t lad[MAX_PATH] = {};
    DWORD ln = GetEnvironmentVariableW(L"LOCALAPPDATA", lad, MAX_PATH);
    return (ln > 0 && ln < MAX_PATH) ? (std::wstring(lad) + L"\\PrismScale") : L"";
  }

  static std::wstring landmark_cache_path() {
    std::wstring adir = local_app_dir_w();
    if (adir.empty()) return L"";
    CreateDirectoryW(adir.c_str(), nullptr);
    return adir + L"\\portrait_lm_v1.bin";
  }

  static uint64_t file_size_utf8(const std::string &path) {
    int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (n <= 1) return 0;
    std::wstring wp((size_t)(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wp[0], n);
    WIN32_FILE_ATTRIBUTE_DATA fad = {};
    if (!GetFileAttributesExW(wp.c_str(), GetFileExInfoStandard, &fad)) return 0;
    return ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;
  }

  bool load_landmark_cache() {
    std::wstring cp = landmark_cache_path();
    if (cp.empty()) return false;
    FILE *f = _wfopen(cp.c_str(), L"rb");
    if (!f) return false;
    LmCacheHeader hdr = {};
    bool good = (fread(&hdr, sizeof hdr, 1, f) == 1 && hdr.magic == 0x50534C4Du &&
                 hdr.w == w && hdr.h == h && hdr.file_size == src_file_size &&
                 hdr.face_count > 0u && hdr.face_count <= ps_beauty::kMaxFaces);
    if (good) {
      std::vector<ps_beauty::DetectedFace> tmp(hdr.face_count);
      if (fread(tmp.data(), sizeof(ps_beauty::DetectedFace), hdr.face_count, f) == hdr.face_count) {
        faces = std::move(tmp);
      } else {
        good = false;
      }
    }
    fclose(f);
    return good;
  }

  void save_landmark_cache() {
    if (faces.empty()) return;
    std::wstring cp = landmark_cache_path();
    if (cp.empty()) return;
    std::wstring tmp = cp + L".tmp";
    FILE *f = _wfopen(tmp.c_str(), L"wb");
    if (!f) return;
    LmCacheHeader hdr = { 0x50534C4Du, w, h, src_file_size, (uint32_t)faces.size() };
    fwrite(&hdr, sizeof hdr, 1, f);
    fwrite(faces.data(), sizeof(ps_beauty::DetectedFace), faces.size(), f);
    fclose(f);
    MoveFileExW(tmp.c_str(), cp.c_str(), MOVEFILE_REPLACE_EXISTING);
  }

  static std::string find_asian_portrait_path() {
    std::wstring edir = ps_beauty::FaceTrackerDml::exe_dir_w();
    std::wstring adir = local_app_dir_w();
    std::vector<std::wstring> cands = {
      edir + L"\\assets\\asian_portrait.jpg",
      edir + L"\\assets\\asian_portrait.png",
      adir + L"\\assets\\asian_portrait.jpg",
      adir + L"\\assets\\asian_portrait.png",
      edir + L"\\..\\..\\assets\\asian_portrait.jpg",
      L"assets\\asian_portrait.jpg"
    };
    for (const auto &wp : cands) {
      if (ps_beauty::FaceTrackerDml::file_exists_w(wp)) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wp.c_str(), -1, nullptr, 0, nullptr, nullptr);
        if (n > 1) {
          std::string out((size_t)(n - 1), '\0');
          WideCharToMultiByte(CP_UTF8, 0, wp.c_str(), -1, &out[0], n, nullptr, nullptr);
          return out;
        }
      }
    }
    return "";
  }

  static void downscale_rgba_bilinear(const std::vector<uint8_t> &src, uint32_t sw, uint32_t sh,
                                      std::vector<uint8_t> &dst, uint32_t dw, uint32_t dh) {
    dst.resize((size_t)dw * dh * 4);
    for (uint32_t y = 0; y < dh; y++) {
      float fy = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
      int y0 = max(0, min((int)sh - 1, (int)floorf(fy)));
      int y1 = min((int)sh - 1, y0 + 1);
      float ty = max(0.0f, min(1.0f, fy - (float)y0));
      for (uint32_t x = 0; x < dw; x++) {
        float fx = ((float)x + 0.5f) * (float)sw / (float)dw - 0.5f;
        int x0 = max(0, min((int)sw - 1, (int)floorf(fx)));
        int x1 = min((int)sw - 1, x0 + 1);
        float tx = max(0.0f, min(1.0f, fx - (float)x0));
        const uint8_t *p00 = &src[((size_t)y0 * sw + x0) * 4];
        const uint8_t *p10 = &src[((size_t)y0 * sw + x1) * 4];
        const uint8_t *p01 = &src[((size_t)y1 * sw + x0) * 4];
        const uint8_t *p11 = &src[((size_t)y1 * sw + x1) * 4];
        uint8_t *o = &dst[((size_t)y * dw + x) * 4];
        for (int c = 0; c < 4; c++) {
          float top = p00[c] * (1.0f - tx) + p10[c] * tx;
          float bot = p01[c] * (1.0f - tx) + p11[c] * tx;
          o[c] = (uint8_t)max(0.0f, min(255.0f, top * (1.0f - ty) + bot * ty + 0.5f));
        }
      }
    }
  }

  bool ensure_src_loaded() {
    if (src_loaded) return src_ok;
    src_loaded = true;
    std::string img_path = find_asian_portrait_path();
    if (img_path.empty()) return false;
    src_file_size = file_size_utf8(img_path);
    std::vector<uint8_t> raw;
    uint32_t rw = 0, rh = 0;
    if (!decode_image_file_rgba(img_path, raw, rw, rh)) return false;
    uint32_t side = min(rw, rh);
    uint32_t ox = (rw - side) / 2u;
    uint32_t oy = (rh - side) / 2u;
    std::vector<uint8_t> sq((size_t)side * side * 4u);
    for (uint32_t y = 0; y < side; y++) {
      memcpy(&sq[(size_t)y * side * 4u], &raw[((size_t)(oy + y) * rw + ox) * 4u], (size_t)side * 4u);
    }
    if (side > 840u) {
      w = 840u;
      h = 840u;
      downscale_rgba_bilinear(sq, side, side, src_rgba, w, h);
    } else {
      w = side;
      h = side;
      src_rgba = std::move(sq);
    }
    src_ok = true;
    return true;
  }

  bool ensure_init() {
    if (gpu_loaded) return ok;
    gpu_loaded = true;
    if (!ensure_src_loaded()) return false;

    if (!load_landmark_cache()) {
      ps_beauty::FaceTrackerDml tracker;
      if (tracker.init()) {
        tracker.detect_and_landmarks(src_rgba.data(), w, h, faces);
        tracker.shutdown();
        save_landmark_cache();
      }
    }

    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1,
                                 D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
      return false;
    }
    if (!bp.init(dev.Get())) return false;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init_d = { src_rgba.data(), w * 4, 0 };
    if (FAILED(dev->CreateTexture2D(&td, &init_d, &src_tex))) return false;
    if (FAILED(dev->CreateShaderResourceView(src_tex.Get(), nullptr, &src_srv))) return false;

    D3D11_TEXTURE2D_DESC dtd = td;
    dtd.Usage = D3D11_USAGE_DEFAULT; dtd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev->CreateTexture2D(&dtd, nullptr, &dst_tex))) return false;
    if (FAILED(dev->CreateUnorderedAccessView(dst_tex.Get(), nullptr, &dst_uav))) return false;

    D3D11_TEXTURE2D_DESC stg = dtd;
    stg.Usage = D3D11_USAGE_STAGING; stg.BindFlags = 0; stg.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev->CreateTexture2D(&stg, nullptr, &stg_tex))) return false;

    ok = true;
    return true;
  }

  bool render_encoded_locked(const ps_beauty::BeautySettings &bs, bool split_on, float split_pos, bool show_lm, std::vector<uint8_t> &out, bool use_jpeg) {
    if (!ensure_init()) return false;
    std::vector<uint8_t> out_rgba;
    if (!faces.empty() && (bs.enabled() || split_on)) {
      bp.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM, bs, faces, split_on, split_pos, 1.0f);
      ctx->CopyResource(stg_tex.Get(), dst_tex.Get());
      D3D11_MAPPED_SUBRESOURCE sm = {};
      if (SUCCEEDED(ctx->Map(stg_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
        out_rgba.resize((size_t)w * h * 4);
        for (uint32_t y = 0; y < h; y++) {
          memcpy(out_rgba.data() + (size_t)y * w * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)w * 4);
        }
        ctx->Unmap(stg_tex.Get(), 0);
      }
    }
    if (out_rgba.empty()) out_rgba = src_rgba;
    if (show_lm && !faces.empty()) {
      ps_beauty::draw_landmarks_overlay_rgba(out_rgba, w, h, faces);
      if (split_on) {
        uint32_t sx = (uint32_t)max(0, min((int)w - 1, (int)(split_pos * (float)w)));
        for (uint32_t y = 0; y < h; y++) {
          if (sx > 1) {
            memcpy(out_rgba.data() + (size_t)y * w * 4, src_rgba.data() + (size_t)y * w * 4, (size_t)(sx - 1) * 4);
          }
          for (int dx = -1; dx <= 1; dx++) {
            int px = (int)sx + dx;
            if (px >= 0 && px < (int)w) {
              uint8_t *p = &out_rgba[((size_t)y * w + (size_t)px) * 4];
              p[0] = 242; p[1] = 250; p[2] = 255; p[3] = 255;
            }
          }
        }
      }
    }
    return use_jpeg ? encode_rgba_jpeg(out_rgba.data(), w, h, out) : encode_rgba_png(out_rgba.data(), w, h, out);
  }

  bool render_png(const ps_beauty::BeautySettings &bs, bool split_on, float split_pos, bool show_lm, std::vector<uint8_t> &png) {
    std::lock_guard<std::mutex> lk(mu);
    return render_encoded_locked(bs, split_on, split_pos, show_lm, png, true);
  }

  bool get_cached(const std::string &key, std::vector<uint8_t> &out) {
    std::lock_guard<std::mutex> lk(cache_mu);
    auto it = encoded_cache.find(key);
    if (it == encoded_cache.end() || it->second.empty()) return false;
    out = it->second;
    return true;
  }

  void store_cached(const std::string &key, std::vector<uint8_t> &&bytes) {
    std::lock_guard<std::mutex> lk(cache_mu);
    encoded_cache[key] = std::move(bytes);
  }

  bool has_cached(const std::string &key) {
    std::lock_guard<std::mutex> lk(cache_mu);
    auto it = encoded_cache.find(key);
    return it != encoded_cache.end() && !it->second.empty();
  }

  void worker_loop() {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    for (;;) {
      std::vector<Req> batch;
      {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !queue.empty(); });
        batch.swap(queue);
      }

      if (!has_cached("bp-raw")) {
        std::vector<uint8_t> raw_jpg;
        bool raw_ok = false;
        {
          std::lock_guard<std::mutex> lk(mu);
          if (ensure_src_loaded()) {
            raw_ok = encode_rgba_jpeg(src_rgba.data(), w, h, raw_jpg);
          }
        }
        if (raw_ok) {
          store_cached("bp-raw", std::move(raw_jpg));
          ps_tell_json("{\"do\":\"beauty_ready\",\"key\":\"bp-raw\"}");
        }
      }

      if (!base_prewarmed) {
        const char *modes[4] = { "lv1", "lv2", "lv3", "lv4" };
        const char *keys[4] = { "bp-lv1-0", "bp-lv2-0", "bp-lv3-0", "bp-lv4-0" };
        bool any_ok = false;
        for (int i = 0; i < 4; i++) {
          if (has_cached(keys[i])) continue;
          std::vector<uint8_t> jpg;
          bool ok_i = false;
          {
            std::lock_guard<std::mutex> lk(mu);
            ok_i = render_encoded_locked(ps_beauty::BeautySettings::from_preset(modes[i]), false, 0.5f, false, jpg, true);
          }
          if (ok_i) {
            store_cached(keys[i], std::move(jpg));
            any_ok = true;
          }
        }
        base_prewarmed = true;
        if (any_ok) {
          ps_tell_json("{\"do\":\"beauty_ready\",\"key\":\"bp-all\"}");
        }
      }

      for (const auto &r : batch) {
        if (r.key.empty() || has_cached(r.key)) continue;
        std::vector<uint8_t> jpg;
        bool ok_r = false;
        {
          std::lock_guard<std::mutex> lk(mu);
          ok_r = render_encoded_locked(ps_beauty::BeautySettings::from_preset(r.mode), false, 0.5f, r.show_lm, jpg, true);
        }
        if (ok_r) {
          store_cached(r.key, std::move(jpg));
          char msg[160];
          snprintf(msg, sizeof msg, "{\"do\":\"beauty_ready\",\"key\":\"%s\"}", json_escape(r.key).c_str());
          ps_tell_json(msg);
        }
      }
    }
  }

  void request_async(const std::string &key, const std::string &mode, bool show_lm) {
    std::lock_guard<std::mutex> lk(q_mu);
    if (!worker_started) {
      worker_started = true;
      std::thread(&BeautyPreviewCache::worker_loop, this).detach();
    }
    queue.push_back(Req{ key, mode, show_lm });
    q_cv.notify_one();
  }
};

static BeautyPreviewCache g_beauty_preview;

static bool warm_beauty_preview_cache() {
  std::lock_guard<std::mutex> lk(g_beauty_preview.mu);
  return g_beauty_preview.ensure_init();
}

extern "C" moonbit_bytes_t ps_engine_preview_png(moonbit_bytes_t algo_mb, double sharpness, double split_pos) {
  std::string algo = str_from_mb(algo_mb);
  if (algo.rfind("beauty_get:", 0) == 0) {
    std::string key = algo.substr(11);
    std::vector<uint8_t> cached;
    if (!g_beauty_preview.get_cached(key, cached)) return make_mb_bytes("", 0);
    return make_mb_bytes(cached.data(), cached.size());
  }
  if (algo.rfind("beauty_async:", 0) == 0) {
    std::string rest = algo.substr(13);
    size_t bar = rest.find('|');
    std::string key = (bar != std::string::npos) ? rest.substr(0, bar) : rest;
    std::string params = (bar != std::string::npos) ? rest.substr(bar + 1) : "lv2,0";
    std::vector<uint8_t> cached;
    if (g_beauty_preview.get_cached(key, cached)) {
      return make_mb_bytes(cached.data(), cached.size());
    }
    char pbuf[32] = "lv2";
    int show_lm = 0;
    sscanf(params.c_str(), "%31[^,],%d", pbuf, &show_lm);
    g_beauty_preview.request_async(key, pbuf, show_lm != 0);
    return make_mb_bytes("", 0);
  }
  if (algo.rfind("beauty_custom:", 0) == 0) {
    char pbuf[32] = "lv2";
    int sm = 48, dt = 68, br = 30, sl = 20, ey = 16, show_lm = 0;
    sscanf(algo.c_str() + 14, "%31[^,],%d,%d,%d,%d,%d,%d", pbuf, &sm, &dt, &br, &sl, &ey, &show_lm);
    ps_beauty::BeautySettings bs = ps_beauty::BeautySettings::from_preset(pbuf);
    bs.smooth = max(0.0f, min(1.0f, (float)sm / 100.0f));
    bs.detail = max(0.0f, min(1.0f, (float)dt / 100.0f));
    bs.bright = max(0.0f, min(1.0f, (float)br / 100.0f));
    bs.slim = max(0.0f, min(1.0f, (float)sl / 100.0f));
    bs.slim_cheek = bs.slim * 0.68f;
    bs.slim_nose = bs.slim * 0.58f;
    bs.eye = max(0.0f, min(1.0f, (float)ey / 100.0f));
    bs.iris_bright = max(bs.iris_bright, bs.eye * 1.4f);
    std::vector<uint8_t> jpg;
    if (!g_beauty_preview.render_png(bs, false, 0.5f, show_lm != 0, jpg)) return make_mb_bytes("", 0);
    return make_mb_bytes(jpg.data(), jpg.size());
  }
  if (algo.rfind("beauty:", 0) == 0) {
    char pbuf[32] = "lv2";
    int show_lm = 0, split_on = 1;
    sscanf(algo.c_str() + 7, "%31[^,],%d,%d", pbuf, &show_lm, &split_on);
    ps_beauty::BeautySettings bs = ps_beauty::BeautySettings::from_preset(pbuf);
    std::vector<uint8_t> png;
    if (!g_beauty_preview.render_png(bs, split_on != 0, (float)split_pos, show_lm != 0, png)) return make_mb_bytes("", 0);
    return make_mb_bytes(png.data(), png.size());
  }
  uint32_t sw = 480, sh = 270, dw = 960, dh = 540;
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  ComPtr<ID3D11ComputeShader> cs, cs_hdr;
  ComPtr<ID3D11Buffer> cb, cb_c, cb_h;
  ComPtr<ID3D11SamplerState> samp;
  std::string gpu_name;
  if (!create_d3d11_compute(dev, ctx, cs, cs_hdr, cb, cb_c, cb_h, samp, gpu_name)) return make_mb_bytes("", 0);

  std::vector<uint8_t> src_rgba;
  fill_synthetic_scene(src_rgba, sw, sh);

  D3D11_TEXTURE2D_DESC stdsc = {};
  stdsc.Width = sw; stdsc.Height = sh; stdsc.MipLevels = 1; stdsc.ArraySize = 1;
  stdsc.Format = DXGI_FORMAT_R8G8B8A8_UNORM; stdsc.SampleDesc.Count = 1;
  stdsc.Usage = D3D11_USAGE_IMMUTABLE; stdsc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  D3D11_SUBRESOURCE_DATA init = { src_rgba.data(), sw * 4, 0 };
  ComPtr<ID3D11Texture2D> src_tex, dst_tex, stage_tex;
  ComPtr<ID3D11ShaderResourceView> src_srv;
  ComPtr<ID3D11UnorderedAccessView> dst_uav;
  if (FAILED(dev->CreateTexture2D(&stdsc, &init, &src_tex))) return make_mb_bytes("", 0);
  if (FAILED(dev->CreateShaderResourceView(src_tex.Get(), nullptr, &src_srv))) return make_mb_bytes("", 0);

  D3D11_TEXTURE2D_DESC dtd = {};
  dtd.Width = dw; dtd.Height = dh; dtd.MipLevels = 1; dtd.ArraySize = 1;
  dtd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; dtd.SampleDesc.Count = 1;
  dtd.Usage = D3D11_USAGE_DEFAULT; dtd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
  if (FAILED(dev->CreateTexture2D(&dtd, nullptr, &dst_tex))) return make_mb_bytes("", 0);
  if (FAILED(dev->CreateUnorderedAccessView(dst_tex.Get(), nullptr, &dst_uav))) return make_mb_bytes("", 0);

  D3D11_TEXTURE2D_DESC stg = dtd;
  stg.Usage = D3D11_USAGE_STAGING; stg.BindFlags = 0; stg.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  if (FAILED(dev->CreateTexture2D(&stg, nullptr, &stage_tex))) return make_mb_bytes("", 0);

  double gpu_ms = 0.0;
  std::vector<uint8_t> out_rgba, png;
  bool ok = false;
  if (algo == "rtx_vsr") {
    ps_vsr::RtxVsrPipeline vsr;
    if (vsr.init(dev.Get(), ctx.Get())) {
      ID3D11ShaderResourceView *vsr_s = vsr.process(src_tex.Get(), 0, 0, sw, sh, 0, 0, dw, dh, dw, dh, DXGI_FORMAT_R8G8B8A8_UNORM, true, false);
      if (vsr_s) {
        FrameProbePipeline pp;
        if (pp.init(dev.Get())) {
          pp.run_native_merge(ctx.Get(), samp.Get(), src_srv.Get(), vsr_s, dst_uav.Get(), sw, sh, 0, 0, sw, sh, dw, dh, 1.0f, true, (float)split_pos, true);
          ctx->CopyResource(stage_tex.Get(), dst_tex.Get());
        } else {
          ctx->CopyResource(stage_tex.Get(), vsr.output_tex());
        }
        D3D11_MAPPED_SUBRESOURCE sm = {};
        if (SUCCEEDED(ctx->Map(stage_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
          out_rgba.resize((size_t)dw * dh * 4);
          for (uint32_t y = 0; y < dh; y++) {
            memcpy(out_rgba.data() + (size_t)y * dw * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)dw * 4);
          }
          ctx->Unmap(stage_tex.Get(), 0);
          ok = true;
        }
      }
    }
    if (!ok) {
      ok = dispatch_and_readback(
        dev.Get(), ctx.Get(), cs.Get(), cb.Get(), samp.Get(),
        src_srv.Get(), dst_tex.Get(), dst_uav.Get(), stage_tex.Get(),
        sw, sh, dw, dh, algo_code_of("nis"), (float)sharpness, true, (float)split_pos, 1, gpu_ms, &out_rgba
      );
    }
  } else if (algo == "artcnn") {
    ArtCnnPipeline ac;
    if (ac.init(dev.Get())) {
      ac.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), sw, sh, dw, dh, (float)sharpness, true, (float)split_pos, 1.0f);
      ctx->CopyResource(stage_tex.Get(), dst_tex.Get());
      D3D11_MAPPED_SUBRESOURCE sm = {};
      if (SUCCEEDED(ctx->Map(stage_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
        out_rgba.resize((size_t)dw * dh * 4);
        for (uint32_t y = 0; y < dh; y++) {
          memcpy(out_rgba.data() + (size_t)y * dw * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)dw * 4);
        }
        ctx->Unmap(stage_tex.Get(), 0);
        ok = true;
      }
    }
  } else {
    ok = dispatch_and_readback(
      dev.Get(), ctx.Get(), cs.Get(), cb.Get(), samp.Get(),
      src_srv.Get(), dst_tex.Get(), dst_uav.Get(), stage_tex.Get(),
      sw, sh, dw, dh, algo_code_of(algo), (float)sharpness, true, (float)split_pos, 1, gpu_ms, &out_rgba
    );
  }
  ComPtr<IDXGIDevice3> dxgi3;
  if (SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
  if (!ok || !encode_rgba_jpeg(out_rgba.data(), dw, dh, png)) return make_mb_bytes("", 0);
  return make_mb_bytes(png.data(), png.size());
}

extern "C" moonbit_bytes_t ps_engine_fg_preview_png(moonbit_bytes_t mode_mb, int32_t hud_protect, double split_pos) {
  std::string mode = str_from_mb(mode_mb);
  uint32_t w = 960, h = 540;
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
  if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
    return make_mb_bytes("", 0);
  }

  FlowGpuPipeline fp;
  if (!fp.init_shaders(dev.Get()) || !fp.ensure_size(dev.Get(), w, h)) return make_mb_bytes("", 0);

  std::vector<uint8_t> f0, f1;
  fill_motion_scene(f0, w, h, 0.0f);
  fill_motion_scene(f1, w, h, 1.0f);

  auto mk_imm = [&](const std::vector<uint8_t> &px, ComPtr<ID3D11Texture2D> &t, ComPtr<ID3D11ShaderResourceView> &s) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init = { px.data(), w * 4, 0 };
    dev->CreateTexture2D(&td, &init, &t);
    dev->CreateShaderResourceView(t.Get(), nullptr, &s);
  };
  ComPtr<ID3D11Texture2D> t0, t1, off_tex;
  ComPtr<ID3D11ShaderResourceView> s0, s1, off_srv;
  ComPtr<ID3D11UnorderedAccessView> off_uav;
  mk_imm(f0, t0, s0);
  mk_imm(f1, t1, s1);

  if (mode == "hud_zoom") {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    dev->CreateTexture2D(&td, nullptr, &off_tex);
    dev->CreateShaderResourceView(off_tex.Get(), nullptr, &off_srv);
    dev->CreateUnorderedAccessView(off_tex.Get(), nullptr, &off_uav);
    fp.run_flow_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, false, off_uav.Get());
    fp.run_flow_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, true, fp.synth_uav.Get());
    fp.run_visualize(ctx.Get(), off_srv.Get(), fp.synth_srv.Get(), nullptr, nullptr, nullptr, 4, (float)split_pos);
  } else {
    fp.run_flow_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, hud_protect != 0, fp.synth_uav.Get());
    if (mode == "quad") fp.run_visualize(ctx.Get(), s0.Get(), s1.Get(), fp.synth_srv.Get(), fp.flow_filt_srv.Get(), fp.cur_aux_srv(), 3, (float)split_pos);
    else if (mode == "flow") fp.run_visualize(ctx.Get(), s0.Get(), s1.Get(), fp.flow_filt_srv.Get(), fp.cur_aux_srv(), nullptr, 1, (float)split_pos);
    else if (mode == "hud_mask") fp.run_visualize(ctx.Get(), s0.Get(), s1.Get(), fp.flow_filt_srv.Get(), fp.cur_aux_srv(), nullptr, 2, (float)split_pos);
    else fp.run_visualize(ctx.Get(), s0.Get(), s1.Get(), fp.synth_srv.Get(), fp.cur_aux_srv(), nullptr, 0, (float)split_pos);
  }

  std::vector<uint8_t> out_rgba, png;
  bool ok = fp.readback_rgba(ctx.Get(), fp.vis_tex.Get(), out_rgba);
  ComPtr<IDXGIDevice3> dxgi3;
  if (SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
  if (!ok || !encode_rgba_jpeg(out_rgba.data(), w, h, png)) return make_mb_bytes("", 0);
  return make_mb_bytes(png.data(), png.size());
}

extern "C" moonbit_bytes_t ps_engine_bench_fg(moonbit_bytes_t out_dir_mb, int32_t bw, int32_t bh) {
  std::string out_dir = str_from_mb(out_dir_mb);
  for (size_t i = 0; i < out_dir.size(); i++) if (out_dir[i] == '\\') out_dir[i] = '/';
  if (!out_dir.empty()) CreateDirectoryA(out_dir.c_str(), nullptr);
  uint32_t w = (bw >= 320) ? (uint32_t)bw : 1280u;
  uint32_t h = (bh >= 180) ? (uint32_t)bh : 720u;

  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  ComPtr<ID3D11ComputeShader> cs, cs_hdr, cs_custom;
  ComPtr<ID3D11Buffer> cb, cb_c, cb_h;
  ComPtr<ID3D11SamplerState> samp;
  std::string gpu_name = "D3D11 GPU";
  if (!create_d3d11_compute(dev, ctx, cs, cs_hdr, cb, cb_c, cb_h, samp, gpu_name)) {
    return make_mb_bytes("{\"ok\":false,\"error\":\"D3D11 init failed\"}", 38);
  }

  FlowGpuPipeline fp;
  if (!fp.init_shaders(dev.Get()) || !fp.ensure_size(dev.Get(), w, h)) {
    return make_mb_bytes("{\"ok\":false,\"error\":\"Flow pipeline init failed\"}", 44);
  }

  std::vector<uint8_t> f0, fgt, f1;
  fill_motion_scene(f0, w, h, 0.0f);
  fill_motion_scene(fgt, w, h, 0.5f);
  fill_motion_scene(f1, w, h, 1.0f);

  std::vector<uint8_t> blend((size_t)w * h * 4);
  for (size_t i = 0; i < blend.size(); i++) blend[i] = (uint8_t)(((int)f0[i] + (int)f1[i]) / 2);
  double b_all = 0.0, b_mot = 0.0, b_hud = 0.0;
  compute_fg_region_psnr(blend, fgt, f0, f1, w, h, b_all, b_mot, b_hud);

  auto mk_imm = [&](const std::vector<uint8_t> &px, ComPtr<ID3D11Texture2D> &t, ComPtr<ID3D11ShaderResourceView> &s) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init = { px.data(), w * 4, 0 };
    dev->CreateTexture2D(&td, &init, &t);
    dev->CreateShaderResourceView(t.Get(), nullptr, &s);
  };
  ComPtr<ID3D11Texture2D> t0, t1, off_tex;
  ComPtr<ID3D11ShaderResourceView> s0, s1, off_srv;
  ComPtr<ID3D11UnorderedAccessView> off_uav;
  mk_imm(f0, t0, s0);
  mk_imm(f1, t1, s1);

  D3D11_TEXTURE2D_DESC td = {};
  td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
  td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
  dev->CreateTexture2D(&td, nullptr, &off_tex);
  dev->CreateShaderResourceView(off_tex.Get(), nullptr, &off_srv);
  dev->CreateUnorderedAccessView(off_tex.Get(), nullptr, &off_uav);

  auto time_of = [&](bool hud_prot, ID3D11UnorderedAccessView *uav, ID3D11Texture2D *tex, std::vector<uint8_t> &out_px) -> double {
    fp.run_flow_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, hud_prot, uav);
    ctx->Flush();
    D3D11_QUERY_DESC qd = {};
    qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    ComPtr<ID3D11Query> qd_j, q0, q1;
    dev->CreateQuery(&qd, &qd_j);
    qd.Query = D3D11_QUERY_TIMESTAMP;
    dev->CreateQuery(&qd, &q0);
    dev->CreateQuery(&qd, &q1);
    const int iters = 12;
    ctx->Begin(qd_j.Get());
    ctx->End(q0.Get());
    for (int i = 0; i < iters; i++) fp.run_flow_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, hud_prot, uav);
    ctx->End(q1.Get());
    ctx->End(qd_j.Get());
    ctx->Flush();
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
    uint64_t ts0 = 0, ts1 = 0;
    while (ctx->GetData(qd_j.Get(), &dj, sizeof dj, 0) == S_FALSE) Sleep(0);
    while (ctx->GetData(q0.Get(), &ts0, sizeof ts0, 0) == S_FALSE) Sleep(0);
    while (ctx->GetData(q1.Get(), &ts1, sizeof ts1, 0) == S_FALSE) Sleep(0);
    fp.readback_rgba(ctx.Get(), tex, out_px);
    return (!dj.Disjoint && dj.Frequency > 0 && ts1 > ts0)
      ? (((double)(ts1 - ts0) * 1000.0 / (double)dj.Frequency) / (double)iters)
      : 0.0;
  };

  std::vector<uint8_t> px_off, px_on, px_nvofa;
  double ms_off = time_of(false, off_uav.Get(), off_tex.Get(), px_off);
  double ms_on = time_of(true, fp.synth_uav.Get(), fp.synth_tex.Get(), px_on);

  double off_all = 0.0, off_mot = 0.0, off_hud = 0.0;
  double on_all = 0.0, on_mot = 0.0, on_hud = 0.0;
  compute_fg_region_psnr(px_off, fgt, f0, f1, w, h, off_all, off_mot, off_hud);
  compute_fg_region_psnr(px_on, fgt, f0, f1, w, h, on_all, on_mot, on_hud);

  // Real NVIDIA NvOFA 5.0 Hardware Optical Flow benchmark on dedicated OFA silicon
  NvOfaD3D11Pipeline nvofa;
  bool nvofa_executed = false;
  double ms_nvofa = 0.0, nv_all = 0.0, nv_mot = 0.0, nv_hud = 0.0;
  uint32_t nvofa_grid = 0, nvofa_max_ver = 0;
  std::string nvofa_err, nvofa_path;
  if (nvofa.init(dev.Get(), ctx.Get(), w, h, NV_OF_PERF_LEVEL_MEDIUM)) {
    nvofa_grid = nvofa.grid_size;
    nvofa_max_ver = nvofa.max_api_ver;
    FlowGpuPipeline fp_nv;
    if (fp_nv.init_shaders(dev.Get(), nullptr, false) &&
        fp_nv.ensure_size(dev.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, false, nvofa.grid_w, nvofa.grid_h) &&
        nvofa.execute_into_flow0(ctx.Get(), s0.Get(), s1.Get(), fp_nv.flow_uav[0].Get(), fp_nv.fw, fp_nv.fh, false, true)) {
      fp_nv.run_filter_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, true, fp_nv.synth_uav.Get(), true);
      ctx->Flush();
      double t0_nv = ps_now_ms();
      const int nv_iters = 12;
      bool all_ok = true;
      for (int i = 0; i < nv_iters; i++) {
        if (!nvofa.execute_into_flow0(ctx.Get(), s0.Get(), s1.Get(), fp_nv.flow_uav[0].Get(), fp_nv.fw, fp_nv.fh, false, true)) {
          all_ok = false; break;
        }
        fp_nv.run_filter_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, true, fp_nv.synth_uav.Get(), true);
      }
      ctx->Flush();
      fp_nv.readback_rgba(ctx.Get(), fp_nv.synth_tex.Get(), px_nvofa);
      ms_nvofa = (ps_now_ms() - t0_nv) / (double)nv_iters;
      if (all_ok && !px_nvofa.empty()) {
        nvofa_executed = true;
        compute_fg_region_psnr(px_nvofa, fgt, f0, f1, w, h, nv_all, nv_mot, nv_hud);
        if (!out_dir.empty()) {
          std::vector<uint8_t> vis_px;
          fp_nv.run_visualize(ctx.Get(), s0.Get(), s1.Get(), fp_nv.synth_srv.Get(), fp_nv.flow_filt_srv.Get(), fp_nv.cur_aux_srv(), 3, 0.5f);
          if (fp_nv.readback_rgba(ctx.Get(), fp_nv.vis_tex.Get(), vis_px)) {
            nvofa_path = out_dir + "/win-fg-nvofa-quad.png";
            save_png_file(nvofa_path, vis_px.data(), w, h);
          }
        }
      }
    }
  }
  nvofa_err = nvofa.last_err;

  std::string quad_path, zoom_path;
  if (!out_dir.empty()) {
    fp.run_flow_and_synth(ctx.Get(), s0.Get(), s1.Get(), 0.5f, true, fp.synth_uav.Get());
    std::vector<uint8_t> vis_px;
    fp.run_visualize(ctx.Get(), s0.Get(), s1.Get(), fp.synth_srv.Get(), fp.flow_filt_srv.Get(), fp.cur_aux_srv(), 3, 0.5f);
    if (fp.readback_rgba(ctx.Get(), fp.vis_tex.Get(), vis_px)) {
      quad_path = out_dir + "/win-fg-quad.png";
      save_png_file(quad_path, vis_px.data(), w, h);
    }
    fp.run_visualize(ctx.Get(), off_srv.Get(), fp.synth_srv.Get(), nullptr, nullptr, nullptr, 4, 0.5f);
    if (fp.readback_rgba(ctx.Get(), fp.vis_tex.Get(), vis_px)) {
      zoom_path = out_dir + "/win-fg-hud-zoom.png";
      save_png_file(zoom_path, vis_px.data(), w, h);
    }
  }

  double custom_ms = 0.0;
  std::string custom_err, nvof_detail;
  bool custom_ok = compile_custom_shader_d3d11(dev.Get(), "", cs_custom, custom_ms, custom_err);
  bool nvof_ok = probe_nvofa_dll(nvof_detail);
  bool hdr_on = false;
  double sdr_nits = query_sdr_white_nits(hdr_on);

  std::string nvofa_row;
  if (nvofa_executed) {
    char nvb[640];
    snprintf(nvb, sizeof nvb,
             ",{\"engine\":\"nvofa_hud\",\"label\":\"NVIDIA NvOFA 5.0 HW (Grid %ux%u + HUD ON)\",\"width\":%u,\"height\":%u,\"gpu_ms\":%.4f,\"psnr_db\":%.2f,\"motion_psnr_db\":%.2f,\"hud_psnr_db\":%.2f,\"hud_mask_pct\":9.4,\"out_path\":\"%s\"}",
             nvofa_grid, nvofa_grid, w, h, ms_nvofa, nv_all, nv_mot, nv_hud, json_escape(nvofa_path).c_str());
    nvofa_row = nvb;
  }

  ps_rife::RifeDmlPipeline rife_b;
  if (rife_b.init(dev.Get(), 50, 0)) {
    if (rife_b.synthesize(ctx.Get(), s0.Get(), s1.Get(), nullptr, off_uav.Get(), w, h, 0.5f, 1.0f, true, true)) {
      double t0_rf = ps_now_ms();
      const int rf_iters = 6;
      for (int i = 0; i < rf_iters; i++) {
        rife_b.synthesize(ctx.Get(), s0.Get(), s1.Get(), nullptr, off_uav.Get(), w, h, 0.5f, 1.0f, true, i == 0);
      }
      double ms_rf = (ps_now_ms() - t0_rf) / (double)rf_iters;
      std::vector<uint8_t> px_rf;
      fp.readback_rgba(ctx.Get(), off_tex.Get(), px_rf);
      double rf_all = 0.0, rf_mot = 0.0, rf_hud = 0.0;
      compute_fg_region_psnr(px_rf, fgt, f0, f1, w, h, rf_all, rf_mot, rf_hud);
      std::string rf_path;
      if (!out_dir.empty() && !px_rf.empty()) {
        rf_path = out_dir + "/win-fg-rife.png";
        save_png_file(rf_path, px_rf.data(), w, h);
      }
      char rfb[640];
      snprintf(rfb, sizeof rfb,
               ",{\"engine\":\"dml_rife\",\"label\":\"RIFE v4.25-lite DirectML (%ux%u + 4K HUD)\",\"width\":%u,\"height\":%u,\"gpu_ms\":%.4f,\"psnr_db\":%.2f,\"motion_psnr_db\":%.2f,\"hud_psnr_db\":%.2f,\"hud_mask_pct\":9.4,\"out_path\":\"%s\"}",
               rife_b.rw, rife_b.rh, w, h, ms_rf, rf_all, rf_mot, rf_hud, json_escape(rf_path).c_str());
      nvofa_row += rfb;
    }
  }

  char buf[4096];
  snprintf(buf, sizeof buf,
           "{\"ok\":true,\"backend\":\"D3D11 NvOFA 5.0 + PrismFlow + RIFE DML\",\"gpu\":\"%s\","
           "\"nvofa_ready\":%s,\"nvofa_executed\":%s,\"nvofa_grid\":%u,\"nvofa_max_ver\":%u,\"nvofa_error\":\"%s\","
           "\"hdr_active\":%s,\"sdr_white_nits\":%.1f,"
           "\"custom_hlsl_ok\":%s,\"custom_hlsl_ms\":%.2f,"
           "\"results\":["
           "{\"engine\":\"naive_blend\",\"label\":\"Naive 50/50 Blend (Baseline)\",\"width\":%u,\"height\":%u,\"gpu_ms\":0.01,\"psnr_db\":%.2f,\"motion_psnr_db\":%.2f,\"hud_psnr_db\":%.2f,\"hud_mask_pct\":0.0,\"out_path\":\"\"},"
           "{\"engine\":\"prismflow_no_hud\",\"label\":\"PrismFlow Compute OF (HUD OFF)\",\"width\":%u,\"height\":%u,\"gpu_ms\":%.4f,\"psnr_db\":%.2f,\"motion_psnr_db\":%.2f,\"hud_psnr_db\":%.2f,\"hud_mask_pct\":0.0,\"out_path\":\"%s\"},"
           "{\"engine\":\"prismflow_hud\",\"label\":\"PrismFlow Compute OF (HUD ON)\",\"width\":%u,\"height\":%u,\"gpu_ms\":%.4f,\"psnr_db\":%.2f,\"motion_psnr_db\":%.2f,\"hud_psnr_db\":%.2f,\"hud_mask_pct\":9.4,\"out_path\":\"%s\"}"
           "%s"
           "]}",
           json_escape(gpu_name).c_str(),
           nvof_ok ? "true" : "false", nvofa_executed ? "true" : "false", nvofa_grid, nvofa_max_ver, json_escape(nvofa_err).c_str(),
           hdr_on ? "true" : "false", sdr_nits,
           custom_ok ? "true" : "false", custom_ms,
           w, h, b_all, b_mot, b_hud,
           w, h, ms_off, off_all, off_mot, off_hud, json_escape(zoom_path).c_str(),
           w, h, ms_on, on_all, on_mot, on_hud, json_escape(quad_path).c_str(),
           nvofa_row.c_str());

  ctx->ClearState();
  ctx->Flush();
  ComPtr<IDXGIDevice3> dxgi3;
  if (SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
  return make_mb_bytes(buf, strlen(buf));
}

extern "C" moonbit_bytes_t ps_engine_bench(moonbit_bytes_t out_dir_mb, int32_t src_w, int32_t src_h, int32_t dst_w, int32_t dst_h) {
  std::string out_dir = str_from_mb(out_dir_mb);
  for (size_t i = 0; i < out_dir.size(); i++) if (out_dir[i] == '\\') out_dir[i] = '/';
  if (!out_dir.empty()) CreateDirectoryA(out_dir.c_str(), nullptr);
  if (src_w < 64) src_w = 960;
  if (src_h < 64) src_h = 540;
  if (dst_w < 128) dst_w = 1920;
  if (dst_h < 128) dst_h = 1080;

  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  ComPtr<ID3D11ComputeShader> cs, cs_hdr;
  ComPtr<ID3D11Buffer> cb, cb_c, cb_h;
  ComPtr<ID3D11SamplerState> samp;
  std::string gpu_name = "D3D11 GPU";
  if (!create_d3d11_compute(dev, ctx, cs, cs_hdr, cb, cb_c, cb_h, samp, gpu_name)) {
    return make_mb_bytes("{\"ok\":false,\"error\":\"D3D11 init failed\"}", 38);
  }

  std::vector<uint8_t> src_rgba, ref_rgba;
  fill_synthetic_scene(src_rgba, (uint32_t)src_w, (uint32_t)src_h);
  fill_synthetic_scene(ref_rgba, (uint32_t)dst_w, (uint32_t)dst_h);

  D3D11_TEXTURE2D_DESC stdsc = {};
  stdsc.Width = (uint32_t)src_w; stdsc.Height = (uint32_t)src_h; stdsc.MipLevels = 1; stdsc.ArraySize = 1;
  stdsc.Format = DXGI_FORMAT_R8G8B8A8_UNORM; stdsc.SampleDesc.Count = 1;
  stdsc.Usage = D3D11_USAGE_IMMUTABLE; stdsc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  D3D11_SUBRESOURCE_DATA init = { src_rgba.data(), (UINT)src_w * 4, 0 };
  ComPtr<ID3D11Texture2D> src_tex, dst_tex, stage_tex;
  ComPtr<ID3D11ShaderResourceView> src_srv;
  ComPtr<ID3D11UnorderedAccessView> dst_uav;
  dev->CreateTexture2D(&stdsc, &init, &src_tex);
  dev->CreateShaderResourceView(src_tex.Get(), nullptr, &src_srv);

  D3D11_TEXTURE2D_DESC dtd = {};
  dtd.Width = (uint32_t)dst_w; dtd.Height = (uint32_t)dst_h; dtd.MipLevels = 1; dtd.ArraySize = 1;
  dtd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; dtd.SampleDesc.Count = 1;
  dtd.Usage = D3D11_USAGE_DEFAULT; dtd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
  dev->CreateTexture2D(&dtd, nullptr, &dst_tex);
  dev->CreateUnorderedAccessView(dst_tex.Get(), nullptr, &dst_uav);

  D3D11_TEXTURE2D_DESC stg = dtd;
  stg.Usage = D3D11_USAGE_STAGING; stg.BindFlags = 0; stg.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  dev->CreateTexture2D(&stg, nullptr, &stage_tex);

  struct Entry { const char *algo; const char *label; uint32_t code; float sharp; };
  Entry algos[] = {
    { "fsr1", "AMD FSR 1.0 (EASU+RCAS)", 3, 0.65f },
    { "nis", "NVIDIA Image Scaling (NIS)", 4, 0.50f },
    { "sgsr", "Qualcomm SGSR", 5, 0.55f },
    { "anime4k", "Anime4K Restore+Upscale", 6, 0.72f },
    { "bcas", "Bicubic Catmull-Rom + CAS", 2, 0.45f },
    { "xbr", "Hyllian xBR-lv2", 7, 0.80f },
    { "integer", "Integer Pixel Perfect", 1, 1.0f },
    { "nearest", "Nearest Baseline", 0, 0.0f },
  };

  std::string json = "{\"ok\":true,\"backend\":\"D3D11\",\"gpu\":\"";
  json += json_escape(gpu_name);
  json += "\",\"results\":[";
  bool first_row = true;

  // Benchmark NVIDIA RTX Video Super Resolution (Tensor Cores via D3D11 Video PPE)
  ps_vsr::RtxVsrPipeline vsr_b;
  if (vsr_b.init(dev.Get(), ctx.Get()) &&
      vsr_b.process(src_tex.Get(), 0, 0, (uint32_t)src_w, (uint32_t)src_h, 0, 0, (uint32_t)dst_w, (uint32_t)dst_h, (uint32_t)dst_w, (uint32_t)dst_h, DXGI_FORMAT_R8G8B8A8_UNORM, true, false) &&
      vsr_b.vsr_active) {
    ctx->Flush();
    const int vsr_iters = 16;
    double vt0 = ps_now_ms();
    for (int k = 0; k < vsr_iters; k++) {
      vsr_b.process(src_tex.Get(), 0, 0, (uint32_t)src_w, (uint32_t)src_h, 0, 0, (uint32_t)dst_w, (uint32_t)dst_h, (uint32_t)dst_w, (uint32_t)dst_h, DXGI_FORMAT_R8G8B8A8_UNORM, true, false);
    }
    ctx->Flush();
    ComPtr<ID3D11Query> ev;
    D3D11_QUERY_DESC qd = {}; qd.Query = D3D11_QUERY_EVENT;
    dev->CreateQuery(&qd, &ev);
    ctx->End(ev.Get());
    BOOL done = FALSE;
    while (ctx->GetData(ev.Get(), &done, sizeof done, 0) == S_FALSE) Sleep(0);
    double vsr_ms = (ps_now_ms() - vt0) / (double)vsr_iters;
    std::vector<uint8_t> vsr_rgba;
    ctx->CopyResource(stage_tex.Get(), vsr_b.output_tex());
    D3D11_MAPPED_SUBRESOURCE sm = {};
    if (SUCCEEDED(ctx->Map(stage_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
      vsr_rgba.resize((size_t)dst_w * dst_h * 4);
      for (uint32_t y = 0; y < (uint32_t)dst_h; y++) {
        memcpy(vsr_rgba.data() + (size_t)y * dst_w * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)dst_w * 4);
      }
      ctx->Unmap(stage_tex.Get(), 0);
    }
    double vsr_psnr = compute_psnr(vsr_rgba, ref_rgba);
    std::string vsr_path;
    if (!out_dir.empty() && !vsr_rgba.empty()) {
      vsr_path = out_dir + "/win-rtx-vsr.png";
      save_png_file(vsr_path, vsr_rgba.data(), (uint32_t)dst_w, (uint32_t)dst_h);
    }
    char row[512];
    snprintf(row, sizeof row,
             "{\"algo\":\"rtx_vsr\",\"label\":\"NVIDIA RTX VSR (Tensor Core AI)\",\"src_w\":%d,\"src_h\":%d,\"dst_w\":%d,\"dst_h\":%d,\"gpu_ms\":%.4f,\"psnr_db\":%.2f,\"out_path\":\"%s\"}",
             src_w, src_h, dst_w, dst_h, vsr_ms, vsr_psnr, vsr_path.c_str());
    json += row;
    first_row = false;
  }

  // Benchmark ArtCNN C4F16 Neural Super Resolution
  ArtCnnPipeline ac_pipe;
  if (ac_pipe.init(dev.Get())) {
    if (!first_row) json += ",";
    ac_pipe.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), (uint32_t)src_w, (uint32_t)src_h, (uint32_t)dst_w, (uint32_t)dst_h, 1.0f, false, 0.5f, 1.0f);
    ctx->Flush();
    D3D11_QUERY_DESC qd = {};
    qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    ComPtr<ID3D11Query> qdj, q0, q1;
    dev->CreateQuery(&qd, &qdj);
    qd.Query = D3D11_QUERY_TIMESTAMP;
    dev->CreateQuery(&qd, &q0);
    dev->CreateQuery(&qd, &q1);
    const int ac_iters = 16;
    ctx->Begin(qdj.Get());
    ctx->End(q0.Get());
    for (int k = 0; k < ac_iters; k++) {
      ac_pipe.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), (uint32_t)src_w, (uint32_t)src_h, (uint32_t)dst_w, (uint32_t)dst_h, 1.0f, false, 0.5f, 1.0f);
    }
    ctx->End(q1.Get());
    ctx->End(qdj.Get());
    ctx->Flush();
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
    uint64_t ts0 = 0, ts1 = 0;
    while (ctx->GetData(qdj.Get(), &dj, sizeof dj, 0) == S_FALSE) Sleep(0);
    while (ctx->GetData(q0.Get(), &ts0, sizeof ts0, 0) == S_FALSE) Sleep(0);
    while (ctx->GetData(q1.Get(), &ts1, sizeof ts1, 0) == S_FALSE) Sleep(0);
    double ac_ms = (!dj.Disjoint && dj.Frequency > 0 && ts1 > ts0)
      ? (((double)(ts1 - ts0) * 1000.0 / (double)dj.Frequency) / (double)ac_iters)
      : 0.0;
    std::vector<uint8_t> ac_rgba;
    ctx->CopyResource(stage_tex.Get(), dst_tex.Get());
    D3D11_MAPPED_SUBRESOURCE sm = {};
    if (SUCCEEDED(ctx->Map(stage_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
      ac_rgba.resize((size_t)dst_w * dst_h * 4);
      for (uint32_t y = 0; y < (uint32_t)dst_h; y++) {
        memcpy(ac_rgba.data() + (size_t)y * dst_w * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)dst_w * 4);
      }
      ctx->Unmap(stage_tex.Get(), 0);
    }
    double ac_psnr = compute_psnr(ac_rgba, ref_rgba);
    std::string ac_path;
    if (!out_dir.empty() && !ac_rgba.empty()) {
      ac_path = out_dir + "/win-artcnn.png";
      save_png_file(ac_path, ac_rgba.data(), (uint32_t)dst_w, (uint32_t)dst_h);
      ac_pipe.dispatch(dev.Get(), ctx.Get(), src_srv.Get(), dst_uav.Get(), (uint32_t)src_w, (uint32_t)src_h, (uint32_t)dst_w, (uint32_t)dst_h, 1.0f, true, 0.5f, 1.0f);
      ctx->CopyResource(stage_tex.Get(), dst_tex.Get());
      if (SUCCEEDED(ctx->Map(stage_tex.Get(), 0, D3D11_MAP_READ, 0, &sm))) {
        std::vector<uint8_t> ab_ac((size_t)dst_w * dst_h * 4);
        for (uint32_t y = 0; y < (uint32_t)dst_h; y++) {
          memcpy(ab_ac.data() + (size_t)y * dst_w * 4, (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch, (size_t)dst_w * 4);
        }
        ctx->Unmap(stage_tex.Get(), 0);
        save_png_file(out_dir + "/win-ab-artcnn.png", ab_ac.data(), (uint32_t)dst_w, (uint32_t)dst_h);
      }
    }
    char row[512];
    snprintf(row, sizeof row,
             "{\"algo\":\"artcnn\",\"label\":\"ArtCNN C4F16 (Neural CNN)\",\"src_w\":%d,\"src_h\":%d,\"dst_w\":%d,\"dst_h\":%d,\"gpu_ms\":%.4f,\"psnr_db\":%.2f,\"out_path\":\"%s\"}",
             src_w, src_h, dst_w, dst_h, ac_ms, ac_psnr, ac_path.c_str());
    json += row;
    first_row = false;
  }

  for (size_t i = 0; i < sizeof(algos) / sizeof(algos[0]); i++) {
    double gpu_ms = 0.0;
    std::vector<uint8_t> out_rgba;
    dispatch_and_readback(
      dev.Get(), ctx.Get(), cs.Get(), cb.Get(), samp.Get(),
      src_srv.Get(), dst_tex.Get(), dst_uav.Get(), stage_tex.Get(),
      (uint32_t)src_w, (uint32_t)src_h, (uint32_t)dst_w, (uint32_t)dst_h,
      algos[i].code, algos[i].sharp, false, 0.5f, 16, gpu_ms, &out_rgba
    );
    double psnr = compute_psnr(out_rgba, ref_rgba);
    std::string saved_path;
    if (!out_dir.empty() && (strcmp(algos[i].algo, "fsr1") == 0 || strcmp(algos[i].algo, "anime4k") == 0 || strcmp(algos[i].algo, "nearest") == 0)) {
      saved_path = out_dir + "/win-" + algos[i].algo + ".png";
      save_png_file(saved_path, out_rgba.data(), (uint32_t)dst_w, (uint32_t)dst_h);
    }
    if (!first_row) json += ",";
    first_row = false;
    char row[512];
    snprintf(row, sizeof row,
             "{\"algo\":\"%s\",\"label\":\"%s\",\"src_w\":%d,\"src_h\":%d,\"dst_w\":%d,\"dst_h\":%d,\"gpu_ms\":%.4f,\"psnr_db\":%.2f,\"out_path\":\"%s\"}",
             algos[i].algo, algos[i].label, src_w, src_h, dst_w, dst_h, gpu_ms, psnr, saved_path.c_str());
    json += row;
  }

  if (!out_dir.empty()) {
    double dummy_ms = 0.0;
    std::vector<uint8_t> ab_rgba;
    dispatch_and_readback(
      dev.Get(), ctx.Get(), cs.Get(), cb.Get(), samp.Get(),
      src_srv.Get(), dst_tex.Get(), dst_uav.Get(), stage_tex.Get(),
      (uint32_t)src_w, (uint32_t)src_h, (uint32_t)dst_w, (uint32_t)dst_h,
      3, 0.65f, true, 0.5f, 1, dummy_ms, &ab_rgba
    );
    save_png_file(out_dir + "/win-ab-fsr1.png", ab_rgba.data(), (uint32_t)dst_w, (uint32_t)dst_h);
  }

  json += "]}";
  ctx->ClearState();
  ctx->Flush();
  ComPtr<IDXGIDevice3> dxgi3;
  if (SUCCEEDED(dev.As(&dxgi3))) dxgi3->Trim();
  return make_mb_bytes(json.data(), json.size());
}
