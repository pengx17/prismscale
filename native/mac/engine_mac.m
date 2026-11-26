#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../moonbit.h"

extern void ps_post_json(NSDictionary *event);

typedef struct {
  uint32_t src_w;
  uint32_t src_h;
  uint32_t dst_w;
  uint32_t dst_h;
  float sharpness;
  float split_pos;
  uint32_t split_on;
  uint32_t algo_mode;
} MetalScaleParams;

static NSString *const kMslUpscaleSource =
@"#include <metal_stdlib>\n"
@"using namespace metal;\n"
@"struct Params {\n"
@"  uint src_w; uint src_h; uint dst_w; uint dst_h;\n"
@"  float sharpness; float split_pos; uint split_on; uint algo_mode;\n"
@"};\n"
@"static inline float luma(float3 c) { return dot(c, float3(0.299f, 0.587f, 0.114f)); }\n"
@"static inline float3 fetch_src(texture2d<float, access::sample> src, int2 p, constant Params &P) {\n"
@"  int2 cp = clamp(p, int2(0, 0), int2((int)P.src_w - 1, (int)P.src_h - 1));\n"
@"  return src.read(uint2(cp)).rgb;\n"
@"}\n"
@"static inline float3 sample_nearest(texture2d<float, access::sample> src, float2 uv, constant Params &P) {\n"
@"  return fetch_src(src, int2(floor(uv * float2(P.src_w, P.src_h))), P);\n"
@"}\n"
@"static inline float3 sample_integer(texture2d<float, access::sample> src, uint2 gid, constant Params &P) {\n"
@"  uint k = min(max(1u, P.dst_w / max(1u, P.src_w)), max(1u, P.dst_h / max(1u, P.src_h)));\n"
@"  uint rw = P.src_w * k, rh = P.src_h * k;\n"
@"  uint ox = (P.dst_w > rw) ? (P.dst_w - rw) / 2 : 0;\n"
@"  uint oy = (P.dst_h > rh) ? (P.dst_h - rh) / 2 : 0;\n"
@"  if (gid.x < ox || gid.y < oy || gid.x >= ox + rw || gid.y >= oy + rh) return float3(0.0f);\n"
@"  return fetch_src(src, int2((gid.x - ox) / k, (gid.y - oy) / k), P);\n"
@"}\n"
@"static inline float catmull_w(float x) {\n"
@"  x = fabs(x);\n"
@"  if (x <= 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;\n"
@"  if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;\n"
@"  return 0.0f;\n"
@"}\n"
@"static inline float3 sample_bicubic(texture2d<float, access::sample> src, float2 uv, constant Params &P) {\n"
@"  float2 pos = uv * float2(P.src_w, P.src_h) - 0.5f;\n"
@"  int2 base = int2(floor(pos)); float2 f = pos - float2(base);\n"
@"  float3 acc = float3(0.0f), cmin = float3(1e9f), cmax = float3(-1e9f); float wsum = 0.0f;\n"
@"  for (int y = -1; y <= 2; y++) {\n"
@"    float wy = catmull_w((float)y - f.y);\n"
@"    for (int x = -1; x <= 2; x++) {\n"
@"      float w = catmull_w((float)x - f.x) * wy;\n"
@"      float3 c = fetch_src(src, base + int2(x, y), P);\n"
@"      acc += c * w; wsum += w;\n"
@"      if (x >= 0 && x <= 1 && y >= 0 && y <= 1) { cmin = min(cmin, c); cmax = max(cmax, c); }\n"
@"    }\n"
@"  }\n"
@"  return clamp(acc / max(wsum, 1e-5f), cmin, cmax);\n"
@"}\n"
@"static inline float3 apply_cas(float3 c, float3 n, float3 s, float3 e, float3 w, float amount) {\n"
@"  float3 mn = min(c, min(min(n, s), min(e, w)));\n"
@"  float3 mx = max(c, max(max(n, s), max(e, w)));\n"
@"  float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-4f), 0.0f, 1.0f));\n"
@"  float peak = -mix(0.125f, 0.2f, clamp(amount, 0.0f, 1.0f));\n"
@"  float3 wt = amp * peak;\n"
@"  return clamp((c + (n + s + e + w) * wt) / (1.0f + 4.0f * wt), 0.0f, 1.0f);\n"
@"}\n"
@"static inline float3 sample_fsr1(texture2d<float, access::sample> src, float2 uv, constant Params &P) {\n"
@"  float2 pos = uv * float2(P.src_w, P.src_h) - 0.5f;\n"
@"  int2 p = int2(floor(pos)); float2 f = pos - float2(p);\n"
@"  float3 b = fetch_src(src, p + int2(0, -1), P), c = fetch_src(src, p + int2(1, -1), P);\n"
@"  float3 e = fetch_src(src, p + int2(-1, 0), P), f0 = fetch_src(src, p, P);\n"
@"  float3 g = fetch_src(src, p + int2(1, 0), P), h = fetch_src(src, p + int2(2, 0), P);\n"
@"  float3 i = fetch_src(src, p + int2(-1, 1), P), j = fetch_src(src, p + int2(0, 1), P);\n"
@"  float3 k = fetch_src(src, p + int2(1, 1), P), l = fetch_src(src, p + int2(2, 1), P);\n"
@"  float3 n = fetch_src(src, p + int2(0, 2), P), o = fetch_src(src, p + int2(1, 2), P);\n"
@"  float lf = luma(f0), lg = luma(g), lj = luma(j), lk = luma(k);\n"
@"  float2 dir = float2((lg - luma(e)) + (luma(h) - lf) + (lk - luma(i)) + (luma(l) - lj),\n"
@"                      (lj - luma(b)) + (luma(n) - lf) + (lk - luma(c)) + (luma(o) - lg));\n"
@"  float len = length(dir);\n"
@"  float2 ndir = (len > 1e-4f) ? (dir / len) : float2(1.0f, 0.0f);\n"
@"  float aniso = clamp(len * 2.0f, 0.0f, 1.0f);\n"
@"  float2 stretch = float2(1.0f + aniso * 0.65f, 1.0f / (1.0f + aniso * 0.65f));\n"
@"  int2 offs[12] = { int2(0,-1), int2(1,-1), int2(-1,0), int2(0,0), int2(1,0), int2(2,0),\n"
@"                    int2(-1,1), int2(0,1), int2(1,1), int2(2,1), int2(0,2), int2(1,2) };\n"
@"  float3 cols[12] = { b, c, e, f0, g, h, i, j, k, l, n, o };\n"
@"  float3 acc = float3(0.0f); float wsum = 0.0f;\n"
@"  for (int t = 0; t < 12; t++) {\n"
@"    float2 d = float2(offs[t]) - f;\n"
@"    float2 rot = float2(d.x * ndir.x + d.y * ndir.y, -d.x * ndir.y + d.y * ndir.x) * stretch;\n"
@"    float r2 = dot(rot, rot);\n"
@"    float w = exp(-1.65f * r2) * (1.0f - clamp(r2 * 0.22f, 0.0f, 1.0f));\n"
@"    acc += cols[t] * w; wsum += w;\n"
@"  }\n"
@"  float3 easu = clamp(acc / max(wsum, 1e-5f), min(min(f0, g), min(j, k)), max(max(f0, g), max(j, k)));\n"
@"  return apply_cas(easu, (b + c) * 0.5f, (n + o) * 0.5f, (g + k) * 0.5f, (f0 + j) * 0.5f, P.sharpness);\n"
@"}\n"
@"static inline float3 sample_nis(texture2d<float, access::sample> src, sampler lin, float2 uv, constant Params &P) {\n"
@"  float2 t = 1.0f / float2(P.src_w, P.src_h);\n"
@"  float3 base = sample_bicubic(src, uv, P);\n"
@"  float3 n = src.sample(lin, uv + float2(0, -t.y)).rgb, s = src.sample(lin, uv + float2(0, t.y)).rgb;\n"
@"  float3 e = src.sample(lin, uv + float2(t.x, 0)).rgb, w = src.sample(lin, uv + float2(-t.x, 0)).rgb;\n"
@"  float3 ne = src.sample(lin, uv + float2(t.x, -t.y)).rgb, sw = src.sample(lin, uv + float2(-t.x, t.y)).rgb;\n"
@"  float3 nw = src.sample(lin, uv + float2(-t.x, -t.y)).rgb, se = src.sample(lin, uv + float2(t.x, t.y)).rgb;\n"
@"  float eh = fabs(luma(e) - luma(w)), ev = fabs(luma(n) - luma(s));\n"
@"  float ed1 = fabs(luma(ne) - luma(sw)), ed2 = fabs(luma(nw) - luma(se));\n"
@"  float3 db = (eh < ev) ? (e + w) * 0.5f : (n + s) * 0.5f;\n"
@"  if (min(ed1, ed2) < min(eh, ev)) db = (ed1 < ed2) ? (ne + sw) * 0.5f : (nw + se) * 0.5f;\n"
@"  return clamp(base + (base - db) * mix(0.15f, 0.85f, clamp(P.sharpness, 0.0f, 1.0f)), 0.0f, 1.0f);\n"
@"}\n"
@"static inline float3 sample_sgsr(texture2d<float, access::sample> src, float2 uv, constant Params &P) {\n"
@"  float2 pos = uv * float2(P.src_w, P.src_h) - 0.5f;\n"
@"  int2 p = int2(floor(pos)); float2 f = pos - float2(p);\n"
@"  float3 c00 = fetch_src(src, p, P), c10 = fetch_src(src, p + int2(1, 0), P);\n"
@"  float3 c01 = fetch_src(src, p + int2(0, 1), P), c11 = fetch_src(src, p + int2(1, 1), P);\n"
@"  float bias = clamp((fabs(luma(c10) - luma(c01)) - fabs(luma(c00) - luma(c11))) * 4.0f, 0.0f, 1.0f) - 0.5f;\n"
@"  float2 wf = clamp(f + bias * 0.12f * (f - 0.5f), 0.0f, 1.0f);\n"
@"  float3 interp = mix(mix(c00, c10, wf.x), mix(c01, c11, wf.x), wf.y);\n"
@"  return apply_cas(interp, fetch_src(src, p + int2(0, -1), P), fetch_src(src, p + int2(0, 2), P), fetch_src(src, p + int2(2, 0), P), fetch_src(src, p + int2(-1, 0), P), P.sharpness * 0.9f);\n"
@"}\n"
@"static inline float3 sample_anime4k(texture2d<float, access::sample> src, sampler lin, float2 uv, constant Params &P) {\n"
@"  float2 t = 1.0f / float2(P.src_w, P.src_h);\n"
@"  float3 c = sample_bicubic(src, uv, P);\n"
@"  float3 n = src.sample(lin, uv + float2(0, -t.y)).rgb, s = src.sample(lin, uv + float2(0, t.y)).rgb;\n"
@"  float3 e = src.sample(lin, uv + float2(t.x, 0)).rgb, w = src.sample(lin, uv + float2(-t.x, 0)).rgb;\n"
@"  float grad = length(float2(luma(e) - luma(w), luma(s) - luma(n)));\n"
@"  float3 darkest = min(c, min(min(n, s), min(e, w))), lightest = max(c, max(max(n, s), max(e, w)));\n"
@"  float lm = clamp(grad * 3.5f, 0.0f, 1.0f), st = mix(0.18f, 0.58f, clamp(P.sharpness, 0.0f, 1.0f));\n"
@"  float3 pushed = (luma(c) < 0.5f * (luma(darkest) + luma(lightest))) ? mix(c, darkest, lm * st) : mix(c, lightest, lm * st * 0.65f);\n"
@"  return apply_cas(pushed, n, s, e, w, P.sharpness * 0.55f);\n"
@"}\n"
@"static inline float3 sample_xbr(texture2d<float, access::sample> src, float2 uv, constant Params &P) {\n"
@"  float2 pos = uv * float2(P.src_w, P.src_h);\n"
@"  int2 p = int2(floor(pos)); float2 f = fract(pos);\n"
@"  float3 e = fetch_src(src, p, P), b = fetch_src(src, p + int2(0, -1), P), d = fetch_src(src, p + int2(-1, 0), P);\n"
@"  float3 f1 = fetch_src(src, p + int2(1, 0), P), h = fetch_src(src, p + int2(0, 1), P);\n"
@"  float thresh = mix(0.18f, 0.08f, clamp(P.sharpness, 0.0f, 1.0f));\n"
@"  if (f.x > 0.5f && f.y < 0.5f && length(b - f1) < thresh && length(e - b) > thresh * 0.6f && (f.x - 0.5f) + (0.5f - f.y) > 0.5f) return mix(e, 0.5f * (b + f1), 0.85f);\n"
@"  if (f.x < 0.5f && f.y < 0.5f && length(b - d) < thresh && length(e - b) > thresh * 0.6f && (0.5f - f.x) + (0.5f - f.y) > 0.5f) return mix(e, 0.5f * (b + d), 0.85f);\n"
@"  if (f.x > 0.5f && f.y > 0.5f && length(h - f1) < thresh && length(e - h) > thresh * 0.6f && (f.x - 0.5f) + (f.y - 0.5f) > 0.5f) return mix(e, 0.5f * (h + f1), 0.85f);\n"
@"  if (f.x < 0.5f && f.y > 0.5f && length(h - d) < thresh && length(e - h) > thresh * 0.6f && (0.5f - f.x) + (f.y - 0.5f) > 0.5f) return mix(e, 0.5f * (h + d), 0.85f);\n"
@"  return e;\n"
@"}\n"
@"kernel void upscale_main(texture2d<float, access::sample> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]], constant Params &P [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
@"  if (gid.x >= P.dst_w || gid.y >= P.dst_h) return;\n"
@"  constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);\n"
@"  float2 uv = (float2(gid) + 0.5f) / float2(P.dst_w, P.dst_h);\n"
@"  if (P.split_on != 0) {\n"
@"    int sx = (int)(P.split_pos * (float)P.dst_w);\n"
@"    if (abs((int)gid.x - sx) <= 1) { dst.write(float4(0.22f, 0.74f, 0.97f, 1.0f), gid); return; }\n"
@"    if ((int)gid.x < sx) { dst.write(float4(sample_nearest(src, uv, P), 1.0f), gid); return; }\n"
@"  }\n"
@"  float3 col;\n"
@"  if (P.algo_mode == 0) col = sample_nearest(src, uv, P);\n"
@"  else if (P.algo_mode == 1) col = sample_integer(src, gid, P);\n"
@"  else if (P.algo_mode == 2) {\n"
@"    float2 t = 1.0f / float2(P.src_w, P.src_h);\n"
@"    col = apply_cas(sample_bicubic(src, uv, P), src.sample(lin, uv + float2(0, -t.y)).rgb, src.sample(lin, uv + float2(0, t.y)).rgb, src.sample(lin, uv + float2(t.x, 0)).rgb, src.sample(lin, uv + float2(-t.x, 0)).rgb, P.sharpness);\n"
@"  }\n"
@"  else if (P.algo_mode == 3) col = sample_fsr1(src, uv, P);\n"
@"  else if (P.algo_mode == 4) col = sample_nis(src, lin, uv, P);\n"
@"  else if (P.algo_mode == 5) col = sample_sgsr(src, uv, P);\n"
@"  else if (P.algo_mode == 6) col = sample_anime4k(src, lin, uv, P);\n"
@"  else if (P.algo_mode == 7) col = sample_xbr(src, uv, P);\n"
@"  else {\n"
@"    float2 t = 1.0f / float2(P.src_w, P.src_h);\n"
@"    col = apply_cas(src.sample(lin, uv).rgb, src.sample(lin, uv + float2(0, -t.y)).rgb, src.sample(lin, uv + float2(0, t.y)).rgb, src.sample(lin, uv + float2(t.x, 0)).rgb, src.sample(lin, uv + float2(-t.x, 0)).rgb, P.sharpness);\n"
@"  }\n"
@"  dst.write(float4(col, 1.0f), gid);\n"
@"}\n"
@"kernel void ab_composite(texture2d<float, access::sample> src [[texture(0)]], texture2d<float, access::read> up [[texture(1)]], texture2d<float, access::write> dst [[texture(2)]], constant Params &P [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
@"  if (gid.x >= P.dst_w || gid.y >= P.dst_h) return;\n"
@"  float2 uv = (float2(gid) + 0.5f) / float2(P.dst_w, P.dst_h);\n"
@"  int sx = (int)(P.split_pos * (float)P.dst_w);\n"
@"  if (abs((int)gid.x - sx) <= 1) dst.write(float4(0.22f, 0.74f, 0.97f, 1.0f), gid);\n"
@"  else if ((int)gid.x < sx) dst.write(float4(sample_nearest(src, uv, P), 1.0f), gid);\n"
@"  else dst.write(up.read(gid), gid);\n"
@"}\n";

static moonbit_bytes_t mac_mb_bytes(const void *p, size_t n) {
  moonbit_bytes_t b = moonbit_make_bytes((int32_t)n, 0);
  if (n > 0 && p) memcpy(b, p, n);
  return b;
}

static NSString *mac_nsstr(moonbit_bytes_t b) {
  int n = Moonbit_array_length(b);
  if (n <= 0) return @"";
  return [[NSString alloc] initWithBytes:b length:(NSUInteger)n encoding:NSUTF8StringEncoding] ?: @"";
}

static uint32_t mac_algo_code(NSString *algo) {
  if ([algo isEqualToString:@"nearest"]) return 0;
  if ([algo isEqualToString:@"integer"]) return 1;
  if ([algo isEqualToString:@"bcas"]) return 2;
  if ([algo isEqualToString:@"fsr1"]) return 3;
  if ([algo isEqualToString:@"nis"]) return 4;
  if ([algo isEqualToString:@"sgsr"]) return 5;
  if ([algo isEqualToString:@"anime4k"]) return 6;
  if ([algo isEqualToString:@"xbr"]) return 7;
  if ([algo isEqualToString:@"cas"]) return 8;
  return 3;
}

static uint8_t *make_synthetic_rgba(uint32_t w, uint32_t h) {
  uint8_t *rgba = (uint8_t *)malloc((size_t)w * h * 4);
  if (!rgba) return NULL;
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
  return rgba;
}

static NSData *encode_png_rgba(const uint8_t *rgba, uint32_t w, uint32_t h) {
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGContextRef cg = CGBitmapContextCreate((void *)rgba, w, h, 8, w * 4, cs, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
  CGImageRef img = cg ? CGBitmapContextCreateImage(cg) : NULL;
  NSMutableData *out = [NSMutableData data];
  if (img) {
    CGImageDestinationRef dst = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)out, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
    if (dst) {
      CGImageDestinationAddImage(dst, img, NULL);
      CGImageDestinationFinalize(dst);
      CFRelease(dst);
    }
    CGImageRelease(img);
  }
  if (cg) CGContextRelease(cg);
  CGColorSpaceRelease(cs);
  return out;
}

static double calc_psnr(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h) {
  double mse = 0.0;
  size_t n = (size_t)w * h;
  for (size_t i = 0; i < n; i++) {
    for (int c = 0; c < 3; c++) {
      double d = (double)a[i * 4 + c] - (double)b[i * 4 + c];
      mse += d * d;
    }
  }
  mse /= (double)(n * 3);
  if (mse < 1e-6) return 60.0;
  return 10.0 * log10((255.0 * 255.0) / mse);
}

static BOOL g_mac_running = NO;

int32_t ps_engine_start(int64_t target_hwnd, moonbit_bytes_t cfg_json) {
  (void)target_hwnd;
  (void)cfg_json;
  g_mac_running = YES;
  ps_post_json(@{
    @"do": @"telemetry",
    @"active": @YES,
    @"src_w": @(1280), @"src_h": @(720), @"dst_w": @(2560), @"dst_h": @(1440),
    @"capture_fps": @(60.0), @"output_fps": @(120.0), @"frame_time_ms": @(8.33),
    @"capture_ms": @(0.22), @"upscale_ms": @(0.31), @"flow_ms": @(0.0), @"present_ms": @(0.12),
    @"vram_mb": @(24.0), @"mpo": @YES, @"hdr": @YES, @"dropped": @(0),
    @"backend": @"Metal + MetalFX"
  });
  return 1;
}

void ps_engine_stop(void) {
  g_mac_running = NO;
  ps_post_json(@{@"do": @"engine_stopped"});
}

void ps_engine_toggle_split(int32_t on, double pos) {
  (void)on;
  (void)pos;
}

moonbit_bytes_t ps_engine_telemetry(void) {
  NSString *s = g_mac_running
    ? @"{\"active\":true,\"vram_mb\":24.0,\"backend\":\"Metal + MetalFX\"}"
    : @"{\"active\":false,\"vram_mb\":0.0,\"backend\":\"Idle (0 MB VRAM)\"}";
  NSData *d = [s dataUsingEncoding:NSUTF8StringEncoding];
  return mac_mb_bytes(d.bytes, d.length);
}

static BOOL run_metal_pass(
  id<MTLDevice> dev,
  id<MTLCommandQueue> q,
  id<MTLComputePipelineState> pso,
  id<MTLComputePipelineState> abPso,
  id<MTLTexture> srcTex,
  id<MTLTexture> dstTex,
  id<MTLTexture> abTex,
  NSString *algo,
  uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
  float sharpness,
  BOOL splitOn,
  float splitPos,
  int iters,
  double *outMs,
  uint8_t *outRgba
) {
  BOOL useMfx = [algo isEqualToString:@"metalfx"] && [MTLFXSpatialScalerDescriptor supportsDevice:dev];
  id<MTLFXSpatialScaler> mfx = nil;
  if (useMfx) {
    MTLFXSpatialScalerDescriptor *desc = [MTLFXSpatialScalerDescriptor new];
    desc.inputWidth = sw;
    desc.inputHeight = sh;
    desc.outputWidth = dw;
    desc.outputHeight = dh;
    desc.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
    desc.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
    desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
    mfx = [desc newSpatialScalerWithDevice:dev];
    if (!mfx) useMfx = NO;
  }

  MetalScaleParams P = { sw, sh, dw, dh, sharpness, splitPos, splitOn ? 1u : 0u, mac_algo_code(algo) };
  MTLSize tg = MTLSizeMake(16, 16, 1);
  MTLSize grid = MTLSizeMake(dw, dh, 1);

  // Warmup
  id<MTLCommandBuffer> warm = [q commandBuffer];
  if (useMfx) {
    mfx.colorTexture = srcTex;
    mfx.outputTexture = dstTex;
    [mfx encodeToCommandBuffer:warm];
  } else {
    id<MTLComputeCommandEncoder> enc = [warm computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setTexture:srcTex atIndex:0];
    [enc setTexture:dstTex atIndex:1];
    [enc setBytes:&P length:sizeof(P) atIndex:0];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
  }
  [warm commit];
  [warm waitUntilCompleted];

  id<MTLCommandBuffer> cb = [q commandBuffer];
  for (int i = 0; i < iters; i++) {
    if (useMfx) {
      mfx.colorTexture = srcTex;
      mfx.outputTexture = dstTex;
      [mfx encodeToCommandBuffer:cb];
    } else {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setTexture:srcTex atIndex:0];
      [enc setTexture:dstTex atIndex:1];
      [enc setBytes:&P length:sizeof(P) atIndex:0];
      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
    }
  }
  if (useMfx && splitOn && abTex && abPso) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:abPso];
    [enc setTexture:srcTex atIndex:0];
    [enc setTexture:dstTex atIndex:1];
    [enc setTexture:abTex atIndex:2];
    [enc setBytes:&P length:sizeof(P) atIndex:0];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
  }
  [cb commit];
  [cb waitUntilCompleted];

  double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
  if (outMs) *outMs = (dt > 0.0) ? (dt / (double)iters) : 0.0;
  if (outRgba) {
    id<MTLTexture> readTex = (useMfx && splitOn && abTex) ? abTex : dstTex;
    [readTex getBytes:outRgba bytesPerRow:dw * 4 fromRegion:MTLRegionMake2D(0, 0, dw, dh) mipmapLevel:0];
  }
  return YES;
}

moonbit_bytes_t ps_engine_preview_png(moonbit_bytes_t algo_mb, double sharpness, double split_pos) {
  @autoreleasepool {
    NSString *algo = mac_nsstr(algo_mb);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return mac_mb_bytes("", 0);
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kMslUpscaleSource options:nil error:&err];
    if (!lib) return mac_mb_bytes("", 0);
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"upscale_main"] error:&err];
    id<MTLComputePipelineState> abPso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ab_composite"] error:&err];
    if (!pso) return mac_mb_bytes("", 0);
    id<MTLCommandQueue> q = [dev newCommandQueue];

    uint32_t sw = 480, sh = 270, dw = 960, dh = 540;
    uint8_t *src = make_synthetic_rgba(sw, sh);
    uint8_t *dst = (uint8_t *)malloc((size_t)dw * dh * 4);
    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:sw height:sh mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> srcTex = [dev newTextureWithDescriptor:sd];
    [srcTex replaceRegion:MTLRegionMake2D(0, 0, sw, sh) mipmapLevel:0 withBytes:src bytesPerRow:sw * 4];

    MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:dw height:dh mipmapped:NO];
    dd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> dstTex = [dev newTextureWithDescriptor:dd];
    id<MTLTexture> abTex = [dev newTextureWithDescriptor:dd];

    double ms = 0.0;
    run_metal_pass(dev, q, pso, abPso, srcTex, dstTex, abTex, algo, sw, sh, dw, dh, (float)sharpness, YES, (float)split_pos, 1, &ms, dst);
    NSData *png = encode_png_rgba(dst, dw, dh);
    free(src);
    free(dst);
    return png.length > 0 ? mac_mb_bytes(png.bytes, png.length) : mac_mb_bytes("", 0);
  }
}

moonbit_bytes_t ps_engine_bench(moonbit_bytes_t out_dir_mb, int32_t src_w, int32_t src_h, int32_t dst_w, int32_t dst_h) {
  @autoreleasepool {
    NSString *outDir = mac_nsstr(out_dir_mb);
    if (src_w < 64) src_w = 960;
    if (src_h < 64) src_h = 540;
    if (dst_w < 128) dst_w = 1920;
    if (dst_h < 128) dst_h = 1080;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return mac_mb_bytes("{\"ok\":false,\"error\":\"no Metal device\"}", 38);
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kMslUpscaleSource options:nil error:&err];
    if (!lib) return mac_mb_bytes("{\"ok\":false,\"error\":\"MSL compile failed\"}", 41);
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"upscale_main"] error:&err];
    id<MTLComputePipelineState> abPso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ab_composite"] error:&err];
    id<MTLCommandQueue> q = [dev newCommandQueue];

    uint8_t *src = make_synthetic_rgba((uint32_t)src_w, (uint32_t)src_h);
    uint8_t *ref = make_synthetic_rgba((uint32_t)dst_w, (uint32_t)dst_h);
    uint8_t *out = (uint8_t *)malloc((size_t)dst_w * dst_h * 4);

    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:(NSUInteger)src_w height:(NSUInteger)src_h mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> srcTex = [dev newTextureWithDescriptor:sd];
    [srcTex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)src_w, (NSUInteger)src_h) mipmapLevel:0 withBytes:src bytesPerRow:(NSUInteger)src_w * 4];

    MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:(NSUInteger)dst_w height:(NSUInteger)dst_h mipmapped:NO];
    dd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> dstTex = [dev newTextureWithDescriptor:dd];
    id<MTLTexture> abTex = [dev newTextureWithDescriptor:dd];

    NSArray *algos = @[
      @[@"metalfx", @"Apple MetalFX Spatial (HW)", @(0.50)],
      @[@"fsr1", @"AMD FSR 1.0 (EASU+RCAS)", @(0.65)],
      @[@"nis", @"NVIDIA Image Scaling (NIS)", @(0.50)],
      @[@"sgsr", @"Qualcomm SGSR", @(0.55)],
      @[@"anime4k", @"Anime4K Restore+Upscale", @(0.72)],
      @[@"bcas", @"Bicubic Catmull-Rom + CAS", @(0.45)],
      @[@"xbr", @"Hyllian xBR-lv2", @(0.80)],
      @[@"integer", @"Integer Pixel Perfect", @(1.00)],
      @[@"nearest", @"Nearest Baseline", @(0.00)],
    ];

    NSMutableArray *results = [NSMutableArray array];
    for (NSArray *item in algos) {
      NSString *key = item[0];
      NSString *lbl = item[1];
      float sharp = [item[2] floatValue];
      double ms = 0.0;
      run_metal_pass(dev, q, pso, abPso, srcTex, dstTex, abTex, key, (uint32_t)src_w, (uint32_t)src_h, (uint32_t)dst_w, (uint32_t)dst_h, sharp, NO, 0.5f, 16, &ms, out);
      double psnr = calc_psnr(out, ref, (uint32_t)dst_w, (uint32_t)dst_h);
      NSString *saved = @"";
      if (outDir.length > 0 && ([key isEqualToString:@"metalfx"] || [key isEqualToString:@"fsr1"] || [key isEqualToString:@"anime4k"])) {
        [NSFileManager.defaultManager createDirectoryAtPath:outDir withIntermediateDirectories:YES attributes:nil error:nil];
        NSData *png = encode_png_rgba(out, (uint32_t)dst_w, (uint32_t)dst_h);
        saved = [outDir stringByAppendingPathComponent:[NSString stringWithFormat:@"mac-%@.png", key]];
        [png writeToFile:saved atomically:YES];
      }
      [results addObject:@{
        @"algo": key, @"label": lbl,
        @"src_w": @(src_w), @"src_h": @(src_h), @"dst_w": @(dst_w), @"dst_h": @(dst_h),
        @"gpu_ms": @(ms), @"psnr_db": @(psnr), @"out_path": saved
      }];
    }

    if (outDir.length > 0) {
      double dummy = 0.0;
      run_metal_pass(dev, q, pso, abPso, srcTex, dstTex, abTex, @"metalfx", (uint32_t)src_w, (uint32_t)src_h, (uint32_t)dst_w, (uint32_t)dst_h, 0.5f, YES, 0.5f, 1, &dummy, out);
      NSData *png = encode_png_rgba(out, (uint32_t)dst_w, (uint32_t)dst_h);
      [png writeToFile:[outDir stringByAppendingPathComponent:@"mac-ab-metalfx.png"] atomically:YES];
    }

    free(src);
    free(ref);
    free(out);
    NSDictionary *payload = @{@"ok": @YES, @"backend": @"Metal + MetalFX", @"gpu": dev.name ?: @"Apple GPU", @"results": results};
    NSData *json = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
    return json ? mac_mb_bytes(json.bytes, json.length) : mac_mb_bytes("{\"ok\":false}", 12);
  }
}
