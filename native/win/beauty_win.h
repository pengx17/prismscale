#pragma once

#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ort/onnxruntime_c_api.h"

namespace ps_beauty {

static constexpr uint32_t kMaxFaces = 8u;

template <typename T>
static inline T ps_max(T a, T b) { return a > b ? a : b; }
template <typename T>
static inline T ps_min(T a, T b) { return a < b ? a : b; }

using Microsoft::WRL::ComPtr;

struct BeautySettings {
  std::string mode = "off";
  float smooth = 0.0f;
  float detail = 0.65f;
  float bright = 0.0f;
  float cool_pink = 0.0f;
  float dark_circle = 0.0f;
  float nasolabial = 0.0f;
  float slim = 0.0f;
  float slim_cheek = 0.0f;
  float slim_nose = 0.0f;
  float eye = 0.0f;
  float aegyo_sal = 0.0f;
  float iris_bright = 0.0f;
  float lip_tint = 0.0f;
  float contour = 0.0f;
  float clarity = 0.0f;
  float blush = 0.0f;
  float blemish = 0.0f;

  static BeautySettings from_preset(const std::string &m) {
    BeautySettings b;
    b.mode = m;
    if (m == "lv1") {
      b.smooth = 0.28f; b.detail = 0.78f; b.bright = 0.16f; b.cool_pink = 0.08f;
      b.dark_circle = 0.35f; b.nasolabial = 0.20f;
      b.slim = 0.08f; b.slim_cheek = 0.04f; b.slim_nose = 0.00f;
      b.eye = 0.08f; b.aegyo_sal = 0.05f; b.iris_bright = 0.16f; b.lip_tint = 0.10f;
      b.contour = 0.16f; b.clarity = 0.18f; b.blush = 0.00f; b.blemish = 0.40f;
    } else if (m == "lv2" || m == "natural") {
      b.mode = "lv2";
      b.smooth = 0.48f; b.detail = 0.68f; b.bright = 0.30f; b.cool_pink = 0.22f;
      b.dark_circle = 0.55f; b.nasolabial = 0.35f;
      b.slim = 0.20f; b.slim_cheek = 0.12f; b.slim_nose = 0.10f;
      b.eye = 0.16f; b.aegyo_sal = 0.18f; b.iris_bright = 0.32f; b.lip_tint = 0.24f;
      b.contour = 0.34f; b.clarity = 0.30f; b.blush = 0.12f; b.blemish = 0.65f;
    } else if (m == "lv3") {
      b.smooth = 0.66f; b.detail = 0.58f; b.bright = 0.44f; b.cool_pink = 0.34f;
      b.dark_circle = 0.72f; b.nasolabial = 0.52f;
      b.slim = 0.34f; b.slim_cheek = 0.24f; b.slim_nose = 0.20f;
      b.eye = 0.26f; b.aegyo_sal = 0.32f; b.iris_bright = 0.46f; b.lip_tint = 0.36f;
      b.contour = 0.50f; b.clarity = 0.38f; b.blush = 0.22f; b.blemish = 0.80f;
    } else if (m == "lv4" || m == "studio") {
      b.mode = "lv4";
      b.smooth = 0.80f; b.detail = 0.48f; b.bright = 0.56f; b.cool_pink = 0.46f;
      b.dark_circle = 0.86f; b.nasolabial = 0.68f;
      b.slim = 0.48f; b.slim_cheek = 0.34f; b.slim_nose = 0.30f;
      b.eye = 0.36f; b.aegyo_sal = 0.44f; b.iris_bright = 0.58f; b.lip_tint = 0.48f;
      b.contour = 0.64f; b.clarity = 0.44f; b.blush = 0.30f; b.blemish = 0.92f;
    } else if (m == "custom") {
      b.mode = "custom";
    } else {
      b.mode = "off";
    }
    return b;
  }

  bool enabled() const {
    return mode != "off" && mode != "lv0" &&
           (smooth > 0.005f || slim > 0.005f || eye > 0.005f || bright > 0.005f ||
            cool_pink > 0.005f || dark_circle > 0.005f || lip_tint > 0.005f ||
            contour > 0.005f || clarity > 0.005f || blush > 0.005f || blemish > 0.005f);
  }
};

struct OrtDmlApiMin {
  OrtStatus *(ORT_API_CALL *SessionOptionsAppendExecutionProvider_DML)(OrtSessionOptions *options, int device_id);
};

struct Float2 {
  float x;
  float y;
};

struct Float4 {
  float x;
  float y;
  float z;
  float w;
};

struct FaceGpuUniform {
  Float4 active_and_center;
  Float4 axis_and_scale;
  Float4 aabb;
  Float4 eye_l;
  Float4 eye_r;
  Float4 iris_l;
  Float4 iris_r;
  Float4 brow_l;
  Float4 brow_r;
  Float4 lip_outer;
  Float4 lip_inner;
  Float4 nose_wing_l;
  Float4 nose_wing_r;
  Float4 dark_l;
  Float4 dark_r;
  Float4 naso_l;
  Float4 naso_r;
  Float4 aegyo_l;
  Float4 aegyo_r;
  Float4 nose_bridge;
  Float4 cheek_l_hi;
  Float4 cheek_r_hi;
  Float4 forehead_hi;
  Float4 mouth_corners;
  Float4 lip_poly[6];
  Float4 mouth_poly[4];
  Float4 warp_src[8];
  Float4 warp_dst[8];
  Float4 oval[12];
};

struct BeautyConstantBuffer {
  uint32_t width;
  uint32_t height;
  uint32_t face_count;
  uint32_t split_on;
  uint32_t half_w;
  uint32_t half_h;
  uint32_t roi_x;
  uint32_t roi_y;
  uint32_t roi_w;
  uint32_t roi_h;
  uint32_t hroi_x;
  uint32_t hroi_y;
  uint32_t hroi_w;
  uint32_t hroi_h;
  uint32_t warp_full;
  uint32_t pad_u0;
  Float4 roi_uv;
  Float4 hroi_uv;
  float split_pos;
  float smooth;
  float detail;
  float bright;
  float cool_pink;
  float dark_circle;
  float nasolabial;
  float lip_tint;
  float slim_jaw;
  float slim_cheek;
  float slim_nose;
  float eye;
  float aegyo_sal;
  float iris_bright;
  float hdr_scale;
  float contour;
  float clarity;
  float blush;
  float blemish;
  float pad_f0;
  FaceGpuUniform faces[kMaxFaces];
};

struct DetectedFace {
  float score = 0.0f;
  float lm[478][2] = {};
  int lm_count = 0;
};

struct OneEuro1D {
  bool init = false;
  float x_prev = 0.0f;
  float dx_prev = 0.0f;

  static float alpha(float cutoff, float dt) {
    float tau = 1.0f / (6.2831853f * cutoff);
    return 1.0f / (1.0f + tau / ps_max(dt, 1e-4f));
  }

  float filter(float x, float dt, float min_cutoff = 2.8f, float beta = 28.0f, float d_cutoff = 1.0f) {
    if (!init) {
      init = true;
      x_prev = x;
      dx_prev = 0.0f;
      return x;
    }
    float dx = (x - x_prev) / ps_max(dt, 1e-4f);
    float ad = alpha(d_cutoff, dt);
    float dx_hat = ad * dx + (1.0f - ad) * dx_prev;
    float cutoff = min_cutoff + beta * fabsf(dx_hat);
    float a = alpha(cutoff, dt);
    float x_hat = a * x + (1.0f - a) * x_prev;
    x_prev = x_hat;
    dx_prev = dx_hat;
    return x_hat;
  }

  void reset() {
    init = false;
    x_prev = 0.0f;
    dx_prev = 0.0f;
  }
};

struct FaceOneEuroState {
  bool active = false;
  float cx = 0.0f, cy = 0.0f;
  int stale_frames = 0;
  OneEuro1D fx[478];
  OneEuro1D fy[478];

  void reset() {
    active = false;
    stale_frames = 0;
    for (int i = 0; i < 478; i++) {
      fx[i].reset();
      fy[i].reset();
    }
  }
};

static inline float ps_b_sigmoid(float x) {
  if (x >= 0.0f) {
    float z = expf(-x);
    return 1.0f / (1.0f + z);
  }
  float z = expf(x);
  return z / (1.0f + z);
}

static inline void sample_rgb3_bilinear(
  const uint8_t *rgba, uint32_t w, uint32_t h, float x, float y,
  float &out_r, float &out_g, float &out_b
) {
  int iw = (int)w, ih = (int)h;
  if (x < -0.5f || y < -0.5f || x > (float)iw - 0.5f || y > (float)ih - 0.5f) {
    out_r = 0.0f; out_g = 0.0f; out_b = 0.0f;
    return;
  }
  int x0 = (int)floorf(x);
  int y0 = (int)floorf(y);
  float fx = x - (float)x0;
  float fy = y - (float)y0;
  float w00 = (1.0f - fx) * (1.0f - fy);
  float w10 = fx * (1.0f - fy);
  float w01 = (1.0f - fx) * fy;
  float w11 = fx * fy;
  if (x0 >= 0 && y0 >= 0 && x0 + 1 < iw && y0 + 1 < ih) {
    const uint8_t *p0 = rgba + ((size_t)y0 * w + (size_t)x0) * 4;
    const uint8_t *p1 = p0 + (size_t)w * 4;
    out_r = p0[0] * w00 + p0[4] * w10 + p1[0] * w01 + p1[4] * w11;
    out_g = p0[1] * w00 + p0[5] * w10 + p1[1] * w01 + p1[5] * w11;
    out_b = p0[2] * w00 + p0[6] * w10 + p1[2] * w01 + p1[6] * w11;
    return;
  }
  float r = 0.0f, g = 0.0f, b = 0.0f;
  auto acc = [&](int px, int py, float wt) {
    if (px >= 0 && py >= 0 && px < iw && py < ih) {
      const uint8_t *p = rgba + ((size_t)py * w + (size_t)px) * 4;
      r += p[0] * wt;
      g += p[1] * wt;
      b += p[2] * wt;
    }
  };
  acc(x0, y0, w00);
  acc(x0 + 1, y0, w10);
  acc(x0, y0 + 1, w01);
  acc(x0 + 1, y0 + 1, w11);
  out_r = r; out_g = g; out_b = b;
}

static inline void build_face_gpu_uniform(const DetectedFace &f, uint32_t img_w, uint32_t img_h, FaceGpuUniform &u) {
  memset(&u, 0, sizeof(u));
  if (f.lm_count < 468) return;
  float asp = (img_h > 0) ? ((float)img_w / (float)img_h) : (16.0f / 9.0f);

  auto pt = [&](int idx) -> Float2 {
    if (idx < 0 || idx >= f.lm_count) return { 0.5f, 0.5f };
    return { f.lm[idx][0], f.lm[idx][1] };
  };
  auto dist_asp = [&](Float2 a, Float2 b) -> float {
    float dx = (a.x - b.x) * asp;
    float dy = a.y - b.y;
    return sqrtf(dx * dx + dy * dy);
  };

  Float2 forehead = pt(10);
  Float2 chin = pt(152);
  Float2 cheek_l = pt(234);
  Float2 cheek_r = pt(454);
  Float2 nose_tip = pt(1);
  Float2 nose_mid = pt(2);
  Float2 nasion = pt(168);
  Float2 eye_lo = pt(33);
  Float2 eye_li = pt(133);
  Float2 eye_lt = pt(159);
  Float2 eye_lb = pt(145);
  Float2 eye_ri = pt(362);
  Float2 eye_ro = pt(263);
  Float2 eye_rt = pt(386);
  Float2 eye_rb = pt(374);

  Float2 el_c = { 0.5f * (eye_lo.x + eye_li.x), 0.5f * (eye_lt.y + eye_lb.y) };
  Float2 er_c = { 0.5f * (eye_ri.x + eye_ro.x), 0.5f * (eye_rt.y + eye_rb.y) };
  float el_rx = ps_max(0.006f, 0.58f * dist_asp(eye_lo, eye_li));
  float el_ry = ps_max(0.004f, 0.78f * dist_asp(eye_lt, eye_lb));
  float er_rx = ps_max(0.006f, 0.58f * dist_asp(eye_ri, eye_ro));
  float er_ry = ps_max(0.004f, 0.78f * dist_asp(eye_rt, eye_rb));

  Float2 fc = { 0.5f * (cheek_l.x + cheek_r.x), 0.5f * (forehead.y + chin.y) };
  float face_w = ps_max(0.025f, dist_asp(cheek_l, cheek_r));
  float face_h = ps_max(0.032f, dist_asp(forehead, chin));
  float fsz = ps_max(face_w, face_h);
  float ax_x = (er_c.x - el_c.x) * asp;
  float ax_y = er_c.y - el_c.y;
  float alen = sqrtf(ax_x * ax_x + ax_y * ax_y);
  if (alen > 1e-5f) { ax_x /= alen; ax_y /= alen; }
  else { ax_x = 1.0f; ax_y = 0.0f; }

  u.active_and_center = { 1.0f, fc.x, fc.y, fsz };
  u.axis_and_scale = { ax_x, ax_y, asp, face_w };

  static const int kOval24[24] = {
    10, 338, 297, 332, 284, 389, 454, 323, 361, 397, 379, 400,
    152, 148, 176, 150, 172, 132, 234, 162, 54, 103, 67, 109
  };
  float min_u = 1.0f, min_v = 1.0f, max_u = 0.0f, max_v = 0.0f;
  for (int i = 0; i < 12; i++) {
    Float2 p0 = pt(kOval24[i * 2 + 0]);
    Float2 p1 = pt(kOval24[i * 2 + 1]);
    u.oval[i] = { p0.x, p0.y, p1.x, p1.y };
    min_u = ps_min(min_u, ps_min(p0.x, p1.x));
    max_u = ps_max(max_u, ps_max(p0.x, p1.x));
    min_v = ps_min(min_v, ps_min(p0.y, p1.y));
    max_v = ps_max(max_v, ps_max(p0.y, p1.y));
  }
  float pad_u = (fsz * 0.24f) / ps_max(asp, 0.25f);
  float pad_v_top = fsz * 0.22f;
  float pad_v_bot = fsz * 0.62f;
  u.aabb = {
    ps_max(0.0f, min_u - pad_u),
    ps_max(0.0f, min_v - pad_v_top),
    ps_min(1.0f, max_u + pad_u),
    ps_min(1.0f, ps_max(max_v + fsz * 0.24f, fc.y + fsz * 0.62f + pad_v_bot * 0.55f))
  };

  u.eye_l = { el_c.x, el_c.y, el_rx, el_ry };
  u.eye_r = { er_c.x, er_c.y, er_rx, er_ry };

  if (f.lm_count >= 478) {
    Float2 il = pt(468);
    float il_r = 0.25f * (dist_asp(il, pt(469)) + dist_asp(il, pt(470)) + dist_asp(il, pt(471)) + dist_asp(il, pt(472)));
    Float2 ir = pt(473);
    float ir_r = 0.25f * (dist_asp(ir, pt(474)) + dist_asp(ir, pt(475)) + dist_asp(ir, pt(476)) + dist_asp(ir, pt(477)));
    u.iris_l = { il.x, il.y, ps_max(0.003f, il_r), el_rx * 1.65f };
    u.iris_r = { ir.x, ir.y, ps_max(0.003f, ir_r), er_rx * 1.65f };
  } else {
    u.iris_l = { el_c.x, el_c.y, el_rx * 0.36f, el_rx * 1.65f };
    u.iris_r = { er_c.x, er_c.y, er_rx * 0.36f, er_rx * 1.65f };
  }

  Float2 bl0 = pt(70), bl1 = pt(105), bl2 = pt(107), bl3 = pt(52);
  Float2 br0 = pt(336), br1 = pt(334), br2 = pt(300), br3 = pt(282);
  u.brow_l = { 0.25f * (bl0.x + bl1.x + bl2.x + bl3.x), 0.25f * (bl0.y + bl1.y + bl2.y + bl3.y), ps_max(0.010f, 0.68f * dist_asp(bl0, bl2)), ps_max(0.006f, face_h * 0.062f) };
  u.brow_r = { 0.25f * (br0.x + br1.x + br2.x + br3.x), 0.25f * (br0.y + br1.y + br2.y + br3.y), ps_max(0.010f, 0.68f * dist_asp(br0, br2)), ps_max(0.006f, face_h * 0.062f) };

  Float2 ml = pt(61), mr = pt(291), mu = pt(0), md = pt(17), miu = pt(13), mid = pt(14);
  u.lip_outer = { 0.5f * (ml.x + mr.x), 0.5f * (mu.y + md.y), ps_max(0.008f, 0.54f * dist_asp(ml, mr)), ps_max(0.005f, 0.60f * dist_asp(mu, md)) };
  u.lip_inner = { 0.5f * (ml.x + mr.x), 0.5f * (miu.y + mid.y), ps_max(0.005f, 0.42f * dist_asp(ml, mr)), dist_asp(miu, mid) * 0.5f };
  u.mouth_corners = { ml.x, ml.y, mr.x, mr.y };

  static const int kLipOuter12[12] = { 61, 91, 84, 17, 314, 321, 291, 270, 267, 0, 37, 40 };
  for (int i = 0; i < 6; i++) {
    Float2 p0 = pt(kLipOuter12[i * 2 + 0]);
    Float2 p1 = pt(kLipOuter12[i * 2 + 1]);
    u.lip_poly[i] = { p0.x, p0.y, p1.x, p1.y };
  }
  static const int kMouthInner8[8] = { 78, 88, 14, 318, 308, 311, 13, 81 };
  for (int i = 0; i < 4; i++) {
    Float2 p0 = pt(kMouthInner8[i * 2 + 0]);
    Float2 p1 = pt(kMouthInner8[i * 2 + 1]);
    u.mouth_poly[i] = { p0.x, p0.y, p1.x, p1.y };
  }

  Float2 nwl = pt(129), nwr = pt(358);
  u.nose_wing_l = { nwl.x, nwl.y, nose_tip.x, nose_tip.y };
  u.nose_wing_r = { nwr.x, nwr.y, face_w * 0.24f, face_h * 0.16f };
  u.nose_bridge = { nasion.x, nasion.y, nose_tip.x, nose_tip.y };

  Float2 uel = { 0.5f * (eye_lb.x + pt(111).x), eye_lb.y + (pt(111).y - eye_lb.y) * 0.48f };
  Float2 uer = { 0.5f * (eye_rb.x + pt(340).x), eye_rb.y + (pt(340).y - eye_rb.y) * 0.48f };
  u.dark_l = { uel.x, uel.y, el_rx * 1.15f, ps_max(0.005f, face_h * 0.055f) };
  u.dark_r = { uer.x, uer.y, er_rx * 1.15f, ps_max(0.005f, face_h * 0.055f) };

  Float2 nfl = { 0.5f * (pt(205).x + ml.x) * 0.5f + 0.5f * pt(206).x, 0.5f * (nwl.y + ml.y) };
  Float2 nfr = { 0.5f * (pt(425).x + mr.x) * 0.5f + 0.5f * pt(426).x, 0.5f * (nwr.y + mr.y) };
  u.naso_l = { nfl.x, nfl.y, ps_max(0.006f, face_w * 0.11f), ps_max(0.010f, face_h * 0.095f) };
  u.naso_r = { nfr.x, nfr.y, ps_max(0.006f, face_w * 0.11f), ps_max(0.010f, face_h * 0.095f) };

  Float2 agl = { el_c.x, eye_lb.y + ps_max(0.0025f, el_ry * 0.62f) };
  Float2 agr = { er_c.x, eye_rb.y + ps_max(0.0025f, er_ry * 0.62f) };
  u.aegyo_l = { agl.x, agl.y, el_rx * 0.92f, ps_max(0.0025f, el_ry * 0.45f) };
  u.aegyo_r = { agr.x, agr.y, er_rx * 0.92f, ps_max(0.0025f, er_ry * 0.45f) };

  Float2 ckl = { 0.5f * (pt(50).x + pt(123).x), 0.5f * (pt(50).y + pt(118).y) };
  Float2 ckr = { 0.5f * (pt(280).x + pt(352).x), 0.5f * (pt(280).y + pt(347).y) };
  u.cheek_l_hi = { ckl.x, ckl.y, ps_max(0.010f, face_w * 0.21f), ps_max(0.009f, face_h * 0.14f) };
  u.cheek_r_hi = { ckr.x, ckr.y, ps_max(0.010f, face_w * 0.21f), ps_max(0.009f, face_h * 0.14f) };

  Float2 fhc = { pt(151).x, 0.55f * pt(151).y + 0.45f * pt(9).y };
  u.forehead_hi = { fhc.x, fhc.y, ps_max(0.012f, face_w * 0.24f), ps_max(0.009f, face_h * 0.13f) };

  const int slim_idx[8] = { 234, 132, 172, 150, 454, 361, 397, 379 };
  const float slim_rad[8] = { 0.30f, 0.34f, 0.36f, 0.28f, 0.30f, 0.34f, 0.36f, 0.28f };
  const float slim_wt[8] = { 0.72f, 0.85f, 1.00f, 0.78f, 0.72f, 0.85f, 1.00f, 0.78f };
  const float slim_grp[8] = { 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f };
  Float2 targets[4] = { nose_tip, nose_mid, chin, chin };
  for (int k = 0; k < 8; k++) {
    Float2 s = pt(slim_idx[k]);
    Float2 t = targets[k % 4];
    u.warp_src[k] = { s.x, s.y, face_w * slim_rad[k], slim_wt[k] };
    u.warp_dst[k] = { t.x, t.y, slim_grp[k], 0.0f };
  }
}

class FaceTrackerDml {
public:
  bool ready = false;
  bool using_dml = false;
  bool batch_lm_supported = true;
  int landmarker_size = 256;
  int landmarker_pts = 478;
  std::string provider_name = "Unavailable";
  std::string last_err;

  ~FaceTrackerDml() { shutdown(); }

  void shutdown() {
    ready = false;
    prev_rois.clear();
    frame_counter = 0;
    if (api) {
      if (lm_sess) { api->ReleaseSession(lm_sess); lm_sess = nullptr; }
      if (det_sess) { api->ReleaseSession(det_sess); det_sess = nullptr; }
      if (mem_info) { api->ReleaseMemoryInfo(mem_info); mem_info = nullptr; }
      if (env) { api->ReleaseEnv(env); env = nullptr; }
      api = nullptr;
    }
    if (ort_dll) {
      FreeLibrary(ort_dll);
      ort_dll = nullptr;
    }
  }

  static bool file_exists_w(const std::wstring &p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
  }

  static std::wstring exe_dir_w() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0) return L".";
    std::wstring s(buf, n);
    size_t pos = s.find_last_of(L"\\/");
    return (pos != std::wstring::npos) ? s.substr(0, pos) : L".";
  }

  static std::wstring local_app_dir_w() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L"";
    return std::wstring(buf, n) + L"\\PrismScale";
  }

  // CPU ORT avoids D3D12/DirectML context switches against the main D3D11 4K render loop;
  // allow_dml=false forces CPU, true attempts DirectML first (used for A/B benchmarking).
  bool init(bool allow_dml = false, bool prefer_lite_192 = true) {
    if (ready) return true;
    shutdown();
    last_err.clear();
    batch_lm_supported = true;

    std::wstring edir = exe_dir_w();
    std::wstring adir = local_app_dir_w();

    std::vector<std::wstring> dll_cands = {
      edir + L"\\onnxruntime.dll",
      adir + L"\\onnxruntime.dll",
      edir + L"\\..\\..\\..\\beauty_deps\\bin\\onnxruntime.dll",
      L"..\\beauty_deps\\bin\\onnxruntime.dll"
    };
    std::wstring dll_path;
    for (const auto &c : dll_cands) {
      if (file_exists_w(c)) { dll_path = c; break; }
    }
    if (dll_path.empty()) {
      last_err = "onnxruntime.dll not found";
      return false;
    }

    std::wstring dll_dir = dll_path.substr(0, dll_path.find_last_of(L"\\/"));
    if (allow_dml) {
      std::wstring dml_path = dll_dir + L"\\DirectML.dll";
      if (file_exists_w(dml_path)) {
        LoadLibraryExW(dml_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
      }
    }
    ort_dll = LoadLibraryExW(dll_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!ort_dll) {
      last_err = "LoadLibrary onnxruntime.dll failed";
      return false;
    }

    typedef const OrtApiBase *(ORT_API_CALL *PFN_OrtGetApiBase)(void);
    auto pGetBase = (PFN_OrtGetApiBase)GetProcAddress(ort_dll, "OrtGetApiBase");
    if (!pGetBase) { last_err = "OrtGetApiBase missing"; shutdown(); return false; }
    const OrtApiBase *base = pGetBase();
    if (!base) { last_err = "OrtGetApiBase returned null"; shutdown(); return false; }
    api = base->GetApi(ORT_API_VERSION);
    if (!api) { last_err = "OrtApi version mismatch"; shutdown(); return false; }

    auto check = [&](OrtStatus *st, const char *ctx_name) -> bool {
      if (!st) return true;
      last_err = std::string(ctx_name) + ": " + api->GetErrorMessage(st);
      api->ReleaseStatus(st);
      return false;
    };

    if (!check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "PrismScaleBeauty", &env), "CreateEnv")) { shutdown(); return false; }
    if (!check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info), "CreateCpuMemoryInfo")) { shutdown(); return false; }

    std::vector<std::wstring> model_dirs = {
      edir + L"\\models",
      adir + L"\\models",
      edir + L"\\..\\..\\..\\beauty_deps\\models",
      L"..\\beauty_deps\\models"
    };
    std::wstring det_path, lm_path;
    for (const auto &d : model_dirs) {
      if (det_path.empty() && file_exists_w(d + L"\\face_detection_short_range.onnx")) {
        det_path = d + L"\\face_detection_short_range.onnx";
      }
      if (prefer_lite_192 && lm_path.empty() && file_exists_w(d + L"\\face_mesh_Nx3x192x192.onnx")) {
        lm_path = d + L"\\face_mesh_Nx3x192x192.onnx";
        landmarker_size = 192;
        landmarker_pts = 468;
      }
      if (!prefer_lite_192 && lm_path.empty() && file_exists_w(d + L"\\face_landmarker_Nx3x256x256.onnx")) {
        lm_path = d + L"\\face_landmarker_Nx3x256x256.onnx";
        landmarker_size = 256;
        landmarker_pts = 478;
      }
    }
    if (lm_path.empty()) {
      for (const auto &d : model_dirs) {
        if (file_exists_w(d + L"\\face_landmarker_Nx3x256x256.onnx")) {
          lm_path = d + L"\\face_landmarker_Nx3x256x256.onnx";
          landmarker_size = 256;
          landmarker_pts = 478;
          break;
        }
        if (file_exists_w(d + L"\\face_mesh_Nx3x192x192.onnx")) {
          lm_path = d + L"\\face_mesh_Nx3x192x192.onnx";
          landmarker_size = 192;
          landmarker_pts = 468;
          break;
        }
      }
    }
    if (det_path.empty() || lm_path.empty()) {
      last_err = "Face ONNX models missing";
      shutdown();
      return false;
    }

    auto make_session = [&](const std::wstring &mpath, OrtSession **out_sess, bool &used_dml) -> bool {
      OrtSessionOptions *opts = nullptr;
      if (!check(api->CreateSessionOptions(&opts), "CreateSessionOptions")) return false;
      api->SetIntraOpNumThreads(opts, 2);
      api->SetInterOpNumThreads(opts, 1);
      api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
      api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
      if (allow_dml) {
        api->DisableMemPattern(opts);
      } else {
        api->EnableMemPattern(opts);
      }

      used_dml = false;
      if (allow_dml) {
        const void *dml_raw = nullptr;
        OrtStatus *ep_st = api->GetExecutionProviderApi("DML", ORT_API_VERSION, &dml_raw);
        if (!ep_st && dml_raw) {
          const auto *dml_api = (const OrtDmlApiMin *)dml_raw;
          OrtStatus *app_st = dml_api->SessionOptionsAppendExecutionProvider_DML(opts, 0);
          if (!app_st) {
            used_dml = true;
          } else {
            api->ReleaseStatus(app_st);
          }
        } else if (ep_st) {
          api->ReleaseStatus(ep_st);
        }
      }

      OrtStatus *cs = api->CreateSession(env, mpath.c_str(), opts, out_sess);
      if (cs && used_dml) {
        api->ReleaseStatus(cs);
        api->ReleaseSessionOptions(opts);
        used_dml = false;
        if (!check(api->CreateSessionOptions(&opts), "CreateSessionOptionsFallback")) return false;
        api->SetIntraOpNumThreads(opts, 2);
        api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        api->EnableMemPattern(opts);
        cs = api->CreateSession(env, mpath.c_str(), opts, out_sess);
      }
      api->ReleaseSessionOptions(opts);
      return check(cs, "CreateSession");
    };

    bool dml1 = false, dml2 = false;
    if (!make_session(det_path, &det_sess, dml1)) { shutdown(); return false; }
    if (!make_session(lm_path, &lm_sess, dml2)) { shutdown(); return false; }

    using_dml = dml1 && dml2;
    provider_name = using_dml ? "DirectML GPU (ONNX Runtime)" : "CPU AVX (ONNX Runtime)";
    init_anchors();
    ready = true;
    return true;
  }

  void reset_tracking() {
    prev_rois.clear();
    frame_counter = 0;
  }

  bool detect_and_landmarks(
    const uint8_t *rgba, uint32_t w, uint32_t h,
    std::vector<DetectedFace> &out_faces,
    double *out_det_ms = nullptr, double *out_lm_ms = nullptr,
    bool force_discovery = false
  ) {
    out_faces.clear();
    if (!ready || !rgba || w < 32 || h < 32) return false;

    struct LmRoi {
      float cx, cy, side, ang, score;
    };

    double t0 = now_ms();
    bool full_disc = force_discovery || (prev_rois.empty() && frame_counter < 2u);
    bool need_discovery = full_disc || prev_rois.empty() || ((frame_counter % 30u) == 0u);
    std::vector<LmRoi> work_rois;
    work_rois.reserve(kMaxFaces);

    for (const auto &pr : prev_rois) {
      LmRoi r;
      r.cx = pr.cx_n * (float)w;
      r.cy = pr.cy_n * (float)h;
      r.side = pr.side_n * ps_max((float)w, (float)h);
      r.ang = pr.ang;
      r.score = pr.score;
      if (r.side >= 12.0f) work_rois.push_back(r);
    }

    if (need_discovery) {
      const int DS = 128;
      det_in_buf.resize((size_t)3 * DS * DS);

      struct DetCand {
        float score;
        float d[16];
      };

      auto run_det_roi = [&](float rx0, float ry0, float rw, float rh, float score_thr, std::vector<DetCand> &cands) -> bool {
        if (rw < 24.0f || rh < 24.0f) return false;
        float scale = (float)DS / ps_max(rw, rh);
        float pad_x = ((float)DS - rw * scale) * 0.5f;
        float pad_y = ((float)DS - rh * scale) * 0.5f;
        float inv_scale = 1.0f / scale;
        float *ch0 = det_in_buf.data();
        float *ch1 = ch0 + (size_t)DS * DS;
        float *ch2 = ch1 + (size_t)DS * DS;
        const float kNorm = 1.0f / 127.5f;

        for (int y = 0; y < DS; y++) {
          float sy = ry0 + ((float)y - pad_y) * inv_scale;
          bool y_in = (sy >= ry0 - 0.5f && sy <= ry0 + rh - 0.5f);
          size_t row_off = (size_t)y * DS;
          for (int x = 0; x < DS; x++) {
            float sx = rx0 + ((float)x - pad_x) * inv_scale;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            if (y_in && sx >= rx0 - 0.5f && sx <= rx0 + rw - 0.5f) {
              sample_rgb3_bilinear(rgba, w, h, sx, sy, r, g, b);
            }
            size_t idx = row_off + (size_t)x;
            ch0[idx] = (r - 127.5f) * kNorm;
            ch1[idx] = (g - 127.5f) * kNorm;
            ch2[idx] = (b - 127.5f) * kNorm;
          }
        }

        int64_t det_shape[4] = { 1, 3, DS, DS };
        OrtValue *det_in = nullptr;
        OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
          mem_info, det_in_buf.data(), det_in_buf.size() * sizeof(float), det_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &det_in
        );
        if (st) { api->ReleaseStatus(st); return false; }

        const char *det_in_names[1] = { "input" };
        const char *det_out_names[2] = { "regressors", "scores" };
        OrtValue *det_outs[2] = { nullptr, nullptr };
        st = api->Run(det_sess, nullptr, det_in_names, (const OrtValue *const *)&det_in, 1, det_out_names, 2, det_outs);
        api->ReleaseValue(det_in);
        if (st) {
          last_err = api->GetErrorMessage(st);
          api->ReleaseStatus(st);
          if (det_outs[0]) api->ReleaseValue(det_outs[0]);
          if (det_outs[1]) api->ReleaseValue(det_outs[1]);
          return false;
        }

        float *reg_ptr = nullptr, *scr_ptr = nullptr;
        api->GetTensorMutableData(det_outs[0], (void **)&reg_ptr);
        api->GetTensorMutableData(det_outs[1], (void **)&scr_ptr);

        float min_box = ps_max(10.0f, ps_min((float)w, (float)h) * 0.034f);
        for (int i = 0; i < 896; i++) {
          float sc = ps_b_sigmoid(scr_ptr[i]);
          if (sc < score_thr) continue;
          const float *r = reg_ptr + i * 16;
          float ax = anchors[i * 2 + 0];
          float ay = anchors[i * 2 + 1];
          float nx = r[0] / 128.0f + ax;
          float ny = r[1] / 128.0f + ay;
          float nw = r[2] / 128.0f;
          float nh = r[3] / 128.0f;
          float px = rx0 + (nx * (float)DS - pad_x) * inv_scale;
          float py = ry0 + (ny * (float)DS - pad_y) * inv_scale;
          float pbw = nw * (float)DS * inv_scale;
          float pbh = nh * (float)DS * inv_scale;
          if (pbw < min_box || pbh < min_box) continue;
          if (px < 0.0f || py < 0.0f || px >= (float)w || py >= (float)h) continue;
          DetCand c = {};
          c.score = sc;
          c.d[0] = px;
          c.d[1] = py;
          c.d[2] = pbw;
          c.d[3] = pbh;
          for (int k = 0; k < 6; k++) {
            float kpx = r[4 + k * 2 + 0] / 128.0f + ax;
            float kpy = r[4 + k * 2 + 1] / 128.0f + ay;
            c.d[4 + k * 2 + 0] = rx0 + (kpx * (float)DS - pad_x) * inv_scale;
            c.d[4 + k * 2 + 1] = ry0 + (kpy * (float)DS - pad_y) * inv_scale;
          }
          cands.push_back(c);
        }
        api->ReleaseValue(det_outs[0]);
        api->ReleaseValue(det_outs[1]);
        return true;
      };

      uint32_t min_x = w, min_y = h, max_x = 0, max_y = 0;
      uint32_t scan_step = ps_max(8u, ps_min(w, h) / 64u);
      for (uint32_t y = 0; y < h; y += scan_step) {
        const uint8_t *row = rgba + (size_t)y * w * 4;
        for (uint32_t x = 0; x < w; x += scan_step) {
          uint8_t mx = ps_max(row[x * 4 + 0], ps_max(row[x * 4 + 1], row[x * 4 + 2]));
          if (mx > 14) {
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
          }
        }
      }
      float vx0 = 0.0f, vy0 = 0.0f, vw = (float)w, vh = (float)h;
      if (max_x > min_x + 32 && max_y > min_y + 32) {
        float bx0 = (float)(min_x > scan_step ? min_x - scan_step : 0);
        float by0 = (float)(min_y > scan_step ? min_y - scan_step : 0);
        float bx1 = (float)ps_min(w, max_x + scan_step * 2u);
        float by1 = (float)ps_min(h, max_y + scan_step * 2u);
        if ((bx1 - bx0) >= (float)w * 0.16f && (by1 - by0) >= (float)h * 0.16f) {
          vx0 = bx0; vy0 = by0; vw = bx1 - bx0; vh = by1 - by0;
        }
      }

      std::vector<DetCand> cands;
      run_det_roi(vx0, vy0, vw, vh, 0.44f, cands);
      if (vw > vh * 1.12f) {
        if (full_disc) {
          run_det_roi(vx0, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
          run_det_roi(vx0 + vw * 0.44f, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
          run_det_roi(vx0 + vw * 0.22f, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
          if (vw > vh * 1.45f) {
            run_det_roi(vx0 + vw * 0.00f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
            run_det_roi(vx0 + vw * 0.29f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
            run_det_roi(vx0 + vw * 0.58f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
          }
        } else if (prev_rois.empty()) {
          if (cands.empty()) {
            if ((frame_counter & 1u) == 0u || vw <= vh * 1.45f) {
              run_det_roi(vx0, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
              run_det_roi(vx0 + vw * 0.44f, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
              run_det_roi(vx0 + vw * 0.22f, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
            } else {
              run_det_roi(vx0 + vw * 0.00f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
              run_det_roi(vx0 + vw * 0.29f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
              run_det_roi(vx0 + vw * 0.58f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
            }
          }
        } else {
          uint32_t phase = (frame_counter / 30u) % 3u;
          if (phase == 0u) {
            run_det_roi(vx0, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
            run_det_roi(vx0 + vw * 0.44f, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
          } else if (phase == 1u) {
            run_det_roi(vx0 + vw * 0.22f, vy0, vw * 0.56f, vh * 0.86f, 0.44f, cands);
            if (vw > vh * 1.45f) run_det_roi(vx0 + vw * 0.00f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
          } else if (vw > vh * 1.45f) {
            run_det_roi(vx0 + vw * 0.29f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
            run_det_roi(vx0 + vw * 0.58f, vy0, vw * 0.42f, vh * 0.72f, 0.42f, cands);
          }
        }
      } else if (cands.empty()) {
        run_det_roi(vx0 + vw * 0.20f, vy0, vw * 0.60f, vh * 0.72f, 0.46f, cands);
        run_det_roi(vx0 + vw * 0.28f, vy0 + vh * 0.04f, vw * 0.44f, vh * 0.52f, 0.44f, cands);
      }

      if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), [](const DetCand &a, const DetCand &b) {
          float pa = a.score * sqrtf(ps_max(1.0f, a.d[2] * a.d[3]));
          float pb = b.score * sqrtf(ps_max(1.0f, b.d[2] * b.d[3]));
          return pa > pb;
        });
        std::vector<bool> used(cands.size(), false);
        std::vector<DetCand> nms_out;
        for (size_t i = 0; i < cands.size() && nms_out.size() < (size_t)kMaxFaces; i++) {
          if (used[i]) continue;
          const DetCand &top = cands[i];
          float tx1 = top.d[0] - top.d[2] * 0.5f, ty1 = top.d[1] - top.d[3] * 0.5f;
          float tx2 = top.d[0] + top.d[2] * 0.5f, ty2 = top.d[1] + top.d[3] * 0.5f;
          float ta = ps_max(0.0f, tx2 - tx1) * ps_max(0.0f, ty2 - ty1);

          DetCand blend = {};
          blend.score = top.score;
          float wsum = 0.0f;
          for (size_t j = i; j < cands.size(); j++) {
            if (used[j]) continue;
            const DetCand &o = cands[j];
            float ox1 = o.d[0] - o.d[2] * 0.5f, oy1 = o.d[1] - o.d[3] * 0.5f;
            float ox2 = o.d[0] + o.d[2] * 0.5f, oy2 = o.d[1] + o.d[3] * 0.5f;
            float ix = ps_max(0.0f, ps_min(tx2, ox2) - ps_max(tx1, ox1));
            float iy = ps_max(0.0f, ps_min(ty2, oy2) - ps_max(ty1, oy1));
            float inter = ix * iy;
            float oa = ps_max(0.0f, ox2 - ox1) * ps_max(0.0f, oy2 - oy1);
            float iou = inter / ps_max(ta + oa - inter, 1e-6f);
            float cdist = hypotf(top.d[0] - o.d[0], top.d[1] - o.d[1]);
            float min_dim = ps_min(ps_max(top.d[2], top.d[3]), ps_max(o.d[2], o.d[3]));
            if (iou > 0.28f || cdist < min_dim * 0.42f) {
              used[j] = true;
              float wt = o.score * o.score;
              wsum += wt;
              for (int k = 0; k < 16; k++) blend.d[k] += o.d[k] * wt;
            }
          }
          if (wsum > 1e-6f) {
            for (int k = 0; k < 16; k++) blend.d[k] /= wsum;
          }
          nms_out.push_back(blend);
        }

        for (const auto &det : nms_out) {
          float cx = det.d[0], cy = det.d[1], bw = det.d[2], bh = det.d[3];
          float side = 1.50f * ps_max(bw, bh);
          if (side < 14.0f) continue;
          bool dup = false;
          for (const auto &er : work_rois) {
            float d = hypotf(cx - er.cx, cy - er.cy);
            if (d < ps_min(side, er.side) * 0.42f) { dup = true; break; }
          }
          if (!dup && work_rois.size() < (size_t)kMaxFaces) {
            float ang = atan2f(det.d[7] - det.d[5], det.d[6] - det.d[4]);
            work_rois.push_back({ cx, cy, side, ang, det.score });
          }
        }
      }
    }
    frame_counter++;

    double t1 = now_ms();
    if (out_det_ms) *out_det_ms = t1 - t0;
    if (work_rois.empty()) {
      prev_rois.clear();
      if (out_lm_ms) *out_lm_ms = 0.0;
      return true;
    }

    double t2 = now_ms();
    const int LS = landmarker_size;
    const size_t plane = (size_t)LS * LS;
    const size_t face_stride = 3u * plane;
    const size_t N = work_rois.size();
    lm_in_buf.resize(N * face_stride);
    const float inv255 = 1.0f / 255.0f;
    const float half = (float)LS * 0.5f;

    std::vector<float> roi_ca(N), roi_sa(N), roi_step(N);
    for (size_t bi = 0; bi < N; bi++) {
      const auto &r = work_rois[bi];
      float ca = cosf(r.ang), sa = sinf(r.ang);
      float step = r.side / (float)LS;
      roi_ca[bi] = ca;
      roi_sa[bi] = sa;
      roi_step[bi] = step;
      float *c0 = lm_in_buf.data() + bi * face_stride;
      float *c1 = c0 + plane;
      float *c2 = c1 + plane;
      for (int v = 0; v < LS; v++) {
        float dv = ((float)v - half) * step;
        float bx = r.cx - sa * dv;
        float by = r.cy + ca * dv;
        size_t roff = (size_t)v * LS;
        for (int u = 0; u < LS; u++) {
          float du = ((float)u - half) * step;
          float sx = bx + ca * du;
          float sy = by + sa * du;
          float rv, gv, bv;
          sample_rgb3_bilinear(rgba, w, h, sx, sy, rv, gv, bv);
          size_t idx = roff + (size_t)u;
          c0[idx] = rv * inv255;
          c1[idx] = gv * inv255;
          c2[idx] = bv * inv255;
        }
      }
    }

    auto emit_face_from_out = [&](size_t bi, const float *lm_ptr, float fscore) {
      if (fscore < 0.36f) return;
      const auto &r = work_rois[bi];
      float ca = roi_ca[bi], sa = roi_sa[bi], step = roi_step[bi];
      float inv_w = 1.0f / (float)w;
      float inv_h = 1.0f / (float)h;
      DetectedFace df;
      df.score = fscore;
      df.lm_count = landmarker_pts;
      for (int k = 0; k < landmarker_pts; k++) {
        float du = (lm_ptr[k * 3 + 0] - half) * step;
        float dv = (lm_ptr[k * 3 + 1] - half) * step;
        float fx = r.cx + ca * du - sa * dv;
        float fy = r.cy + sa * du + ca * dv;
        df.lm[k][0] = fx * inv_w;
        df.lm[k][1] = fy * inv_h;
      }
      float nose_x = df.lm[1][0], nose_y = df.lm[1][1];
      float face_span = hypotf((df.lm[454][0] - df.lm[234][0]) * (float)w, (df.lm[454][1] - df.lm[234][1]) * (float)h);
      for (auto &ex : out_faces) {
        float ex_span = hypotf((ex.lm[454][0] - ex.lm[234][0]) * (float)w, (ex.lm[454][1] - ex.lm[234][1]) * (float)h);
        float d = hypotf((nose_x - ex.lm[1][0]) * (float)w, (nose_y - ex.lm[1][1]) * (float)h);
        if (d < ps_min(face_span, ex_span) * 0.45f) {
          if (df.score > ex.score) ex = df;
          return;
        }
      }
      out_faces.push_back(df);
    };

    const char *lm_in_names[1] = { "input" };
    const char *lm_out_names[2] = { "landmarks", "score" };
    bool ran_batched = false;
    if (N > 1 && batch_lm_supported) {
      int64_t lm_shape[4] = { (int64_t)N, 3, LS, LS };
      OrtValue *lm_in = nullptr;
      OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
        mem_info, lm_in_buf.data(), lm_in_buf.size() * sizeof(float), lm_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &lm_in
      );
      if (!st) {
        OrtValue *lm_outs[2] = { nullptr, nullptr };
        st = api->Run(lm_sess, nullptr, lm_in_names, (const OrtValue *const *)&lm_in, 1, lm_out_names, 2, lm_outs);
        api->ReleaseValue(lm_in);
        if (!st) {
          OrtTensorTypeAndShapeInfo *ti0 = nullptr, *ti1 = nullptr;
          size_t elems0 = 0, elems1 = 0;
          if (!api->GetTensorTypeAndShape(lm_outs[0], &ti0) && ti0) {
            api->GetTensorShapeElementCount(ti0, &elems0);
            api->ReleaseTensorTypeAndShapeInfo(ti0);
          }
          if (!api->GetTensorTypeAndShape(lm_outs[1], &ti1) && ti1) {
            api->GetTensorShapeElementCount(ti1, &elems1);
            api->ReleaseTensorTypeAndShapeInfo(ti1);
          }
          float *lm_ptr = nullptr, *lsc_ptr = nullptr;
          api->GetTensorMutableData(lm_outs[0], (void **)&lm_ptr);
          api->GetTensorMutableData(lm_outs[1], (void **)&lsc_ptr);
          size_t one_lm = (size_t)landmarker_pts * 3u;
          if (lm_ptr && lsc_ptr && elems0 >= N * one_lm && elems1 >= N) {
            size_t sc_stride = elems1 / N;
            for (size_t bi = 0; bi < N; bi++) {
              emit_face_from_out(bi, lm_ptr + bi * one_lm, ps_b_sigmoid(lsc_ptr[bi * sc_stride]));
            }
            ran_batched = true;
          } else {
            batch_lm_supported = false;
          }
          api->ReleaseValue(lm_outs[0]);
          api->ReleaseValue(lm_outs[1]);
        } else {
          api->ReleaseStatus(st);
          if (lm_outs[0]) api->ReleaseValue(lm_outs[0]);
          if (lm_outs[1]) api->ReleaseValue(lm_outs[1]);
          batch_lm_supported = false;
        }
      } else {
        api->ReleaseStatus(st);
      }
    }

    if (!ran_batched) {
      int64_t lm_shape[4] = { 1, 3, LS, LS };
      for (size_t bi = 0; bi < N; bi++) {
        OrtValue *lm_in = nullptr;
        OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
          mem_info, lm_in_buf.data() + bi * face_stride, face_stride * sizeof(float), lm_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &lm_in
        );
        if (st) { api->ReleaseStatus(st); continue; }
        OrtValue *lm_outs[2] = { nullptr, nullptr };
        st = api->Run(lm_sess, nullptr, lm_in_names, (const OrtValue *const *)&lm_in, 1, lm_out_names, 2, lm_outs);
        api->ReleaseValue(lm_in);
        if (st) {
          api->ReleaseStatus(st);
          if (lm_outs[0]) api->ReleaseValue(lm_outs[0]);
          if (lm_outs[1]) api->ReleaseValue(lm_outs[1]);
          continue;
        }
        float *lm_ptr = nullptr, *lsc_ptr = nullptr;
        api->GetTensorMutableData(lm_outs[0], (void **)&lm_ptr);
        api->GetTensorMutableData(lm_outs[1], (void **)&lsc_ptr);
        if (lm_ptr && lsc_ptr) {
          emit_face_from_out(bi, lm_ptr, ps_b_sigmoid(lsc_ptr[0]));
        }
        api->ReleaseValue(lm_outs[0]);
        api->ReleaseValue(lm_outs[1]);
      }
    }

    prev_rois.clear();
    float max_wh = ps_max((float)w, (float)h);
    for (const auto &df : out_faces) {
      if (prev_rois.size() >= (size_t)kMaxFaces) break;
      float mnx = 1e9f, mny = 1e9f, mxx = -1e9f, mxy = -1e9f;
      int cnt = ps_min(df.lm_count, 468);
      for (int k = 0; k < cnt; k++) {
        float px = df.lm[k][0] * (float)w;
        float py = df.lm[k][1] * (float)h;
        if (px < mnx) mnx = px;
        if (px > mxx) mxx = px;
        if (py < mny) mny = py;
        if (py > mxy) mxy = py;
      }
      float bw = mxx - mnx;
      float bh = mxy - mny;
      float side = 1.52f * ps_max(bw, bh);
      float elx = 0.5f * (df.lm[33][0] + df.lm[133][0]) * (float)w;
      float ely = 0.5f * (df.lm[159][1] + df.lm[145][1]) * (float)h;
      float erx = 0.5f * (df.lm[362][0] + df.lm[263][0]) * (float)w;
      float ery = 0.5f * (df.lm[386][1] + df.lm[374][1]) * (float)h;
      float ang = atan2f(ery - ely, erx - elx);
      TrackedRoi tr;
      tr.cx_n = (0.5f * (mnx + mxx)) / (float)w;
      tr.cy_n = (0.5f * (mny + mxy)) / (float)h;
      tr.side_n = side / max_wh;
      tr.ang = ang;
      tr.score = df.score;
      prev_rois.push_back(tr);
    }

    if (out_lm_ms) *out_lm_ms = now_ms() - t2;
    return true;
  }

private:
  struct TrackedRoi {
    float cx_n, cy_n, side_n, ang, score;
  };

  HMODULE ort_dll = nullptr;
  const OrtApi *api = nullptr;
  OrtEnv *env = nullptr;
  OrtMemoryInfo *mem_info = nullptr;
  OrtSession *det_sess = nullptr;
  OrtSession *lm_sess = nullptr;
  std::vector<float> anchors;
  std::vector<float> det_in_buf;
  std::vector<float> lm_in_buf;
  std::vector<TrackedRoi> prev_rois;
  uint32_t frame_counter = 0;

  static double now_ms() {
    static LARGE_INTEGER freq = {};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER cur = {};
    QueryPerformanceCounter(&cur);
    return (double)cur.QuadPart * 1000.0 / (double)freq.QuadPart;
  }

  void init_anchors() {
    anchors.clear();
    anchors.reserve(896 * 2);
    const int strides[2] = { 8, 16 };
    const int repeats[2] = { 2, 6 };
    for (int s = 0; s < 2; s++) {
      int cells = 128 / strides[s];
      for (int y = 0; y < cells; y++) {
        for (int x = 0; x < cells; x++) {
          float cx = ((float)x + 0.5f) / (float)cells;
          float cy = ((float)y + 0.5f) / (float)cells;
          for (int r = 0; r < repeats[s]; r++) {
            anchors.push_back(cx);
            anchors.push_back(cy);
          }
        }
      }
    }
  }
};

static const char *kHlslBeautySource = R"HLSL(
struct FaceData {
  float4 active_and_center;
  float4 axis_and_scale;
  float4 aabb;
  float4 eye_l;
  float4 eye_r;
  float4 iris_l;
  float4 iris_r;
  float4 brow_l;
  float4 brow_r;
  float4 lip_outer;
  float4 lip_inner;
  float4 nose_wing_l;
  float4 nose_wing_r;
  float4 dark_l;
  float4 dark_r;
  float4 naso_l;
  float4 naso_r;
  float4 aegyo_l;
  float4 aegyo_r;
  float4 nose_bridge;
  float4 cheek_l_hi;
  float4 cheek_r_hi;
  float4 forehead_hi;
  float4 mouth_corners;
  float4 lip_poly[6];
  float4 mouth_poly[4];
  float4 warp_src[8];
  float4 warp_dst[8];
  float4 oval[12];
};

cbuffer BeautyCB : register(b0) {
  uint width;
  uint height;
  uint face_count;
  uint split_on;
  uint half_w;
  uint half_h;
  uint roi_x;
  uint roi_y;
  uint roi_w;
  uint roi_h;
  uint hroi_x;
  uint hroi_y;
  uint hroi_w;
  uint hroi_h;
  uint warp_full;
  uint pad_u0;
  float4 roi_uv;
  float4 hroi_uv;
  float split_pos;
  float smooth_amt;
  float detail_keep;
  float bright_amt;
  float cool_pink_amt;
  float dark_amt;
  float naso_amt;
  float lip_amt;
  float slim_jaw;
  float slim_cheek;
  float slim_nose;
  float eye_amt;
  float aegyo_amt;
  float iris_amt;
  float hdr_scale;
  float contour_amt;
  float clarity_amt;
  float blush_amt;
  float blemish_amt;
  float pad_f0;
  FaceData faces[8];
};

Texture2D<float4> srcTex : register(t0);
Texture2D<float4> lowTex : register(t1);
Texture2D<float4> maskTex : register(t2);
Texture2D<float4> zoneTex : register(t3);
Texture2D<float4> auxTex : register(t4);
Texture2D<float2> warpTex : register(t5);
SamplerState linSamp : register(s0);
RWTexture2D<float4> out0 : register(u0);
RWTexture2D<float4> out1 : register(u1);
RWTexture2D<float4> out2 : register(u2);
RWTexture2D<float4> out3 : register(u3);
RWTexture2D<float2> outWarp : register(u4);

float3 to_sdr(float3 c) {
  if (hdr_scale <= 1.001) return saturate(c);
  float3 s = max(c, 0.0) / hdr_scale;
  return pow(saturate(s), 1.0 / 2.2);
}

float3 from_sdr(float3 s, float3 orig) {
  if (hdr_scale <= 1.001) return saturate(s);
  float3 lin = pow(saturate(s), 2.2) * hdr_scale;
  float3 hi = max(orig - hdr_scale, 0.0);
  return lin + hi;
}

float2 get_oval_v(FaceData f, int idx) {
  float4 pair = f.oval[idx >> 1];
  return ((idx & 1) == 0) ? pair.xy : pair.zw;
}

float oval_sdf(FaceData f, float2 uv) {
  float asp = f.axis_and_scale.z;
  float min_d2 = 1e9;
  bool inside = false;
  float2 prev = get_oval_v(f, 23);
  [unroll]
  for (int i = 0; i < 24; i++) {
    float2 cur = get_oval_v(f, i);
    bool cond = ((cur.y > uv.y) != (prev.y > uv.y)) &&
                (uv.x < (prev.x - cur.x) * (uv.y - cur.y) / ((prev.y - cur.y) + 1e-6) + cur.x);
    if (cond) inside = !inside;
    float2 pa = float2((uv.x - cur.x) * asp, uv.y - cur.y);
    float2 ba = float2((prev.x - cur.x) * asp, prev.y - cur.y);
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-8));
    float2 diff = pa - ba * h;
    min_d2 = min(min_d2, dot(diff, diff));
    prev = cur;
  }
  float d = sqrt(min_d2);
  return inside ? -d : d;
}

float2 get_lip_v(FaceData f, int idx) {
  float4 pair = f.lip_poly[idx >> 1];
  return ((idx & 1) == 0) ? pair.xy : pair.zw;
}

float lip_poly_sdf(FaceData f, float2 uv) {
  float asp = f.axis_and_scale.z;
  float min_d2 = 1e9;
  bool inside = false;
  float2 prev = get_lip_v(f, 11);
  [unroll]
  for (int i = 0; i < 12; i++) {
    float2 cur = get_lip_v(f, i);
    bool cond = ((cur.y > uv.y) != (prev.y > uv.y)) &&
                (uv.x < (prev.x - cur.x) * (uv.y - cur.y) / ((prev.y - cur.y) + 1e-6) + cur.x);
    if (cond) inside = !inside;
    float2 pa = float2((uv.x - cur.x) * asp, uv.y - cur.y);
    float2 ba = float2((prev.x - cur.x) * asp, prev.y - cur.y);
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-8));
    float2 diff = pa - ba * h;
    min_d2 = min(min_d2, dot(diff, diff));
    prev = cur;
  }
  float d = sqrt(min_d2);
  return inside ? -d : d;
}

float2 get_mouth_v(FaceData f, int idx) {
  float4 pair = f.mouth_poly[idx >> 1];
  return ((idx & 1) == 0) ? pair.xy : pair.zw;
}

float mouth_poly_sdf(FaceData f, float2 uv) {
  float asp = f.axis_and_scale.z;
  float min_d2 = 1e9;
  bool inside = false;
  float2 prev = get_mouth_v(f, 7);
  [unroll]
  for (int i = 0; i < 8; i++) {
    float2 cur = get_mouth_v(f, i);
    bool cond = ((cur.y > uv.y) != (prev.y > uv.y)) &&
                (uv.x < (prev.x - cur.x) * (uv.y - cur.y) / ((prev.y - cur.y) + 1e-6) + cur.x);
    if (cond) inside = !inside;
    float2 pa = float2((uv.x - cur.x) * asp, uv.y - cur.y);
    float2 ba = float2((prev.x - cur.x) * asp, prev.y - cur.y);
    float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-8));
    float2 diff = pa - ba * h;
    min_d2 = min(min_d2, dot(diff, diff));
    prev = cur;
  }
  float d = sqrt(min_d2);
  return inside ? -d : d;
}

float ellipse_dist(float2 uv, float4 e, float2 ax, float asp) {
  float2 d = float2((uv.x - e.x) * asp, uv.y - e.y);
  float2 ay = float2(-ax.y, ax.x);
  float lx = dot(d, ax) / max(e.z, 1e-4);
  float ly = dot(d, ay) / max(e.w, 1e-4);
  return sqrt(lx * lx + ly * ly);
}

float skin_prob(float3 sdr) {
  float cb = -0.168736 * sdr.r - 0.331264 * sdr.g + 0.5 * sdr.b + 0.5;
  float cr =  0.5 * sdr.r - 0.418688 * sdr.g - 0.081312 * sdr.b + 0.5;
  float y = dot(sdr, float3(0.299, 0.587, 0.114));
  float p_cb = smoothstep(0.26, 0.34, cb) * (1.0 - smoothstep(0.51, 0.57, cb));
  float p_cr = smoothstep(0.49, 0.545, cr) * (1.0 - smoothstep(0.71, 0.77, cr));
  float p_y = smoothstep(0.08, 0.22, y);
  return p_cb * p_cr * p_y;
}

float3 rgb_to_ycbcr(float3 c) {
  float y  =  0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
  float cb = -0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
  float cr =  0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
  return float3(y, cb, cr);
}

float3 ycbcr_to_rgb(float3 ycc) {
  float r = ycc.x + 1.402 * ycc.z;
  float g = ycc.x - 0.344136 * ycc.y - 0.714136 * ycc.z;
  float b = ycc.x + 1.772 * ycc.y;
  return saturate(float3(r, g, b));
}

[numthreads(16, 16, 1)]
void CSBeautyDown(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(width, height);
  float3 c = to_sdr(srcTex.SampleLevel(linSamp, uv, 0).rgb);
  out0[id.xy] = float4(c, 1.0);
}

[numthreads(16, 16, 1)]
void CSBeautyHalfSdr(uint3 id : SV_DispatchThreadID) {
  if (id.x >= hroi_w || id.y >= hroi_h) return;
  uint2 pix = uint2(hroi_x + id.x, hroi_y + id.y);
  if (pix.x >= half_w || pix.y >= half_h) return;
  float2 uv = (float2(pix) + 0.5) / float2(half_w, half_h);
  out0[pix] = float4(to_sdr(srcTex.SampleLevel(linSamp, uv, 0).rgb), 1.0);
}

[numthreads(16, 16, 1)]
void CSBeautyMaskAndLowH(uint3 id : SV_DispatchThreadID) {
  if (id.x >= hroi_w || id.y >= hroi_h) return;
  uint2 pix = uint2(hroi_x + id.x, hroi_y + id.y);
  if (pix.x >= half_w || pix.y >= half_h) return;
  float2 inv_hsz = 1.0 / float2(half_w, half_h);
  float2 uv = (float2(pix) + 0.5) * inv_hsz;
  float3 c0 = srcTex.Load(int3(pix, 0)).rgb;

  float skin_m = 0.0;
  float dark_m = 0.0;
  float iris_m = 0.0;
  float mouth_m = 0.0;
  float naso_m = 0.0;
  float aegyo_m = 0.0;
  float hi_contour_m = 0.0;
  float sh_contour_m = 0.0;
  float blush_m = 0.0;
  float tzone_m = 0.0;
  float feat_m = 0.0;
  float active_fsz = 0.25;
  float step_px = 1.4;

  [loop]
  for (uint fi = 0; fi < face_count; fi++) {
    FaceData f = faces[fi];
    if (f.active_and_center.x < 0.5) continue;
    if (uv.x < f.aabb.x || uv.x > f.aabb.z || uv.y < f.aabb.y || uv.y > f.aabb.w) continue;
    float fsz = f.active_and_center.w;
    float asp = f.axis_and_scale.z;
    float2 ax = f.axis_and_scale.xy;
    float2 fc = f.active_and_center.yz;
    float face_w = f.axis_and_scale.w;
    active_fsz = fsz;

    float sd = oval_sdf(f, uv);
    float feather = max(0.008, fsz * 0.075);
    float in_face = 1.0 - smoothstep(-feather * 0.30, feather * 0.70, sd);
    float sp = skin_prob(c0);

    float2 neck_c = float2(fc.x, fc.y + fsz * 0.62);
    float2 dn = float2((uv.x - neck_c.x) * asp / max(fsz * 0.42, 0.018), (uv.y - neck_c.y) / max(fsz * 0.48, 0.018));
    float neck_env = (1.0 - smoothstep(0.32, 1.05, length(dn))) * smoothstep(fc.y + fsz * 0.18, fc.y + fsz * 0.40, uv.y);
    float neck_skin = neck_env * smoothstep(0.30, 0.72, sp) * 0.74;

    float de_l = ellipse_dist(uv, f.eye_l, ax, asp);
    float de_r = ellipse_dist(uv, f.eye_r, ax, asp);
    float db_l = ellipse_dist(uv, f.brow_l, ax, asp);
    float db_r = ellipse_dist(uv, f.brow_r, ax, asp);
    float dl_o = ellipse_dist(uv, f.lip_outer, ax, asp);
    float in_lip_o = 0.0;
    float in_mouth = 0.0;
    if (dl_o < 1.42) {
      float l_feath = max(0.0020, fsz * 0.014);
      float lsd = lip_poly_sdf(f, uv);
      in_lip_o = 1.0 - smoothstep(-l_feath * 0.55, l_feath * 0.55, lsd);
      if (f.lip_inner.w > fsz * 0.008) {
        float msd = mouth_poly_sdf(f, uv);
        in_mouth = 1.0 - smoothstep(-l_feath * 0.45, l_feath * 0.35, msd);
      }
    }

    float protect = 1.0;
    protect *= smoothstep(0.95, 1.38, de_l);
    protect *= smoothstep(0.95, 1.38, de_r);
    float brow_zone = max(1.0 - smoothstep(0.72, 1.18, db_l), 1.0 - smoothstep(0.72, 1.18, db_r));
    float hair_dark = 1.0 - smoothstep(0.16, 0.44, dot(c0, float3(0.299, 0.587, 0.114)));
    protect *= 1.0 - brow_zone * lerp(0.12, 0.92, hair_dark);
    protect *= (1.0 - in_lip_o * 0.96);

    float face_sm = in_face * protect * lerp(0.18, 1.0, smoothstep(0.05, 0.42, sp));
    float sm = max(face_sm, neck_skin);
    if (sm > skin_m) {
      skin_m = sm;
      step_px = clamp(fsz * float(half_h) * 0.0062, 1.0, 3.8);
    }

    float eye_feat = max(1.0 - smoothstep(0.85, 1.45, de_l), 1.0 - smoothstep(0.85, 1.45, de_r));
    float brow_feat = max(1.0 - smoothstep(0.65, 1.18, db_l), 1.0 - smoothstep(0.65, 1.18, db_r));
    feat_m = max(feat_m, max(eye_feat, brow_feat * 0.85));

    float dal = ellipse_dist(uv, f.aegyo_l, ax, asp);
    float dar = ellipse_dist(uv, f.aegyo_r, ax, asp);
    float am = max(1.0 - smoothstep(0.30, 1.05, dal), 1.0 - smoothstep(0.30, 1.05, dar));
    am *= smoothstep(0.88, 1.16, min(de_l, de_r));
    aegyo_m = max(aegyo_m, am);

    if (in_face > 0.002) {
      float ddk_l = ellipse_dist(uv, f.dark_l, ax, asp);
      float ddk_r = ellipse_dist(uv, f.dark_r, ax, asp);
      float dm = max(1.0 - smoothstep(0.28, 1.15, ddk_l), 1.0 - smoothstep(0.28, 1.15, ddk_r));
      dm *= smoothstep(0.88, 1.20, min(de_l, de_r)) * in_face * lerp(0.75, 1.0, sp);
      dark_m = max(dark_m, dm);

      float2 dil = float2((uv.x - f.iris_l.x) * asp, uv.y - f.iris_l.y);
      float2 dir = float2((uv.x - f.iris_r.x) * asp, uv.y - f.iris_r.y);
      float ir_l = 1.0 - smoothstep(f.iris_l.z * 0.60, f.iris_l.z * 1.22, length(dil));
      float ir_r = 1.0 - smoothstep(f.iris_r.z * 0.60, f.iris_r.z * 1.22, length(dir));
      float eye_open = max(1.0 - smoothstep(0.75, 1.05, de_l), 1.0 - smoothstep(0.75, 1.05, de_r));
      iris_m = max(iris_m, max(ir_l, ir_r) * eye_open);

      float teeth = in_mouth * smoothstep(0.36, 0.60, dot(c0, float3(0.33, 0.34, 0.33))) * (1.0 - smoothstep(0.06, 0.16, c0.r - c0.b));
      mouth_m = max(mouth_m, teeth);
    }

    if (sm > 0.01) {
      float dnl = ellipse_dist(uv, f.naso_l, ax, asp);
      float dnr = ellipse_dist(uv, f.naso_r, ax, asp);
      float nm = max(1.0 - smoothstep(0.32, 1.12, dnl), 1.0 - smoothstep(0.32, 1.12, dnr));
      naso_m = max(naso_m, nm * sm);

      float2 nb0 = f.nose_bridge.xy;
      float2 nb1 = f.nose_bridge.zw;
      float2 nvec = float2((nb1.x - nb0.x) * asp, nb1.y - nb0.y);
      float nlen = max(length(nvec), 1e-4);
      float2 ndir = nvec / nlen;
      float2 nperp = float2(-ndir.y, ndir.x);
      float2 np = float2((uv.x - nb0.x) * asp, uv.y - nb0.y);
      float nt = dot(np, ndir) / nlen;
      float nlat = dot(np, nperp) / max(face_w, 0.02);
      float nb_gate = smoothstep(-0.08, 0.14, nt) * (1.0 - smoothstep(0.86, 1.10, nt));
      float hi_nose = exp(-(nlat * nlat) / (0.044 * 0.044)) * nb_gate;
      float sh_n_l = exp(-((nlat - 0.090) * (nlat - 0.090)) / (0.040 * 0.040));
      float sh_n_r = exp(-((nlat + 0.090) * (nlat + 0.090)) / (0.040 * 0.040));
      float sh_nose = (sh_n_l + sh_n_r) * smoothstep(0.02, 0.24, nt) * (1.0 - smoothstep(0.74, 0.96, nt));

      float dfh = ellipse_dist(uv, f.forehead_hi, ax, asp);
      float hi_fh = 1.0 - smoothstep(0.18, 1.0, dfh);
      float dck_l = ellipse_dist(uv, f.cheek_l_hi, ax, asp);
      float dck_r = ellipse_dist(uv, f.cheek_r_hi, ax, asp);
      float hi_ck = max(1.0 - smoothstep(0.20, 1.0, dck_l), 1.0 - smoothstep(0.20, 1.0, dck_r));

      hi_contour_m = max(hi_contour_m, saturate(hi_nose + hi_fh * 0.42 + hi_ck * 0.50) * sm);
      tzone_m = max(tzone_m, saturate(hi_nose + hi_fh) * sm);

      float2 dfc = float2((uv.x - fc.x) * asp, uv.y - fc.y);
      float jaw_side = smoothstep(0.28 * face_w, 0.48 * face_w, abs(dot(dfc, ax))) *
                       smoothstep(fc.y + fsz * 0.04, fc.y + fsz * 0.24, uv.y) *
                       (1.0 - smoothstep(fc.y + fsz * 0.42, fc.y + fsz * 0.56, uv.y));
      sh_contour_m = max(sh_contour_m, saturate(sh_nose * 0.85 + jaw_side * 0.50) * sm);

      float bl_l = 1.0 - smoothstep(0.18, 1.18, dck_l);
      float bl_r = 1.0 - smoothstep(0.18, 1.18, dck_r);
      blush_m = max(blush_m, max(bl_l, bl_r) * sm);
    }
  }

  float3 low_c = c0;
  if (skin_m > 0.006 || dark_m > 0.006) {
    float eff_sm = max(smooth_amt, blemish_amt * 0.85);
    float sigma_r = 0.115 + 0.145 * eff_sm;
    float inv_2sr2 = 1.0 / (2.0 * sigma_r * sigma_r);
    float c0_red = c0.r - c0.g;
    float c0_y = dot(c0, float3(0.299, 0.587, 0.114));
    float3 acc = c0;
    float wsum = 1.0;
    static const float gw[6] = { 0.94, 0.78, 0.56, 0.36, 0.20, 0.09 };
    [unroll]
    for (int k = 1; k <= 6; k++) {
      float dx = float(k) * step_px * inv_hsz.x;
      float2 uv1 = float2(clamp(uv.x + dx, hroi_uv.x, hroi_uv.z), uv.y);
      float2 uv2 = float2(clamp(uv.x - dx, hroi_uv.x, hroi_uv.z), uv.y);
      float3 s1 = srcTex.SampleLevel(linSamp, uv1, 0).rgb;
      float3 s2 = srcTex.SampleLevel(linSamp, uv2, 0).rgb;
      float3 d1 = s1 - c0;
      float3 d2 = s2 - c0;
      float clean1 = 1.0 + blemish_amt * smoothstep(0.015, 0.09, (c0_red - (s1.r - s1.g)) + max(0.0, dot(s1, float3(0.299, 0.587, 0.114)) - c0_y) * 0.8) * 1.4;
      float clean2 = 1.0 + blemish_amt * smoothstep(0.015, 0.09, (c0_red - (s2.r - s2.g)) + max(0.0, dot(s2, float3(0.299, 0.587, 0.114)) - c0_y) * 0.8) * 1.4;
      float w1 = gw[k - 1] * exp(-dot(d1, d1) * inv_2sr2) * clean1;
      float w2 = gw[k - 1] * exp(-dot(d2, d2) * inv_2sr2) * clean2;
      acc += s1 * w1 + s2 * w2;
      wsum += w1 + w2;
    }
    low_c = acc / wsum;
  }

  out0[pix] = float4(low_c, step_px * 0.20);
  out1[pix] = float4(skin_m, dark_m, iris_m, mouth_m);
  out2[pix] = float4(naso_m, aegyo_m, hi_contour_m, sh_contour_m);
  out3[pix] = float4(blush_m, tzone_m, feat_m, saturate(active_fsz));
}

[numthreads(16, 16, 1)]
void CSBeautyLowV(uint3 id : SV_DispatchThreadID) {
  if (id.x >= hroi_w || id.y >= hroi_h) return;
  uint2 pix = uint2(hroi_x + id.x, hroi_y + id.y);
  if (pix.x >= half_w || pix.y >= half_h) return;
  float2 inv_hsz = 1.0 / float2(half_w, half_h);
  float2 uv = (float2(pix) + 0.5) * inv_hsz;
  float4 low0a = lowTex.SampleLevel(linSamp, uv, 0);
  float3 low0 = low0a.rgb;
  float4 m0 = maskTex.SampleLevel(linSamp, uv, 0);
  if (m0.x <= 0.006 && m0.y <= 0.006) {
    out0[pix] = float4(low0, 1.0);
    return;
  }
  float step_px = clamp(low0a.a * 5.0, 1.0, 3.8);
  float eff_sm = max(smooth_amt, blemish_amt * 0.85);
  float sr2 = 0.12 + 0.145 * eff_sm;
  float inv2 = 1.0 / (2.0 * sr2 * sr2);
  float l0_red = low0.r - low0.g;
  float l0_y = dot(low0, float3(0.299, 0.587, 0.114));
  float3 acc = low0;
  float wsum = 1.0;
  static const float gw[6] = { 0.94, 0.78, 0.56, 0.36, 0.20, 0.09 };
  [unroll]
  for (int k = 1; k <= 6; k++) {
    float dy = float(k) * step_px * inv_hsz.y;
    float2 uv1 = float2(uv.x, clamp(uv.y + dy, hroi_uv.y, hroi_uv.w));
    float2 uv2 = float2(uv.x, clamp(uv.y - dy, hroi_uv.y, hroi_uv.w));
    float3 s1 = lowTex.SampleLevel(linSamp, uv1, 0).rgb;
    float3 s2 = lowTex.SampleLevel(linSamp, uv2, 0).rgb;
    float m1 = maskTex.SampleLevel(linSamp, uv1, 0).x;
    float m2 = maskTex.SampleLevel(linSamp, uv2, 0).x;
    float3 d1 = s1 - low0;
    float3 d2 = s2 - low0;
    float clean1 = 1.0 + blemish_amt * smoothstep(0.015, 0.09, (l0_red - (s1.r - s1.g)) + max(0.0, dot(s1, float3(0.299, 0.587, 0.114)) - l0_y) * 0.8) * 1.4;
    float clean2 = 1.0 + blemish_amt * smoothstep(0.015, 0.09, (l0_red - (s2.r - s2.g)) + max(0.0, dot(s2, float3(0.299, 0.587, 0.114)) - l0_y) * 0.8) * 1.4;
    float w1 = gw[k - 1] * exp(-dot(d1, d1) * inv2) * lerp(0.18, 1.0, m1) * clean1;
    float w2 = gw[k - 1] * exp(-dot(d2, d2) * inv2) * lerp(0.18, 1.0, m2) * clean2;
    acc += s1 * w1 + s2 * w2;
    wsum += w1 + w2;
  }
  out0[pix] = float4(acc / wsum, 1.0);
}

[numthreads(16, 16, 1)]
void CSBeautyRetouch(uint3 id : SV_DispatchThreadID) {
  if (id.x >= roi_w || id.y >= roi_h) return;
  uint2 pix = uint2(roi_x + id.x, roi_y + id.y);
  if (pix.x >= width || pix.y >= height) return;
  float2 inv_sz = 1.0 / float2(width, height);
  float2 uv = (float2(pix) + 0.5) * inv_sz;
  float4 orig4 = srcTex.SampleLevel(linSamp, uv, 0);
  float3 orig = orig4.rgb;
  float2 huv = clamp(uv, hroi_uv.xy, hroi_uv.zw);
  float4 m = maskTex.SampleLevel(linSamp, huv, 0);
  float4 z = zoneTex.SampleLevel(linSamp, huv, 0);
  float4 a = auxTex.SampleLevel(linSamp, huv, 0);
  float skin_m = m.x;
  float dark_m = m.y;
  float iris_m = m.z;
  float teeth_m = m.w;
  float naso_m = z.x;
  float aegyo_m = z.y;
  float hi_contour_m = z.z;
  float sh_contour_m = z.w;
  float blush_m = a.x;
  float tzone_m = a.y;
  float feat_m = a.z;
  float active_fsz = max(a.w, 0.04);

  float lip_m = 0.0;
  float lip_core_m = 0.0;
  float lip_sheen_m = 0.0;
  if (lip_amt > 0.004 || clarity_amt > 0.004) {
    [loop]
    for (uint fi = 0; fi < face_count; fi++) {
      FaceData f = faces[fi];
      if (f.active_and_center.x < 0.5) continue;
      float asp = f.axis_and_scale.z;
      float rmax = max(f.lip_outer.z, f.lip_outer.w) * 1.55;
      if (abs(uv.x - f.lip_outer.x) > rmax / max(asp, 1e-4) || abs(uv.y - f.lip_outer.y) > rmax) continue;
      float fsz = f.active_and_center.w;
      float2 ax = f.axis_and_scale.xy;
      float dlo = ellipse_dist(uv, f.lip_outer, ax, asp);
      if (dlo < 1.42) {
        float l_feath = max(0.0018, fsz * 0.013);
        float lsd = lip_poly_sdf(f, uv);
        float in_lip_o = 1.0 - smoothstep(-l_feath * 0.65, l_feath * 0.45, lsd);
        float in_mouth = 0.0;
        if (f.lip_inner.w > fsz * 0.008) {
          float msd = mouth_poly_sdf(f, uv);
          in_mouth = 1.0 - smoothstep(-l_feath * 0.45, l_feath * 0.35, msd);
        }
        float lm = in_lip_o * (1.0 - in_mouth);
        lip_m = max(lip_m, lm);
        float lcore = smoothstep(0.0, -l_feath * 2.2, lsd) * (1.0 - in_mouth);
        lip_core_m = max(lip_core_m, lcore);
        float2 dlip = float2((uv.x - f.lip_outer.x) * asp, uv.y - f.lip_inner.y);
        float lx_c = 1.0 - smoothstep(0.15, 0.78, abs(dot(dlip, ax)) / max(f.lip_outer.z, 0.008));
        float lower_lip = smoothstep(0.0, f.lip_outer.w * 0.35, dot(dlip, float2(-ax.y, ax.x)));
        lip_sheen_m = max(lip_sheen_m, lm * lx_c * lerp(0.35, 1.0, lower_lip));
        float lip_edge = (1.0 - smoothstep(0.0, l_feath * 1.4, abs(lsd))) * (1.0 - in_mouth);
        feat_m = max(feat_m, lip_edge * 0.65);
        active_fsz = fsz;
      }
    }
  }

  if (skin_m < 0.004 && dark_m < 0.004 && iris_m < 0.004 && teeth_m < 0.004 && aegyo_m < 0.004 && lip_m < 0.004 && feat_m < 0.004) {
    out0[pix] = orig4;
    return;
  }

  float3 c0 = to_sdr(orig);
  float3 low_smooth = lowTex.SampleLevel(linSamp, huv, 0).rgb;
  float3 res = c0;

  float3 fine_blur = c0;
  bool need_fine = (skin_m > 0.004 && (smooth_amt > 0.004 || blemish_amt > 0.004)) ||
                   (feat_m > 0.004 && clarity_amt > 0.004) ||
                   (lip_m > 0.004 && lip_amt > 0.004);
  if (need_fine) {
    float f_rad = clamp(active_fsz * float(height) * 0.0018, 1.0, 2.3);
    float3 s_avg = 0.25 * (
      srcTex.SampleLevel(linSamp, uv + float2( f_rad * inv_sz.x, 0.0), 0).rgb +
      srcTex.SampleLevel(linSamp, uv + float2(-f_rad * inv_sz.x, 0.0), 0).rgb +
      srcTex.SampleLevel(linSamp, uv + float2(0.0,  f_rad * inv_sz.y), 0).rgb +
      srcTex.SampleLevel(linSamp, uv + float2(0.0, -f_rad * inv_sz.y), 0).rgb
    );
    fine_blur = 0.40 * c0 + 0.60 * to_sdr(s_avg);
  }

  if (skin_m > 0.004 && (smooth_amt > 0.004 || blemish_amt > 0.004)) {
    float3 pores = c0 - fine_blur;
    float3 blotches = fine_blur - low_smooth;
    float b_luma = dot(blotches, float3(0.299, 0.587, 0.114));
    float red_excess = max(0.0, (fine_blur.r - fine_blur.g) - (low_smooth.r - low_smooth.g));
    float spot_w = saturate(max(smoothstep(0.012, 0.052, red_excess), smoothstep(0.014, 0.062, -b_luma)));
    float spot_damp = lerp(lerp(1.0, 0.22, smooth_amt), lerp(1.0, 0.04, max(smooth_amt, blemish_amt)), spot_w);
    float pore_luma = dot(pores, float3(0.299, 0.587, 0.114));
    float pore_damp = (pore_luma < -0.014) ? lerp(1.0, 0.24, max(smooth_amt, blemish_amt * 0.7)) : 1.0;
    float pore_gain = lerp(1.0, clamp(detail_keep, 0.28, 0.92), smooth_amt) * pore_damp;
    float3 freq_sep = saturate(low_smooth + blotches * spot_damp + pores * pore_gain);

    if (blemish_amt > 0.01 && spot_w > 0.02) {
      float3 ycc_f = rgb_to_ycbcr(freq_sep);
      float3 ycc_l = rgb_to_ycbcr(low_smooth);
      float heal = spot_w * blemish_amt * smoothstep(0.25, 0.70, skin_m);
      ycc_f.z = lerp(ycc_f.z, ycc_l.z, 0.78 * heal);
      ycc_f.y = lerp(ycc_f.y, ycc_l.y, 0.55 * heal);
      ycc_f.x = lerp(ycc_f.x, max(ycc_f.x, ycc_l.x), 0.52 * heal);
      freq_sep = ycbcr_to_rgb(ycc_f);
    }

    if (tzone_m > 0.02 && smooth_amt > 0.02) {
      float3 ycc_t = rgb_to_ycbcr(freq_sep);
      float shine = smoothstep(0.76, 0.96, ycc_t.x) * tzone_m * smooth_amt;
      if (shine > 0.002) {
        float3 ycc_lt = rgb_to_ycbcr(low_smooth);
        ycc_t.x = ycc_t.x - (ycc_t.x - 0.74) * (0.24 * shine);
        ycc_t.y = lerp(ycc_t.y, ycc_lt.y, 0.28 * shine);
        ycc_t.z = lerp(ycc_t.z, ycc_lt.z, 0.28 * shine);
        freq_sep = ycbcr_to_rgb(ycc_t);
      }
    }
    res = lerp(res, freq_sep, skin_m);
  }

  if (dark_m > 0.004 && dark_amt > 0.004) {
    float off_y = clamp(active_fsz * 0.052, 0.010, 0.065);
    float2 ruv = clamp(uv + float2(0.0, off_y), hroi_uv.xy, hroi_uv.zw);
    float3 cheek_ref = lowTex.SampleLevel(linSamp, ruv, 0).rgb;
    float3 ycc_cur = rgb_to_ycbcr(res);
    float3 ycc_ref = rgb_to_ycbcr(cheek_ref);
    float dy = max(0.0, ycc_ref.x - ycc_cur.x);
    ycc_cur.x = saturate(ycc_cur.x + dy * (0.62 * dark_amt) + 0.020 * dark_amt);
    ycc_cur.y = lerp(ycc_cur.y, min(ycc_cur.y, ycc_ref.y), 0.45 * dark_amt);
    ycc_cur.z = lerp(ycc_cur.z, ycc_ref.z, 0.35 * dark_amt);
    res = lerp(res, ycbcr_to_rgb(ycc_cur), dark_m * 0.84);
  }

  if (naso_m > 0.004 && naso_amt > 0.004) {
    float off_x = clamp(active_fsz * 0.036, 0.007, 0.045);
    float off_y = clamp(active_fsz * 0.016, 0.003, 0.022);
    float3 ref_l = lowTex.SampleLevel(linSamp, clamp(uv + float2(-off_x, -off_y), hroi_uv.xy, hroi_uv.zw), 0).rgb;
    float3 ref_r = lowTex.SampleLevel(linSamp, clamp(uv + float2( off_x, -off_y), hroi_uv.xy, hroi_uv.zw), 0).rgb;
    float3 cheek_hi = max(ref_l, ref_r);
    float3 soft_nf = max(res, lerp(res, cheek_hi, 0.48 * naso_amt));
    res = lerp(res, saturate(soft_nf + 0.012 * naso_amt), naso_m * 0.78);
  }

  if (skin_m > 0.004 && (bright_amt > 0.004 || cool_pink_amt > 0.004 || contour_amt > 0.004 || blush_amt > 0.004)) {
    float b = bright_amt;
    float cp = cool_pink_amt;
    float3 ycc = rgb_to_ycbcr(res);
    float y0 = ycc.x;
    float filmic_lift = (0.22 * b + 0.045 * cp) * pow(saturate(1.0 - y0), 1.28) * smoothstep(0.06, 0.26, y0);
    float highlight_glow = smoothstep(0.56, 0.88, y0) * (0.026 * b + 0.020 * cp);
    float hi_c = hi_contour_m * (0.046 * contour_amt) * (1.0 - y0 * 0.55);
    float sh_c = sh_contour_m * (0.032 * contour_amt) * smoothstep(0.12, 0.42, y0);
    ycc.x = saturate(y0 + filmic_lift + highlight_glow + hi_c - sh_c);
    float yellow_cut = smoothstep(0.22, 0.78, y0) * (0.014 * b + 0.015 * cp);
    ycc.y = ycc.y + yellow_cut * 0.42 - blush_m * (0.008 * blush_amt);
    ycc.z = ycc.z + smoothstep(0.20, 0.80, y0) * (0.007 * b + 0.016 * cp) + blush_m * (0.024 * blush_amt);
    float3 clean_skin = ycbcr_to_rgb(ycc);
    res = lerp(res, clean_skin, skin_m * 0.90);
  }

  if (aegyo_m > 0.004 && aegyo_amt > 0.004) {
    float3 pearl = saturate(res + float3(0.034, 0.030, 0.027) * aegyo_amt);
    res = lerp(res, pearl, aegyo_m * 0.64);
  }

  if (feat_m > 0.004 && clarity_amt > 0.004) {
    float3 det = clamp(c0 - fine_blur, float3(-0.075, -0.075, -0.075), float3(0.075, 0.075, 0.075));
    res = saturate(res + det * (0.85 * clarity_amt * feat_m));
  }

  if (iris_m > 0.004 && iris_amt > 0.004) {
    float3 blur_e = to_sdr(0.25 * (
      srcTex.SampleLevel(linSamp, uv + float2( inv_sz.x, 0.0), 0).rgb +
      srcTex.SampleLevel(linSamp, uv + float2(-inv_sz.x, 0.0), 0).rgb +
      srcTex.SampleLevel(linSamp, uv + float2(0.0,  inv_sz.y), 0).rgb +
      srcTex.SampleLevel(linSamp, uv + float2(0.0, -inv_sz.y), 0).rgb
    ));
    float3 sharp_e = saturate(res + (res - blur_e) * (0.95 * iris_amt));
    float y_e = dot(sharp_e, float3(0.299, 0.587, 0.114));
    float catchlight = smoothstep(0.45, 0.84, y_e) * 0.10 * iris_amt;
    sharp_e = saturate(sharp_e * (1.0 + 0.07 * iris_amt) + catchlight);
    res = lerp(res, sharp_e, iris_m * 0.85);
  }

  if (lip_m > 0.004 && lip_amt > 0.004) {
    float3 soft_base = lerp(res, fine_blur, 0.38 * lip_amt * lip_core_m);
    float3 ycc_l = rgb_to_ycbcr(soft_base);
    float y_l = ycc_l.x;
    float grad_w = lerp(0.58, 1.0, lip_core_m);
    float3 tint_col = float3(0.86, 0.40, 0.46);
    float3 mul_lip = soft_base * lerp(float3(1.0, 1.0, 1.0), tint_col * 1.28, 0.56 * lip_amt * grad_w);
    float3 tinted = lerp(mul_lip, saturate(soft_base * 0.74 + tint_col * 0.34), 0.36 * lip_amt * grad_w);
    float ridge_spec = smoothstep(0.40, 0.82, y_l) * 0.075 * lip_amt * lerp(0.45, 1.0, lip_sheen_m);
    float plump_glow = smoothstep(0.22, 0.68, y_l) * 0.032 * lip_amt * lip_sheen_m;
    res = lerp(res, saturate(tinted + float3(1.0, 0.96, 0.95) * (ridge_spec + plump_glow)), lip_m * 0.82);
  }

  if (teeth_m > 0.004 && bright_amt > 0.01) {
    float y_t = dot(res, float3(0.299, 0.587, 0.114));
    float3 white_t = lerp(res, float3(y_t, y_t, y_t) * 1.06 + 0.02, 0.45 * bright_amt);
    res = lerp(res, saturate(white_t), teeth_m * 0.70);
  }

  out0[pix] = float4(from_sdr(res, orig), orig4.a);
}

[numthreads(16, 16, 1)]
void CSBeautyWarpField(uint3 id : SV_DispatchThreadID) {
  if (id.x >= hroi_w || id.y >= hroi_h) return;
  uint2 pix = uint2(hroi_x + id.x, hroi_y + id.y);
  if (pix.x >= half_w || pix.y >= half_h) return;
  float2 uv = (float2(pix) + 0.5) / float2(half_w, half_h);
  float2 total_disp = float2(0.0, 0.0);

  if (face_count > 0 && (slim_jaw > 0.004 || slim_cheek > 0.004 || slim_nose > 0.004 || eye_amt > 0.004)) {
    uint best_fi = 99u;
    float best_nsd = 1e9;
    float second_nsd = 1e9;
    float best_sd = 1e9;

    [loop]
    for (uint fi = 0; fi < face_count; fi++) {
      FaceData f = faces[fi];
      if (f.active_and_center.x < 0.5) continue;
      if (uv.x < f.aabb.x || uv.x > f.aabb.z || uv.y < f.aabb.y || uv.y > f.aabb.w) continue;
      float fsz = f.active_and_center.w;
      float asp = f.axis_and_scale.z;
      float2 fc = f.active_and_center.yz;
      float2 dfc = float2((uv.x - fc.x) * asp, uv.y - fc.y);
      if (dot(dfc, dfc) > fsz * fsz * 0.52) continue;
      float sd = oval_sdf(f, uv);
      float nsd = sd / max(fsz, 0.02);
      if (nsd < best_nsd) {
        second_nsd = best_nsd;
        best_nsd = nsd;
        best_sd = sd;
        best_fi = fi;
      } else if (nsd < second_nsd) {
        second_nsd = nsd;
      }
    }

    if (best_fi < face_count) {
      FaceData f = faces[best_fi];
      float fsz = f.active_and_center.w;
      float asp = f.axis_and_scale.z;
      float2 ax = f.axis_and_scale.xy;
      float2 ay = float2(-ax.y, ax.x);
      float env = 1.0 - smoothstep(-fsz * 0.02, fsz * 0.16, best_sd);
      float seam_w = smoothstep(0.0, 0.045, second_nsd - best_nsd);
      env *= seam_w;

      if (env > 0.001) {
        if (slim_jaw > 0.004 || slim_cheek > 0.004) {
          [unroll]
          for (int k = 0; k < 8; k++) {
            float2 p = f.warp_src[k].xy;
            float rad = max(f.warp_src[k].z * 1.15, 0.014);
            float wt = f.warp_src[k].w;
            float2 t = f.warp_dst[k].xy;
            float amt = (f.warp_dst[k].z < 0.5) ? slim_cheek : slim_jaw;
            if (amt <= 0.004) continue;
            float2 d = float2((uv.x - p.x) * asp, uv.y - p.y);
            float r2 = dot(d, d) / (rad * rad);
            if (r2 < 1.0) {
              float fall = (1.0 - r2);
              fall = fall * fall;
              float2 pull = (t - p) * (0.115 * amt * wt * fall);
              total_disp -= pull * env;
            }
          }
        }
        if (slim_nose > 0.004) {
          float nw_rad = max(f.nose_wing_r.z, 0.010);
          float2 nt = f.nose_wing_l.zw;
          float2 nwl = f.nose_wing_l.xy;
          float2 nwr = f.nose_wing_r.xy;
          float2 dl = float2((uv.x - nwl.x) * asp, uv.y - nwl.y);
          float r2l = dot(dl, dl) / (nw_rad * nw_rad);
          if (r2l < 1.0) {
            float fall = (1.0 - r2l) * (1.0 - r2l);
            total_disp -= (nt - nwl) * (0.105 * slim_nose * fall) * env;
          }
          float2 dr = float2((uv.x - nwr.x) * asp, uv.y - nwr.y);
          float r2r = dot(dr, dr) / (nw_rad * nw_rad);
          if (r2r < 1.0) {
            float fall = (1.0 - r2r) * (1.0 - r2r);
            total_disp -= (nt - nwr) * (0.105 * slim_nose * fall) * env;
          }
        }
        if (eye_amt > 0.004) {
          float2 elc = f.eye_l.xy;
          float el_rx = max(f.eye_l.z * 1.48, 0.010);
          float el_ry = max(f.eye_l.w * 2.10, 0.009);
          float2 dl = float2((uv.x - elc.x) * asp, uv.y - elc.y);
          float lx = dot(dl, ax) / el_rx;
          float ly = dot(dl, ay) / el_ry;
          float r2l = lx * lx + ly * ly;
          if (r2l < 1.0) {
            float w = (1.0 - r2l) * (1.0 - r2l);
            float sx = 1.0 - 0.13 * eye_amt * w;
            float sy = 1.0 - 0.19 * eye_amt * w;
            float2 nl = ax * (dot(dl, ax) * sx) + ay * (dot(dl, ay) * sy);
            float2 delta = float2((nl.x - dl.x) / max(asp, 1e-4), nl.y - dl.y);
            total_disp += delta * env;
          }
          float2 erc = f.eye_r.xy;
          float er_rx = max(f.eye_r.z * 1.48, 0.010);
          float er_ry = max(f.eye_r.w * 2.10, 0.009);
          float2 dr = float2((uv.x - erc.x) * asp, uv.y - erc.y);
          float rx = dot(dr, ax) / er_rx;
          float ry = dot(dr, ay) / er_ry;
          float r2r = rx * rx + ry * ry;
          if (r2r < 1.0) {
            float w = (1.0 - r2r) * (1.0 - r2r);
            float sx = 1.0 - 0.13 * eye_amt * w;
            float sy = 1.0 - 0.19 * eye_amt * w;
            float2 nr = ax * (dot(dr, ax) * sx) + ay * (dot(dr, ay) * sy);
            float2 delta = float2((nr.x - dr.x) / max(asp, 1e-4), nr.y - dr.y);
            total_disp += delta * env;
          }
          float smile_amt = smoothstep(0.12, 0.36, eye_amt) * 0.0085 * fsz;
          if (smile_amt > 1e-5) {
            float mrad = max(0.012, f.lip_outer.z * 0.55);
            float2 ml = f.mouth_corners.xy;
            float2 mr = f.mouth_corners.zw;
            float2 dml = float2((uv.x - ml.x) * asp, uv.y - ml.y);
            float rml = dot(dml, dml) / (mrad * mrad);
            if (rml < 1.0) {
              float w = (1.0 - rml) * (1.0 - rml);
              total_disp += float2(ay.x / max(asp, 1e-4), ay.y) * (smile_amt * w * env);
            }
            float2 dmr = float2((uv.x - mr.x) * asp, uv.y - mr.y);
            float rmr = dot(dmr, dmr) / (mrad * mrad);
            if (rmr < 1.0) {
              float w = (1.0 - rmr) * (1.0 - rmr);
              total_disp += float2(ay.x / max(asp, 1e-4), ay.y) * (smile_amt * w * env);
            }
          }
        }
      }
    }
  }
  outWarp[pix] = total_disp;
}

[numthreads(16, 16, 1)]
void CSBeautyWarp(uint3 id : SV_DispatchThreadID) {
  uint2 pix = (warp_full != 0) ? id.xy : uint2(roi_x + id.x, roi_y + id.y);
  if (warp_full == 0 && (id.x >= roi_w || id.y >= roi_h)) return;
  if (pix.x >= width || pix.y >= height) return;
  float2 uv = (float2(pix) + 0.5) / float2(width, height);

  if (split_on != 0 && uv.x < split_pos) {
    if (abs(uv.x - split_pos) < 1.5 / float(width)) {
      out0[pix] = float4(from_sdr(float3(0.95, 0.98, 1.0), float3(0.0, 0.0, 0.0)), 1.0);
    } else {
      out0[pix] = lowTex.SampleLevel(linSamp, uv, 0);
    }
    return;
  }
  if (split_on != 0 && abs(uv.x - split_pos) < 1.5 / float(width)) {
    out0[pix] = float4(from_sdr(float3(0.95, 0.98, 1.0), float3(0.0, 0.0, 0.0)), 1.0);
    return;
  }
  if (warp_full != 0 && (pix.x < roi_x || pix.x >= roi_x + roi_w || pix.y < roi_y || pix.y >= roi_y + roi_h)) {
    out0[pix] = lowTex.SampleLevel(linSamp, uv, 0);
    return;
  }

  float2 src_uv = uv;
  if (face_count > 0 && (slim_jaw > 0.004 || slim_cheek > 0.004 || slim_nose > 0.004 || eye_amt > 0.004)) {
    float2 disp = warpTex.SampleLevel(linSamp, clamp(uv, hroi_uv.xy, hroi_uv.zw), 0).xy;
    src_uv = clamp(uv + disp, roi_uv.xy, roi_uv.zw);
  }

  out0[pix] = srcTex.SampleLevel(linSamp, src_uv, 0);
}
)HLSL";

struct BeautyGpuPipeline {
  ComPtr<ID3D11ComputeShader> cs_down, cs_half_sdr, cs_mask_low_h, cs_low_v, cs_warp_field, cs_retouch, cs_warp;
  ComPtr<ID3D11Buffer> cb;
  ComPtr<ID3D11SamplerState> samp;

  uint32_t w = 0, h = 0;
  uint32_t hw = 0, hh = 0;
  DXGI_FORMAT cur_fmt = DXGI_FORMAT_UNKNOWN;
  ComPtr<ID3D11Texture2D> half_sdr_tex, low_tex, low2_tex, mask_tex, zone_tex, aux_tex, warp_tex, retouch_tex;
  ComPtr<ID3D11ShaderResourceView> half_sdr_srv, low_srv, low2_srv, mask_srv, zone_srv, aux_srv, warp_srv, retouch_srv;
  ComPtr<ID3D11UnorderedAccessView> half_sdr_uav, low_uav, low2_uav, mask_uav, zone_uav, aux_uav, warp_uav, retouch_uav;

  static constexpr uint32_t kTrackW = 512u;
  static constexpr uint32_t kTrackH = 288u;
  ComPtr<ID3D11Texture2D> track_tex, track_stage[2];
  ComPtr<ID3D11UnorderedAccessView> track_uav;
  bool stage_inflight[2] = { false, false };
  int stage_write = 0;

  bool ready = false;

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
    return dir + L"\\beauty_v7c.cso";
  }

  static bool load_disk_cache(std::vector<std::vector<uint8_t>> &out) {
    std::wstring p = cache_file_path();
    if (p.empty()) return false;
    FILE *f = _wfopen(p.c_str(), L"rb");
    if (!f) return false;
    uint32_t magic = 0, count = 0;
    bool ok = (fread(&magic, 4, 1, f) == 1 && magic == 0x38595442u && fread(&count, 4, 1, f) == 1 && count == 7u);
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
    if (blobs.size() != 7u) return;
    std::wstring p = cache_file_path();
    if (p.empty()) return;
    std::wstring tmp = p + L".tmp";
    FILE *f = _wfopen(tmp.c_str(), L"wb");
    if (!f) return;
    uint32_t magic = 0x38595442u, count = 7u;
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
    std::vector<std::vector<uint8_t>> blobs;
    {
      std::lock_guard<std::mutex> lk(cache_mutex());
      if (cached_blobs().size() == 7u) blobs = cached_blobs();
      else if (load_disk_cache(blobs)) cached_blobs() = blobs;
    }
    if (blobs.size() != 7u) {
      const char *entries[7] = {
        "CSBeautyDown", "CSBeautyHalfSdr", "CSBeautyMaskAndLowH",
        "CSBeautyLowV", "CSBeautyWarpField", "CSBeautyRetouch", "CSBeautyWarp"
      };
      size_t slen = strlen(kHlslBeautySource);
      blobs.resize(7u);
      for (int i = 0; i < 7; i++) {
        if (keep_running && !keep_running->load()) return false;
        ComPtr<ID3DBlob> blob, err;
        UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
        if (FAILED(D3DCompile(kHlslBeautySource, slen, "beauty.hlsl", nullptr, nullptr, entries[i], "cs_5_0", flags, 0, &blob, &err))) {
          return false;
        }
        const uint8_t *bp = (const uint8_t *)blob->GetBufferPointer();
        blobs[i].assign(bp, bp + blob->GetBufferSize());
      }
      std::lock_guard<std::mutex> lk(cache_mutex());
      cached_blobs() = blobs;
      save_disk_cache(blobs);
    }

    ComPtr<ID3D11ComputeShader> *outs[7] = {
      &cs_down, &cs_half_sdr, &cs_mask_low_h, &cs_low_v, &cs_warp_field, &cs_retouch, &cs_warp
    };
    for (int i = 0; i < 7; i++) {
      if (keep_running && !keep_running->load()) return false;
      if (FAILED(dev->CreateComputeShader(blobs[i].data(), blobs[i].size(), nullptr, &(*outs[i])))) return false;
    }

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = (sizeof(BeautyConstantBuffer) + 15u) & ~15u;
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb))) return false;

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    if (FAILED(dev->CreateSamplerState(&sd, &samp))) return false;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = kTrackW; td.Height = kTrackH; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &track_tex))) return false;
    if (FAILED(dev->CreateUnorderedAccessView(track_tex.Get(), nullptr, &track_uav))) return false;

    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    for (int i = 0; i < 2; i++) {
      if (FAILED(dev->CreateTexture2D(&td, nullptr, &track_stage[i]))) return false;
      stage_inflight[i] = false;
    }
    stage_write = 0;

    ready = true;
    return true;
  }

  bool ensure_size(ID3D11Device *dev, uint32_t nw, uint32_t nh, DXGI_FORMAT work_fmt) {
    uint32_t nhw = (nw >= 1600u) ? ((nw + 1u) / 2u) : nw;
    uint32_t nhh = (nw >= 1600u) ? ((nh + 1u) / 2u) : nh;
    if (w == nw && h == nh && hw == nhw && hh == nhh && cur_fmt == work_fmt && retouch_tex) return true;
    w = nw; h = nh; hw = nhw; hh = nhh; cur_fmt = work_fmt;
    half_sdr_tex.Reset(); half_sdr_srv.Reset(); half_sdr_uav.Reset();
    low_tex.Reset(); low_srv.Reset(); low_uav.Reset();
    low2_tex.Reset(); low2_srv.Reset(); low2_uav.Reset();
    mask_tex.Reset(); mask_srv.Reset(); mask_uav.Reset();
    zone_tex.Reset(); zone_srv.Reset(); zone_uav.Reset();
    aux_tex.Reset(); aux_srv.Reset(); aux_uav.Reset();
    warp_tex.Reset(); warp_srv.Reset(); warp_uav.Reset();
    retouch_tex.Reset(); retouch_srv.Reset(); retouch_uav.Reset();

    auto mk = [&](uint32_t tw, uint32_t th, DXGI_FORMAT fmt, ComPtr<ID3D11Texture2D> &t,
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
    if (!mk(hw, hh, DXGI_FORMAT_R8G8B8A8_UNORM, half_sdr_tex, half_sdr_srv, half_sdr_uav)) return false;
    if (!mk(hw, hh, DXGI_FORMAT_R8G8B8A8_UNORM, low_tex, low_srv, low_uav)) return false;
    if (!mk(hw, hh, DXGI_FORMAT_R8G8B8A8_UNORM, low2_tex, low2_srv, low2_uav)) return false;
    if (!mk(hw, hh, DXGI_FORMAT_R8G8B8A8_UNORM, mask_tex, mask_srv, mask_uav)) return false;
    if (!mk(hw, hh, DXGI_FORMAT_R8G8B8A8_UNORM, zone_tex, zone_srv, zone_uav)) return false;
    if (!mk(hw, hh, DXGI_FORMAT_R8G8B8A8_UNORM, aux_tex, aux_srv, aux_uav)) return false;
    if (!mk(hw, hh, DXGI_FORMAT_R16G16_FLOAT, warp_tex, warp_srv, warp_uav)) return false;
    if (!mk(w, h, work_fmt, retouch_tex, retouch_srv, retouch_uav)) return false;
    return true;
  }

  void unbind(ID3D11DeviceContext *ctx) {
    ID3D11UnorderedAccessView *nu[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
    ID3D11ShaderResourceView *ns[6] = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    ctx->CSSetUnorderedAccessViews(0, 5, nu, nullptr);
    ctx->CSSetShaderResources(0, 6, ns);
  }

  bool capture_track_frame(
    ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *src_srv, float hdr_scale,
    bool want_new_capture, std::vector<uint8_t> &out_rgba
  ) {
    if (!ready) return false;
    bool got = false;
    int rslot = stage_inflight[stage_write ^ 1] ? (stage_write ^ 1) : (stage_inflight[stage_write] ? stage_write : -1);
    if (rslot >= 0) {
      D3D11_MAPPED_SUBRESOURCE rm = {};
      if (SUCCEEDED(ctx->Map(track_stage[rslot].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &rm))) {
        out_rgba.resize((size_t)kTrackW * kTrackH * 4);
        for (uint32_t y = 0; y < kTrackH; y++) {
          memcpy(out_rgba.data() + (size_t)y * kTrackW * 4, (const uint8_t *)rm.pData + (size_t)y * rm.RowPitch, (size_t)kTrackW * 4);
        }
        ctx->Unmap(track_stage[rslot].Get(), 0);
        stage_inflight[rslot] = false;
        got = true;
      }
    }
    if (want_new_capture && !stage_inflight[stage_write]) {
      BeautyConstantBuffer cbd = {};
      cbd.width = kTrackW;
      cbd.height = kTrackH;
      cbd.hdr_scale = hdr_scale;
      D3D11_MAPPED_SUBRESOURCE m = {};
      if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        memcpy(m.pData, &cbd, offsetof(BeautyConstantBuffer, faces));
        ctx->Unmap(cb.Get(), 0);
      }
      ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
      ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
      ctx->CSSetShader(cs_down.Get(), nullptr, 0);
      ctx->CSSetShaderResources(0, 1, &src_srv);
      ctx->CSSetUnorderedAccessViews(0, 1, track_uav.GetAddressOf(), nullptr);
      ctx->Dispatch((kTrackW + 15) / 16, (kTrackH + 15) / 16, 1);
      unbind(ctx);

      ctx->CopyResource(track_stage[stage_write].Get(), track_tex.Get());
      stage_inflight[stage_write] = true;
      stage_write ^= 1;
    }
    return got;
  }

  void dispatch(
    ID3D11Device *dev, ID3D11DeviceContext *ctx,
    ID3D11ShaderResourceView *src_srv, ID3D11UnorderedAccessView *dst_uav,
    uint32_t dw, uint32_t dh, DXGI_FORMAT work_fmt,
    const BeautySettings &cfg,
    const std::vector<DetectedFace> &faces,
    bool split_on, float split_pos, float hdr_scale
  ) {
    if (!ready || !ensure_size(dev, dw, dh, work_fmt)) return;

    ComPtr<ID3D11Resource> sres, dres;
    if (src_srv) src_srv->GetResource(&sres);
    if (dst_uav) dst_uav->GetResource(&dres);
    bool in_place = (sres && dres && sres.Get() == dres.Get());
    bool can_copy_bg = false;
    if (sres && dres) {
      if (in_place) {
        can_copy_bg = true;
      } else {
        ComPtr<ID3D11Texture2D> st2, dt2;
        if (SUCCEEDED(sres.As(&st2)) && SUCCEEDED(dres.As(&dt2))) {
          D3D11_TEXTURE2D_DESC sd = {}, dd = {};
          st2->GetDesc(&sd);
          dt2->GetDesc(&dd);
          if (sd.Width == dd.Width && sd.Height == dd.Height && sd.Format == dd.Format) {
            can_copy_bg = true;
          }
        }
      }
    }

    BeautyConstantBuffer cbd = {};
    cbd.width = dw;
    cbd.height = dh;
    cbd.half_w = hw;
    cbd.half_h = hh;
    cbd.face_count = (uint32_t)ps_min<size_t>(faces.size(), (size_t)kMaxFaces);
    cbd.split_on = split_on ? 1u : 0u;
    cbd.split_pos = split_pos;
    cbd.smooth = cfg.smooth;
    cbd.detail = cfg.detail;
    cbd.bright = cfg.bright;
    cbd.cool_pink = cfg.cool_pink;
    cbd.dark_circle = cfg.dark_circle;
    cbd.nasolabial = cfg.nasolabial;
    cbd.lip_tint = cfg.lip_tint;
    cbd.slim_jaw = cfg.slim;
    cbd.slim_cheek = cfg.slim_cheek;
    cbd.slim_nose = cfg.slim_nose;
    cbd.eye = cfg.eye;
    cbd.aegyo_sal = cfg.aegyo_sal;
    cbd.iris_bright = cfg.iris_bright;
    cbd.hdr_scale = hdr_scale;
    cbd.contour = cfg.contour;
    cbd.clarity = cfg.clarity;
    cbd.blush = cfg.blush;
    cbd.blemish = cfg.blemish;

    float u0 = 1.0f, v0 = 1.0f, u1 = 0.0f, v1 = 0.0f;
    for (uint32_t i = 0; i < cbd.face_count; i++) {
      build_face_gpu_uniform(faces[i], dw, dh, cbd.faces[i]);
      if (cbd.faces[i].active_and_center.x > 0.5f) {
        u0 = ps_min(u0, cbd.faces[i].aabb.x);
        v0 = ps_min(v0, cbd.faces[i].aabb.y);
        u1 = ps_max(u1, cbd.faces[i].aabb.z);
        v1 = ps_max(v1, cbd.faces[i].aabb.w);
      }
    }

    if (cbd.face_count == 0u || u1 <= u0 || v1 <= v0) {
      if (!split_on && can_copy_bg) {
        if (!in_place) ctx->CopyResource(dres.Get(), sres.Get());
        return;
      }
      u0 = 0.0f; v0 = 0.0f; u1 = 1.0f; v1 = 1.0f;
    }

    uint32_t rx0 = (uint32_t)ps_max(0, (int)floorf(u0 * (float)dw) - 16);
    uint32_t ry0 = (uint32_t)ps_max(0, (int)floorf(v0 * (float)dh) - 16);
    uint32_t rx1 = (uint32_t)ps_min((int)dw, (int)ceilf(u1 * (float)dw) + 16);
    uint32_t ry1 = (uint32_t)ps_min((int)dh, (int)ceilf(v1 * (float)dh) + 16);
    cbd.roi_x = rx0;
    cbd.roi_y = ry0;
    cbd.roi_w = (rx1 > rx0) ? (rx1 - rx0) : 1u;
    cbd.roi_h = (ry1 > ry0) ? (ry1 - ry0) : 1u;
    cbd.roi_uv = {
      ((float)cbd.roi_x + 0.5f) / (float)dw,
      ((float)cbd.roi_y + 0.5f) / (float)dh,
      ((float)(cbd.roi_x + cbd.roi_w) - 0.5f) / (float)dw,
      ((float)(cbd.roi_y + cbd.roi_h) - 0.5f) / (float)dh
    };

    uint32_t hrx0 = (uint32_t)ps_max(0, (int)floorf(u0 * (float)hw) - 12);
    uint32_t hry0 = (uint32_t)ps_max(0, (int)floorf(v0 * (float)hh) - 12);
    uint32_t hrx1 = (uint32_t)ps_min((int)hw, (int)ceilf(u1 * (float)hw) + 12);
    uint32_t hry1 = (uint32_t)ps_min((int)hh, (int)ceilf(v1 * (float)hh) + 12);
    cbd.hroi_x = hrx0;
    cbd.hroi_y = hry0;
    cbd.hroi_w = (hrx1 > hrx0) ? (hrx1 - hrx0) : 1u;
    cbd.hroi_h = (hry1 > hry0) ? (hry1 - hry0) : 1u;
    cbd.hroi_uv = {
      ((float)cbd.hroi_x + 0.5f) / (float)hw,
      ((float)cbd.hroi_y + 0.5f) / (float)hh,
      ((float)(cbd.hroi_x + cbd.hroi_w) - 0.5f) / (float)hw,
      ((float)(cbd.hroi_y + cbd.hroi_h) - 0.5f) / (float)hh
    };

    bool has_warp = (cfg.slim > 0.004f || cfg.slim_cheek > 0.004f || cfg.slim_nose > 0.004f || cfg.eye > 0.004f);
    bool use_roi_fast = (!split_on && can_copy_bg);
    cbd.warp_full = use_roi_fast ? 0u : 1u;

    size_t cb_used = offsetof(BeautyConstantBuffer, faces) + sizeof(FaceGpuUniform) * (size_t)cbd.face_count;
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      memcpy(m.pData, &cbd, cb_used);
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());

    UINT hgx = (cbd.hroi_w + 15u) / 16u;
    UINT hgy = (cbd.hroi_h + 15u) / 16u;
    UINT rgx = (cbd.roi_w + 15u) / 16u;
    UINT rgy = (cbd.roi_h + 15u) / 16u;

    ctx->CSSetShader(cs_half_sdr.Get(), nullptr, 0);
    ctx->CSSetShaderResources(0, 1, &src_srv);
    ctx->CSSetUnorderedAccessViews(0, 1, half_sdr_uav.GetAddressOf(), nullptr);
    ctx->Dispatch(hgx, hgy, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_mask_low_h.Get(), nullptr, 0);
    ID3D11ShaderResourceView *srvs1[1] = { half_sdr_srv.Get() };
    ctx->CSSetShaderResources(0, 1, srvs1);
    ID3D11UnorderedAccessView *uavs1[4] = { low_uav.Get(), mask_uav.Get(), zone_uav.Get(), aux_uav.Get() };
    ctx->CSSetUnorderedAccessViews(0, 4, uavs1, nullptr);
    ctx->Dispatch(hgx, hgy, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_low_v.Get(), nullptr, 0);
    ID3D11ShaderResourceView *srvs1b[3] = { nullptr, low_srv.Get(), mask_srv.Get() };
    ctx->CSSetShaderResources(0, 3, srvs1b);
    ctx->CSSetUnorderedAccessViews(0, 1, low2_uav.GetAddressOf(), nullptr);
    ctx->Dispatch(hgx, hgy, 1);
    unbind(ctx);

    if (has_warp) {
      ctx->CSSetShader(cs_warp_field.Get(), nullptr, 0);
      ctx->CSSetUnorderedAccessViews(4, 1, warp_uav.GetAddressOf(), nullptr);
      ctx->Dispatch(hgx, hgy, 1);
      unbind(ctx);
    }

    if (use_roi_fast && !in_place) {
      ctx->CopyResource(dres.Get(), sres.Get());
    }

    ID3D11ShaderResourceView *srvs2[5] = { src_srv, low2_srv.Get(), mask_srv.Get(), zone_srv.Get(), aux_srv.Get() };
    if (use_roi_fast && !has_warp) {
      ctx->CSSetShader(cs_retouch.Get(), nullptr, 0);
      ctx->CSSetShaderResources(0, 5, srvs2);
      // Avoid D3D11 SRV/UAV hazard when src_srv and dst_uav alias the same texture.
      ID3D11UnorderedAccessView *ret_u = in_place ? retouch_uav.Get() : dst_uav;
      ctx->CSSetUnorderedAccessViews(0, 1, &ret_u, nullptr);
      ctx->Dispatch(rgx, rgy, 1);
      unbind(ctx);
      if (in_place) {
        D3D11_BOX box = { cbd.roi_x, cbd.roi_y, 0u, cbd.roi_x + cbd.roi_w, cbd.roi_y + cbd.roi_h, 1u };
        ctx->CopySubresourceRegion(dres.Get(), 0, cbd.roi_x, cbd.roi_y, 0, retouch_tex.Get(), 0, &box);
      }
      return;
    }

    ctx->CSSetShader(cs_retouch.Get(), nullptr, 0);
    ctx->CSSetShaderResources(0, 5, srvs2);
    ctx->CSSetUnorderedAccessViews(0, 1, retouch_uav.GetAddressOf(), nullptr);
    ctx->Dispatch(rgx, rgy, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_warp.Get(), nullptr, 0);
    // Keep t1 unbound on use_roi_fast (warp_full==0 && split_on==0 never reads lowTex) so in-place dst_uav never aliases src_srv.
    ID3D11ShaderResourceView *srvs3[6] = {
      retouch_srv.Get(),
      use_roi_fast ? nullptr : src_srv,
      nullptr, nullptr, nullptr,
      has_warp ? warp_srv.Get() : nullptr
    };
    ctx->CSSetShaderResources(0, 6, srvs3);
    ctx->CSSetUnorderedAccessViews(0, 1, &dst_uav, nullptr);
    if (use_roi_fast) {
      ctx->Dispatch(rgx, rgy, 1);
    } else {
      ctx->Dispatch((dw + 15u) / 16u, (dh + 15u) / 16u, 1);
    }
    unbind(ctx);
  }
};

class AsyncFaceTracker {
public:
  ~AsyncFaceTracker() { stop(); }

  bool start() {
    stop();
    if (!tracker.init(false, true)) return false;
    running = true;
    has_pending = false;
    worker = std::thread([this]() { loop(); });
    return true;
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(in_mu);
      running = false;
    }
    in_cv.notify_all();
    if (worker.joinable()) worker.join();
    has_pending = false;
    tracker.shutdown();
  }

  bool is_ready() const { return tracker.ready; }
  bool is_dml() const { return tracker.using_dml; }
  bool wants_frame() const { return running.load(std::memory_order_relaxed) && !has_pending.load(std::memory_order_relaxed); }

  void submit_frame_move(std::vector<uint8_t> &rgba, uint32_t w, uint32_t h) {
    if (!running.load(std::memory_order_relaxed)) return;
    {
      std::lock_guard<std::mutex> lk(in_mu);
      in_w = w; in_h = h;
      in_rgba.swap(rgba);
      in_seq++;
      has_pending.store(true, std::memory_order_relaxed);
    }
    in_cv.notify_one();
  }

  void get_latest_faces(std::vector<DetectedFace> &out) {
    std::lock_guard<std::mutex> lk(out_mu);
    out = latest_faces;
  }

private:
  FaceTrackerDml tracker;
  std::atomic<bool> running{false};
  std::atomic<bool> has_pending{false};
  std::thread worker;
  std::mutex in_mu, out_mu;
  std::condition_variable in_cv;
  std::vector<uint8_t> in_rgba;
  uint32_t in_w = 0, in_h = 0;
  uint64_t in_seq = 0;
  std::vector<DetectedFace> latest_faces;
  FaceOneEuroState euro[kMaxFaces];

  void loop() {
    uint64_t done_seq = 0;
    std::vector<uint8_t> buf;
    uint32_t bw = 0, bh = 0;
    uint8_t prev_sig[64] = {};
    bool has_sig = false;
    int empty_hold = 0;
    int no_face_streak = 0;
    LARGE_INTEGER freq = {}, prev_t = {};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&prev_t);

    while (running.load()) {
      {
        std::unique_lock<std::mutex> lk(in_mu);
        in_cv.wait(lk, [&]() { return !running.load() || (in_seq != done_seq && !in_rgba.empty()); });
        if (!running.load()) break;
        buf.swap(in_rgba);
        bw = in_w; bh = in_h;
        done_seq = in_seq;
        has_pending.store(false, std::memory_order_relaxed);
      }

      uint8_t cur_sig[64] = {};
      float sig_diff = 0.0f;
      for (int gy = 0; gy < 8; gy++) {
        uint32_t sy = (uint32_t)((gy + 0.5f) * (float)bh / 8.0f);
        for (int gx = 0; gx < 8; gx++) {
          uint32_t sx = (uint32_t)((gx + 0.5f) * (float)bw / 8.0f);
          size_t pi = ((size_t)sy * bw + sx) * 4;
          uint8_t lv = (uint8_t)((buf[pi] * 77u + buf[pi + 1] * 150u + buf[pi + 2] * 29u) >> 8);
          int k = gy * 8 + gx;
          cur_sig[k] = lv;
          if (has_sig) sig_diff += fabsf((float)lv - (float)prev_sig[k]);
        }
      }
      float mean_diff = sig_diff / 64.0f;
      bool scene_cut = has_sig && (mean_diff > 46.0f);
      memcpy(prev_sig, cur_sig, sizeof cur_sig);
      bool had_sig = has_sig;
      has_sig = true;
      if (scene_cut) {
        for (uint32_t s = 0; s < kMaxFaces; s++) euro[s].reset();
        tracker.reset_tracking();
        empty_hold = 10;
        no_face_streak = 0;
      }

      if (!scene_cut && had_sig && no_face_streak >= 2 && mean_diff < 1.5f) {
        continue;
      }

      std::vector<DetectedFace> raw;
      tracker.detect_and_landmarks(buf.data(), bw, bh, raw);
      if (raw.empty()) no_face_streak++;
      else no_face_streak = 0;

      LARGE_INTEGER cur_t = {};
      QueryPerformanceCounter(&cur_t);
      float dt = (float)((double)(cur_t.QuadPart - prev_t.QuadPart) / (double)freq.QuadPart);
      prev_t = cur_t;
      if (dt < 0.004f || dt > 0.5f) dt = 0.033f;

      std::vector<DetectedFace> smoothed;
      bool slot_used[kMaxFaces] = {};
      std::vector<int> raw_slot(raw.size(), -1);

      struct PairCand {
        int ri;
        int si;
        float dist;
      };
      std::vector<PairCand> pairs;
      for (size_t ri = 0; ri < raw.size(); ri++) {
        float cx = raw[ri].lm[1][0], cy = raw[ri].lm[1][1];
        for (uint32_t s = 0; s < kMaxFaces; s++) {
          if (!euro[s].active) continue;
          float d = hypotf(cx - euro[s].cx, cy - euro[s].cy);
          if (d < 0.16f) pairs.push_back({ (int)ri, (int)s, d });
        }
      }
      std::sort(pairs.begin(), pairs.end(), [](const PairCand &a, const PairCand &b) { return a.dist < b.dist; });
      for (const auto &pc : pairs) {
        if (raw_slot[pc.ri] >= 0 || slot_used[pc.si]) continue;
        raw_slot[pc.ri] = pc.si;
        slot_used[pc.si] = true;
      }

      for (size_t ri = 0; ri < raw.size(); ri++) {
        int best = raw_slot[ri];
        if (best < 0) {
          for (uint32_t s = 0; s < kMaxFaces; s++) {
            if (!slot_used[s]) { best = (int)s; euro[s].reset(); slot_used[s] = true; break; }
          }
        }
        if (best < 0) break;
        const auto &df = raw[ri];
        euro[best].active = true;
        euro[best].stale_frames = 0;
        euro[best].cx = df.lm[1][0];
        euro[best].cy = df.lm[1][1];

        DetectedFace sf = df;
        for (int k = 0; k < df.lm_count; k++) {
          sf.lm[k][0] = euro[best].fx[k].filter(df.lm[k][0], dt);
          sf.lm[k][1] = euro[best].fy[k].filter(df.lm[k][1], dt);
        }
        smoothed.push_back(sf);
      }
      for (uint32_t s = 0; s < kMaxFaces; s++) {
        if (!slot_used[s] && euro[s].active) {
          euro[s].stale_frames++;
          if (euro[s].stale_frames > 8) euro[s].reset();
        }
      }

      {
        std::lock_guard<std::mutex> lk(out_mu);
        if (!smoothed.empty()) {
          latest_faces = smoothed;
          empty_hold = 0;
        } else if (empty_hold < 2 && !latest_faces.empty()) {
          empty_hold++;
        } else {
          latest_faces.clear();
        }
      }
    }
  }
};

static inline void draw_landmarks_overlay_rgba(std::vector<uint8_t> &rgba, uint32_t w, uint32_t h, const std::vector<DetectedFace> &faces) {
  auto put = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b, float a) {
    if (x < 0 || y < 0 || x >= (int)w || y >= (int)h) return;
    size_t idx = ((size_t)y * w + (size_t)x) * 4;
    rgba[idx + 0] = (uint8_t)(rgba[idx + 0] * (1.0f - a) + r * a);
    rgba[idx + 1] = (uint8_t)(rgba[idx + 1] * (1.0f - a) + g * a);
    rgba[idx + 2] = (uint8_t)(rgba[idx + 2] * (1.0f - a) + b * a);
  };
  auto draw_disc = [&](int cx, int cy, int rad, uint8_t r, uint8_t g, uint8_t b, float a) {
    for (int dy = -rad; dy <= rad; dy++) {
      for (int dx = -rad; dx <= rad; dx++) {
        if (dx * dx + dy * dy <= rad * rad) put(cx + dx, cy + dy, r, g, b, a);
      }
    }
  };
  auto draw_line = [&](int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, float a) {
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    for (int step = 0; step < 4096; step++) {
      put(x0, y0, r, g, b, a);
      if (x0 == x1 && y0 == y1) break;
      int e2 = 2 * err;
      if (e2 >= dy) { err += dy; x0 += sx; }
      if (e2 <= dx) { err += dx; y0 += sy; }
    }
  };
  auto draw_poly = [&](const DetectedFace &f, const int *idx, int n, bool closed, uint8_t r, uint8_t g, uint8_t b) {
    for (int i = 0; i < n - 1 + (closed ? 1 : 0); i++) {
      int a = idx[i], bi = idx[(i + 1) % n];
      int x0 = (int)(f.lm[a][0] * w), y0 = (int)(f.lm[a][1] * h);
      int x1 = (int)(f.lm[bi][0] * w), y1 = (int)(f.lm[bi][1] * h);
      draw_line(x0, y0, x1, y1, r, g, b, 0.85f);
    }
  };

  static const int kOval[] = {10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109};
  static const int kEyeL[] = {33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246};
  static const int kEyeR[] = {362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398};
  static const int kLipO[] = {61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185};
  static const int kBrowL[] = {70,63,105,66,107};
  static const int kBrowR[] = {336,296,334,293,300};

  for (const auto &f : faces) {
    draw_poly(f, kOval, (int)(sizeof(kOval) / sizeof(int)), true, 56, 224, 240);
    draw_poly(f, kEyeL, (int)(sizeof(kEyeL) / sizeof(int)), true, 80, 245, 160);
    draw_poly(f, kEyeR, (int)(sizeof(kEyeR) / sizeof(int)), true, 80, 245, 160);
    draw_poly(f, kLipO, (int)(sizeof(kLipO) / sizeof(int)), true, 255, 115, 150);
    draw_poly(f, kBrowL, (int)(sizeof(kBrowL) / sizeof(int)), false, 255, 210, 65);
    draw_poly(f, kBrowR, (int)(sizeof(kBrowR) / sizeof(int)), false, 255, 210, 65);

    int dot_r = ps_max(1, (int)(ps_min(w, h) / 420u));
    for (int k = 0; k < ps_min(f.lm_count, 468); k++) {
      draw_disc((int)(f.lm[k][0] * w), (int)(f.lm[k][1] * h), dot_r, 255, 209, 0, 0.72f);
    }
    if (f.lm_count >= 478) {
      int iris_centers[2] = { 468, 473 };
      for (int e = 0; e < 2; e++) {
        int c = iris_centers[e];
        float cx = f.lm[c][0] * w, cy = f.lm[c][1] * h;
        float rad = 0.0f;
        for (int p = 1; p <= 4; p++) {
          rad += hypotf(f.lm[c + p][0] * w - cx, f.lm[c + p][1] * h - cy);
        }
        rad *= 0.25f;
        int steps = ps_max(24, (int)(rad * 6.0f));
        for (int s = 0; s < steps; s++) {
          float a = 6.2831853f * (float)s / (float)steps;
          draw_disc((int)(cx + cosf(a) * rad), (int)(cy + sinf(a) * rad), 1, 255, 65, 85, 0.95f);
        }
        draw_disc((int)cx, (int)cy, dot_r + 1, 255, 65, 85, 0.98f);
      }
    }
  }
}

}  // namespace ps_beauty
