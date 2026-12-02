#pragma once

#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ort/onnxruntime_c_api.h"

namespace ps_beauty {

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

  static BeautySettings from_preset(const std::string &m) {
    BeautySettings b;
    b.mode = m;
    if (m == "lv1") {
      b.smooth = 0.28f; b.detail = 0.78f; b.bright = 0.16f; b.cool_pink = 0.08f;
      b.dark_circle = 0.35f; b.nasolabial = 0.20f;
      b.slim = 0.08f; b.slim_cheek = 0.04f; b.slim_nose = 0.00f;
      b.eye = 0.08f; b.aegyo_sal = 0.05f; b.iris_bright = 0.15f; b.lip_tint = 0.12f;
    } else if (m == "lv2" || m == "natural") {
      b.mode = "lv2";
      b.smooth = 0.48f; b.detail = 0.68f; b.bright = 0.30f; b.cool_pink = 0.24f;
      b.dark_circle = 0.55f; b.nasolabial = 0.35f;
      b.slim = 0.20f; b.slim_cheek = 0.12f; b.slim_nose = 0.10f;
      b.eye = 0.16f; b.aegyo_sal = 0.18f; b.iris_bright = 0.30f; b.lip_tint = 0.26f;
    } else if (m == "lv3") {
      b.smooth = 0.66f; b.detail = 0.58f; b.bright = 0.44f; b.cool_pink = 0.38f;
      b.dark_circle = 0.72f; b.nasolabial = 0.52f;
      b.slim = 0.34f; b.slim_cheek = 0.24f; b.slim_nose = 0.20f;
      b.eye = 0.26f; b.aegyo_sal = 0.32f; b.iris_bright = 0.45f; b.lip_tint = 0.40f;
    } else if (m == "lv4" || m == "studio") {
      b.mode = "lv4";
      b.smooth = 0.80f; b.detail = 0.48f; b.bright = 0.56f; b.cool_pink = 0.52f;
      b.dark_circle = 0.86f; b.nasolabial = 0.68f;
      b.slim = 0.48f; b.slim_cheek = 0.34f; b.slim_nose = 0.30f;
      b.eye = 0.36f; b.aegyo_sal = 0.44f; b.iris_bright = 0.58f; b.lip_tint = 0.54f;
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
            cool_pink > 0.005f || dark_circle > 0.005f || lip_tint > 0.005f);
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
  Float4 warp_src[8];
  Float4 warp_dst[8];
  Float4 oval[12];
};

struct BeautyConstantBuffer {
  uint32_t width;
  uint32_t height;
  uint32_t face_count;
  uint32_t split_on;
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
  float pad0;
  FaceGpuUniform faces[2];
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

static inline float sample_rgb_bilinear(const uint8_t *rgba, uint32_t w, uint32_t h, float x, float y, int c) {
  if (x < -0.5f || y < -0.5f || x > (float)w - 0.5f || y > (float)h - 0.5f) return 0.0f;
  int x0 = (int)floorf(x);
  int y0 = (int)floorf(y);
  float fx = x - (float)x0;
  float fy = y - (float)y0;
  auto at = [&](int px, int py) -> float {
    if (px < 0 || py < 0 || px >= (int)w || py >= (int)h) return 0.0f;
    return (float)rgba[((size_t)py * w + (size_t)px) * 4 + (size_t)c];
  };
  float v00 = at(x0, y0);
  float v10 = at(x0 + 1, y0);
  float v01 = at(x0, y0 + 1);
  float v11 = at(x0 + 1, y0 + 1);
  return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) + (v01 * (1.0f - fx) + v11 * fx) * fy;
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
  float el_rx = ps_max(0.008f, 0.58f * dist_asp(eye_lo, eye_li));
  float el_ry = ps_max(0.005f, 0.78f * dist_asp(eye_lt, eye_lb));
  float er_rx = ps_max(0.008f, 0.58f * dist_asp(eye_ri, eye_ro));
  float er_ry = ps_max(0.005f, 0.78f * dist_asp(eye_rt, eye_rb));

  Float2 fc = { 0.5f * (cheek_l.x + cheek_r.x), 0.5f * (forehead.y + chin.y) };
  float face_w = ps_max(0.04f, dist_asp(cheek_l, cheek_r));
  float face_h = ps_max(0.05f, dist_asp(forehead, chin));
  float ax_x = (er_c.x - el_c.x) * asp;
  float ax_y = er_c.y - el_c.y;
  float alen = sqrtf(ax_x * ax_x + ax_y * ax_y);
  if (alen > 1e-5f) { ax_x /= alen; ax_y /= alen; }
  else { ax_x = 1.0f; ax_y = 0.0f; }

  u.active_and_center = { 1.0f, fc.x, fc.y, ps_max(face_w, face_h) };
  u.axis_and_scale = { ax_x, ax_y, asp, face_w };
  u.eye_l = { el_c.x, el_c.y, el_rx, el_ry };
  u.eye_r = { er_c.x, er_c.y, er_rx, er_ry };

  if (f.lm_count >= 478) {
    Float2 il = pt(468);
    float il_r = 0.25f * (dist_asp(il, pt(469)) + dist_asp(il, pt(470)) + dist_asp(il, pt(471)) + dist_asp(il, pt(472)));
    Float2 ir = pt(473);
    float ir_r = 0.25f * (dist_asp(ir, pt(474)) + dist_asp(ir, pt(475)) + dist_asp(ir, pt(476)) + dist_asp(ir, pt(477)));
    u.iris_l = { il.x, il.y, ps_max(0.004f, il_r), el_rx * 1.65f };
    u.iris_r = { ir.x, ir.y, ps_max(0.004f, ir_r), er_rx * 1.65f };
  } else {
    u.iris_l = { el_c.x, el_c.y, el_rx * 0.36f, el_rx * 1.65f };
    u.iris_r = { er_c.x, er_c.y, er_rx * 0.36f, er_rx * 1.65f };
  }

  Float2 bl0 = pt(70), bl1 = pt(105), bl2 = pt(107), bl3 = pt(52);
  Float2 br0 = pt(336), br1 = pt(334), br2 = pt(300), br3 = pt(282);
  u.brow_l = { 0.25f * (bl0.x + bl1.x + bl2.x + bl3.x), 0.25f * (bl0.y + bl1.y + bl2.y + bl3.y), ps_max(0.014f, 0.68f * dist_asp(bl0, bl2)), ps_max(0.008f, face_h * 0.062f) };
  u.brow_r = { 0.25f * (br0.x + br1.x + br2.x + br3.x), 0.25f * (br0.y + br1.y + br2.y + br3.y), ps_max(0.014f, 0.68f * dist_asp(br0, br2)), ps_max(0.008f, face_h * 0.062f) };

  Float2 ml = pt(61), mr = pt(291), mu = pt(0), md = pt(17), miu = pt(13), mid = pt(14);
  u.lip_outer = { 0.5f * (ml.x + mr.x), 0.5f * (mu.y + md.y), ps_max(0.01f, 0.54f * dist_asp(ml, mr)), ps_max(0.006f, 0.60f * dist_asp(mu, md)) };
  u.lip_inner = { 0.5f * (ml.x + mr.x), 0.5f * (miu.y + mid.y), ps_max(0.007f, 0.42f * dist_asp(ml, mr)), ps_max(0.002f, 0.55f * dist_asp(miu, mid)) };

  Float2 nwl = pt(129), nwr = pt(358);
  u.nose_wing_l = { nwl.x, nwl.y, nose_tip.x, nose_tip.y };
  u.nose_wing_r = { nwr.x, nwr.y, face_w * 0.24f, face_h * 0.16f };

  Float2 uel = { 0.5f * (eye_lb.x + pt(111).x), eye_lb.y + (pt(111).y - eye_lb.y) * 0.48f };
  Float2 uer = { 0.5f * (eye_rb.x + pt(340).x), eye_rb.y + (pt(340).y - eye_rb.y) * 0.48f };
  u.dark_l = { uel.x, uel.y, el_rx * 1.15f, ps_max(0.006f, face_h * 0.055f) };
  u.dark_r = { uer.x, uer.y, er_rx * 1.15f, ps_max(0.006f, face_h * 0.055f) };

  Float2 nfl = { 0.5f * (pt(205).x + ml.x) * 0.5f + 0.5f * pt(206).x, 0.5f * (nwl.y + ml.y) };
  Float2 nfr = { 0.5f * (pt(425).x + mr.x) * 0.5f + 0.5f * pt(426).x, 0.5f * (nwr.y + mr.y) };
  u.naso_l = { nfl.x, nfl.y, ps_max(0.008f, face_w * 0.11f), ps_max(0.012f, face_h * 0.095f) };
  u.naso_r = { nfr.x, nfr.y, ps_max(0.008f, face_w * 0.11f), ps_max(0.012f, face_h * 0.095f) };

  Float2 agl = { el_c.x, eye_lb.y + ps_max(0.003f, el_ry * 0.62f) };
  Float2 agr = { er_c.x, eye_rb.y + ps_max(0.003f, er_ry * 0.62f) };
  u.aegyo_l = { agl.x, agl.y, el_rx * 0.92f, ps_max(0.003f, el_ry * 0.45f) };
  u.aegyo_r = { agr.x, agr.y, er_rx * 0.92f, ps_max(0.003f, er_ry * 0.45f) };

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

  static const int kOval24[24] = {
    10, 338, 297, 332, 284, 389, 454, 323, 361, 397, 379, 400,
    152, 148, 176, 150, 172, 132, 234, 162, 54, 103, 67, 109
  };
  for (int i = 0; i < 12; i++) {
    Float2 p0 = pt(kOval24[i * 2 + 0]);
    Float2 p1 = pt(kOval24[i * 2 + 1]);
    u.oval[i] = { p0.x, p0.y, p1.x, p1.y };
  }
}

class FaceTrackerDml {
public:
  bool ready = false;
  bool using_dml = false;
  int landmarker_size = 256;
  int landmarker_pts = 478;
  std::string provider_name = "Unavailable";
  std::string last_err;

  ~FaceTrackerDml() { shutdown(); }

  void shutdown() {
    ready = false;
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

  bool init() {
    if (ready) return true;
    shutdown();
    last_err.clear();

    std::wstring edir = exe_dir_w();
    std::wstring adir = local_app_dir_w();

    std::vector<std::wstring> dll_cands = {
      edir + L"\\onnxruntime.dll",
      adir + L"\\onnxruntime.dll",
      edir + L"\\..\\..\\..\\beauty_deps\\bin\\onnxruntime.dll",
      L"..\\beauty_deps\\bin\\onnxruntime.dll",
      L"C:\\Users\\pengx\\AppData\\Local\\PrismScale\\onnxruntime.dll"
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
    std::wstring dml_path = dll_dir + L"\\DirectML.dll";
    if (file_exists_w(dml_path)) {
      LoadLibraryExW(dml_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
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
      L"..\\beauty_deps\\models",
      L"C:\\Users\\pengx\\AppData\\Local\\PrismScale\\models"
    };
    std::wstring det_path, lm_path;
    for (const auto &d : model_dirs) {
      if (det_path.empty() && file_exists_w(d + L"\\face_detection_short_range.onnx")) {
        det_path = d + L"\\face_detection_short_range.onnx";
      }
      if (lm_path.empty() && file_exists_w(d + L"\\face_landmarker_Nx3x256x256.onnx")) {
        lm_path = d + L"\\face_landmarker_Nx3x256x256.onnx";
        landmarker_size = 256;
        landmarker_pts = 478;
      }
    }
    if (lm_path.empty()) {
      for (const auto &d : model_dirs) {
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
      api->DisableMemPattern(opts);

      used_dml = false;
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

      OrtStatus *cs = api->CreateSession(env, mpath.c_str(), opts, out_sess);
      if (cs && used_dml) {
        api->ReleaseStatus(cs);
        api->ReleaseSessionOptions(opts);
        used_dml = false;
        if (!check(api->CreateSessionOptions(&opts), "CreateSessionOptionsFallback")) return false;
        api->SetIntraOpNumThreads(opts, 4);
        api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        cs = api->CreateSession(env, mpath.c_str(), opts, out_sess);
      }
      api->ReleaseSessionOptions(opts);
      return check(cs, "CreateSession");
    };

    bool dml1 = false, dml2 = false;
    if (!make_session(det_path, &det_sess, dml1)) { shutdown(); return false; }
    if (!make_session(lm_path, &lm_sess, dml2)) { shutdown(); return false; }

    using_dml = dml1 && dml2;
    provider_name = using_dml ? "DirectML GPU (ONNX Runtime)" : "CPU (ONNX Runtime)";
    init_anchors();
    ready = true;
    return true;
  }

  void reset_tracking() {
    prev_roi_count = 0;
    frame_counter = 0;
  }

  bool detect_and_landmarks(
    const uint8_t *rgba, uint32_t w, uint32_t h,
    std::vector<DetectedFace> &out_faces,
    double *out_det_ms = nullptr, double *out_lm_ms = nullptr
  ) {
    out_faces.clear();
    if (!ready || !rgba || w < 32 || h < 32) return false;

    double t0 = now_ms();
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

      for (int y = 0; y < DS; y++) {
        float sy = ry0 + ((float)y - pad_y) * inv_scale;
        bool y_in = (sy >= ry0 - 0.5f && sy <= ry0 + rh - 0.5f);
        for (int x = 0; x < DS; x++) {
          float sx = rx0 + ((float)x - pad_x) * inv_scale;
          float r = 0.0f, g = 0.0f, b = 0.0f;
          if (y_in && sx >= rx0 - 0.5f && sx <= rx0 + rw - 0.5f) {
            r = sample_rgb_bilinear(rgba, w, h, sx, sy, 0);
            g = sample_rgb_bilinear(rgba, w, h, sx, sy, 1);
            b = sample_rgb_bilinear(rgba, w, h, sx, sy, 2);
          }
          size_t idx = (size_t)y * DS + (size_t)x;
          det_in_buf[0 * DS * DS + idx] = (r - 127.5f) / 127.5f;
          det_in_buf[1 * DS * DS + idx] = (g - 127.5f) / 127.5f;
          det_in_buf[2 * DS * DS + idx] = (b - 127.5f) / 127.5f;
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
        if (pbw < 8.0f || pbh < 8.0f) continue;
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
    for (uint32_t y = 0; y < h; y += 8) {
      const uint8_t *row = rgba + (size_t)y * w * 4;
      for (uint32_t x = 0; x < w; x += 8) {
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
      float bx0 = (float)(min_x > 8 ? min_x - 8 : 0);
      float by0 = (float)(min_y > 8 ? min_y - 8 : 0);
      float bx1 = (float)ps_min(w, max_x + 16);
      float by1 = (float)ps_min(h, max_y + 16);
      if ((bx1 - bx0) >= (float)w * 0.16f && (by1 - by0) >= (float)h * 0.16f) {
        vx0 = bx0; vy0 = by0; vw = bx1 - bx0; vh = by1 - by0;
      }
    }

    std::vector<DetCand> cands;
    for (int p = 0; p < prev_roi_count; p++) {
      float pcx = prev_roi[p][0] * (float)w;
      float pcy = prev_roi[p][1] * (float)h;
      float pside = ps_max(64.0f, prev_roi[p][2] * ps_max((float)w, (float)h) * 2.8f);
      float rx0 = ps_max(0.0f, pcx - pside * 0.5f);
      float ry0 = ps_max(0.0f, pcy - pside * 0.5f);
      float rx1 = ps_min((float)w, rx0 + pside);
      float ry1 = ps_min((float)h, ry0 + pside);
      run_det_roi(rx0, ry0, rx1 - rx0, ry1 - ry0, 0.48f, cands);
    }

    if (cands.empty() || (frame_counter & 3u) == 0u) {
      run_det_roi(vx0, vy0, vw, vh, 0.50f, cands);
    }

    if (cands.empty()) {
      run_det_roi(vx0 + vw * 0.20f, vy0, vw * 0.60f, vh * 0.72f, 0.48f, cands);
      if (vw > vh * 1.10f || cands.empty()) {
        run_det_roi(vx0, vy0, vw * 0.58f, vh * 0.76f, 0.48f, cands);
        run_det_roi(vx0 + vw * 0.42f, vy0, vw * 0.58f, vh * 0.76f, 0.48f, cands);
      }
      if (cands.empty()) {
        run_det_roi(vx0 + vw * 0.28f, vy0 + vh * 0.04f, vw * 0.44f, vh * 0.52f, 0.46f, cands);
      }
    }
    frame_counter++;

    double t1 = now_ms();
    if (out_det_ms) *out_det_ms = t1 - t0;
    if (cands.empty()) {
      prev_roi_count = 0;
      if (out_lm_ms) *out_lm_ms = 0.0;
      return true;
    }

    std::sort(cands.begin(), cands.end(), [](const DetCand &a, const DetCand &b) { return a.score > b.score; });
    std::vector<bool> used(cands.size(), false);
    std::vector<DetCand> nms_out;
    for (size_t i = 0; i < cands.size() && nms_out.size() < 2; i++) {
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
        if (iou > 0.30f) {
          used[j] = true;
          wsum += o.score;
          for (int k = 0; k < 16; k++) blend.d[k] += o.d[k] * o.score;
        }
      }
      if (wsum > 1e-6f) {
        for (int k = 0; k < 16; k++) blend.d[k] /= wsum;
      }
      nms_out.push_back(blend);
    }

    double t2 = now_ms();
    const int LS = landmarker_size;
    lm_in_buf.resize((size_t)3 * LS * LS);
    int next_roi_count = 0;
    for (const auto &det : nms_out) {
      float cx = det.d[0];
      float cy = det.d[1];
      float bw = det.d[2];
      float bh = det.d[3];
      float side = 1.5f * ps_max(bw, bh);
      if (side < 12.0f) continue;

      float kp0x = det.d[4];
      float kp0y = det.d[5];
      float kp1x = det.d[6];
      float kp1y = det.d[7];
      float ang = atan2f(kp1y - kp0y, kp1x - kp0x);
      float ca = cosf(ang), sa = sinf(ang);
      float step = side / (float)LS;
      float half = (float)LS * 0.5f;

      for (int v = 0; v < LS; v++) {
        float dv = ((float)v - half) * step;
        for (int u = 0; u < LS; u++) {
          float du = ((float)u - half) * step;
          float sx = cx + ca * du - sa * dv;
          float sy = cy + sa * du + ca * dv;
          float r = sample_rgb_bilinear(rgba, w, h, sx, sy, 0) * (1.0f / 255.0f);
          float g = sample_rgb_bilinear(rgba, w, h, sx, sy, 1) * (1.0f / 255.0f);
          float b = sample_rgb_bilinear(rgba, w, h, sx, sy, 2) * (1.0f / 255.0f);
          size_t idx = (size_t)v * LS + (size_t)u;
          lm_in_buf[0 * LS * LS + idx] = r;
          lm_in_buf[1 * LS * LS + idx] = g;
          lm_in_buf[2 * LS * LS + idx] = b;
        }
      }

      int64_t lm_shape[4] = { 1, 3, LS, LS };
      OrtValue *lm_in = nullptr;
      OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
        mem_info, lm_in_buf.data(), lm_in_buf.size() * sizeof(float), lm_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &lm_in
      );
      if (st) { api->ReleaseStatus(st); continue; }

      const char *lm_in_names[1] = { "input" };
      const char *lm_out_names[2] = { "landmarks", "score" };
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
      float fscore = ps_b_sigmoid(lsc_ptr[0]);
      if (fscore >= 0.42f) {
        DetectedFace df;
        df.score = fscore;
        df.lm_count = landmarker_pts;
        float inv_w = 1.0f / (float)w;
        float inv_h = 1.0f / (float)h;
        for (int k = 0; k < landmarker_pts; k++) {
          float du = (lm_ptr[k * 3 + 0] - half) * step;
          float dv = (lm_ptr[k * 3 + 1] - half) * step;
          float fx = cx + ca * du - sa * dv;
          float fy = cy + sa * du + ca * dv;
          df.lm[k][0] = fx * inv_w;
          df.lm[k][1] = fy * inv_h;
        }
        out_faces.push_back(df);
        if (next_roi_count < 2) {
          prev_roi[next_roi_count][0] = cx * inv_w;
          prev_roi[next_roi_count][1] = cy * inv_h;
          prev_roi[next_roi_count][2] = ps_max(bw, bh) / ps_max((float)w, (float)h);
          next_roi_count++;
        }
      }
      api->ReleaseValue(lm_outs[0]);
      api->ReleaseValue(lm_outs[1]);
    }
    prev_roi_count = next_roi_count;
    if (out_lm_ms) *out_lm_ms = now_ms() - t2;
    return true;
  }

private:
  HMODULE ort_dll = nullptr;
  const OrtApi *api = nullptr;
  OrtEnv *env = nullptr;
  OrtMemoryInfo *mem_info = nullptr;
  OrtSession *det_sess = nullptr;
  OrtSession *lm_sess = nullptr;
  std::vector<float> anchors;
  std::vector<float> det_in_buf;
  std::vector<float> lm_in_buf;
  float prev_roi[2][3] = {};
  int prev_roi_count = 0;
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
  float4 warp_src[8];
  float4 warp_dst[8];
  float4 oval[12];
};

cbuffer BeautyCB : register(b0) {
  uint width;
  uint height;
  uint face_count;
  uint split_on;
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
  float pad0;
  FaceData faces[2];
};

Texture2D<float4> srcTex : register(t0);
Texture2D<float4> lowTex : register(t1);
Texture2D<float4> maskTex : register(t2);
SamplerState linSamp : register(s0);
RWTexture2D<float4> out0 : register(u0);
RWTexture2D<float4> out1 : register(u1);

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
void CSBeautyMaskAndLow(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 inv_sz = 1.0 / float2(width, height);
  float2 uv = (float2(id.xy) + 0.5) * inv_sz;
  float3 orig = srcTex.SampleLevel(linSamp, uv, 0).rgb;
  float3 c0 = to_sdr(orig);

  float skin_m = 0.0;
  float dark_m = 0.0;
  float iris_m = 0.0;
  float mouth_m = 0.0;
  float step_px = 1.5;

  [unroll]
  for (uint fi = 0; fi < 2; fi++) {
    if (fi >= face_count || faces[fi].active_and_center.x < 0.5) continue;
    FaceData f = faces[fi];
    float fsz = f.active_and_center.w;
    float asp = f.axis_and_scale.z;
    float2 ax = f.axis_and_scale.xy;
    float2 fc = f.active_and_center.yz;
    float2 dfc = float2((uv.x - fc.x) * asp, uv.y - fc.y);
    if (dot(dfc, dfc) > fsz * fsz * 1.15) continue;

    float sd = oval_sdf(f, uv);
    float feather = max(0.010, fsz * 0.075);
    float in_face = 1.0 - smoothstep(-feather * 0.30, feather * 0.70, sd);
    float sp = skin_prob(c0);

    float2 neck_c = float2(fc.x, fc.y + fsz * 0.56);
    float2 dn = float2((uv.x - neck_c.x) * asp / max(fsz * 0.36, 0.02), (uv.y - neck_c.y) / max(fsz * 0.34, 0.02));
    float neck_env = (1.0 - smoothstep(0.35, 1.05, length(dn))) * smoothstep(fc.y + fsz * 0.22, fc.y + fsz * 0.42, uv.y);
    float neck_skin = neck_env * smoothstep(0.28, 0.72, sp) * 0.58;

    float de_l = ellipse_dist(uv, f.eye_l, ax, asp);
    float de_r = ellipse_dist(uv, f.eye_r, ax, asp);
    float db_l = ellipse_dist(uv, f.brow_l, ax, asp);
    float db_r = ellipse_dist(uv, f.brow_r, ax, asp);
    float dl_o = ellipse_dist(uv, f.lip_outer, ax, asp);
    float dl_i = ellipse_dist(uv, f.lip_inner, ax, asp);

    float protect = 1.0;
    protect *= smoothstep(0.95, 1.38, de_l);
    protect *= smoothstep(0.95, 1.38, de_r);
    float brow_zone = max(1.0 - smoothstep(0.72, 1.18, db_l), 1.0 - smoothstep(0.72, 1.18, db_r));
    float hair_dark = 1.0 - smoothstep(0.16, 0.44, dot(c0, float3(0.299, 0.587, 0.114)));
    protect *= 1.0 - brow_zone * lerp(0.12, 0.92, hair_dark);
    protect *= smoothstep(0.90, 1.28, dl_o);

    float face_sm = in_face * protect * lerp(0.18, 1.0, smoothstep(0.05, 0.42, sp));
    float sm = max(face_sm, neck_skin);
    if (sm > skin_m) {
      skin_m = sm;
      step_px = clamp(fsz * float(height) * 0.0055, 1.0, 4.2);
    }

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

      float teeth = (1.0 - smoothstep(0.55, 1.05, dl_i)) * smoothstep(0.38, 0.62, dot(c0, float3(0.33, 0.34, 0.33)));
      mouth_m = max(mouth_m, teeth);
    }
  }

  float3 low_c = c0;
  if (skin_m > 0.006 || dark_m > 0.006) {
    float sigma_r = 0.10 + 0.11 * smooth_amt;
    float inv_2sr2 = 1.0 / (2.0 * sigma_r * sigma_r);
    float3 acc = c0;
    float wsum = 1.0;
    static const float gw[6] = { 0.94, 0.78, 0.56, 0.36, 0.20, 0.09 };
    [unroll]
    for (int k = 1; k <= 6; k++) {
      float dx = float(k) * step_px * inv_sz.x;
      float3 s1 = to_sdr(srcTex.SampleLevel(linSamp, uv + float2( dx, 0.0), 0).rgb);
      float3 s2 = to_sdr(srcTex.SampleLevel(linSamp, uv + float2(-dx, 0.0), 0).rgb);
      float3 d1 = s1 - c0;
      float3 d2 = s2 - c0;
      float w1 = gw[k - 1] * exp(-dot(d1, d1) * inv_2sr2);
      float w2 = gw[k - 1] * exp(-dot(d2, d2) * inv_2sr2);
      acc += s1 * w1 + s2 * w2;
      wsum += w1 + w2;
    }
    low_c = acc / wsum;
  }

  out0[id.xy] = float4(low_c, 1.0);
  out1[id.xy] = float4(skin_m, dark_m, iris_m, mouth_m);
}

[numthreads(16, 16, 1)]
void CSBeautyRetouch(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 inv_sz = 1.0 / float2(width, height);
  float2 uv = (float2(id.xy) + 0.5) * inv_sz;
  float4 orig4 = srcTex.SampleLevel(linSamp, uv, 0);
  float3 orig = orig4.rgb;
  float4 m = maskTex.SampleLevel(linSamp, uv, 0);
  float skin_m = m.x;
  float dark_m = m.y;
  float iris_m = m.z;
  float teeth_m = m.w;

  float naso_m = 0.0;
  float aegyo_m = 0.0;
  float lip_m = 0.0;
  float active_fsz = 0.32;
  [unroll]
  for (uint fi = 0; fi < 2; fi++) {
    if (fi >= face_count || faces[fi].active_and_center.x < 0.5) continue;
    FaceData f = faces[fi];
    float fsz = f.active_and_center.w;
    float asp = f.axis_and_scale.z;
    float2 ax = f.axis_and_scale.xy;
    float2 fc = f.active_and_center.yz;
    float2 dfc = float2((uv.x - fc.x) * asp, uv.y - fc.y);
    if (dot(dfc, dfc) > fsz * fsz * 1.15) continue;
    active_fsz = fsz;

    float dnl = ellipse_dist(uv, f.naso_l, ax, asp);
    float dnr = ellipse_dist(uv, f.naso_r, ax, asp);
    float nm = max(1.0 - smoothstep(0.32, 1.12, dnl), 1.0 - smoothstep(0.32, 1.12, dnr));
    naso_m = max(naso_m, nm * skin_m);

    float dal = ellipse_dist(uv, f.aegyo_l, ax, asp);
    float dar = ellipse_dist(uv, f.aegyo_r, ax, asp);
    float de_l = ellipse_dist(uv, f.eye_l, ax, asp);
    float de_r = ellipse_dist(uv, f.eye_r, ax, asp);
    float am = max(1.0 - smoothstep(0.30, 1.05, dal), 1.0 - smoothstep(0.30, 1.05, dar));
    am *= smoothstep(0.88, 1.16, min(de_l, de_r));
    aegyo_m = max(aegyo_m, am);

    float dlo = ellipse_dist(uv, f.lip_outer, ax, asp);
    float dli = ellipse_dist(uv, f.lip_inner, ax, asp);
    float lm = (1.0 - smoothstep(0.68, 1.05, dlo)) * smoothstep(0.62, 1.00, dli);
    lip_m = max(lip_m, lm);
  }

  if (skin_m < 0.004 && dark_m < 0.004 && iris_m < 0.004 && teeth_m < 0.004 && aegyo_m < 0.004 && lip_m < 0.004) {
    out0[id.xy] = orig4;
    return;
  }

  float3 c0 = to_sdr(orig);
  float3 low0 = lowTex.SampleLevel(linSamp, uv, 0).rgb;
  float3 res = c0;

  if (skin_m > 0.004 && smooth_amt > 0.004) {
    float step_px = clamp(active_fsz * float(height) * 0.0055, 1.0, 4.2);
    float sr2 = 0.11 + 0.11 * smooth_amt;
    float inv2 = 1.0 / (2.0 * sr2 * sr2);
    float3 low_acc = low0;
    float wsum = 1.0;
    static const float gw[6] = { 0.94, 0.78, 0.56, 0.36, 0.20, 0.09 };
    [unroll]
    for (int k = 1; k <= 6; k++) {
      float dy = float(k) * step_px * inv_sz.y;
      float3 s1 = lowTex.SampleLevel(linSamp, uv + float2(0.0,  dy), 0).rgb;
      float3 s2 = lowTex.SampleLevel(linSamp, uv + float2(0.0, -dy), 0).rgb;
      float m1 = maskTex.SampleLevel(linSamp, uv + float2(0.0,  dy), 0).x;
      float m2 = maskTex.SampleLevel(linSamp, uv + float2(0.0, -dy), 0).x;
      float3 d1 = s1 - low0;
      float3 d2 = s2 - low0;
      float w1 = gw[k - 1] * exp(-dot(d1, d1) * inv2) * lerp(0.18, 1.0, m1);
      float w2 = gw[k - 1] * exp(-dot(d2, d2) * inv2) * lerp(0.18, 1.0, m2);
      low_acc += s1 * w1 + s2 * w2;
      wsum += w1 + w2;
    }
    float3 low_smooth = low_acc / wsum;

    float f_rad = clamp(active_fsz * float(height) * 0.0018, 1.0, 2.2);
    float3 fine_blur = 0.40 * c0 + 0.15 * (
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2( f_rad * inv_sz.x, 0.0), 0).rgb) +
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2(-f_rad * inv_sz.x, 0.0), 0).rgb) +
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2(0.0,  f_rad * inv_sz.y), 0).rgb) +
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2(0.0, -f_rad * inv_sz.y), 0).rgb)
    );
    float3 pores = c0 - fine_blur;
    float3 blotches = fine_blur - low_smooth;
    float b_luma = dot(blotches, float3(0.299, 0.587, 0.114));
    float red_spot = max(0.0, blotches.r - blotches.g * 1.15);
    float spot_damp = (b_luma < -0.010 || red_spot > 0.014) ? lerp(1.0, 0.08, smooth_amt) : lerp(1.0, 0.22, smooth_amt);
    float pore_luma = dot(pores, float3(0.299, 0.587, 0.114));
    float pore_damp = (pore_luma < -0.016) ? lerp(1.0, 0.28, smooth_amt) : 1.0;
    float pore_gain = lerp(1.0, clamp(detail_keep, 0.28, 0.92), smooth_amt) * pore_damp;
    float3 freq_sep = saturate(low_smooth + blotches * spot_damp + pores * pore_gain);
    res = lerp(res, freq_sep, skin_m);
  }

  if (dark_m > 0.004 && dark_amt > 0.004) {
    float off_y = clamp(active_fsz * 0.052, 0.012, 0.065);
    float3 cheek_ref = lowTex.SampleLevel(linSamp, uv + float2(0.0, off_y), 0).rgb;
    float3 ycc_cur = rgb_to_ycbcr(res);
    float3 ycc_ref = rgb_to_ycbcr(cheek_ref);
    float dy = max(0.0, ycc_ref.x - ycc_cur.x);
    ycc_cur.x = saturate(ycc_cur.x + dy * (0.62 * dark_amt) + 0.022 * dark_amt);
    ycc_cur.y = lerp(ycc_cur.y, min(ycc_cur.y, ycc_ref.y), 0.45 * dark_amt);
    ycc_cur.z = lerp(ycc_cur.z, ycc_ref.z, 0.35 * dark_amt);
    res = lerp(res, ycbcr_to_rgb(ycc_cur), dark_m * 0.84);
  }

  if (naso_m > 0.004 && naso_amt > 0.004) {
    float off_x = clamp(active_fsz * 0.036, 0.008, 0.045);
    float off_y = clamp(active_fsz * 0.016, 0.004, 0.022);
    float3 ref_l = lowTex.SampleLevel(linSamp, uv + float2(-off_x, -off_y), 0).rgb;
    float3 ref_r = lowTex.SampleLevel(linSamp, uv + float2( off_x, -off_y), 0).rgb;
    float3 cheek_hi = max(ref_l, ref_r);
    float3 soft_nf = max(res, lerp(res, cheek_hi, 0.48 * naso_amt));
    res = lerp(res, saturate(soft_nf + 0.012 * naso_amt), naso_m * 0.78);
  }

  if (skin_m > 0.004 && (bright_amt > 0.004 || cool_pink_amt > 0.004)) {
    float b = bright_amt;
    float cp = cool_pink_amt;
    float3 ycc = rgb_to_ycbcr(res);
    float y0 = ycc.x;
    float filmic_lift = (0.23 * b + 0.05 * cp) * pow(saturate(1.0 - y0), 1.28) * smoothstep(0.06, 0.26, y0);
    float highlight_glow = smoothstep(0.56, 0.88, y0) * (0.028 * b + 0.022 * cp);
    ycc.x = saturate(y0 + filmic_lift + highlight_glow);
    float yellow_cut = smoothstep(0.22, 0.78, y0) * (0.014 * b + 0.016 * cp);
    ycc.y = ycc.y + yellow_cut * 0.42;
    ycc.z = ycc.z + smoothstep(0.20, 0.80, y0) * (0.008 * b + 0.018 * cp);
    float3 clean_skin = ycbcr_to_rgb(ycc);
    res = lerp(res, clean_skin, skin_m * 0.90);
  }

  if (aegyo_m > 0.004 && aegyo_amt > 0.004) {
    float3 pearl = saturate(res + float3(0.036, 0.032, 0.029) * aegyo_amt);
    res = lerp(res, pearl, aegyo_m * 0.66);
  }

  if (iris_m > 0.004 && iris_amt > 0.004) {
    float3 blur_e = 0.25 * (
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2( inv_sz.x, 0.0), 0).rgb) +
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2(-inv_sz.x, 0.0), 0).rgb) +
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2(0.0,  inv_sz.y), 0).rgb) +
      to_sdr(srcTex.SampleLevel(linSamp, uv + float2(0.0, -inv_sz.y), 0).rgb)
    );
    float3 sharp_e = saturate(res + (res - blur_e) * (0.95 * iris_amt));
    float y_e = dot(sharp_e, float3(0.299, 0.587, 0.114));
    float catchlight = smoothstep(0.45, 0.84, y_e) * 0.10 * iris_amt;
    sharp_e = saturate(sharp_e * (1.0 + 0.07 * iris_amt) + catchlight);
    res = lerp(res, sharp_e, iris_m * 0.85);
  }

  if (lip_m > 0.004 && lip_amt > 0.004) {
    float y_l = dot(res, float3(0.299, 0.587, 0.114));
    float3 tint_col = float3(0.86, 0.42, 0.47);
    float3 mul_lip = res * lerp(float3(1.0, 1.0, 1.0), tint_col * 1.25, 0.55 * lip_amt);
    float3 soft_lip = lerp(mul_lip, saturate(res * 0.72 + tint_col * 0.34), 0.42 * lip_amt);
    float gloss = smoothstep(0.48, 0.86, y_l) * 0.045 * lip_amt;
    res = lerp(res, saturate(soft_lip + gloss), lip_m * 0.76);
  }

  if (teeth_m > 0.004 && bright_amt > 0.01) {
    float y_t = dot(res, float3(0.299, 0.587, 0.114));
    float3 white_t = lerp(res, float3(y_t, y_t, y_t) * 1.06 + 0.02, 0.45 * bright_amt);
    res = lerp(res, saturate(white_t), teeth_m * 0.70);
  }

  out0[id.xy] = float4(from_sdr(res, orig), orig4.a);
}

[numthreads(16, 16, 1)]
void CSBeautyWarp(uint3 id : SV_DispatchThreadID) {
  if (id.x >= width || id.y >= height) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(width, height);

  if (split_on != 0 && uv.x < split_pos) {
    if (abs(uv.x - split_pos) < 1.5 / float(width)) {
      out0[id.xy] = float4(0.95, 0.98, 1.0, 1.0);
    } else {
      out0[id.xy] = lowTex.SampleLevel(linSamp, uv, 0);
    }
    return;
  }
  if (split_on != 0 && abs(uv.x - split_pos) < 1.5 / float(width)) {
    out0[id.xy] = float4(0.95, 0.98, 1.0, 1.0);
    return;
  }

  float2 src_uv = uv;
  if (face_count > 0 && (slim_jaw > 0.004 || slim_cheek > 0.004 || slim_nose > 0.004 || eye_amt > 0.004)) {
    float2 total_disp = float2(0.0, 0.0);
    [unroll]
    for (uint fi = 0; fi < 2; fi++) {
      if (fi >= face_count || faces[fi].active_and_center.x < 0.5) continue;
      FaceData f = faces[fi];
      float fsz = f.active_and_center.w;
      float asp = f.axis_and_scale.z;
      float2 ax = f.axis_and_scale.xy;
      float2 ay = float2(-ax.y, ax.x);
      float2 fc = f.active_and_center.yz;
      float2 dfc = float2((uv.x - fc.x) * asp, uv.y - fc.y);
      if (dot(dfc, dfc) > fsz * fsz * 0.90) continue;

      float sd = oval_sdf(f, uv);
      float env = 1.0 - smoothstep(-fsz * 0.02, fsz * 0.16, sd);
      if (env < 0.001) continue;

      if (slim_jaw > 0.004 || slim_cheek > 0.004) {
        [unroll]
        for (int k = 0; k < 8; k++) {
          float2 p = f.warp_src[k].xy;
          float rad = max(f.warp_src[k].z * 1.15, 0.018);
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
        float nw_rad = max(f.nose_wing_r.z, 0.012);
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
        float el_rx = max(f.eye_l.z * 1.48, 0.014);
        float el_ry = max(f.eye_l.w * 2.10, 0.012);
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
        float er_rx = max(f.eye_r.z * 1.48, 0.014);
        float er_ry = max(f.eye_r.w * 2.10, 0.012);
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
      }
    }
    src_uv = clamp(uv + total_disp, float2(0.0, 0.0), float2(1.0, 1.0));
  }

  out0[id.xy] = srcTex.SampleLevel(linSamp, src_uv, 0);
}
)HLSL";

struct BeautyGpuPipeline {
  ComPtr<ID3D11ComputeShader> cs_down, cs_mask_low, cs_retouch, cs_warp;
  ComPtr<ID3D11Buffer> cb;
  ComPtr<ID3D11SamplerState> samp;

  uint32_t w = 0, h = 0;
  ComPtr<ID3D11Texture2D> low_tex, mask_tex, retouch_tex;
  ComPtr<ID3D11ShaderResourceView> low_srv, mask_srv, retouch_srv;
  ComPtr<ID3D11UnorderedAccessView> low_uav, mask_uav, retouch_uav;

  static constexpr uint32_t kTrackW = 512u;
  static constexpr uint32_t kTrackH = 288u;
  ComPtr<ID3D11Texture2D> track_tex, track_stage[2];
  ComPtr<ID3D11UnorderedAccessView> track_uav;
  int stage_idx = 0;
  bool stage_primed = false;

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
    return dir + L"\\beauty_v6b.cso";
  }

  static bool load_disk_cache(std::vector<std::vector<uint8_t>> &out) {
    std::wstring p = cache_file_path();
    if (p.empty()) return false;
    FILE *f = _wfopen(p.c_str(), L"rb");
    if (!f) return false;
    uint32_t magic = 0, count = 0;
    bool ok = (fread(&magic, 4, 1, f) == 1 && magic == 0x31595442u && fread(&count, 4, 1, f) == 1 && count == 4u);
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
    if (blobs.size() != 4u) return;
    std::wstring p = cache_file_path();
    if (p.empty()) return;
    std::wstring tmp = p + L".tmp";
    FILE *f = _wfopen(tmp.c_str(), L"wb");
    if (!f) return;
    uint32_t magic = 0x31595442u, count = 4u;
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
      if (cached_blobs().size() == 4u) blobs = cached_blobs();
      else if (load_disk_cache(blobs)) cached_blobs() = blobs;
    }
    if (blobs.size() != 4u) {
      const char *entries[4] = { "CSBeautyDown", "CSBeautyMaskAndLow", "CSBeautyRetouch", "CSBeautyWarp" };
      size_t slen = strlen(kHlslBeautySource);
      blobs.resize(4u);
      for (int i = 0; i < 4; i++) {
        if (keep_running && !keep_running->load()) return false;
        ComPtr<ID3DBlob> blob, err;
        UINT flags = (i == 0) ? D3DCOMPILE_OPTIMIZATION_LEVEL3 : D3DCOMPILE_OPTIMIZATION_LEVEL1;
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

    ComPtr<ID3D11ComputeShader> *outs[4] = { &cs_down, &cs_mask_low, &cs_retouch, &cs_warp };
    for (int i = 0; i < 4; i++) {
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
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &track_stage[0]))) return false;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &track_stage[1]))) return false;

    ready = true;
    return true;
  }

  bool ensure_size(ID3D11Device *dev, uint32_t nw, uint32_t nh, DXGI_FORMAT work_fmt) {
    if (w == nw && h == nh && retouch_tex) return true;
    w = nw; h = nh;
    low_tex.Reset(); low_srv.Reset(); low_uav.Reset();
    mask_tex.Reset(); mask_srv.Reset(); mask_uav.Reset();
    retouch_tex.Reset(); retouch_srv.Reset(); retouch_uav.Reset();

    auto mk = [&](DXGI_FORMAT fmt, ComPtr<ID3D11Texture2D> &t,
                  ComPtr<ID3D11ShaderResourceView> &s, ComPtr<ID3D11UnorderedAccessView> &u) -> bool {
      D3D11_TEXTURE2D_DESC td = {};
      td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
      td.Format = fmt; td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_DEFAULT;
      td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      if (FAILED(dev->CreateTexture2D(&td, nullptr, &t))) return false;
      if (FAILED(dev->CreateShaderResourceView(t.Get(), nullptr, &s))) return false;
      if (FAILED(dev->CreateUnorderedAccessView(t.Get(), nullptr, &u))) return false;
      return true;
    };
    if (!mk(DXGI_FORMAT_R8G8B8A8_UNORM, low_tex, low_srv, low_uav)) return false;
    if (!mk(DXGI_FORMAT_R8G8B8A8_UNORM, mask_tex, mask_srv, mask_uav)) return false;
    if (!mk(work_fmt, retouch_tex, retouch_srv, retouch_uav)) return false;
    return true;
  }

  void unbind(ID3D11DeviceContext *ctx) {
    ID3D11UnorderedAccessView *nu[2] = { nullptr, nullptr };
    ID3D11ShaderResourceView *ns[3] = { nullptr, nullptr, nullptr };
    ctx->CSSetUnorderedAccessViews(0, 2, nu, nullptr);
    ctx->CSSetShaderResources(0, 3, ns);
  }

  bool capture_track_frame(ID3D11DeviceContext *ctx, ID3D11ShaderResourceView *src_srv, float hdr_scale, std::vector<uint8_t> &out_rgba) {
    if (!ready) return false;
    BeautyConstantBuffer cbd = {};
    cbd.width = kTrackW;
    cbd.height = kTrackH;
    cbd.hdr_scale = hdr_scale;
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      memcpy(m.pData, &cbd, sizeof(cbd));
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());
    ctx->CSSetShader(cs_down.Get(), nullptr, 0);
    ctx->CSSetShaderResources(0, 1, &src_srv);
    ctx->CSSetUnorderedAccessViews(0, 1, track_uav.GetAddressOf(), nullptr);
    ctx->Dispatch((kTrackW + 15) / 16, (kTrackH + 15) / 16, 1);
    unbind(ctx);

    int write_i = stage_idx;
    int read_i = 1 - stage_idx;
    ctx->CopyResource(track_stage[write_i].Get(), track_tex.Get());
    stage_idx = read_i;
    if (!stage_primed) {
      stage_primed = true;
      return false;
    }

    D3D11_MAPPED_SUBRESOURCE rm = {};
    if (FAILED(ctx->Map(track_stage[read_i].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &rm))) {
      return false;
    }
    out_rgba.resize((size_t)kTrackW * kTrackH * 4);
    for (uint32_t y = 0; y < kTrackH; y++) {
      memcpy(out_rgba.data() + (size_t)y * kTrackW * 4, (const uint8_t *)rm.pData + (size_t)y * rm.RowPitch, (size_t)kTrackW * 4);
    }
    ctx->Unmap(track_stage[read_i].Get(), 0);
    return true;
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

    BeautyConstantBuffer cbd = {};
    cbd.width = dw;
    cbd.height = dh;
    cbd.face_count = (uint32_t)ps_min<size_t>(faces.size(), 2u);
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
    for (uint32_t i = 0; i < cbd.face_count; i++) {
      build_face_gpu_uniform(faces[i], dw, dh, cbd.faces[i]);
    }

    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
      memcpy(m.pData, &cbd, sizeof(cbd));
      ctx->Unmap(cb.Get(), 0);
    }
    ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp.GetAddressOf());

    UINT gx = (dw + 15) / 16;
    UINT gy = (dh + 15) / 16;

    ctx->CSSetShader(cs_mask_low.Get(), nullptr, 0);
    ctx->CSSetShaderResources(0, 1, &src_srv);
    ID3D11UnorderedAccessView *uavs1[2] = { low_uav.Get(), mask_uav.Get() };
    ctx->CSSetUnorderedAccessViews(0, 2, uavs1, nullptr);
    ctx->Dispatch(gx, gy, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_retouch.Get(), nullptr, 0);
    ID3D11ShaderResourceView *srvs2[3] = { src_srv, low_srv.Get(), mask_srv.Get() };
    ctx->CSSetShaderResources(0, 3, srvs2);
    ctx->CSSetUnorderedAccessViews(0, 1, retouch_uav.GetAddressOf(), nullptr);
    ctx->Dispatch(gx, gy, 1);
    unbind(ctx);

    ctx->CSSetShader(cs_warp.Get(), nullptr, 0);
    ID3D11ShaderResourceView *srvs3[2] = { retouch_srv.Get(), src_srv };
    ctx->CSSetShaderResources(0, 2, srvs3);
    ctx->CSSetUnorderedAccessViews(0, 1, &dst_uav, nullptr);
    ctx->Dispatch(gx, gy, 1);
    unbind(ctx);
  }
};

class AsyncFaceTracker {
public:
  ~AsyncFaceTracker() { stop(); }

  bool start() {
    stop();
    if (!tracker.init()) return false;
    running = true;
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
    tracker.shutdown();
  }

  bool is_ready() const { return tracker.ready; }
  bool is_dml() const { return tracker.using_dml; }

  void submit_frame(const uint8_t *rgba, uint32_t w, uint32_t h) {
    if (!running.load()) return;
    {
      std::lock_guard<std::mutex> lk(in_mu);
      in_w = w; in_h = h;
      in_rgba.assign(rgba, rgba + (size_t)w * h * 4);
      in_seq++;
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
  std::thread worker;
  std::mutex in_mu, out_mu;
  std::condition_variable in_cv;
  std::vector<uint8_t> in_rgba;
  uint32_t in_w = 0, in_h = 0;
  uint64_t in_seq = 0;
  std::vector<DetectedFace> latest_faces;
  FaceOneEuroState euro[2];

  void loop() {
    uint64_t done_seq = 0;
    std::vector<uint8_t> buf;
    uint32_t bw = 0, bh = 0;
    uint8_t prev_sig[64] = {};
    bool has_sig = false;
    int empty_hold = 0;
    LARGE_INTEGER freq = {}, prev_t = {};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&prev_t);

    while (running.load()) {
      {
        std::unique_lock<std::mutex> lk(in_mu);
        in_cv.wait(lk, [&]() { return !running.load() || (in_seq != done_seq && !in_rgba.empty()); });
        if (!running.load()) break;
        buf = in_rgba;
        bw = in_w; bh = in_h;
        done_seq = in_seq;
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
      bool scene_cut = has_sig && ((sig_diff / 64.0f) > 46.0f);
      memcpy(prev_sig, cur_sig, sizeof cur_sig);
      has_sig = true;
      if (scene_cut) {
        for (int s = 0; s < 2; s++) euro[s].reset();
        tracker.reset_tracking();
        empty_hold = 10;
      }

      std::vector<DetectedFace> raw;
      tracker.detect_and_landmarks(buf.data(), bw, bh, raw);

      LARGE_INTEGER cur_t = {};
      QueryPerformanceCounter(&cur_t);
      float dt = (float)((double)(cur_t.QuadPart - prev_t.QuadPart) / (double)freq.QuadPart);
      prev_t = cur_t;
      if (dt < 0.004f || dt > 0.5f) dt = 0.033f;

      std::vector<DetectedFace> smoothed;
      bool slot_used[2] = { false, false };
      for (const auto &df : raw) {
        float cx = df.lm[1][0], cy = df.lm[1][1];
        int best = -1;
        float best_d = 0.18f;
        for (int s = 0; s < 2; s++) {
          if (slot_used[s] || !euro[s].active) continue;
          float d = hypotf(cx - euro[s].cx, cy - euro[s].cy);
          if (d < best_d) { best_d = d; best = s; }
        }
        if (best < 0) {
          for (int s = 0; s < 2; s++) {
            if (!slot_used[s]) { best = s; euro[s].reset(); break; }
          }
        }
        if (best < 0) break;
        slot_used[best] = true;
        euro[best].active = true;
        euro[best].stale_frames = 0;
        euro[best].cx = cx;
        euro[best].cy = cy;

        DetectedFace sf = df;
        for (int k = 0; k < df.lm_count; k++) {
          sf.lm[k][0] = euro[best].fx[k].filter(df.lm[k][0], dt);
          sf.lm[k][1] = euro[best].fy[k].filter(df.lm[k][1], dt);
        }
        smoothed.push_back(sf);
      }
      for (int s = 0; s < 2; s++) {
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
