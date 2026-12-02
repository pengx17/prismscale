#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11_4.h>
#include <d2d1.h>
#include <dwrite.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ps_hud {

using Microsoft::WRL::ComPtr;

enum HudStyle : int {
  HUD_OFF = 0,
  HUD_MINIMAL = 1,
  HUD_DETAIL = 2,
  HUD_PRO = 2
};

struct HudState {
  int style = HUD_MINIMAL;
  int corner = 0; // 0 = top-left, 1 = top-right
  bool dark_ink = false;
  int cap_fps = 0;
  int out_fps = 0;
  bool fg_on = false;
  double frame_ms = 0.0;
  int dropped = 0;
  bool is_vrr = false;
  std::string badge;
  std::string toast;
};

class HudOverlayRenderer {
public:
  bool ready = false;
  uint32_t tex_w = 0;
  uint32_t tex_h = 0;
  ComPtr<ID3D11Texture2D> tex;
  ComPtr<ID3D11ShaderResourceView> srv;

  ~HudOverlayRenderer() {
    rt_.Reset();
    bmp_.Reset();
    tnum_.Reset();
    fmt_min_.Reset();
    fmt_sep_.Reset();
    fmt_det_.Reset();
    fmt_meta_.Reset();
    fmt_toast_.Reset();
    dw_.Reset();
    d2d_.Reset();
    wic_.Reset();
    if (dw_dll_) FreeLibrary(dw_dll_);
    if (d2d_dll_) FreeLibrary(d2d_dll_);
  }

  bool init(ID3D11Device *dev) {
    if (ready) return true;
    dev_ = dev;
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic_)))) {
      return false;
    }
    d2d_dll_ = LoadLibraryW(L"d2d1.dll");
    dw_dll_ = LoadLibraryW(L"dwrite.dll");
    if (!d2d_dll_ || !dw_dll_) return false;

    typedef HRESULT (WINAPI *PFN_D2D1Create)(D2D1_FACTORY_TYPE, REFIID, const D2D1_FACTORY_OPTIONS *, void **);
    typedef HRESULT (WINAPI *PFN_DWriteCreate)(DWRITE_FACTORY_TYPE, REFIID, IUnknown **);
    auto pD2D = (PFN_D2D1Create)GetProcAddress(d2d_dll_, "D2D1CreateFactory");
    auto pDW = (PFN_DWriteCreate)GetProcAddress(dw_dll_, "DWriteCreateFactory");
    if (!pD2D || !pDW) return false;

    if (FAILED(pD2D(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory), nullptr, (void **)d2d_.GetAddressOf()))) return false;
    if (FAILED(pDW(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory), reinterpret_cast<IUnknown **>(dw_.GetAddressOf())))) return false;

    const wchar_t *fam_txt = L"Segoe UI Variable Text";
    auto mk_fmt = [&](const wchar_t *fam, DWRITE_FONT_WEIGHT w, float sz, ComPtr<IDWriteTextFormat> &out) {
      if (FAILED(dw_->CreateTextFormat(fam, nullptr, w, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, sz, L"en-us", &out))) {
        dw_->CreateTextFormat(L"Segoe UI", nullptr, w, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, sz, L"en-us", &out);
      }
    };
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_SEMI_BOLD, 12.5f, fmt_min_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_REGULAR, 11.0f, fmt_sep_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_SEMI_BOLD, 11.5f, fmt_det_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_MEDIUM, 10.5f, fmt_meta_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_MEDIUM, 11.0f, fmt_toast_);

    dw_->CreateTypography(&tnum_);
    if (tnum_) {
      DWRITE_FONT_FEATURE ff = { DWRITE_FONT_FEATURE_TAG_TABULAR_FIGURES, 1 };
      tnum_->AddFontFeature(ff);
    }

    ready = (fmt_min_ && fmt_sep_ && fmt_det_ && fmt_meta_ && fmt_toast_);
    return ready;
  }

  static std::wstring to_wide(const std::string &s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return L"";
    std::wstring w((size_t)(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
  }

  bool update(ID3D11DeviceContext *ctx, const HudState &st, uint32_t dst_w, uint32_t dst_h,
              uint32_t &out_x, uint32_t &out_y, uint32_t &out_w, uint32_t &out_h) {
    out_x = 0; out_y = 0; out_w = 0; out_h = 0;
    if (!ready || !ctx) return false;
    bool has_toast = !st.toast.empty();
    int eff_style = (st.style <= HUD_OFF) ? HUD_OFF : ((st.style >= HUD_DETAIL) ? HUD_DETAIL : HUD_MINIMAL);
    if (eff_style == HUD_OFF && !has_toast) return false;

    float scale = (std::max)(1.0f, (std::min)(2.5f, (float)dst_h / 1080.0f));
    char key[256];
    snprintf(key, sizeof key, "%d|%d|%d|%d|%d|%d|%.1f|%d|%d|%s|%s|%.2f",
             eff_style, st.corner, st.dark_ink ? 1 : 0, st.cap_fps, st.out_fps, st.fg_on ? 1 : 0,
             st.frame_ms, st.dropped, st.is_vrr ? 1 : 0, st.badge.c_str(), st.toast.c_str(), scale);

    if (key != last_key_ || !tex || !srv) {
      HudState norm = st;
      norm.style = eff_style;
      if (!render_bitmap(norm, scale)) return false;
      if (!upload_texture(ctx)) return false;
      last_key_ = key;
    }

    uint32_t mx = (uint32_t)llround(10.0 * (double)scale);
    uint32_t my = (uint32_t)llround(8.0 * (double)scale);
    out_w = drawn_w_;
    out_h = drawn_h_;
    if (has_toast && eff_style == HUD_OFF) {
      out_x = (st.corner == 1 && dst_w > out_w + mx) ? (dst_w - out_w - mx) : mx;
      out_y = my;
    } else if (st.corner == 1) {
      out_x = (dst_w > out_w + mx) ? (dst_w - out_w - mx) : 0u;
      out_y = my;
    } else {
      out_x = mx;
      out_y = my;
    }
    return (out_w > 0 && out_h > 0 && srv != nullptr);
  }

  bool render_preview_sheet(const std::wstring &out_png_path) {
    if (!ready) return false;
    const uint32_t W = 1280u, H = 580u;
    ComPtr<IWICBitmap> bmp;
    if (FAILED(wic_->CreateBitmap(W, H, GUID_WICPixelFormat32bppPBGRA, WICBitmapCacheOnLoad, &bmp))) return false;
    D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
      D2D1_RENDER_TARGET_TYPE_SOFTWARE,
      D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED),
      192.0f, 192.0f
    );
    ComPtr<ID2D1RenderTarget> rt;
    if (FAILED(d2d_->CreateWicBitmapRenderTarget(bmp.Get(), props, &rt))) return false;
    rt->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);

    rt->BeginDraw();
    ComPtr<ID2D1GradientStopCollection> gsc_d, gsc_l;
    D2D1_GRADIENT_STOP sd[2] = { {0.0f, D2D1::ColorF(0.08f, 0.10f, 0.14f, 1.0f)}, {1.0f, D2D1::ColorF(0.15f, 0.12f, 0.19f, 1.0f)} };
    D2D1_GRADIENT_STOP sl[2] = { {0.0f, D2D1::ColorF(0.94f, 0.96f, 0.99f, 1.0f)}, {1.0f, D2D1::ColorF(0.84f, 0.89f, 0.95f, 1.0f)} };
    rt->CreateGradientStopCollection(sd, 2, &gsc_d);
    rt->CreateGradientStopCollection(sl, 2, &gsc_l);
    ComPtr<ID2D1LinearGradientBrush> br_d, br_l;
    rt->CreateLinearGradientBrush(D2D1::LinearGradientBrushProperties(D2D1::Point2F(0, 0), D2D1::Point2F(320, 290)), gsc_d.Get(), &br_d);
    rt->CreateLinearGradientBrush(D2D1::LinearGradientBrushProperties(D2D1::Point2F(320, 0), D2D1::Point2F(640, 290)), gsc_l.Get(), &br_l);
    rt->FillRectangle(D2D1::RectF(0, 0, 320, 290), br_d.Get());
    rt->FillRectangle(D2D1::RectF(320, 0, 640, 290), br_l.Get());

    ComPtr<IDWriteTextFormat> fmt_lbl;
    dw_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, 10.0f, L"zh-cn", &fmt_lbl);
    ComPtr<ID2D1SolidColorBrush> br_ld, br_ll;
    rt->CreateSolidColorBrush(D2D1::ColorF(0.70f, 0.76f, 0.84f, 0.86f), &br_ld);
    rt->CreateSolidColorBrush(D2D1::ColorF(0.24f, 0.29f, 0.37f, 0.86f), &br_ll);

    const wchar_t *labels[3] = {
      L"旧版 V11 胶囊 Pill（太大太抢眼，已移除）",
      L"V12 · 极简（默认 · 按背景深浅自适应）",
      L"V12 · 详情（无框单行 · 含耗时与引擎）"
    };
    float ys[3] = { 34.0f, 130.0f, 212.0f };
    for (int i = 0; i < 3; i++) {
      rt->DrawText(labels[i], (UINT32)wcslen(labels[i]), fmt_lbl.Get(), D2D1::RectF(20, ys[i] - 18, 314, ys[i] - 2), br_ld.Get());
      rt->DrawText(labels[i], (UINT32)wcslen(labels[i]), fmt_lbl.Get(), D2D1::RectF(340, ys[i] - 18, 634, ys[i] - 2), br_ll.Get());
    }

    auto draw_old_pill = [&](float x, float y) {
      ComPtr<IDWriteTextFormat> f1;
      dw_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, 18.0f, L"en-us", &f1);
      ComPtr<ID2D1SolidColorBrush> bg, bd, tx, gr;
      rt->CreateSolidColorBrush(D2D1::ColorF(0.055f, 0.067f, 0.086f, 0.64f), &bg);
      rt->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.16f), &bd);
      rt->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.95f), &tx);
      rt->CreateSolidColorBrush(D2D1::ColorF(0.24f, 0.85f, 0.56f, 0.95f), &gr);
      D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(D2D1::RectF(x, y, x + 122, y + 32), 16.0f, 16.0f);
      rt->FillRoundedRectangle(rr, bg.Get());
      rt->DrawRoundedRectangle(rr, bd.Get(), 1.0f);
      rt->FillEllipse(D2D1::Ellipse(D2D1::Point2F(x + 15, y + 16), 3.0f, 3.0f), gr.Get());
      rt->DrawText(L"60 → 120", 8, f1.Get(), D2D1::RectF(x + 25, y + 4, x + 116, y + 28), tx.Get());
    };
    draw_old_pill(20.0f, ys[0]);
    draw_old_pill(340.0f, ys[0]);
    rt->EndDraw();

    std::vector<uint8_t> canvas(W * H * 4);
    WICRect rc = { 0, 0, (INT)W, (INT)H };
    bmp->CopyPixels(&rc, W * 4, (UINT)canvas.size(), canvas.data());

    auto composite_style = [&](const HudState &hst, int px, int py) {
      if (!render_bitmap(hst, 2.0f)) return;
      for (uint32_t y = 0; y < drawn_h_; y++) {
        int dy = py + (int)y;
        if (dy < 0 || dy >= (int)H) continue;
        for (uint32_t x = 0; x < drawn_w_; x++) {
          int dx = px + (int)x;
          if (dx < 0 || dx >= (int)W) continue;
          const uint8_t *s = &pixels_[((size_t)y * tex_w + x) * 4];
          uint8_t *d = &canvas[((size_t)dy * W + dx) * 4];
          float sa = (float)s[3] / 255.0f;
          float inv_a = 1.0f - sa;
          d[0] = (uint8_t)(std::min)(255.0f, (float)s[0] + (float)d[0] * inv_a);
          d[1] = (uint8_t)(std::min)(255.0f, (float)s[1] + (float)d[1] * inv_a);
          d[2] = (uint8_t)(std::min)(255.0f, (float)s[2] + (float)d[2] * inv_a);
          d[3] = 255;
        }
      }
    };

    HudState s1; s1.style = HUD_MINIMAL; s1.cap_fps = 60; s1.out_fps = 120; s1.fg_on = true; s1.dark_ink = false;
    HudState s1l = s1; s1l.dark_ink = true;
    HudState s2; s2.style = HUD_DETAIL;  s2.cap_fps = 60; s2.out_fps = 120; s2.fg_on = true; s2.frame_ms = 4.1; s2.is_vrr = true; s2.badge = "VSR"; s2.dark_ink = false;
    HudState s2l = s2; s2l.dark_ink = true;

    composite_style(s1,  36, (int)(ys[1] * 2));
    composite_style(s1l, 676, (int)(ys[1] * 2));
    composite_style(s2,  36, (int)(ys[2] * 2));
    composite_style(s2l, 676, (int)(ys[2] * 2));

    ComPtr<IWICStream> st;
    if (FAILED(wic_->CreateStream(&st)) || FAILED(st->InitializeFromFilename(out_png_path.c_str(), GENERIC_WRITE))) return false;
    ComPtr<IWICBitmapEncoder> enc;
    if (FAILED(wic_->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc)) || FAILED(enc->Initialize(st.Get(), WICBitmapEncoderNoCache))) return false;
    ComPtr<IWICBitmapFrameEncode> fr;
    if (FAILED(enc->CreateNewFrame(&fr, nullptr)) || FAILED(fr->Initialize(nullptr)) || FAILED(fr->SetSize(W, H))) return false;
    WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
    fr->SetPixelFormat(&fmt);
    fr->WritePixels(H, W * 4, (UINT)canvas.size(), canvas.data());
    fr->Commit();
    enc->Commit();
    return true;
  }

private:
  ID3D11Device *dev_ = nullptr;
  HMODULE d2d_dll_ = nullptr;
  HMODULE dw_dll_ = nullptr;
  ComPtr<IWICImagingFactory> wic_;
  ComPtr<ID2D1Factory> d2d_;
  ComPtr<IDWriteFactory> dw_;
  ComPtr<IDWriteTypography> tnum_;
  ComPtr<IDWriteTextFormat> fmt_min_, fmt_sep_, fmt_det_, fmt_meta_, fmt_toast_;
  ComPtr<IWICBitmap> bmp_;
  ComPtr<ID2D1RenderTarget> rt_;
  std::vector<uint8_t> pixels_;
  uint32_t drawn_w_ = 0, drawn_h_ = 0;
  std::string last_key_;

  void mk_layout(IDWriteTextFormat *f, const std::wstring &s, ComPtr<IDWriteTextLayout> &out, float &tw, float &th) {
    dw_->CreateTextLayout(s.c_str(), (UINT32)s.size(), f, 800.0f, 80.0f, &out);
    if (out && tnum_) {
      DWRITE_TEXT_RANGE r = { 0, (UINT32)s.size() };
      out->SetTypography(tnum_.Get(), r);
    }
    DWRITE_TEXT_METRICS m = {};
    if (out) out->GetMetrics(&m);
    tw = m.widthIncludingTrailingWhitespace;
    th = m.height;
  }

  static void apply_tight_shadow(std::vector<uint8_t> &px, int w, int h, int rad, int off_y, float strength, bool light_halo) {
    std::vector<float> a0((size_t)w * h, 0.0f), a1((size_t)w * h, 0.0f);
    for (int i = 0; i < w * h; i++) a0[i] = (float)px[i * 4 + 3] / 255.0f;
    for (int pass = 0; pass < 2; pass++) {
      for (int y = 0; y < h; y++) {
        float sum = 0.0f;
        int cnt = 0;
        for (int dx = -rad; dx <= rad; dx++) {
          int x = (std::max)(0, (std::min)(w - 1, dx));
          sum += a0[(size_t)y * w + x]; cnt++;
        }
        for (int x = 0; x < w; x++) {
          a1[(size_t)y * w + x] = sum / (float)cnt;
          int x_sub = (std::max)(0, x - rad);
          int x_add = (std::min)(w - 1, x + rad + 1);
          sum += a0[(size_t)y * w + x_add] - a0[(size_t)y * w + x_sub];
        }
      }
      for (int x = 0; x < w; x++) {
        float sum = 0.0f;
        int cnt = 0;
        for (int dy = -rad; dy <= rad; dy++) {
          int y = (std::max)(0, (std::min)(h - 1, dy));
          sum += a1[(size_t)y * w + x]; cnt++;
        }
        for (int y = 0; y < h; y++) {
          a0[(size_t)y * w + x] = sum / (float)cnt;
          int y_sub = (std::max)(0, y - rad);
          int y_add = (std::min)(h - 1, y + rad + 1);
          sum += a1[(size_t)y_add * w + x] - a1[(size_t)y_sub * w + x];
        }
      }
    }
    for (int y = 0; y < h; y++) {
      int sy = y - off_y;
      for (int x = 0; x < w; x++) {
        float sh_a = (sy >= 0 && sy < h) ? (std::min)(1.0f, a0[(size_t)sy * w + x] * strength) : 0.0f;
        uint8_t *p = &px[((size_t)y * w + x) * 4];
        float fg_a = (float)p[3] / 255.0f;
        float add_a = sh_a * (1.0f - fg_a);
        float out_a = fg_a + add_a;
        if (light_halo && add_a > 0.001f) {
          float add_c = add_a * 255.0f;
          p[0] = (uint8_t)(std::min)(255.0f, (float)p[0] + add_c);
          p[1] = (uint8_t)(std::min)(255.0f, (float)p[1] + add_c);
          p[2] = (uint8_t)(std::min)(255.0f, (float)p[2] + add_c);
        }
        p[3] = (uint8_t)(std::min)(255.0f, out_a * 255.0f + 0.5f);
      }
    }
  }

  bool ensure_canvas(uint32_t w, uint32_t h, float dpi) {
    w = (std::max)(64u, (w + 15u) & ~15u);
    h = (std::max)(24u, (h + 7u) & ~7u);
    if (!bmp_ || tex_w != w || tex_h != h) {
      rt_.Reset();
      bmp_.Reset();
      tex.Reset();
      srv.Reset();
      if (FAILED(wic_->CreateBitmap(w, h, GUID_WICPixelFormat32bppPBGRA, WICBitmapCacheOnLoad, &bmp_))) return false;
      D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
        D2D1_RENDER_TARGET_TYPE_SOFTWARE,
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED),
        dpi, dpi
      );
      if (FAILED(d2d_->CreateWicBitmapRenderTarget(bmp_.Get(), props, &rt_))) return false;
      rt_->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
      tex_w = w;
      tex_h = h;
      pixels_.resize((size_t)w * h * 4);
    } else {
      rt_->SetDpi(dpi, dpi);
    }
    return true;
  }

  bool render_bitmap(const HudState &st, float scale) {
    float dpi = 96.0f * scale;
    wchar_t cap_buf[16], out_buf[16], meta_buf[96], drop_buf[32];
    if (st.cap_fps > 0) swprintf(cap_buf, 16, L"%d", st.cap_fps); else wcscpy(cap_buf, L"-");
    if (st.out_fps > 0) swprintf(out_buf, 16, L"%d", st.out_fps); else wcscpy(out_buf, L"-");
    std::wstring tag_w = to_wide(st.badge);
    if (!tag_w.empty()) {
      swprintf(meta_buf, 96, L" · %.1fms · %ls", st.frame_ms > 0.05 ? st.frame_ms : 0.0, tag_w.c_str());
    } else {
      swprintf(meta_buf, 96, L" · %.1fms", st.frame_ms > 0.05 ? st.frame_ms : 0.0);
    }
    swprintf(drop_buf, 32, L" · %d drop", st.dropped);

    float logical_w = 48.0f, logical_h = 22.0f, hud_item_w = 48.0f, hud_line_h = 20.0f;
    bool has_toast = !st.toast.empty();
    bool show_hud = (st.style != HUD_OFF);

    ComPtr<IDWriteTextLayout> l_cap, l_sep, l_out, l_meta, l_drop, l_toast;
    float w_cap = 0, h_cap = 0, w_sep = 0, h_sep = 0, w_out = 0, h_out = 0;
    float w_meta = 0, h_meta = 0, w_drop = 0, h_drop = 0, w_toast = 0, h_toast = 0;

    if (show_hud) {
      IDWriteTextFormat *f_num = (st.style == HUD_DETAIL) ? fmt_det_.Get() : fmt_min_.Get();
      mk_layout(f_num, cap_buf, l_cap, w_cap, h_cap);
      mk_layout(fmt_sep_.Get(), L"/", l_sep, w_sep, h_sep);
      mk_layout(f_num, out_buf, l_out, w_out, h_out);
      float cw = (st.fg_on ? (w_cap + 2.0f + w_sep + 2.0f) : 0.0f) + w_out;
      if (st.style == HUD_DETAIL) {
        mk_layout(fmt_meta_.Get(), meta_buf, l_meta, w_meta, h_meta);
        cw += w_meta;
        if (st.dropped > 0) {
          mk_layout(fmt_meta_.Get(), drop_buf, l_drop, w_drop, h_drop);
          cw += w_drop;
        }
      }
      hud_item_w = cw + 12.0f;
      hud_line_h = (std::max)(18.0f, h_out + 6.0f);
      logical_w = hud_item_w;
      logical_h = hud_line_h;
    }
    if (has_toast) {
      mk_layout(fmt_toast_.Get(), to_wide(st.toast), l_toast, w_toast, h_toast);
      float tw_full = w_toast + 12.0f;
      logical_w = show_hud ? (std::max)(logical_w, tw_full) : tw_full;
      logical_h = show_hud ? (hud_line_h + h_toast + 8.0f) : (h_toast + 8.0f);
    }

    uint32_t px_w = (uint32_t)ceilf(logical_w * scale);
    uint32_t px_h = (uint32_t)ceilf(logical_h * scale);
    if (!ensure_canvas((std::max)(px_w, 96u), (std::max)(px_h, 28u), dpi)) return false;
    drawn_w_ = (std::min)(tex_w, px_w);
    drawn_h_ = (std::min)(tex_h, px_h);

    rt_->BeginDraw();
    rt_->Clear(D2D1::ColorF(0, 0, 0, 0));

    ComPtr<ID2D1SolidColorBrush> br_dim, br_sep, br_hi, br_meta, br_warn, br_toast;
    if (st.dark_ink) {
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.18f, 0.21f, 0.27f, 0.68f), &br_dim);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.24f, 0.28f, 0.35f, 0.44f), &br_sep);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.08f, 0.10f, 0.13f, 0.90f), &br_hi);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.18f, 0.21f, 0.27f, 0.72f), &br_meta);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.68f, 0.34f, 0.02f, 0.92f), &br_warn);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.10f, 0.12f, 0.16f, 0.88f), &br_toast);
    } else {
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.95f, 0.97f, 1.0f, 0.58f), &br_dim);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.90f, 0.94f, 1.0f, 0.36f), &br_sep);
      rt_->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.86f), &br_hi);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.92f, 0.95f, 1.0f, 0.62f), &br_meta);
      rt_->CreateSolidColorBrush(D2D1::ColorF(1.0f, 0.80f, 0.36f, 0.88f), &br_warn);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.96f, 0.98f, 1.0f, 0.82f), &br_toast);
    }

    if (show_hud) {
      float cx = (st.corner == 1) ? (logical_w - hud_item_w + 6.0f) : 6.0f;
      float cy = 3.0f;
      if (st.fg_on) {
        rt_->DrawTextLayout(D2D1::Point2F(cx, cy), l_cap.Get(), br_dim.Get());
        cx += w_cap + 2.0f;
        rt_->DrawTextLayout(D2D1::Point2F(cx, cy + (h_cap - h_sep) * 0.55f), l_sep.Get(), br_sep.Get());
        cx += w_sep + 2.0f;
      }
      rt_->DrawTextLayout(D2D1::Point2F(cx, cy), l_out.Get(), br_hi.Get());
      cx += w_out;
      if (st.style == HUD_DETAIL && l_meta) {
        rt_->DrawTextLayout(D2D1::Point2F(cx, cy + (h_out - h_meta) * 0.55f), l_meta.Get(), br_meta.Get());
        cx += w_meta;
        if (st.dropped > 0 && l_drop) {
          rt_->DrawTextLayout(D2D1::Point2F(cx, cy + (h_out - h_drop) * 0.55f), l_drop.Get(), br_warn.Get());
        }
      }
    }

    if (has_toast && l_toast) {
      float ty = show_hud ? (hud_line_h + 1.0f) : 3.0f;
      float tx = (st.corner == 1) ? (logical_w - w_toast - 6.0f) : 6.0f;
      rt_->DrawTextLayout(D2D1::Point2F(tx, ty), l_toast.Get(), br_toast.Get());
    }

    if (FAILED(rt_->EndDraw())) return false;

    WICRect wrc = { 0, 0, (INT)tex_w, (INT)tex_h };
    if (FAILED(bmp_->CopyPixels(&wrc, tex_w * 4, (UINT)pixels_.size(), pixels_.data()))) return false;
    int rad = (std::max)(1, (int)llround(1.1 * (double)scale));
    int oy = st.dark_ink ? 0 : (std::max)(1, (int)llround(0.8 * (double)scale));
    apply_tight_shadow(pixels_, (int)tex_w, (int)drawn_h_, rad, oy, st.dark_ink ? 0.52f : 0.85f, st.dark_ink);
    return true;
  }

  bool upload_texture(ID3D11DeviceContext *ctx) {
    if (!dev_ || tex_w == 0 || tex_h == 0) return false;
    if (!tex || !srv) {
      D3D11_TEXTURE2D_DESC td = {};
      td.Width = tex_w; td.Height = tex_h; td.MipLevels = 1; td.ArraySize = 1;
      td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; td.SampleDesc.Count = 1;
      td.Usage = D3D11_USAGE_DYNAMIC; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
      if (FAILED(dev_->CreateTexture2D(&td, nullptr, &tex))) return false;
      if (FAILED(dev_->CreateShaderResourceView(tex.Get(), nullptr, &srv))) return false;
    }
    D3D11_MAPPED_SUBRESOURCE sm = {};
    if (FAILED(ctx->Map(tex.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &sm))) return false;
    for (uint32_t y = 0; y < tex_h; y++) {
      memcpy((uint8_t *)sm.pData + (size_t)y * sm.RowPitch, pixels_.data() + (size_t)y * tex_w * 4, (size_t)tex_w * 4);
    }
    ctx->Unmap(tex.Get(), 0);
    return true;
  }
};

} // namespace ps_hud
