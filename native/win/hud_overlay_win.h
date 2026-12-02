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
  HUD_PILL = 2,
  HUD_PRO = 3
};

struct HudState {
  int style = HUD_PILL;
  int corner = 0; // 0 = top-left, 1 = top-right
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
    fmt_big_.Reset();
    fmt_sep_big_.Reset();
    fmt_unit_.Reset();
    fmt_num_.Reset();
    fmt_sep_.Reset();
    fmt_meta_.Reset();
    fmt_tag_.Reset();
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

    const wchar_t *fam_disp = L"Segoe UI Variable Display";
    const wchar_t *fam_txt = L"Segoe UI Variable Text";
    auto mk_fmt = [&](const wchar_t *fam, DWRITE_FONT_WEIGHT w, float sz, ComPtr<IDWriteTextFormat> &out) {
      if (FAILED(dw_->CreateTextFormat(fam, nullptr, w, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, sz, L"en-us", &out))) {
        dw_->CreateTextFormat(L"Segoe UI", nullptr, w, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, sz, L"en-us", &out);
      }
    };
    mk_fmt(fam_disp, DWRITE_FONT_WEIGHT_SEMI_BOLD, 24.0f, fmt_big_);
    mk_fmt(fam_disp, DWRITE_FONT_WEIGHT_REGULAR, 18.0f, fmt_sep_big_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_SEMI_BOLD, 11.0f, fmt_unit_);
    mk_fmt(fam_disp, DWRITE_FONT_WEIGHT_SEMI_BOLD, 18.5f, fmt_num_);
    mk_fmt(fam_disp, DWRITE_FONT_WEIGHT_REGULAR, 14.5f, fmt_sep_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_MEDIUM, 12.5f, fmt_meta_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_SEMI_BOLD, 11.0f, fmt_tag_);
    mk_fmt(fam_txt, DWRITE_FONT_WEIGHT_SEMI_BOLD, 13.5f, fmt_toast_);

    dw_->CreateTypography(&tnum_);
    if (tnum_) {
      DWRITE_FONT_FEATURE ff = { DWRITE_FONT_FEATURE_TAG_TABULAR_FIGURES, 1 };
      tnum_->AddFontFeature(ff);
    }

    ready = (fmt_big_ && fmt_num_ && fmt_meta_ && fmt_tag_);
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
    if (st.style == HUD_OFF && !has_toast) return false;

    float scale = (std::max)(1.0f, (std::min)(2.5f, (float)dst_h / 1080.0f));
    char key[256];
    snprintf(key, sizeof key, "%d|%d|%d|%d|%d|%.1f|%d|%d|%s|%s|%.2f",
             st.style, st.corner, st.cap_fps, st.out_fps, st.fg_on ? 1 : 0,
             st.frame_ms, st.dropped, st.is_vrr ? 1 : 0, st.badge.c_str(), st.toast.c_str(), scale);

    if (key != last_key_ || !tex || !srv) {
      if (!render_bitmap(st, scale)) return false;
      if (!upload_texture(ctx)) return false;
      last_key_ = key;
    }

    uint32_t margin = (uint32_t)llround(16.0 * (double)scale);
    out_w = drawn_w_;
    out_h = drawn_h_;
    if (has_toast && st.style == HUD_OFF) {
      out_x = (dst_w > out_w) ? (dst_w - out_w) / 2u : 0u;
      out_y = margin;
    } else if (st.corner == 1) {
      out_x = (dst_w > out_w + margin) ? (dst_w - out_w - margin) : 0u;
      out_y = margin;
    } else {
      out_x = margin;
      out_y = margin;
    }
    return (out_w > 0 && out_h > 0 && srv != nullptr);
  }

  bool render_preview_sheet(const std::wstring &out_png_path) {
    if (!ready) return false;
    const uint32_t W = 1280u, H = 760u;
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
    D2D1_GRADIENT_STOP sd[2] = { {0.0f, D2D1::ColorF(0.08f, 0.11f, 0.17f, 1.0f)}, {1.0f, D2D1::ColorF(0.18f, 0.12f, 0.22f, 1.0f)} };
    D2D1_GRADIENT_STOP sl[2] = { {0.0f, D2D1::ColorF(0.92f, 0.95f, 0.98f, 1.0f)}, {1.0f, D2D1::ColorF(0.81f, 0.87f, 0.94f, 1.0f)} };
    rt->CreateGradientStopCollection(sd, 2, &gsc_d);
    rt->CreateGradientStopCollection(sl, 2, &gsc_l);
    ComPtr<ID2D1LinearGradientBrush> br_d, br_l;
    rt->CreateLinearGradientBrush(D2D1::LinearGradientBrushProperties(D2D1::Point2F(0, 0), D2D1::Point2F(320, 380)), gsc_d.Get(), &br_d);
    rt->CreateLinearGradientBrush(D2D1::LinearGradientBrushProperties(D2D1::Point2F(320, 0), D2D1::Point2F(640, 380)), gsc_l.Get(), &br_l);
    rt->FillRectangle(D2D1::RectF(0, 0, 320, 380), br_d.Get());
    rt->FillRectangle(D2D1::RectF(320, 0, 640, 380), br_l.Get());

    ComPtr<IDWriteTextFormat> fmt_lbl;
    dw_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, 10.5f, L"zh-cn", &fmt_lbl);
    ComPtr<ID2D1SolidColorBrush> br_ld, br_ll;
    rt->CreateSolidColorBrush(D2D1::ColorF(0.72f, 0.78f, 0.86f, 0.88f), &br_ld);
    rt->CreateSolidColorBrush(D2D1::ColorF(0.24f, 0.29f, 0.37f, 0.88f), &br_ll);

    const wchar_t *labels[4] = {
      L"旧版 V10（笨重白框 + 空半截 + 破坏 VRR）",
      L"V11 · 极简无框 Minimal（柔焦暗影，无边框）",
      L"V11 · 精致微透胶囊 Pill（默认，自适应紧贴）",
      L"V11 · 专业诊断条 Pro（VRR / VSR / 耗时一目了然）"
    };
    float ys[4] = { 34.0f, 124.0f, 214.0f, 304.0f };
    for (int i = 0; i < 4; i++) {
      rt->DrawText(labels[i], (UINT32)wcslen(labels[i]), fmt_lbl.Get(), D2D1::RectF(20, ys[i] - 20, 314, ys[i] - 2), br_ld.Get());
      rt->DrawText(labels[i], (UINT32)wcslen(labels[i]), fmt_lbl.Get(), D2D1::RectF(340, ys[i] - 20, 634, ys[i] - 2), br_ll.Get());
    }

    // Old HUD reference
    auto draw_old = [&](float x, float y) {
      ComPtr<IDWriteTextFormat> f1;
      dw_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, 15.0f, L"en-us", &f1);
      ComPtr<ID2D1SolidColorBrush> bg, bd, tx, gr, wbd;
      rt->CreateSolidColorBrush(D2D1::ColorF(0.043f, 0.063f, 0.102f, 0.85f), &bg);
      rt->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.25f), &bd);
      rt->CreateSolidColorBrush(D2D1::ColorF(0.70f, 0.72f, 0.76f, 0.80f), &wbd);
      rt->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 1.0f), &tx);
      rt->CreateSolidColorBrush(D2D1::ColorF(0.133f, 0.773f, 0.369f, 1.0f), &gr);
      rt->DrawRectangle(D2D1::RectF(x - 1, y - 1, x + 161, y + 33), wbd.Get(), 1.5f);
      D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(D2D1::RectF(x, y, x + 160, y + 32), 8.0f, 8.0f);
      rt->FillRoundedRectangle(rr, bg.Get());
      rt->DrawRoundedRectangle(rr, bd.Get(), 1.0f);
      rt->DrawText(L"60 / 120", 8, f1.Get(), D2D1::RectF(x + 10, y + 6, x + 90, y + 28), tx.Get());
      rt->FillEllipse(D2D1::Ellipse(D2D1::Point2F(x + 84, y + 16), 3.0f, 3.0f), gr.Get());
    };
    draw_old(20.0f, ys[0]);
    draw_old(340.0f, ys[0]);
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
          // Premultiplied BGRA over opaque canvas
          d[0] = (uint8_t)(std::min)(255.0f, (float)s[0] + (float)d[0] * inv_a);
          d[1] = (uint8_t)(std::min)(255.0f, (float)s[1] + (float)d[1] * inv_a);
          d[2] = (uint8_t)(std::min)(255.0f, (float)s[2] + (float)d[2] * inv_a);
          d[3] = 255;
        }
      }
    };

    HudState s1; s1.style = HUD_MINIMAL; s1.cap_fps = 60; s1.out_fps = 120; s1.fg_on = true;
    HudState s2; s2.style = HUD_PILL;    s2.cap_fps = 60; s2.out_fps = 120; s2.fg_on = true;
    HudState s3; s3.style = HUD_PRO;     s3.cap_fps = 60; s3.out_fps = 120; s3.fg_on = true; s3.frame_ms = 4.1; s3.is_vrr = true; s3.badge = "VRR · VSR";

    composite_style(s1, 40, (int)(ys[1] * 2));
    composite_style(s1, 680, (int)(ys[1] * 2));
    composite_style(s2, 40, (int)(ys[2] * 2));
    composite_style(s2, 680, (int)(ys[2] * 2));
    composite_style(s3, 40, (int)(ys[3] * 2));
    composite_style(s3, 680, (int)(ys[3] * 2));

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
  ComPtr<IDWriteTextFormat> fmt_big_, fmt_sep_big_, fmt_unit_, fmt_num_, fmt_sep_, fmt_meta_, fmt_tag_, fmt_toast_;
  ComPtr<IWICBitmap> bmp_;
  ComPtr<ID2D1RenderTarget> rt_;
  std::vector<uint8_t> pixels_;
  uint32_t drawn_w_ = 0, drawn_h_ = 0;
  std::string last_key_;

  void mk_layout(IDWriteTextFormat *f, const std::wstring &s, ComPtr<IDWriteTextLayout> &out, float &tw, float &th) {
    dw_->CreateTextLayout(s.c_str(), (UINT32)s.size(), f, 800.0f, 100.0f, &out);
    if (out && tnum_) {
      DWRITE_TEXT_RANGE r = { 0, (UINT32)s.size() };
      out->SetTypography(tnum_.Get(), r);
    }
    DWRITE_TEXT_METRICS m = {};
    if (out) out->GetMetrics(&m);
    tw = m.widthIncludingTrailingWhitespace;
    th = m.height;
  }

  static void apply_soft_shadow(std::vector<uint8_t> &px, int w, int h, int rad, int off_y, float strength) {
    std::vector<float> a0((size_t)w * h, 0.0f), a1((size_t)w * h, 0.0f);
    for (int i = 0; i < w * h; i++) a0[i] = (float)px[i * 4 + 3] / 255.0f;
    // Two box blur passes approximate a smooth Gaussian shadow kernel.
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
        float out_a = fg_a + sh_a * (1.0f - fg_a);
        // Premultiplied black shadow behind premultiplied foreground leaves RGB untouched and increases alpha.
        p[3] = (uint8_t)(std::min)(255.0f, out_a * 255.0f + 0.5f);
      }
    }
  }

  bool ensure_canvas(uint32_t w, uint32_t h, float dpi) {
    w = (std::max)(64u, (w + 15u) & ~15u);
    h = (std::max)(32u, (h + 7u) & ~7u);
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
    wchar_t cap_buf[16], out_buf[16], ms_buf[32], drop_buf[32];
    if (st.cap_fps > 0) swprintf(cap_buf, 16, L"%d", st.cap_fps); else wcscpy(cap_buf, L"—");
    if (st.out_fps > 0) swprintf(out_buf, 16, L"%d", st.out_fps); else wcscpy(out_buf, L"—");
    swprintf(ms_buf, 32, L"%.1f ms", st.frame_ms > 0.05 ? st.frame_ms : 0.0);
    swprintf(drop_buf, 32, L"%d drop", st.dropped);

    float logical_w = 180.0f, logical_h = 44.0f, hud_item_w = 180.0f;
    bool has_toast = !st.toast.empty();
    bool show_hud = (st.style != HUD_OFF);

    ComPtr<IDWriteTextLayout> l_cap, l_sep, l_out, l_unit, l_tag, l_meta, l_drop, l_toast;
    float w_cap = 0, h_cap = 0, w_sep = 0, h_sep = 0, w_out = 0, h_out = 0;
    float w_unit = 0, h_unit = 0, w_tag = 0, h_tag = 0, w_meta = 0, h_meta = 0, w_drop = 0, h_drop = 0;
    float w_toast = 0, h_toast = 0;

    if (show_hud) {
      if (st.style == HUD_MINIMAL) {
        mk_layout(fmt_big_.Get(), cap_buf, l_cap, w_cap, h_cap);
        mk_layout(fmt_sep_big_.Get(), L"/", l_sep, w_sep, h_sep);
        mk_layout(fmt_big_.Get(), out_buf, l_out, w_out, h_out);
        mk_layout(fmt_unit_.Get(), L"FPS", l_unit, w_unit, h_unit);
        hud_item_w = 16.0f + (st.fg_on ? (w_cap + 6.0f + w_sep + 6.0f) : 0.0f) + w_out + 6.0f + w_unit + 16.0f;
        logical_w = hud_item_w;
        logical_h = (std::max)(38.0f, h_out + 14.0f);
      } else {
        mk_layout(fmt_num_.Get(), cap_buf, l_cap, w_cap, h_cap);
        mk_layout(fmt_sep_.Get(), L"→", l_sep, w_sep, h_sep);
        mk_layout(fmt_num_.Get(), out_buf, l_out, w_out, h_out);
        float cw = 6.0f + 8.0f + (st.fg_on ? (w_cap + 5.0f + w_sep + 5.0f) : 0.0f) + w_out;
        if (!st.fg_on) {
          mk_layout(fmt_unit_.Get(), L"FPS", l_unit, w_unit, h_unit);
          cw += 5.0f + w_unit;
        }
        if (st.style == HUD_PRO) {
          std::wstring tb = to_wide(st.badge.empty() ? (st.is_vrr ? "VRR" : "VSync") : st.badge);
          mk_layout(fmt_tag_.Get(), tb, l_tag, w_tag, h_tag);
          mk_layout(fmt_meta_.Get(), ms_buf, l_meta, w_meta, h_meta);
          cw += 10.0f + 1.0f + 10.0f + (w_tag + 12.0f) + 8.0f + w_meta;
          if (st.dropped > 0) {
            mk_layout(fmt_tag_.Get(), drop_buf, l_drop, w_drop, h_drop);
            cw += 8.0f + (w_drop + 10.0f);
          }
        }
        hud_item_w = 24.0f + cw;
        logical_w = hud_item_w + 4.0f;
        logical_h = 38.0f;
      }
    }
    if (has_toast) {
      mk_layout(fmt_toast_.Get(), to_wide(st.toast), l_toast, w_toast, h_toast);
      logical_w = show_hud ? (std::max)(logical_w, w_toast + 32.0f) : (w_toast + 32.0f);
      logical_h = show_hud ? (logical_h + 38.0f) : 38.0f;
    }

    uint32_t px_w = (uint32_t)ceilf(logical_w * scale);
    uint32_t px_h = (uint32_t)ceilf(logical_h * scale);
    if (!ensure_canvas((std::max)(px_w, 320u), (std::max)(px_h, 48u), dpi)) return false;
    drawn_w_ = (std::min)(tex_w, px_w);
    drawn_h_ = (std::min)(tex_h, px_h);

    rt_->BeginDraw();
    rt_->Clear(D2D1::ColorF(0, 0, 0, 0));

    if (show_hud && st.style == HUD_MINIMAL) {
      ComPtr<ID2D1SolidColorBrush> br_dim, br_sep, br_hi, br_unit;
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.92f, 0.95f, 1.0f, 0.80f), &br_dim);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.78f, 0.84f, 0.92f, 0.58f), &br_sep);
      rt_->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.98f), &br_hi);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.88f, 0.92f, 0.98f, 0.72f), &br_unit);
      float cx = (st.corner == 1) ? (logical_w - hud_item_w + 10.0f) : 10.0f;
      float cy = 4.0f;
      if (st.fg_on) {
        rt_->DrawTextLayout(D2D1::Point2F(cx, cy), l_cap.Get(), br_dim.Get());
        cx += w_cap + 6.0f;
        rt_->DrawTextLayout(D2D1::Point2F(cx, cy + (h_cap - h_sep) * 0.52f), l_sep.Get(), br_sep.Get());
        cx += w_sep + 6.0f;
      }
      rt_->DrawTextLayout(D2D1::Point2F(cx, cy), l_out.Get(), br_hi.Get());
      cx += w_out + 6.0f;
      rt_->DrawTextLayout(D2D1::Point2F(cx, cy + h_out - h_unit - 3.5f), l_unit.Get(), br_unit.Get());
    } else if (show_hud) {
      ComPtr<ID2D1SolidColorBrush> br_bg, br_edge, br_dot, br_dim, br_sep, br_hi, br_unit, br_div, br_tag_bg, br_tag_fg, br_meta, br_dr_bg, br_dr_fg;
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.055f, 0.067f, 0.086f, 0.64f), &br_bg);
      rt_->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.14f), &br_edge);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.24f, 0.85f, 0.56f, 0.95f), &br_dot);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.84f, 0.89f, 0.95f, 0.80f), &br_dim);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.58f, 0.65f, 0.75f, 0.74f), &br_sep);
      rt_->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.98f), &br_hi);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.82f, 0.87f, 0.94f, 0.70f), &br_unit);
      rt_->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.16f), &br_div);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.22f, 0.68f, 0.98f, 0.24f), &br_tag_bg);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.56f, 0.86f, 1.0f, 0.98f), &br_tag_fg);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.86f, 0.90f, 0.95f, 0.84f), &br_meta);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.95f, 0.64f, 0.14f, 0.24f), &br_dr_bg);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.98f, 0.78f, 0.34f, 0.98f), &br_dr_fg);

      float ph = 32.0f, py = 2.0f;
      float pw = hud_item_w;
      float px0 = (st.corner == 1) ? (logical_w - pw - 2.0f) : 2.0f;
      D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(D2D1::RectF(px0, py, px0 + pw, py + ph), ph * 0.5f, ph * 0.5f);
      rt_->FillRoundedRectangle(rr, br_bg.Get());
      rt_->DrawRoundedRectangle(rr, br_edge.Get(), 1.0f);

      float cx = px0 + 12.0f;
      rt_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(cx + 3.0f, py + ph * 0.5f), 3.0f, 3.0f), br_dot.Get());
      cx += 6.0f + 8.0f;
      if (st.fg_on) {
        rt_->DrawTextLayout(D2D1::Point2F(cx, py + (ph - h_cap) * 0.5f - 0.5f), l_cap.Get(), br_dim.Get());
        cx += w_cap + 5.0f;
        rt_->DrawTextLayout(D2D1::Point2F(cx, py + (ph - h_sep) * 0.5f), l_sep.Get(), br_sep.Get());
        cx += w_sep + 5.0f;
      }
      rt_->DrawTextLayout(D2D1::Point2F(cx, py + (ph - h_out) * 0.5f - 0.5f), l_out.Get(), br_hi.Get());
      cx += w_out;
      if (!st.fg_on && l_unit) {
        cx += 5.0f;
        rt_->DrawTextLayout(D2D1::Point2F(cx, py + (ph - h_unit) * 0.5f + 1.5f), l_unit.Get(), br_unit.Get());
        cx += w_unit;
      }
      if (st.style == HUD_PRO && l_tag && l_meta) {
        cx += 10.0f;
        rt_->DrawLine(D2D1::Point2F(cx, py + 8.0f), D2D1::Point2F(cx, py + ph - 8.0f), br_div.Get(), 1.0f);
        cx += 11.0f;
        float tw_p = w_tag + 12.0f;
        D2D1_ROUNDED_RECT tr = D2D1::RoundedRect(D2D1::RectF(cx, py + 6.0f, cx + tw_p, py + ph - 6.0f), 5.0f, 5.0f);
        rt_->FillRoundedRectangle(tr, br_tag_bg.Get());
        rt_->DrawTextLayout(D2D1::Point2F(cx + 6.0f, py + (ph - h_tag) * 0.5f - 0.5f), l_tag.Get(), br_tag_fg.Get());
        cx += tw_p + 8.0f;
        rt_->DrawTextLayout(D2D1::Point2F(cx, py + (ph - h_meta) * 0.5f - 0.5f), l_meta.Get(), br_meta.Get());
        cx += w_meta;
        if (st.dropped > 0 && l_drop) {
          cx += 8.0f;
          float dw_p = w_drop + 10.0f;
          D2D1_ROUNDED_RECT dr = D2D1::RoundedRect(D2D1::RectF(cx, py + 6.0f, cx + dw_p, py + ph - 6.0f), 5.0f, 5.0f);
          rt_->FillRoundedRectangle(dr, br_dr_bg.Get());
          rt_->DrawTextLayout(D2D1::Point2F(cx + 5.0f, py + (ph - h_drop) * 0.5f - 0.5f), l_drop.Get(), br_dr_fg.Get());
        }
      }
    }

    if (has_toast && l_toast) {
      ComPtr<ID2D1SolidColorBrush> br_tbg, br_tedge, br_ttxt;
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.06f, 0.08f, 0.12f, 0.78f), &br_tbg);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.38f, 0.78f, 1.0f, 0.42f), &br_tedge);
      rt_->CreateSolidColorBrush(D2D1::ColorF(0.96f, 0.98f, 1.0f, 0.98f), &br_ttxt);
      float ty = show_hud ? 42.0f : 2.0f;
      float th = 30.0f;
      float tw = w_toast + 24.0f;
      float tx0 = (st.corner == 1 && show_hud) ? (logical_w - tw - 2.0f) : 2.0f;
      D2D1_ROUNDED_RECT tr = D2D1::RoundedRect(D2D1::RectF(tx0, ty, tx0 + tw, ty + th), 8.0f, 8.0f);
      rt_->FillRoundedRectangle(tr, br_tbg.Get());
      rt_->DrawRoundedRectangle(tr, br_tedge.Get(), 1.0f);
      rt_->DrawTextLayout(D2D1::Point2F(tx0 + 12.0f, ty + (th - h_toast) * 0.5f - 0.5f), l_toast.Get(), br_ttxt.Get());
    }

    if (FAILED(rt_->EndDraw())) return false;

    WICRect wrc = { 0, 0, (INT)tex_w, (INT)tex_h };
    if (FAILED(bmp_->CopyPixels(&wrc, tex_w * 4, (UINT)pixels_.size(), pixels_.data()))) return false;
    if (show_hud && st.style == HUD_MINIMAL) {
      int rad = (std::max)(2, (int)llround(2.6 * (double)scale));
      int oy = (std::max)(1, (int)llround(1.4 * (double)scale));
      int sh_h = has_toast ? (std::min)((int)tex_h, (int)llround(40.0 * (double)scale)) : (int)tex_h;
      apply_soft_shadow(pixels_, (int)tex_w, sh_h, rad, oy, 0.85f);
    }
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
