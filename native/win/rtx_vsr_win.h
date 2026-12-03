#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>

namespace ps_vsr {

using Microsoft::WRL::ComPtr;

static const GUID kNvidiaPpeGuid = {
  0xd43ce1b3, 0x1f4b, 0x48ac, { 0xba, 0xee, 0xc3, 0xc2, 0x53, 0x75, 0xe6, 0xf7 }
};

// Chromium NVIDIA TrueHDR extension GUID (v4, method 3); PPE method 0x4 is a no-op on newer drivers.
static const GUID kNvidiaTrueHdrGuid = {
  0xfdd62bb4, 0x620b, 0x4fd7, { 0x9a, 0xb3, 0x1e, 0x59, 0xd0, 0xd5, 0x44, 0xb3 }
};

struct NvPpeStreamExt {
  UINT version;
  UINT method;
  UINT enable;
};

class RtxVsrPipeline {
public:
  bool supported = false;
  bool vsr_active = false;
  bool truehdr_active = false;

  bool init(ID3D11Device *dev, ID3D11DeviceContext *ctx) {
    if (!dev || !ctx) return false;
    dev_ = dev;
    ctx_ = ctx;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&vdev_))) ||
        FAILED(ctx->QueryInterface(IID_PPV_ARGS(&vctx_)))) {
      supported = false;
      return false;
    }
    vctx_.As(&vctx1_);
    supported = true;
    return true;
  }

  bool ensure_processor(
    uint32_t sw, uint32_t sh, DXGI_FORMAT in_fmt,
    uint32_t dw, uint32_t dh, DXGI_FORMAT out_fmt,
    bool want_vsr, bool want_truehdr
  ) {
    if (!supported || !vdev_ || !vctx_) return false;
    if (vp_ && sw == sw_ && sh == sh_ && in_fmt == in_fmt_ &&
        dw == dw_ && dh == dh_ && out_fmt == out_fmt_ &&
        want_vsr == want_vsr_ && want_truehdr == want_truehdr_) {
      return true;
    }
    vp_.Reset();
    vpe_.Reset();
    in_copy_tex_.Reset();
    in_view_.Reset();
    out_tex_.Reset();
    out_srv_.Reset();
    out_view_.Reset();
    vsr_active = false;
    truehdr_active = false;

    D3D11_VIDEO_PROCESSOR_CONTENT_DESC cd = {};
    cd.InputFrameFormat = D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE;
    cd.InputWidth = sw;
    cd.InputHeight = sh;
    cd.OutputWidth = dw;
    cd.OutputHeight = dh;
    cd.Usage = D3D11_VIDEO_USAGE_PLAYBACK_NORMAL;
    if (FAILED(vdev_->CreateVideoProcessorEnumerator(&cd, &vpe_))) return false;

    UINT isup = 0, osup = 0;
    vpe_->CheckVideoProcessorFormat(in_fmt, &isup);
    vpe_->CheckVideoProcessorFormat(out_fmt, &osup);
    if (!(isup & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT) ||
        !(osup & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT)) {
      vpe_.Reset();
      return false;
    }

    if (FAILED(vdev_->CreateVideoProcessor(vpe_.Get(), 0, &vp_))) {
      vpe_.Reset();
      return false;
    }

    vctx_->VideoProcessorSetStreamFrameFormat(vp_.Get(), 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
    vctx_->VideoProcessorSetStreamAutoProcessingMode(vp_.Get(), 0, FALSE);
    if (vctx1_) {
      vctx1_->VideoProcessorSetStreamColorSpace1(vp_.Get(), 0,
        (in_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT)
          ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
          : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
      vctx1_->VideoProcessorSetOutputColorSpace1(vp_.Get(),
        (out_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT)
          ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
          : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    }

    if (want_vsr) {
      NvPpeStreamExt ext = { 0x1u, 0x2u, 1u };
      vsr_active = SUCCEEDED(vctx_->VideoProcessorSetStreamExtension(vp_.Get(), 0, &kNvidiaPpeGuid, sizeof(ext), &ext));
    }
    if (want_truehdr && out_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
      NvPpeStreamExt ext = { 0x4u, 0x3u, 1u };
      truehdr_active = SUCCEEDED(vctx_->VideoProcessorSetStreamExtension(vp_.Get(), 0, &kNvidiaTrueHdrGuid, sizeof(ext), &ext));
    }
    if ((want_vsr && !vsr_active) && (want_truehdr && !truehdr_active)) {
      vp_.Reset();
      vpe_.Reset();
      return false;
    }

    D3D11_TEXTURE2D_DESC itd = {};
    itd.Width = sw; itd.Height = sh; itd.MipLevels = 1; itd.ArraySize = 1;
    itd.Format = in_fmt; itd.SampleDesc.Count = 1; itd.Usage = D3D11_USAGE_DEFAULT;
    itd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    if (FAILED(dev_->CreateTexture2D(&itd, nullptr, &in_copy_tex_))) { vp_.Reset(); vpe_.Reset(); return false; }

    D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC ivd = {};
    ivd.ViewDimension = D3D11_VPIV_DIMENSION_TEXTURE2D;
    if (FAILED(vdev_->CreateVideoProcessorInputView(in_copy_tex_.Get(), vpe_.Get(), &ivd, &in_view_))) {
      in_copy_tex_.Reset(); vp_.Reset(); vpe_.Reset(); return false;
    }

    D3D11_TEXTURE2D_DESC otd = itd;
    otd.Width = dw; otd.Height = dh; otd.Format = out_fmt;
    otd.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev_->CreateTexture2D(&otd, nullptr, &out_tex_)) ||
        FAILED(dev_->CreateShaderResourceView(out_tex_.Get(), nullptr, &out_srv_))) {
      in_view_.Reset(); in_copy_tex_.Reset(); vp_.Reset(); vpe_.Reset(); return false;
    }
    D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC ovd = {};
    ovd.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
    if (FAILED(vdev_->CreateVideoProcessorOutputView(out_tex_.Get(), vpe_.Get(), &ovd, &out_view_))) {
      out_srv_.Reset(); out_tex_.Reset(); in_view_.Reset(); in_copy_tex_.Reset(); vp_.Reset(); vpe_.Reset(); return false;
    }

    sw_ = sw; sh_ = sh; in_fmt_ = in_fmt;
    dw_ = dw; dh_ = dh; out_fmt_ = out_fmt;
    want_vsr_ = want_vsr; want_truehdr_ = want_truehdr;
    frame_idx_ = 0;
    return true;
  }

  ID3D11ShaderResourceView *process(
    ID3D11Texture2D *src_tex,
    uint32_t cx, uint32_t cy, uint32_t cw, uint32_t ch,
    uint32_t ox, uint32_t oy, uint32_t ow, uint32_t oh,
    uint32_t dst_w, uint32_t dst_h, DXGI_FORMAT out_fmt,
    bool want_vsr, bool want_truehdr
  ) {
    if (!supported || !src_tex) return nullptr;
    D3D11_TEXTURE2D_DESC sd = {};
    src_tex->GetDesc(&sd);
    if (sd.Format != DXGI_FORMAT_B8G8R8A8_UNORM && sd.Format != DXGI_FORMAT_R8G8B8A8_UNORM) {
      return nullptr;
    }
    if (!ensure_processor(sd.Width, sd.Height, sd.Format, dst_w, dst_h, out_fmt, want_vsr, want_truehdr)) {
      return nullptr;
    }
    ctx_->CopyResource(in_copy_tex_.Get(), src_tex);

    RECT src_rc = { (LONG)cx, (LONG)cy, (LONG)(cx + cw), (LONG)(cy + ch) };
    RECT dst_rc = { (LONG)ox, (LONG)oy, (LONG)(ox + ow), (LONG)(oy + oh) };
    RECT tgt_rc = { 0, 0, (LONG)dst_w, (LONG)dst_h };
    vctx_->VideoProcessorSetStreamSourceRect(vp_.Get(), 0, TRUE, &src_rc);
    vctx_->VideoProcessorSetStreamDestRect(vp_.Get(), 0, TRUE, &dst_rc);
    vctx_->VideoProcessorSetOutputTargetRect(vp_.Get(), TRUE, &tgt_rc);

    D3D11_VIDEO_PROCESSOR_STREAM st = {};
    st.Enable = TRUE;
    st.pInputSurface = in_view_.Get();
    if (FAILED(vctx_->VideoProcessorBlt(vp_.Get(), out_view_.Get(), frame_idx_++, 1, &st))) {
      return nullptr;
    }
    return out_srv_.Get();
  }

  ID3D11Texture2D *output_tex() const { return out_tex_.Get(); }

private:
  ID3D11Device *dev_ = nullptr;
  ID3D11DeviceContext *ctx_ = nullptr;
  ComPtr<ID3D11VideoDevice> vdev_;
  ComPtr<ID3D11VideoContext> vctx_;
  ComPtr<ID3D11VideoContext1> vctx1_;
  ComPtr<ID3D11VideoProcessorEnumerator> vpe_;
  ComPtr<ID3D11VideoProcessor> vp_;
  ComPtr<ID3D11Texture2D> in_copy_tex_, out_tex_;
  ComPtr<ID3D11ShaderResourceView> out_srv_;
  ComPtr<ID3D11VideoProcessorInputView> in_view_;
  ComPtr<ID3D11VideoProcessorOutputView> out_view_;
  uint32_t sw_ = 0, sh_ = 0, dw_ = 0, dh_ = 0;
  DXGI_FORMAT in_fmt_ = DXGI_FORMAT_UNKNOWN, out_fmt_ = DXGI_FORMAT_UNKNOWN;
  bool want_vsr_ = false, want_truehdr_ = false;
  UINT frame_idx_ = 0;
};

} // namespace ps_vsr
