#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11_4.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ort/onnxruntime_c_api.h"

namespace ps_rife {

using Microsoft::WRL::ComPtr;

struct OrtDmlApiMin {
  OrtStatus *(ORT_API_CALL *SessionOptionsAppendExecutionProvider_DML)(OrtSessionOptions *options, int device_id);
};

static const char *kHlslRifeSource = R"HLSL(
Texture2D<float4> tex0 : register(t0);
Texture2D<float4> tex1 : register(t1);
Texture2D<float4> texRife : register(t2);
Texture2D<float4> texAux : register(t3);
RWTexture2D<float4> outTex : register(u0);
SamplerState linSamp : register(s0);

cbuffer RifeCB : register(b0) {
  uint dst_w;
  uint dst_h;
  uint rife_w;
  uint rife_h;
  float hdr_scale;
  float phase;
  uint hud_protect;
  uint flags;
};

float3 to_srgb01(float3 c) {
  if (hdr_scale > 1.01) {
    float3 lin = max(c, 0.0) / max(hdr_scale, 1.0);
    return pow(saturate(lin / (1.0 + 0.12 * lin)), 1.0 / 2.2);
  }
  return saturate(c);
}

float3 from_srgb01(float3 c) {
  if (hdr_scale > 1.01) {
    float3 lin = pow(saturate(c), 2.2);
    return lin * max(hdr_scale, 1.0);
  }
  return saturate(c);
}

[numthreads(16, 16, 1)]
void CSRifeDown(uint3 id : SV_DispatchThreadID) {
  if (id.x >= rife_w || id.y >= rife_h) return;
  float2 inv = 1.0 / float2(rife_w, rife_h);
  float2 uv = (float2(id.xy) + 0.5) * inv;
  float2 q = inv * 0.25;
  float3 c = 0.25 * (
    tex0.SampleLevel(linSamp, saturate(uv + float2(-q.x, -q.y)), 0).rgb +
    tex0.SampleLevel(linSamp, saturate(uv + float2( q.x, -q.y)), 0).rgb +
    tex0.SampleLevel(linSamp, saturate(uv + float2(-q.x,  q.y)), 0).rgb +
    tex0.SampleLevel(linSamp, saturate(uv + float2( q.x,  q.y)), 0).rgb);
  outTex[id.xy] = float4(to_srgb01(c), 1.0);
}

float3 sample_rife_bicubic(float2 uv) {
  float2 sz = float2(rife_w, rife_h);
  float2 pos = uv * sz - 0.5;
  int2 base = int2(floor(pos));
  float2 f = pos - float2(base);
  float2 f2 = f * f, f3 = f2 * f;
  float wx[4] = { -0.5*f3.x + f2.x - 0.5*f.x, 1.5*f3.x - 2.5*f2.x + 1.0, -1.5*f3.x + 2.0*f2.x + 0.5*f.x, 0.5*f3.x - 0.5*f2.x };
  float wy[4] = { -0.5*f3.y + f2.y - 0.5*f.y, 1.5*f3.y - 2.5*f2.y + 1.0, -1.5*f3.y + 2.0*f2.y + 0.5*f.y, 0.5*f3.y - 0.5*f2.y };
  int2 lim = int2((int)rife_w - 1, (int)rife_h - 1);
  float3 acc = 0.0;
  float3 cmin = 1e9, cmax = -1e9;
  [unroll]
  for (int y = 0; y < 4; y++) {
    [unroll]
    for (int x = 0; x < 4; x++) {
      int2 p = clamp(base + int2(x - 1, y - 1), int2(0, 0), lim);
      float3 c = texRife.Load(int3(p, 0)).rgb;
      acc += c * (wx[x] * wy[y]);
      if (x >= 1 && x <= 2 && y >= 1 && y <= 2) { cmin = min(cmin, c); cmax = max(cmax, c); }
    }
  }
  return clamp(acc, cmin, cmax);
}

// Fuses neural RIFE mid-frame with native 4K static-HUD protection & detail preservation.
[numthreads(16, 16, 1)]
void CSRifeFuse4K(uint3 id : SV_DispatchThreadID) {
  if (id.x >= dst_w || id.y >= dst_h) return;
  float2 uv = (float2(id.xy) + 0.5) / float2(dst_w, dst_h);
  float3 c0 = tex0.Load(int3(id.xy, 0)).rgb;
  float3 c1 = tex1.Load(int3(id.xy, 0)).rgb;
  float3 rife_col = from_srgb01(sample_rife_bicubic(uv));

  float static_d = length(to_srgb01(c0) - to_srgb01(c1));
  float hud_m = (hud_protect != 0) ? texAux.SampleLevel(linSamp, uv, 0).r : 0.0;
  float static_w = saturate(1.0 - static_d * 24.0);
  // Preserve native 4K crispness on static areas and HUD/subtitles while using clean RIFE on all motion.
  float keep_orig = max(hud_m, static_w * 0.92);
  float3 orig_blend = lerp(c0, c1, phase);
  outTex[id.xy] = float4(lerp(rife_col, orig_blend, keep_orig), 1.0);
}
)HLSL";

struct RifeCB {
  uint32_t dst_w, dst_h, rife_w, rife_h;
  float hdr_scale, phase;
  uint32_t hud_protect, flags;
};

class RifeDmlPipeline {
public:
  bool ready = false;
  bool using_dml = false;
  uint32_t rw = 640u;
  uint32_t rh = 360u;
  std::string last_err;

  ~RifeDmlPipeline() { shutdown(); }

  void shutdown() {
    if (api_) {
      if (mem_info_) { api_->ReleaseMemoryInfo(mem_info_); mem_info_ = nullptr; }
      if (sess_) { api_->ReleaseSession(sess_); sess_ = nullptr; }
      if (opts_) { api_->ReleaseSessionOptions(opts_); opts_ = nullptr; }
      if (env_) { api_->ReleaseEnv(env_); env_ = nullptr; }
    }
    ready = false;
  }

  static std::wstring find_model_path() {
    wchar_t exe_dir[MAX_PATH] = {};
    if (GetModuleFileNameW(nullptr, exe_dir, MAX_PATH) > 0) {
      wchar_t *sl = wcsrchr(exe_dir, L'\\');
      if (sl) *sl = 0;
      std::wstring p1 = std::wstring(exe_dir) + L"\\models\\rife_v4.25_lite.onnx";
      if (GetFileAttributesW(p1.c_str()) != INVALID_FILE_ATTRIBUTES) return p1;
    }
    wchar_t lad[MAX_PATH] = {};
    DWORD ln = GetEnvironmentVariableW(L"LOCALAPPDATA", lad, MAX_PATH);
    if (ln > 0 && ln < MAX_PATH) {
      std::wstring p2 = std::wstring(lad) + L"\\PrismScale\\models\\rife_v4.25_lite.onnx";
      if (GetFileAttributesW(p2.c_str()) != INVALID_FILE_ATTRIBUTES) return p2;
    }
    return L"";
  }

  bool init(ID3D11Device *dev, int flow_scale_pct = 50, int gpu_idx = 0) {
    if (ready) return true;
    std::wstring mpath = find_model_path();
    if (mpath.empty()) { last_err = "rife_v4.25_lite.onnx not found in models/"; return false; }

    wchar_t lad[MAX_PATH] = {};
    DWORD ln = GetEnvironmentVariableW(L"LOCALAPPDATA", lad, MAX_PATH);
    if (ln > 0 && ln < MAX_PATH) {
      std::wstring dir = std::wstring(lad) + L"\\PrismScale";
      SetDllDirectoryW(dir.c_str());
    }
    HMODULE dml_mod = GetModuleHandleW(L"DirectML.dll");
    if (!dml_mod) dml_mod = LoadLibraryW(L"DirectML.dll");
    HMODULE ort_mod = GetModuleHandleW(L"onnxruntime.dll");
    if (!ort_mod) ort_mod = LoadLibraryW(L"onnxruntime.dll");
    if (!ort_mod) { last_err = "onnxruntime.dll unavailable"; return false; }

    typedef const OrtApiBase *(ORT_API_CALL *PFN_GetBase)(void);
    auto pGetBase = (PFN_GetBase)GetProcAddress(ort_mod, "OrtGetApiBase");
    api_ = pGetBase ? pGetBase()->GetApi(ORT_API_VERSION) : nullptr;
    if (!api_) { last_err = "OrtGetApi failed"; return false; }

    auto chk = [&](OrtStatus *st) -> bool {
      if (!st) return true;
      last_err = api_->GetErrorMessage(st);
      api_->ReleaseStatus(st);
      return false;
    };
    if (!chk(api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "prismscale_rife", &env_))) return false;
    if (!chk(api_->CreateSessionOptions(&opts_))) return false;
    api_->SetSessionGraphOptimizationLevel(opts_, ORT_ENABLE_ALL);
    api_->DisableMemPattern(opts_);
    api_->SetSessionExecutionMode(opts_, ORT_SEQUENTIAL);

    const OrtDmlApiMin *dml = nullptr;
    if (dml_mod && api_->GetExecutionProviderApi("DML", ORT_API_VERSION, (const void **)&dml) == nullptr && dml) {
      OrtStatus *ds = dml->SessionOptionsAppendExecutionProvider_DML(opts_, (std::max)(0, gpu_idx));
      if (!ds) using_dml = true;
      else api_->ReleaseStatus(ds);
    }
    if (!using_dml) { last_err = "DirectML EP unavailable for RIFE"; shutdown(); return false; }
    if (!chk(api_->CreateSession(env_, mpath.c_str(), opts_, &sess_))) { shutdown(); return false; }
    if (!chk(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_))) { shutdown(); return false; }

    ComPtr<ID3DBlob> b0, b1, err;
    if (FAILED(D3DCompile(kHlslRifeSource, strlen(kHlslRifeSource), "rife_gpu.hlsl", nullptr, nullptr, "CSRifeDown", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL2, 0, &b0, &err)) ||
        FAILED(D3DCompile(kHlslRifeSource, strlen(kHlslRifeSource), "rife_gpu.hlsl", nullptr, nullptr, "CSRifeFuse4K", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL2, 0, &b1, &err)) ||
        FAILED(dev->CreateComputeShader(b0->GetBufferPointer(), b0->GetBufferSize(), nullptr, &cs_down_)) ||
        FAILED(dev->CreateComputeShader(b1->GetBufferPointer(), b1->GetBufferSize(), nullptr, &cs_fuse_))) {
      last_err = "RIFE HLSL compile failed";
      shutdown();
      return false;
    }

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(RifeCB); bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cb_))) { shutdown(); return false; }

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    if (FAILED(dev->CreateSamplerState(&sd, &samp_))) { shutdown(); return false; }

    // Pick RIFE internal grid size (multiple of 32) tuned for real-time RTX DirectML speed.
    if (flow_scale_pct <= 35) { rw = 512u; rh = 288u; }
    else if (flow_scale_pct >= 75) { rw = 768u; rh = 448u; }
    else { rw = 640u; rh = 384u; }

    if (!alloc_buffers(dev, rw, rh)) { shutdown(); return false; }
    ready = true;
    return true;
  }

  bool synthesize(
    ID3D11DeviceContext *ctx,
    ID3D11ShaderResourceView *prev_srv,
    ID3D11ShaderResourceView *curr_srv,
    ID3D11ShaderResourceView *hud_aux_srv,
    ID3D11UnorderedAccessView *out_uav,
    uint32_t dst_w, uint32_t dst_h,
    float phase, float hdr_scale, bool hud_protect,
    bool new_pair = true
  ) {
    if (!ready || !ctx || !prev_srv || !curr_srv || !out_uav) return false;

    auto set_cb = [&]() {
      D3D11_MAPPED_SUBRESOURCE m = {};
      if (SUCCEEDED(ctx->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        RifeCB c = { dst_w, dst_h, rw, rh, hdr_scale, phase, (hud_protect && hud_aux_srv) ? 1u : 0u, 0u };
        memcpy(m.pData, &c, sizeof c);
        ctx->Unmap(cb_.Get(), 0);
      }
    };
    set_cb();

    auto down_to_cpu = [&](ID3D11ShaderResourceView *s, int ch_offset) -> bool {
      ctx->CSSetShader(cs_down_.Get(), nullptr, 0);
      ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
      ctx->CSSetSamplers(0, 1, samp_.GetAddressOf());
      ctx->CSSetShaderResources(0, 1, &s);
      ctx->CSSetUnorderedAccessViews(0, 1, down_uav_.GetAddressOf(), nullptr);
      ctx->Dispatch((rw + 15) / 16, (rh + 15) / 16, 1);
      ID3D11ShaderResourceView *ns = nullptr;
      ID3D11UnorderedAccessView *nu = nullptr;
      ctx->CSSetShaderResources(0, 1, &ns);
      ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
      ctx->CopyResource(down_stg_.Get(), down_tex_.Get());
      D3D11_MAPPED_SUBRESOURCE sm = {};
      if (FAILED(ctx->Map(down_stg_.Get(), 0, D3D11_MAP_READ, 0, &sm))) return false;
      const size_t plane = (size_t)rw * rh;
      float *pR = in_tensor_.data() + (size_t)ch_offset * plane;
      float *pG = pR + plane;
      float *pB = pG + plane;
      const float inv255 = 1.0f / 255.0f;
      for (uint32_t y = 0; y < rh; y++) {
        const uint8_t *row = (const uint8_t *)sm.pData + (size_t)y * sm.RowPitch;
        size_t base = (size_t)y * rw;
        for (uint32_t x = 0; x < rw; x++) {
          pR[base + x] = (float)row[x * 4 + 0] * inv255;
          pG[base + x] = (float)row[x * 4 + 1] * inv255;
          pB[base + x] = (float)row[x * 4 + 2] * inv255;
        }
      }
      ctx->Unmap(down_stg_.Get(), 0);
      return true;
    };

    const size_t plane = (size_t)rw * rh;
    if (new_pair || !has_pair_) {
      if (has_pair_ && last_curr_srv_ == prev_srv) {
        memcpy(in_tensor_.data(), in_tensor_.data() + 3u * plane, 3u * plane * sizeof(float));
      } else {
        if (!down_to_cpu(prev_srv, 0)) return false;
      }
      if (!down_to_cpu(curr_srv, 3)) return false;
      last_curr_srv_ = curr_srv;
      has_pair_ = true;
    }
    float *pT = in_tensor_.data() + 6u * plane;
    std::fill(pT, pT + plane, phase);

    int64_t shp[4] = { 1, 7, (int64_t)rh, (int64_t)rw };
    OrtValue *in_val = nullptr;
    OrtStatus *st = api_->CreateTensorWithDataAsOrtValue(
      mem_info_, in_tensor_.data(), in_tensor_.size() * sizeof(float), shp, 4,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_val);
    if (st) { api_->ReleaseStatus(st); return false; }

    const char *in_names[1] = { "input" };
    const char *out_names[1] = { "output" };
    OrtValue *out_val = nullptr;
    st = api_->Run(sess_, nullptr, in_names, &in_val, 1, out_names, 1, &out_val);
    api_->ReleaseValue(in_val);
    if (st || !out_val) { if (st) api_->ReleaseStatus(st); return false; }

    float *out_fp = nullptr;
    st = api_->GetTensorMutableData(out_val, (void **)&out_fp);
    if (st || !out_fp) {
      if (st) api_->ReleaseStatus(st);
      api_->ReleaseValue(out_val);
      return false;
    }

    D3D11_MAPPED_SUBRESOURCE um = {};
    if (SUCCEEDED(ctx->Map(rife_tex_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &um))) {
      const float *oR = out_fp;
      const float *oG = out_fp + plane;
      const float *oB = out_fp + 2u * plane;
      for (uint32_t y = 0; y < rh; y++) {
        uint8_t *dst = (uint8_t *)um.pData + (size_t)y * um.RowPitch;
        size_t base = (size_t)y * rw;
        for (uint32_t x = 0; x < rw; x++) {
          float r = (std::max)(0.0f, (std::min)(1.0f, oR[base + x]));
          float g = (std::max)(0.0f, (std::min)(1.0f, oG[base + x]));
          float b = (std::max)(0.0f, (std::min)(1.0f, oB[base + x]));
          dst[x * 4 + 0] = (uint8_t)(r * 255.0f + 0.5f);
          dst[x * 4 + 1] = (uint8_t)(g * 255.0f + 0.5f);
          dst[x * 4 + 2] = (uint8_t)(b * 255.0f + 0.5f);
          dst[x * 4 + 3] = 255;
        }
      }
      ctx->Unmap(rife_tex_.Get(), 0);
    }
    api_->ReleaseValue(out_val);

    ctx->CSSetShader(cs_fuse_.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
    ctx->CSSetSamplers(0, 1, samp_.GetAddressOf());
    ID3D11ShaderResourceView *srvs[4] = { prev_srv, curr_srv, rife_srv_.Get(), hud_aux_srv };
    ctx->CSSetShaderResources(0, 4, srvs);
    ctx->CSSetUnorderedAccessViews(0, 1, &out_uav, nullptr);
    ctx->Dispatch((dst_w + 15) / 16, (dst_h + 15) / 16, 1);
    ID3D11ShaderResourceView *ns[4] = { nullptr, nullptr, nullptr, nullptr };
    ID3D11UnorderedAccessView *nu = nullptr;
    ctx->CSSetShaderResources(0, 4, ns);
    ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
    return true;
  }

private:
  const OrtApi *api_ = nullptr;
  OrtEnv *env_ = nullptr;
  OrtSessionOptions *opts_ = nullptr;
  OrtSession *sess_ = nullptr;
  OrtMemoryInfo *mem_info_ = nullptr;
  ComPtr<ID3D11ComputeShader> cs_down_, cs_fuse_;
  ComPtr<ID3D11Buffer> cb_;
  ComPtr<ID3D11SamplerState> samp_;
  ComPtr<ID3D11Texture2D> down_tex_, down_stg_, rife_tex_;
  ComPtr<ID3D11UnorderedAccessView> down_uav_;
  ComPtr<ID3D11ShaderResourceView> rife_srv_;
  std::vector<float> in_tensor_;
  ID3D11ShaderResourceView *last_curr_srv_ = nullptr;
  bool has_pair_ = false;

  bool alloc_buffers(ID3D11Device *dev, uint32_t w, uint32_t h) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &down_tex_)) ||
        FAILED(dev->CreateUnorderedAccessView(down_tex_.Get(), nullptr, &down_uav_))) return false;
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &down_stg_))) return false;
    td.Usage = D3D11_USAGE_DYNAMIC; td.BindFlags = D3D11_BIND_SHADER_RESOURCE; td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &rife_tex_)) ||
        FAILED(dev->CreateShaderResourceView(rife_tex_.Get(), nullptr, &rife_srv_))) return false;
    in_tensor_.resize((size_t)7u * w * h, 0.0f);
    return true;
  }
};

} // namespace ps_rife
