# PrismScale

Native GPU window upscaler, frame generator, and real-time multi-face AI beauty overlay built with **Pion** + **Invar (`packages/lg`)**.

## Features

- **Zero Idle VRAM Native App**: Single lightweight executable (~8 MB on Windows), full GPU resource teardown and `IDXGIDevice3::Trim()` on stop.
- **Composable GPU Upscaling**:
  - **NVIDIA RTX VSR** & **RTX TrueHDR** (Windows, Direct3D 11 video processor)
  - **ArtCNN** (embedded HLSL / MSL shaders)
  - **AMD FSR 1.0 (EASU + RCAS)**, **NVIDIA NIS**, **Qualcomm SGSR**, **Anime4K**, **Bicubic CAS**, **Hyllian xBR-lv2**, **Integer / Nearest**, and **Apple MetalFX** (macOS)
  - **Auto Video Restore**: GPU periodicity probe automatically detects stretched 720p/1080p web video inside 4K windows and restores effective resolution before upscaling.
- **Frame Generation (up to 240Hz HDR)**:
  - **NVIDIA Optical Flow (NvOFA)** hardware flow, **GPU Optical Flow**, and optional **RIFE DirectML** neural interpolation
  - **Fixed (`2× / 3× / 4×`)** and **Adaptive FPS** modes with event-driven WGC cadence extraction, GPU duplicate-frame deduplication, and HUD protection
- **Real-Time Multi-Face AI Beauty (V7)**:
  - Tracks up to **8 simultaneous faces** via batched **CPU AVX ONNX Runtime** (`face_mesh` 468-pt landmark-to-ROI tracking, zero GPU queue contention; ~1.8 ms single-face / ~6.7 ms 4-face at 512×288)
  - **4K ROI-Scissored + Half-Res Separable Bilateral GPU Shader** (~0.15–0.19 ms at 4K on RTX 5080)
  - 3-band frequency-separated smoothing & blemish healing, T-zone anti-shine, virtual 3D facial contour (nose bridge highlight/shadow, cheekbone/forehead glow, jawline contour), facial feature clarity, 12-pt Cupid's-bow hydrated lip tint with 8-pt inner-mouth teeth exclusion, and Voronoi anti-crosstalk multi-face warp
  - Interactive 1:1 split-compare preview and 5-level presets (`Off / Lv.1–Lv.4`) + custom sliders
- **Background-Adaptive Native 4K HUD & Live Hotkeys**:
  - Frameless DirectWrite HUD that adapts dark/light tone to live scene luminance
  - Global hotkeys: `Ctrl+Alt+S` (toggle scaling), `Ctrl+Alt+B` (cycle beauty), `Ctrl+Alt+U` (cycle upscaler)

## Platforms

- **Windows 11 x64**: Direct3D 11, Windows Graphics Capture (WGC), DXGI Flip Discard / DirectComposition, DirectWrite HUD
- **macOS arm64**: Metal, MetalFX, ScreenCaptureKit, VideoToolbox

## Building

PrismScale depends on **Pion**, **Invar**, and **pion-packages** linked under `deps/`:

```text
deps/
├── invar/           # github.com/AFK-surf/invar
└── pion-packages/   # pion standard packages (json)
```

### Windows (x64 MSVC + Clang + Pion)

```powershell
$env:PIONC = "path\to\pionc.exe"
$env:PION_QBE = "path\to\qbe.exe"
.\scripts\build-win.ps1 -Configuration Release -Test
```

### macOS (arm64)

```bash
PIONC=pionc2 ./scripts/build-mac.sh
```

## Optional Runtime Assets (AI Beauty & RIFE)

ONNX Runtime DLLs and ONNX weights are not checked into git. To enable AI Beauty or RIFE DirectML on Windows, place the runtime binaries and models alongside `prismscale.exe` (or in `%LOCALAPPDATA%\PrismScale\`):

```text
<app_dir>/
├── onnxruntime.dll
├── DirectML.dll                      # required for RIFE DirectML
└── models/
    ├── face_detection_short_range.onnx
    ├── face_mesh_Nx3x192x192.onnx
    ├── face_landmarker_Nx3x256x256.onnx   # optional fallback
    └── rife_v4.25_lite.onnx               # optional RIFE FG
```

## License

MIT License — see [LICENSE](LICENSE).

Third-party headers/shaders included under their respective licenses:
- NVIDIA Optical Flow SDK headers (`native/win/nvof/`)
- ONNX Runtime C API header (`native/win/ort/`)
- ArtCNN shaders (`native/artcnn_hlsl.h`, `native/artcnn_msl.h`)
