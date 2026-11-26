# PrismScale — Cross-Platform Pion + Invar GPU Scaler & Frame Generator

Next-generation open alternative to Lossless Scaling built on **Pion** + **Invar (`packages/lg`)**:
- Single native executable (~6 MB), **0 MB idle VRAM** (`IDXGIDevice3::Trim()` / full GPU teardown on stop).
- **Composable GPU Shader Pipeline**: AMD FSR 1.0 (EASU+RCAS), NVIDIA NIS, Qualcomm SGSR, Anime4K, Bicubic CAS, Hyllian xBR-lv2, Integer Pixel, Nearest, Apple MetalFX (macOS), and chainable multi-pass CAS.
- **Interactive A/B Split-Compare Preview** + hardware GPU timestamp benchmarks (`ID3D11Query` / `MTLCommandBuffer`).
- **Dual-platform native**: Windows 11 x64 (`D3D11 + DXGI Flip Discard + WaitableObject`) and macOS arm64 (`Metal + MetalFX`).
- **Phase 2 Ready**: Open dual-layer Frame Generation architecture (RTX NVOFA / AMD FFX Optical Flow / Apple `VTFrameProcessor` + optional DirectML RIFE plugin slot).
