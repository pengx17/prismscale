#include "moonbit.h"
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

extern void ps_set_menu(moonbit_bytes_t spec);
extern int32_t ps_snap_window(int32_t wid, moonbit_bytes_t path);
extern int32_t ps_write_file(moonbit_bytes_t path, moonbit_bytes_t data);
extern moonbit_bytes_t ps_read_file(moonbit_bytes_t path);
extern int32_t ps_engine_start(int64_t target_hwnd, moonbit_bytes_t cfg_json);
extern moonbit_bytes_t ps_engine_bench(moonbit_bytes_t out_dir, int32_t src_w, int32_t src_h, int32_t dst_w, int32_t dst_h);
extern moonbit_bytes_t ps_engine_preview_png(moonbit_bytes_t algo, double sharpness, double split_pos);
extern moonbit_bytes_t ps_engine_bench_fg(moonbit_bytes_t out_dir, int32_t w, int32_t h);
extern moonbit_bytes_t ps_engine_fg_preview_png(moonbit_bytes_t mode, int32_t hud_protect, double split_pos);
extern moonbit_bytes_t ps_engine_compile_custom_shader(moonbit_bytes_t path_or_src);
extern moonbit_bytes_t ps_engine_capabilities(void);

static inline moonbit_bytes_t mb_from(const uint8_t *p, int64_t n) {
  return pion_mb_bytes_from_raw(p, n);
}

void pion_ps_stdout(const uint8_t *s, int64_t sl) {
  if (s && sl > 0) fwrite(s, 1, (size_t)sl, stdout);
  fputc('\n', stdout);
  fflush(stdout);
}

void pion_ps_set_menu(const uint8_t *s, int64_t sl) {
  moonbit_bytes_t bs = mb_from(s, sl);
  ps_set_menu(bs);
  moonbit_decref(bs);
}

int32_t pion_ps_snap_window(int32_t wid, const uint8_t *p, int64_t pl) {
  moonbit_bytes_t bp = mb_from(p, pl);
  int32_t r = ps_snap_window(wid, bp);
  moonbit_decref(bp);
  return r;
}

int32_t pion_ps_write_file(const uint8_t *p, int64_t pl, const uint8_t *d, int64_t dl) {
  moonbit_bytes_t bp = mb_from(p, pl);
  moonbit_bytes_t bd = mb_from(d, dl);
  int32_t r = ps_write_file(bp, bd);
  moonbit_decref(bp);
  moonbit_decref(bd);
  return r;
}

void *pion_ps_read_file(const uint8_t *p, int64_t pl) {
  moonbit_bytes_t bp = mb_from(p, pl);
  moonbit_bytes_t out = ps_read_file(bp);
  moonbit_decref(bp);
  return out;
}

int32_t pion_ps_engine_start(int64_t target_hwnd, const uint8_t *cfg, int64_t cfgl) {
  moonbit_bytes_t bc = mb_from(cfg, cfgl);
  int32_t r = ps_engine_start(target_hwnd, bc);
  moonbit_decref(bc);
  return r;
}

void *pion_ps_engine_bench(const uint8_t *d, int64_t dl, int32_t sw, int32_t sh, int32_t dw, int32_t dh) {
  moonbit_bytes_t bd = mb_from(d, dl);
  moonbit_bytes_t out = ps_engine_bench(bd, sw, sh, dw, dh);
  moonbit_decref(bd);
  return out;
}

void *pion_ps_engine_preview_png(const uint8_t *a, int64_t al, double sharpness, double split_pos) {
  moonbit_bytes_t ba = mb_from(a, al);
  moonbit_bytes_t out = ps_engine_preview_png(ba, sharpness, split_pos);
  moonbit_decref(ba);
  return out;
}

void *pion_ps_engine_bench_fg(const uint8_t *d, int64_t dl, int32_t w, int32_t h) {
  moonbit_bytes_t bd = mb_from(d, dl);
  moonbit_bytes_t out = ps_engine_bench_fg(bd, w, h);
  moonbit_decref(bd);
  return out;
}

void *pion_ps_engine_fg_preview_png(const uint8_t *m, int64_t ml, int32_t hud_protect, double split_pos) {
  moonbit_bytes_t bm = mb_from(m, ml);
  moonbit_bytes_t out = ps_engine_fg_preview_png(bm, hud_protect, split_pos);
  moonbit_decref(bm);
  return out;
}

void *pion_ps_engine_compile_custom_shader(const uint8_t *s, int64_t sl) {
  moonbit_bytes_t bs = mb_from(s, sl);
  moonbit_bytes_t out = ps_engine_compile_custom_shader(bs);
  moonbit_decref(bs);
  return out;
}
