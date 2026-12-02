#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commctrl.h>
#include <dwmapi.h>
#include <dxgi1_6.h>
#include <objbase.h>
#include <psapi.h>
#include <shellapi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../moonbit.h"
#include "../logo_asset.h"

extern void mb_post(const char *channel, const char *json, size_t len, const uint8_t *bytes, size_t blen);
extern void *mb_app_hwnd_of(int wid);
extern void mb_app_next_clear(void);
extern void mb_render_set_clear(int wid, int on);
extern void mb_app_window_keep_cloaked(int wid, int on);
extern int mb_render_snap_win(int wid, const wchar_t *path);
extern void ps_engine_stop(void);
extern void ps_engine_hot_action(int32_t action);

#define WM_PS_TRAY (WM_APP + 71)
#define WM_PS_MOVE (WM_APP + 72)
#define WM_PS_TELL (WM_APP + 73)
#define WM_PS_INVAL (WM_APP + 74)
#define PS_HOTKEY_ID 1
#define PS_HOTKEY_SPLIT 2
#define PS_HOTKEY_HUD 3
#define PS_HOTKEY_UPSCALE 4

static HWND tray_hwnd = NULL;
static HMENU tray_menu = NULL;
static HICON app_icon_big = NULL;
static HICON app_icon_small = NULL;
static DWORD main_thread_id = 0;
static int tray_on = 0;
static int hotkey_on = 0;
static int extra_hotkeys_mask = 0;
static HWINEVENTHOOK fg_hook = NULL;
static HWND last_fg_hwnd = NULL;

static void ensure_app_icons(void) {
  HINSTANCE hi = GetModuleHandleW(NULL);
  if (!app_icon_big) {
    app_icon_big = (HICON)LoadImageW(hi, MAKEINTRESOURCEW(1), IMAGE_ICON,
      GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR);
  }
  if (!app_icon_small) {
    app_icon_small = (HICON)LoadImageW(hi, MAKEINTRESOURCEW(1), IMAGE_ICON,
      GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR);
  }
}

static void apply_app_icon(HWND h) {
  if (!h) return;
  ensure_app_icons();
  if (app_icon_big) SendMessageW(h, WM_SETICON, ICON_BIG, (LPARAM)app_icon_big);
  if (app_icon_small) SendMessageW(h, WM_SETICON, ICON_SMALL, (LPARAM)app_icon_small);
}

typedef struct {
  char id[64];
} MenuItemEntry;
static MenuItemEntry menu_items[32];
static int menu_item_count = 0;

static moonbit_bytes_t ps_bytes(const void *p, size_t n) {
  moonbit_bytes_t b = moonbit_make_bytes((int32_t)n, 0);
  if (n > 0 && p) memcpy(b, p, n);
  return b;
}

static moonbit_bytes_t ps_text(const char *s) { return ps_bytes(s, strlen(s)); }

static wchar_t *ps_wide(const char *utf8) {
  int n = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, NULL, 0);
  wchar_t *w = (wchar_t *)malloc(sizeof(wchar_t) * (size_t)(n > 0 ? n : 1));
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, utf8, -1, w, n);
  else w[0] = 0;
  return w;
}

static void ps_utf8_buf(const wchar_t *w, char *out, size_t cap) {
  if (!w || !out || cap == 0) return;
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL);
  if (n <= 0) out[0] = 0;
  out[cap - 1] = 0;
}

static void json_append_escaped(char **buf, size_t *len, size_t *cap, const char *s) {
  if (!s) s = "";
  size_t need = strlen(s) * 2 + 16;
  if (*len + need >= *cap) {
    size_t ncap = (*cap + need) * 2;
    char *nb = (char *)realloc(*buf, ncap);
    if (!nb) return;
    *buf = nb;
    *cap = ncap;
  }
  char *d = *buf + *len;
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    unsigned char c = *p;
    if (c == '"' || c == '\\') {
      *d++ = '\\';
      *d++ = (char)c;
    } else if (c == '\n') {
      *d++ = '\\'; *d++ = 'n';
    } else if (c == '\r') {
      *d++ = '\\'; *d++ = 'r';
    } else if (c == '\t') {
      *d++ = '\\'; *d++ = 't';
    } else if (c >= 0x20) {
      *d++ = (char)c;
    }
  }
  *d = 0;
  *len = (size_t)(d - *buf);
}

static void json_append_raw(char **buf, size_t *len, size_t *cap, const char *s) {
  size_t sl = strlen(s);
  if (*len + sl + 16 >= *cap) {
    size_t ncap = (*cap + sl + 64) * 2;
    char *nb = (char *)realloc(*buf, ncap);
    if (!nb) return;
    *buf = nb;
    *cap = ncap;
  }
  memcpy(*buf + *len, s, sl);
  *len += sl;
  (*buf)[*len] = 0;
}

void ps_tell_json(const char *json) {
  if (!json || main_thread_id == 0) return;
  if (tray_hwnd && GetCurrentThreadId() != main_thread_id) {
    char *copy = _strdup(json);
    if (copy && !PostMessageW(tray_hwnd, WM_PS_TELL, 0, (LPARAM)copy)) free(copy);
    return;
  }
  mb_post("ps", json, strlen(json), NULL, 0);
}

static int is_headless(void) {
  const char *e = getenv("PRISMSCALE_HEADLESS");
  return e && e[0] && e[0] != '0';
}

static int is_cloaked_test(void) {
  const char *e = getenv("PRISMSCALE_TEST_CLOAKED");
  return e && e[0] && e[0] != '0';
}

static void apply_test_cloak(HWND h, int wid) {
  if (!is_cloaked_test() || !h) return;
  BOOL b = TRUE;
  DwmSetWindowAttribute(h, DWMWA_CLOAK, &b, sizeof b);
  mb_app_window_keep_cloaked(wid, 1);
}

static void CALLBACK fg_event_proc(
  HWINEVENTHOOK hook, DWORD event, HWND hwnd, LONG idObject, LONG idChild,
  DWORD dwEventThread, DWORD dwmsEventTime
) {
  (void)hook; (void)idObject; (void)idChild; (void)dwEventThread; (void)dwmsEventTime;
  if (event != EVENT_SYSTEM_FOREGROUND || !hwnd || hwnd == last_fg_hwnd || !IsWindow(hwnd)) return;
  last_fg_hwnd = hwnd;
  DWORD pid = 0;
  GetWindowThreadProcessId(hwnd, &pid);
  if (pid == 0 || pid == GetCurrentProcessId()) {
    ps_tell_json("{\"do\":\"fg_changed\",\"self\":true,\"handle\":0,\"exe\":\"\",\"title\":\"\"}");
    return;
  }
  if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return;
  wchar_t cls[64] = {0};
  if (GetClassNameW(hwnd, cls, 63) > 0) {
    if (wcscmp(cls, L"Shell_TrayWnd") == 0 || wcscmp(cls, L"Shell_SecondaryTrayWnd") == 0 ||
        wcscmp(cls, L"Progman") == 0 || wcscmp(cls, L"WorkerW") == 0) {
      ps_tell_json("{\"do\":\"fg_changed\",\"self\":false,\"shell\":true,\"handle\":0,\"exe\":\"\",\"title\":\"\"}");
      return;
    }
  }
  char exe[260] = "";
  HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (proc) {
    wchar_t wpath[MAX_PATH] = {0};
    DWORD plen = MAX_PATH;
    if (QueryFullProcessImageNameW(proc, 0, wpath, &plen)) {
      const wchar_t *base = wcsrchr(wpath, L'\\');
      ps_utf8_buf(base ? base + 1 : wpath, exe, sizeof exe);
    }
    CloseHandle(proc);
  }
  wchar_t wtitle[256] = {0};
  char title[512] = "";
  if (GetWindowTextW(hwnd, wtitle, 255) > 0) ps_utf8_buf(wtitle, title, sizeof title);
  size_t cap = 512, len = 0;
  char *buf = (char *)malloc(cap);
  if (!buf) return;
  buf[0] = 0;
  char head[128];
  snprintf(head, sizeof head, "{\"do\":\"fg_changed\",\"self\":false,\"shell\":false,\"handle\":%lld,\"exe\":\"",
           (long long)(uintptr_t)hwnd);
  json_append_raw(&buf, &len, &cap, head);
  json_append_escaped(&buf, &len, &cap, exe);
  json_append_raw(&buf, &len, &cap, "\",\"title\":\"");
  json_append_escaped(&buf, &len, &cap, title);
  json_append_raw(&buf, &len, &cap, "\"}");
  ps_tell_json(buf);
  free(buf);
}

static LRESULT CALLBACK tray_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_PS_INVAL) {
    HWND wh = (HWND)mb_app_hwnd_of((int)wp);
    if (wh) {
      apply_test_cloak(wh, (int)wp);
      InvalidateRect(wh, NULL, FALSE);
    }
    return 0;
  }
  if (msg == WM_PS_TELL) {
    char *copy = (char *)lp;
    if (copy) {
      mb_post("ps", copy, strlen(copy), NULL, 0);
      free(copy);
    }
    return 0;
  }
  if (msg == WM_HOTKEY) {
    if (wp == PS_HOTKEY_ID) {
      ps_tell_json("{\"do\":\"hotkey\"}");
      return 0;
    }
    if (wp == PS_HOTKEY_SPLIT) {
      ps_engine_hot_action(1);
      return 0;
    }
    if (wp == PS_HOTKEY_HUD) {
      ps_engine_hot_action(2);
      return 0;
    }
    if (wp == PS_HOTKEY_UPSCALE) {
      ps_engine_hot_action(3);
      return 0;
    }
  }
  if (msg == WM_PS_TRAY) {
    UINT ev = LOWORD(lp);
    if (ev == WM_LBUTTONUP) {
      ps_tell_json("{\"do\":\"menu\",\"item\":\"show-main\"}");
      return 0;
    }
    if (ev == WM_RBUTTONUP || ev == WM_CONTEXTMENU) {
      if (tray_menu) {
        POINT p;
        GetCursorPos(&p);
        SetForegroundWindow(h);
        UINT cmd = (UINT)TrackPopupMenu(tray_menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.x, p.y, 0, h, NULL);
        PostMessageW(h, WM_NULL, 0, 0);
        if (cmd >= 100 && (int)(cmd - 100) < menu_item_count) {
          char buf[128];
          snprintf(buf, sizeof buf, "{\"do\":\"menu\",\"item\":\"%s\"}", menu_items[cmd - 100].id);
          ps_tell_json(buf);
        }
      }
      return 0;
    }
  }
  return DefWindowProcW(h, msg, wp, lp);
}

int32_t ps_start(void) {
  SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
  main_thread_id = GetCurrentThreadId();
  if (is_headless()) return 0;

  WNDCLASSW wc;
  memset(&wc, 0, sizeof wc);
  wc.lpfnWndProc = tray_proc;
  wc.hInstance = GetModuleHandleW(NULL);
  wc.lpszClassName = L"PrismScaleTray";
  RegisterClassW(&wc);
  tray_hwnd = CreateWindowExW(0, wc.lpszClassName, L"PrismScale", 0, 0, 0, 0, 0, HWND_MESSAGE, NULL, wc.hInstance, NULL);
  if (!tray_hwnd) return 0;

  if (!is_cloaked_test()) {
    NOTIFYICONDATAW nid;
    memset(&nid, 0, sizeof nid);
    nid.cbSize = sizeof nid;
    nid.hWnd = tray_hwnd;
    nid.uID = 1;
    nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    nid.uCallbackMessage = WM_PS_TRAY;
    ensure_app_icons();
    nid.hIcon = app_icon_small ? app_icon_small : LoadIconW(NULL, MAKEINTRESOURCEW(32512));
    wcsncpy(nid.szTip, L"PrismScale — GPU Scaler", 127);
    if (Shell_NotifyIconW(NIM_ADD, &nid)) {
      nid.uVersion = NOTIFYICON_VERSION_4;
      Shell_NotifyIconW(NIM_SETVERSION, &nid);
      tray_on = 1;
    }
    if (RegisterHotKey(tray_hwnd, PS_HOTKEY_ID, MOD_CONTROL | MOD_ALT, 'S')) {
      hotkey_on = 1;
    } else {
      ps_tell_json("{\"do\":\"engine_notice\",\"level\":\"warn\",\"msg_zh\":\"全局快捷键 Ctrl+Alt+S 注册失败（可能被其他软件占用），仍可通过界面按钮或托盘开启缩放。\",\"msg_en\":\"Global hotkey Ctrl+Alt+S could not be registered (already in use); use the Start button or tray menu.\"}");
    }
    if (RegisterHotKey(tray_hwnd, PS_HOTKEY_SPLIT, MOD_CONTROL | MOD_ALT, 'B')) extra_hotkeys_mask |= 1;
    if (RegisterHotKey(tray_hwnd, PS_HOTKEY_HUD, MOD_CONTROL | MOD_ALT, 'H')) extra_hotkeys_mask |= 2;
    if (RegisterHotKey(tray_hwnd, PS_HOTKEY_UPSCALE, MOD_CONTROL | MOD_ALT, 'U')) extra_hotkeys_mask |= 4;
    fg_hook = SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, NULL, fg_event_proc, 0, 0, WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS);
  }
  HWND main_h = (HWND)mb_app_hwnd_of(0);
  if (main_h) {
    apply_app_icon(main_h);
    apply_test_cloak(main_h, 0);
  }
  return tray_on;
}

void ps_set_tray_active(int32_t active) {
  if (!tray_hwnd || !tray_on) return;
  NOTIFYICONDATAW nid;
  memset(&nid, 0, sizeof nid);
  nid.cbSize = sizeof nid;
  nid.hWnd = tray_hwnd;
  nid.uID = 1;
  nid.uFlags = NIF_TIP;
  wcsncpy(nid.szTip, active ? L"PrismScale — Scaling Active" : L"PrismScale — Idle (0 MB VRAM)", 127);
  Shell_NotifyIconW(NIM_MODIFY, &nid);
}

void ps_set_menu(moonbit_bytes_t spec) {
  if (tray_menu) { DestroyMenu(tray_menu); tray_menu = NULL; }
  menu_item_count = 0;
  tray_menu = CreatePopupMenu();
  int len = Moonbit_array_length(spec);
  if (len <= 0) return;
  char *copy = (char *)malloc((size_t)len + 1);
  if (!copy) return;
  memcpy(copy, spec, (size_t)len);
  copy[len] = 0;
  char *line = copy;
  while (line && *line) {
    char *nl = strchr(line, '\n');
    if (nl) *nl = 0;
    if (strcmp(line, "-") == 0) {
      AppendMenuW(tray_menu, MF_SEPARATOR, 0, NULL);
    } else {
      char *tab = strchr(line, '\t');
      if (tab && menu_item_count < 32) {
        *tab = 0;
        strncpy(menu_items[menu_item_count].id, line, 63);
        menu_items[menu_item_count].id[63] = 0;
        wchar_t *wlabel = ps_wide(tab + 1);
        AppendMenuW(tray_menu, MF_STRING, (UINT_PTR)(100 + menu_item_count), wlabel);
        free(wlabel);
        menu_item_count++;
      }
    }
    line = nl ? nl + 1 : NULL;
  }
  free(copy);
}

void ps_quit(void) {
  ps_engine_stop();
  if (fg_hook) { UnhookWinEvent(fg_hook); fg_hook = NULL; }
  if (tray_hwnd) {
    if (hotkey_on) { UnregisterHotKey(tray_hwnd, PS_HOTKEY_ID); hotkey_on = 0; }
    if (extra_hotkeys_mask & 1) UnregisterHotKey(tray_hwnd, PS_HOTKEY_SPLIT);
    if (extra_hotkeys_mask & 2) UnregisterHotKey(tray_hwnd, PS_HOTKEY_HUD);
    if (extra_hotkeys_mask & 4) UnregisterHotKey(tray_hwnd, PS_HOTKEY_UPSCALE);
    extra_hotkeys_mask = 0;
    if (tray_on) {
      NOTIFYICONDATAW nid;
      memset(&nid, 0, sizeof nid);
      nid.cbSize = sizeof nid;
      nid.hWnd = tray_hwnd;
      nid.uID = 1;
      Shell_NotifyIconW(NIM_DELETE, &nid);
      tray_on = 0;
    }
    DestroyWindow(tray_hwnd);
    tray_hwnd = NULL;
  }
  PostQuitMessage(0);
  if (is_headless() || is_cloaked_test()) ExitProcess(0);
}

void ps_next_win_clear(void) { mb_app_next_clear(); }

static LRESULT CALLBACK hud_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR wid) {
  (void)id;
  switch (msg) {
    case WM_MOUSEACTIVATE:
      if (GetPropW(h, L"PrismScale.NoActivate")) return MA_NOACTIVATE;
      break;
    case WM_CLOSE: {
      char json[64];
      snprintf(json, sizeof json, "{\"do\":\"close\",\"wid\":%d}", (int)wid);
      ps_tell_json(json);
      return 0;
    }
    case WM_PS_MOVE: {
      if (GetKeyState(VK_LBUTTON) >= 0) return 0;
      POINT p;
      GetCursorPos(&p);
      ReleaseCapture();
      SendMessageW(h, WM_NCLBUTTONDOWN, HTCAPTION, MAKELPARAM(p.x, p.y));
      return 0;
    }
  }
  return DefSubclassProc(h, msg, wp, lp);
}

int32_t ps_setup_floating(int32_t wid, int32_t non_activating, int32_t exclude_capture) {
  HWND h = (HWND)mb_app_hwnd_of(wid);
  if (!h) return 0;
  mb_render_set_clear(wid, 1);
  LONG_PTR st = GetWindowLongPtrW(h, GWL_STYLE);
  st = (st & ~(WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU)) | WS_POPUP;
  SetWindowLongPtrW(h, GWL_STYLE, st);
  LONG_PTR ex = GetWindowLongPtrW(h, GWL_EXSTYLE);
  ex = (ex & ~WS_EX_APPWINDOW) | WS_EX_TOOLWINDOW | WS_EX_TOPMOST;
  if (non_activating) {
    ex |= WS_EX_NOACTIVATE;
    SetPropW(h, L"PrismScale.NoActivate", (HANDLE)1);
  }
  SetWindowLongPtrW(h, GWL_EXSTYLE, ex);
  COLORREF no_border = 0xFFFFFFFEu;
  DwmSetWindowAttribute(h, 34, &no_border, sizeof no_border);
  DWORD no_round = 1;
  DwmSetWindowAttribute(h, 33, &no_round, sizeof no_round);
  if (exclude_capture) SetWindowDisplayAffinity(h, WDA_EXCLUDEFROMCAPTURE);
  SetWindowSubclass(h, hud_proc, 1, (DWORD_PTR)wid);
  apply_test_cloak(h, wid);
  SetWindowPos(h, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED);
  return 1;
}

void ps_place_hud(int32_t wid, int32_t corner, int32_t w, int32_t h, int32_t show) {
  HWND hwnd = (HWND)mb_app_hwnd_of(wid);
  if (!hwnd) return;
  apply_test_cloak(hwnd, wid);
  POINT cpt = {0, 0};
  GetCursorPos(&cpt);
  HMONITOR mon = MonitorFromPoint(cpt, MONITOR_DEFAULTTONEAREST);
  MONITORINFO mi;
  mi.cbSize = sizeof mi;
  GetMonitorInfoW(mon, &mi);
  UINT dpi = GetDpiForWindow(hwnd);
  if (dpi < 96) dpi = 96;
  int pw = MulDiv(w, (int)dpi, 96);
  int ph = MulDiv(h, (int)dpi, 96);
  int margin = MulDiv(18, (int)dpi, 96);
  int x = mi.rcWork.left + margin;
  int y = mi.rcWork.top + margin;
  if (corner == 1) x = mi.rcWork.right - pw - margin;
  UINT flags = SWP_NOACTIVATE | (show ? SWP_SHOWWINDOW : SWP_HIDEWINDOW);
  SetWindowPos(hwnd, HWND_TOPMOST, x, y, pw, ph, flags);
}

void ps_hide_window(int32_t wid) {
  HWND h = (HWND)mb_app_hwnd_of(wid);
  if (h) ShowWindow(h, SW_HIDE);
}

void ps_raise_hud(int32_t wid) {
  HWND h = (HWND)mb_app_hwnd_of(wid);
  if (h) {
    SetWindowPos(h, HWND_TOP, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    SetWindowPos(h, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
  }
}

void ps_move_window(int32_t wid) {
  HWND h = (HWND)mb_app_hwnd_of(wid);
  if (h) PostMessageW(h, WM_PS_MOVE, 0, 0);
}

void ps_invalidate(int32_t wid) {
  HWND h = (HWND)mb_app_hwnd_of(wid);
  if (h) apply_test_cloak(h, wid);
  if (tray_hwnd) {
    PostMessageW(tray_hwnd, WM_PS_INVAL, (WPARAM)wid, 0);
  } else if (h) {
    InvalidateRect(h, NULL, FALSE);
  }
}

int32_t ps_snap_window(int32_t wid, moonbit_bytes_t path) {
  int len = Moonbit_array_length(path);
  char *u8 = (char *)malloc((size_t)len + 1);
  if (!u8) return 0;
  memcpy(u8, path, (size_t)len);
  u8[len] = 0;
  wchar_t *wp = ps_wide(u8);
  free(u8);
  int ok = mb_render_snap_win(wid, wp);
  free(wp);
  return ok ? 1 : 0;
}

double ps_now_ms(void) {
  static LARGE_INTEGER freq = {0};
  if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
}

moonbit_bytes_t ps_args(void) {
  int argc = 0;
  LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
  if (!argv || argc <= 1) {
    if (argv) LocalFree(argv);
    return ps_text("");
  }
  size_t cap = 512, len = 0;
  char *buf = (char *)malloc(cap);
  buf[0] = 0;
  for (int i = 1; i < argc; i++) {
    char tmp[1024];
    ps_utf8_buf(argv[i], tmp, sizeof tmp);
    if (i > 1) json_append_raw(&buf, &len, &cap, "\n");
    json_append_raw(&buf, &len, &cap, tmp);
  }
  LocalFree(argv);
  moonbit_bytes_t out = ps_bytes(buf, len);
  free(buf);
  return out;
}

moonbit_bytes_t ps_platform_info(void) {
  return ps_text("{\"os\":\"Windows 11\",\"arch\":\"x64\",\"backend\":\"D3D11 + WGC/DXGI\"}");
}

moonbit_bytes_t ps_data_dir(void) {
  const char *local = getenv("LOCALAPPDATA");
  char path[MAX_PATH];
  snprintf(path, sizeof path, "%s\\PrismScale", local ? local : ".");
  wchar_t *wp = ps_wide(path);
  CreateDirectoryW(wp, NULL);
  free(wp);
  return ps_text(path);
}

int32_t ps_write_file(moonbit_bytes_t path, moonbit_bytes_t data) {
  int pl = Moonbit_array_length(path);
  int dl = Moonbit_array_length(data);
  char *u8 = (char *)malloc((size_t)pl + 1);
  if (!u8) return 0;
  memcpy(u8, path, (size_t)pl);
  u8[pl] = 0;
  wchar_t *wp = ps_wide(u8);
  free(u8);
  FILE *f = _wfopen(wp, L"wb");
  free(wp);
  if (!f) return 0;
  size_t wrote = dl > 0 ? fwrite(data, 1, (size_t)dl, f) : 0;
  fclose(f);
  return wrote == (size_t)dl ? 1 : 0;
}

moonbit_bytes_t ps_read_file(moonbit_bytes_t path) {
  int pl = Moonbit_array_length(path);
  char *u8 = (char *)malloc((size_t)pl + 1);
  if (!u8) return ps_text("");
  memcpy(u8, path, (size_t)pl);
  u8[pl] = 0;
  wchar_t *wp = ps_wide(u8);
  free(u8);
  FILE *f = _wfopen(wp, L"rb");
  free(wp);
  if (!f) return ps_text("");
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz <= 0 || sz > 32 * 1024 * 1024) { fclose(f); return ps_text(""); }
  moonbit_bytes_t b = moonbit_make_bytes((int32_t)sz, 0);
  size_t got = fread(b, 1, (size_t)sz, f);
  fclose(f);
  if ((long)got != sz) { moonbit_decref(b); return ps_text(""); }
  return b;
}

typedef struct {
  char *buf;
  size_t len;
  size_t cap;
  int count;
  DWORD self_pid;
} EnumCtx;

static BOOL CALLBACK enum_win_cb(HWND h, LPARAM lp) {
  EnumCtx *ctx = (EnumCtx *)lp;
  if (ctx->count >= 40) return FALSE;
  if (!IsWindowVisible(h) || IsIconic(h)) return TRUE;
  BOOL cloaked = FALSE;
  DwmGetWindowAttribute(h, DWMWA_CLOAKED, &cloaked, sizeof cloaked);
  if (cloaked) return TRUE;
  DWORD pid = 0;
  GetWindowThreadProcessId(h, &pid);
  if (pid == ctx->self_pid) return TRUE;
  wchar_t wtitle[256];
  int tlen = GetWindowTextW(h, wtitle, 255);
  if (tlen <= 0) return TRUE;
  RECT r;
  if (!GetClientRect(h, &r)) return TRUE;
  int cw = r.right - r.left;
  int ch = r.bottom - r.top;
  if (cw < 160 || ch < 120) return TRUE;

  char title[512];
  ps_utf8_buf(wtitle, title, sizeof title);
  char exe[260] = "app.exe";
  HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (proc) {
    wchar_t wpath[MAX_PATH];
    DWORD plen = MAX_PATH;
    if (QueryFullProcessImageNameW(proc, 0, wpath, &plen)) {
      const wchar_t *base = wcsrchr(wpath, L'\\');
      ps_utf8_buf(base ? base + 1 : wpath, exe, sizeof exe);
    }
    CloseHandle(proc);
  }
  if (_stricmp(exe, "prismscale.exe") == 0) return TRUE;
  UINT dpi = GetDpiForWindow(h);
  if (dpi < 96) dpi = 96;

  if (ctx->count > 0) json_append_raw(&ctx->buf, &ctx->len, &ctx->cap, ",");
  char head[128];
  snprintf(head, sizeof head, "{\"handle\":%lld,\"pid\":%lu,\"w\":%d,\"h\":%d,\"dpi\":%u,\"exe\":\"",
           (long long)(uintptr_t)h, (unsigned long)pid, cw, ch, dpi);
  json_append_raw(&ctx->buf, &ctx->len, &ctx->cap, head);
  json_append_escaped(&ctx->buf, &ctx->len, &ctx->cap, exe);
  json_append_raw(&ctx->buf, &ctx->len, &ctx->cap, "\",\"title\":\"");
  json_append_escaped(&ctx->buf, &ctx->len, &ctx->cap, title);
  json_append_raw(&ctx->buf, &ctx->len, &ctx->cap, "\"}");
  ctx->count++;
  return TRUE;
}

moonbit_bytes_t ps_list_windows(void) {
  DPI_AWARENESS_CONTEXT prev_dpi = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
  EnumCtx ctx;
  ctx.cap = 2048;
  ctx.len = 0;
  ctx.count = 0;
  ctx.self_pid = GetCurrentProcessId();
  ctx.buf = (char *)malloc(ctx.cap);
  ctx.buf[0] = 0;
  json_append_raw(&ctx.buf, &ctx.len, &ctx.cap, "[");
  EnumWindows(enum_win_cb, (LPARAM)&ctx);
  json_append_raw(&ctx.buf, &ctx.len, &ctx.cap, "]");
  if (prev_dpi) SetThreadDpiAwarenessContext(prev_dpi);
  moonbit_bytes_t out = ps_bytes(ctx.buf, ctx.len);
  free(ctx.buf);
  return out;
}

moonbit_bytes_t ps_list_gpus(void) {
  IDXGIFactory6 *fac = NULL;
  if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&fac))) {
    return ps_text("[]");
  }
  size_t cap = 1024, len = 0;
  char *buf = (char *)malloc(cap);
  buf[0] = 0;
  json_append_raw(&buf, &len, &cap, "[");
  int count = 0;
  LUID seen[16];
  int seen_n = 0;
  IDXGIAdapter1 *ad = NULL;
  for (UINT i = 0; fac->lpVtbl->EnumAdapters1(fac, i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
    DXGI_ADAPTER_DESC1 desc;
    ad->lpVtbl->GetDesc1(ad, &desc);
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) {
      ad->lpVtbl->Release(ad);
      continue;
    }
    int dup = 0;
    for (int s = 0; s < seen_n; s++) {
      if (seen[s].LowPart == desc.AdapterLuid.LowPart && seen[s].HighPart == desc.AdapterLuid.HighPart) { dup = 1; break; }
    }
    if (dup) { ad->lpVtbl->Release(ad); continue; }
    if (seen_n < 16) seen[seen_n++] = desc.AdapterLuid;
    char name[256];
    ps_utf8_buf(desc.Description, name, sizeof name);
    const char *vendor = "GPU";
    int nofa = 0;
    if (desc.VendorId == 0x10DE) { vendor = "NVIDIA"; nofa = 1; }
    else if (desc.VendorId == 0x1002) { vendor = "AMD"; }
    else if (desc.VendorId == 0x8086) { vendor = "Intel"; }
    int vram_mb = (int)(desc.DedicatedVideoMemory / (1024ULL * 1024ULL));
    if (count > 0) json_append_raw(&buf, &len, &cap, ",");
    char tmp[160];
    snprintf(tmp, sizeof tmp, "{\"index\":%d,\"vram_mb\":%d,\"vendor\":\"%s\",\"nofa\":%s,\"metalfx\":false,\"name\":\"",
             count, vram_mb, vendor, nofa ? "true" : "false");
    json_append_raw(&buf, &len, &cap, tmp);
    json_append_escaped(&buf, &len, &cap, name);
    json_append_raw(&buf, &len, &cap, "\"}");
    count++;
    ad->lpVtbl->Release(ad);
  }
  fac->lpVtbl->Release(fac);
  json_append_raw(&buf, &len, &cap, "]");
  moonbit_bytes_t out = ps_bytes(buf, len);
  free(buf);
  return out;
}

moonbit_bytes_t ps_list_displays(void) {
  IDXGIFactory6 *fac = NULL;
  if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&fac))) {
    return ps_text("[]");
  }
  size_t cap = 1024, len = 0;
  char *buf = (char *)malloc(cap);
  buf[0] = 0;
  json_append_raw(&buf, &len, &cap, "[");
  int count = 0;
  IDXGIAdapter1 *ad = NULL;
  for (UINT i = 0; fac->lpVtbl->EnumAdapters1(fac, i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
    IDXGIOutput *out = NULL;
    for (UINT j = 0; ad->lpVtbl->EnumOutputs(ad, j, &out) != DXGI_ERROR_NOT_FOUND; j++) {
      DXGI_OUTPUT_DESC desc;
      out->lpVtbl->GetDesc(out, &desc);
      int w = desc.DesktopCoordinates.right - desc.DesktopCoordinates.left;
      int h = desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top;
      int hz = 60;
      DEVMODEW dm;
      memset(&dm, 0, sizeof dm);
      dm.dmSize = sizeof dm;
      if (EnumDisplaySettingsW(desc.DeviceName, ENUM_CURRENT_SETTINGS, &dm)) {
        if (dm.dmPelsWidth > 0 && dm.dmPelsHeight > 0) {
          w = (int)dm.dmPelsWidth;
          h = (int)dm.dmPelsHeight;
        }
        if (dm.dmDisplayFrequency > 0) {
          hz = (int)dm.dmDisplayFrequency;
        }
      }
      int hdr = 0;
      IDXGIOutput6 *out6 = NULL;
      if (SUCCEEDED(out->lpVtbl->QueryInterface(out, &IID_IDXGIOutput6, (void **)&out6))) {
        DXGI_OUTPUT_DESC1 d1;
        if (SUCCEEDED(out6->lpVtbl->GetDesc1(out6, &d1))) {
          hdr = (d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) ? 1 : 0;
        }
        out6->lpVtbl->Release(out6);
      }
      char dname[128];
      ps_utf8_buf(desc.DeviceName, dname, sizeof dname);
      if (count > 0) json_append_raw(&buf, &len, &cap, ",");
      char tmp[160];
      snprintf(tmp, sizeof tmp, "{\"index\":%d,\"w\":%d,\"h\":%d,\"hz\":%d,\"hdr\":%s,\"name\":\"",
               count, w, h, hz, hdr ? "true" : "false");
      json_append_raw(&buf, &len, &cap, tmp);
      json_append_escaped(&buf, &len, &cap, dname);
      json_append_raw(&buf, &len, &cap, "\"}");
      count++;
      out->lpVtbl->Release(out);
    }
    ad->lpVtbl->Release(ad);
  }
  fac->lpVtbl->Release(fac);
  json_append_raw(&buf, &len, &cap, "]");
  moonbit_bytes_t res = ps_bytes(buf, len);
  free(buf);
  return res;
}

void ps_trim_memory(void) {
  SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
}

void ps_set_window_dark(int32_t wid, int32_t dark) {
  HWND h = (HWND)mb_app_hwnd_of(wid);
  if (!h) return;
  apply_app_icon(h);
  BOOL v = dark ? TRUE : FALSE;
  if (FAILED(DwmSetWindowAttribute(h, 20, &v, sizeof v))) {
    DwmSetWindowAttribute(h, 19, &v, sizeof v);
  }
}

void ps_apply_window_icon(int32_t wid) {
  HWND h = (HWND)mb_app_hwnd_of(wid);
  if (h) apply_app_icon(h);
}

moonbit_bytes_t ps_app_logo_png(void) {
  return ps_bytes(ps_logo_png_data, sizeof ps_logo_png_data);
}
