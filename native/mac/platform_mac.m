#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#include <malloc/malloc.h>
#include "../moonbit.h"
#include "../logo_asset.h"

extern void mb_post(const char *channel, const char *json, size_t len, const uint8_t *bytes, size_t blen);
extern NSWindow *mb_app_window_of(int wid);
extern void mb_app_manage_window(int wid);
extern void mb_app_window_clear(int wid);
extern void mb_host_window_drag(void);
extern void mb_app_set_reopen(void (*fn)(void));
extern int mb_render_snapshot(const char *path);
extern void ps_engine_stop(void);

static NSStatusItem *statusItem;

static moonbit_bytes_t ps_data(NSData *data) {
  moonbit_bytes_t bytes = moonbit_make_bytes((int)data.length, 0);
  if (data.length) memcpy(bytes, data.bytes, data.length);
  return bytes;
}

static moonbit_bytes_t ps_string(NSString *s) {
  return ps_data([s dataUsingEncoding:NSUTF8StringEncoding]);
}

static NSString *ps_str_from_mb(moonbit_bytes_t s) {
  int len = Moonbit_array_length(s);
  if (len <= 0) return @"";
  return [[NSString alloc] initWithBytes:s length:(NSUInteger)len encoding:NSUTF8StringEncoding] ?: @"";
}

void ps_post_json(NSDictionary *event) {
  NSData *data = [NSJSONSerialization dataWithJSONObject:event options:0 error:nil];
  if (data) mb_post("ps", (const char *)data.bytes, data.length, NULL, 0);
}

@interface PSMenuActions : NSObject
@end

@implementation PSMenuActions
- (void)trayItem:(NSMenuItem *)sender {
  if ([sender.representedObject isKindOfClass:[NSString class]]) {
    ps_post_json(@{@"do": @"menu", @"item": sender.representedObject});
  }
}

- (void)trayClick:(id)sender {
  NSEvent *ev = NSApp.currentEvent;
  if (ev.type == NSEventTypeRightMouseUp || (ev.modifierFlags & NSEventModifierFlagControl)) {
    NSMenu *menu = [sender menu];
    if (menu) [menu popUpMenuPositioningItem:nil atLocation:NSMakePoint(0, 0) inView:sender];
  } else {
    ps_post_json(@{@"do": @"menu", @"item": @"show-main"});
  }
}
@end

static PSMenuActions *menuActions;

static void ps_reopen(void) {
  ps_post_json(@{@"do": @"menu", @"item": @"show-main"});
}

static BOOL is_headless(void) {
  const char *e = getenv("PRISMSCALE_HEADLESS");
  return e && e[0] && e[0] != '0';
}

int32_t ps_start(void) {
  mb_app_set_reopen(ps_reopen);
  [NSApplication sharedApplication];
  menuActions = [PSMenuActions new];
  if (is_headless()) return 0;

  statusItem = [NSStatusBar.systemStatusBar statusItemWithLength:NSSquareStatusItemLength];
  NSImage *icon = [NSImage imageWithSystemSymbolName:@"sparkles.tv" accessibilityDescription:@"PrismScale"];
  if (!icon) icon = [NSImage imageWithSystemSymbolName:@"display" accessibilityDescription:@"PrismScale"];
  icon.template = YES;
  statusItem.button.image = icon;
  statusItem.button.toolTip = @"PrismScale — GPU Scaler";
  statusItem.button.target = menuActions;
  statusItem.button.action = @selector(trayClick:);
  [statusItem.button sendActionOn:NSEventMaskLeftMouseUp | NSEventMaskRightMouseUp];
  return statusItem != nil ? 1 : 0;
}

void ps_set_tray_active(int32_t active) {
  dispatch_async(dispatch_get_main_queue(), ^{
    if (!statusItem) return;
    statusItem.button.contentTintColor = active
      ? [NSColor colorWithSRGBRed:0.204 green:0.827 blue:0.600 alpha:1.0]
      : nil;
  });
}

void ps_set_menu(moonbit_bytes_t spec) {
  NSString *text = ps_str_from_mb(spec);
  dispatch_async(dispatch_get_main_queue(), ^{
    if (!statusItem) return;
    NSMenu *menu = [NSMenu new];
    menu.autoenablesItems = NO;
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
      if (line.length == 0) continue;
      if ([line isEqualToString:@"-"]) {
        [menu addItem:NSMenuItem.separatorItem];
        continue;
      }
      NSArray<NSString *> *parts = [line componentsSeparatedByString:@"\t"];
      if (parts.count < 2) continue;
      NSMenuItem *item = [menu addItemWithTitle:parts[1] action:@selector(trayItem:) keyEquivalent:@""];
      item.target = menuActions;
      item.representedObject = parts[0];
    }
    statusItem.button.menu = menu;
  });
}

void ps_quit(void) {
  ps_engine_stop();
  if (statusItem) {
    [NSStatusBar.systemStatusBar removeStatusItem:statusItem];
    statusItem = nil;
  }
  [NSApp terminate:nil];
}

void ps_next_win_clear(void) {}

int32_t ps_setup_floating(int32_t wid, int32_t non_activating, int32_t exclude_capture) {
  (void)non_activating;
  NSWindow *w = mb_app_window_of(wid);
  if (!w) return 0;
  mb_app_manage_window(wid);
  mb_app_window_clear(wid);
  w.styleMask = NSWindowStyleMaskBorderless;
  w.opaque = NO;
  w.backgroundColor = NSColor.clearColor;
  w.hasShadow = NO;
  w.level = NSFloatingWindowLevel;
  w.hidesOnDeactivate = NO;
  w.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary;
  w.sharingType = exclude_capture ? NSWindowSharingNone : NSWindowSharingReadOnly;
  return 1;
}

void ps_place_hud(int32_t wid, int32_t corner, int32_t w, int32_t h, int32_t show) {
  NSWindow *win = mb_app_window_of(wid);
  if (!win) return;
  NSScreen *s = NSScreen.mainScreen ?: NSScreen.screens.firstObject;
  NSRect vf = s ? s.visibleFrame : NSMakeRect(0, 0, 1440, 900);
  CGFloat x = (corner == 1) ? (NSMaxX(vf) - w - 18.0) : (NSMinX(vf) + 18.0);
  CGFloat y = NSMaxY(vf) - h - 18.0;
  [win setFrame:NSMakeRect(floor(x), floor(y), w, h) display:YES];
  if (show) [win orderFrontRegardless];
}

void ps_hide_window(int32_t wid) {
  NSWindow *win = mb_app_window_of(wid);
  if (win) [win orderOut:nil];
}

void ps_move_window(int32_t wid) {
  (void)wid;
  mb_host_window_drag();
}

void ps_invalidate(int32_t wid) {
  NSWindow *win = mb_app_window_of(wid);
  if (win) {
    dispatch_async(dispatch_get_main_queue(), ^{
      [win.contentView setNeedsDisplay:YES];
    });
  }
}

int32_t ps_snap_window(int32_t wid, moonbit_bytes_t path) {
  NSString *outPath = ps_str_from_mb(path);
  if (wid == 0) return mb_render_snapshot(outPath.UTF8String) ? 1 : 0;
  NSWindow *win = mb_app_window_of(wid);
  if (!win || !win.contentView) return 0;
  NSView *v = win.contentView;
  NSBitmapImageRep *rep = [v bitmapImageRepForCachingDisplayInRect:v.bounds];
  if (!rep) return 0;
  [v cacheDisplayInRect:v.bounds toBitmapImageRep:rep];
  NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
  return (png && [png writeToFile:outPath atomically:YES]) ? 1 : 0;
}

double ps_now_ms(void) {
  return (double)CACurrentMediaTime() * 1000.0;
}

moonbit_bytes_t ps_args(void) {
  NSArray<NSString *> *args = NSProcessInfo.processInfo.arguments;
  if (args.count <= 1) return ps_string(@"");
  NSArray<NSString *> *tail = [args subarrayWithRange:NSMakeRange(1, args.count - 1)];
  return ps_string([tail componentsJoinedByString:@"\n"]);
}

moonbit_bytes_t ps_platform_info(void) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSString *gname = dev ? dev.name : @"Metal GPU";
  BOOL mfx = dev ? [MTLFXSpatialScalerDescriptor supportsDevice:dev] : NO;
  NSDictionary *info = @{
    @"os": @"macOS",
    @"arch": @"arm64",
    @"backend": mfx ? [NSString stringWithFormat:@"Metal + MetalFX (%@)", gname] : [NSString stringWithFormat:@"Metal (%@)", gname],
  };
  NSData *d = [NSJSONSerialization dataWithJSONObject:info options:0 error:nil];
  return d ? ps_data(d) : ps_string(@"{}");
}

moonbit_bytes_t ps_data_dir(void) {
  NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES);
  NSString *base = dirs.firstObject ?: NSTemporaryDirectory();
  NSString *p = [base stringByAppendingPathComponent:@"PrismScale"];
  [NSFileManager.defaultManager createDirectoryAtPath:p withIntermediateDirectories:YES attributes:nil error:nil];
  return ps_string(p);
}

int32_t ps_write_file(moonbit_bytes_t path, moonbit_bytes_t data) {
  NSString *outPath = ps_str_from_mb(path);
  NSString *dir = outPath.stringByDeletingLastPathComponent;
  if (dir.length > 0) {
    [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
  }
  NSData *bytes = [NSData dataWithBytes:data length:(NSUInteger)Moonbit_array_length(data)];
  return [bytes writeToFile:outPath atomically:YES] ? 1 : 0;
}

moonbit_bytes_t ps_read_file(moonbit_bytes_t path) {
  NSString *p = ps_str_from_mb(path);
  NSData *d = [NSData dataWithContentsOfFile:p];
  return d ? ps_data(d) : ps_string(@"");
}

moonbit_bytes_t ps_list_windows(void) {
  CFArrayRef list = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID);
  NSMutableArray *arr = [NSMutableArray array];
  pid_t selfPid = getpid();
  if (list) {
    NSArray *wins = (__bridge_transfer NSArray *)list;
    for (NSDictionary *w in wins) {
      if (arr.count >= 40) break;
      int layer = [w[(id)kCGWindowLayer] intValue];
      if (layer != 0) continue;
      int pid = [w[(id)kCGWindowOwnerPID] intValue];
      if (pid == selfPid) continue;
      NSDictionary *bounds = w[(id)kCGWindowBounds];
      int bw = [bounds[@"Width"] intValue];
      int bh = [bounds[@"Height"] intValue];
      if (bw < 160 || bh < 120) continue;
      NSString *owner = w[(id)kCGWindowOwnerName] ?: @"App";
      NSString *title = w[(id)kCGWindowName] ?: owner;
      if (title.length == 0) title = owner;
      long long wid = [w[(id)kCGWindowNumber] longLongValue];
      [arr addObject:@{
        @"handle": @(wid),
        @"pid": @(pid),
        @"title": title,
        @"exe": owner,
        @"w": @(bw),
        @"h": @(bh),
        @"dpi": @(144),
      }];
    }
  }
  NSData *d = [NSJSONSerialization dataWithJSONObject:arr options:0 error:nil];
  return d ? ps_data(d) : ps_string(@"[]");
}

moonbit_bytes_t ps_list_gpus(void) {
  NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
  NSMutableArray *arr = [NSMutableArray array];
  NSUInteger idx = 0;
  for (id<MTLDevice> dev in devs) {
    BOOL mfx = [MTLFXSpatialScalerDescriptor supportsDevice:dev];
    uint64_t memMB = dev.recommendedMaxWorkingSetSize / (1024ULL * 1024ULL);
    [arr addObject:@{
      @"index": @(idx++),
      @"name": dev.name ?: @"Apple GPU",
      @"vram_mb": @(memMB),
      @"vendor": @"Apple",
      @"nofa": @NO,
      @"metalfx": @(mfx),
    }];
  }
  NSData *d = [NSJSONSerialization dataWithJSONObject:arr options:0 error:nil];
  return d ? ps_data(d) : ps_string(@"[]");
}

moonbit_bytes_t ps_list_displays(void) {
  NSMutableArray *arr = [NSMutableArray array];
  NSUInteger idx = 0;
  for (NSScreen *s in NSScreen.screens) {
    NSRect f = s.frame;
    CGFloat scale = s.backingScaleFactor;
    int hz = (int)s.maximumFramesPerSecond;
    if (hz <= 0) hz = 60;
    BOOL hdr = s.maximumPotentialExtendedDynamicRangeColorComponentValue > 1.05;
    [arr addObject:@{
      @"index": @(idx++),
      @"name": s.localizedName ?: @"Display",
      @"w": @((int)(f.size.width * scale)),
      @"h": @((int)(f.size.height * scale)),
      @"hz": @(hz),
      @"hdr": @(hdr),
    }];
  }
  NSData *d = [NSJSONSerialization dataWithJSONObject:arr options:0 error:nil];
  return d ? ps_data(d) : ps_string(@"[]");
}

void ps_trim_memory(void) {
  malloc_zone_pressure_relief(NULL, 0);
}

void ps_set_window_dark(int32_t wid, int32_t dark) {
  (void)wid;
  (void)dark;
}

void ps_apply_window_icon(int32_t wid) {
  (void)wid;
}

void ps_raise_hud(int32_t wid) {
  (void)wid;
}

moonbit_bytes_t ps_app_logo_png(void) {
  moonbit_bytes_t b = moonbit_make_bytes((int32_t)(sizeof ps_logo_png_data), 0);
  memcpy(b, ps_logo_png_data, sizeof ps_logo_png_data);
  return b;
}
