// temperature.m [SECONDS] [ALL]: every 2 s the temperature of the SSD's memory, what the disk reads and writes and how many ms a read takes; with ALL once every sensor the Mac shows.
// clang -O2 -fobjc-arc temperature.m -framework Foundation -framework IOKit -o temperature
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/storage/IOBlockStorageDriver.h>
typedef struct __IOHIDEvent *Event; typedef struct __IOHIDServiceClient *Service; typedef struct __IOHIDEventSystemClient *Client;
Client IOHIDEventSystemClientCreate(CFAllocatorRef); void IOHIDEventSystemClientSetMatching(Client, CFDictionaryRef); CFArrayRef IOHIDEventSystemClientCopyServices(Client);
Event IOHIDServiceClientCopyEvent(Service, int64_t, int32_t, int64_t); CFTypeRef IOHIDServiceClientCopyProperty(Service, CFStringRef); double IOHIDEventGetFloatValue(Event, int32_t);
static double heat(Service s) { Event e = IOHIDServiceClientCopyEvent(s, 15, 0, 0); if (!e) return 0; double v = IOHIDEventGetFloatValue(e, 15 << 16); CFRelease((CFTypeRef)e); return v; }
typedef struct { long long read, wrote, reads, writes, ns; } Disk;
static Disk disk(void) {
  io_iterator_t all; Disk o = {0}; if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOBlockStorageDriver"), &all)) return o;
  for (io_object_t d; (d = IOIteratorNext(all)); IOObjectRelease(d)) { NSDictionary *p = CFBridgingRelease(IORegistryEntryCreateCFProperty(d, CFSTR(kIOBlockStorageDriverStatisticsKey), NULL, 0)); o.read += [p[@kIOBlockStorageDriverStatisticsBytesReadKey] longLongValue]; o.wrote += [p[@kIOBlockStorageDriverStatisticsBytesWrittenKey] longLongValue];
    o.reads += [p[@kIOBlockStorageDriverStatisticsReadsKey] longLongValue]; o.writes += [p[@kIOBlockStorageDriverStatisticsWritesKey] longLongValue]; o.ns += [p[@kIOBlockStorageDriverStatisticsTotalReadTimeKey] longLongValue]; }
  IOObjectRelease(all); return o; }
int main(int n, char **a) { @autoreleasepool {
  Client c = IOHIDEventSystemClientCreate(NULL); IOHIDEventSystemClientSetMatching(c, (__bridge CFDictionaryRef)@{@"PrimaryUsagePage": @0xff00, @"PrimaryUsage": @5}); NSArray *l = CFBridgingRelease(IOHIDEventSystemClientCopyServices(c));
  NSMutableArray *ssd = [NSMutableArray array];
  for (id s in l) { NSString *name = CFBridgingRelease(IOHIDServiceClientCopyProperty((__bridge Service)s, CFSTR("Product"))); if (n > 2) printf("%-28s %.1f\n", name.UTF8String, heat((__bridge Service)s)); if ([name containsString:@"NAND"]) [ssd addObject:s]; }
  if (!ssd.count) { printf("no sensor of the SSD\n"); return 1; }
  Disk b = disk(); double end = n > 1 ? atof(a[1]) : 10; NSDateFormatter *f = [NSDateFormatter new]; f.dateFormat = @"HH:mm:ss";
  for (double t = 0; t < end; t += 2) { usleep(2000000); @autoreleasepool { Disk d = disk(); printf("%s %.0f C read %.0f MB/s, a read %.1f ms, write %.1f MB/s in %lld\n", [f stringFromDate:[NSDate date]].UTF8String, heat((__bridge Service)ssd[0]), (d.read - b.read) / 2e6, (d.ns - b.ns) / 1e6 / MAX(1, d.reads - b.reads), (d.wrote - b.wrote) / 2e6, d.writes - b.writes); fflush(stdout); b = d; } }
} }
