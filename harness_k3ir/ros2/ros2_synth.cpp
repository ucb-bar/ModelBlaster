// vsros_sweep K3 synthetic families (legged_nav / legged_vla): ROS 2 arm, one process per node.
//
// What a practitioner deploys: one rclcpp Node + SingleThreadedExecutor per network process, pinned to its core
// block, releases from an rclcpp wall timer at the declared rate, SCHED_OTHER. The network runs with the same
// k3ir kernels as the XPU-RT walker arm, linked as a library (libk3ir.a: the vsros-synth k3ir.c / kern_*.c objects,
// main renamed k3ir_main). The k3ir driver's own path loads, places and prepares the model (run / ddpm / chunk:
// the model glue of the k3ir driver, DDPM row hoist included) and hands its job function to this process through
// k3x_periodic_hook; the hook runs on the driver's thread, which is the k3ir pool's worker 0 on the block's first
// CPU (A100 blocks: registered through /proc/set_ai_thread by mb_place_current_thread), so the executor spins on
// that thread and every job runs on the block.
//
// Releases (the K1 v2 harness semantics, RoSE k1_hetero_v2/ros2/mk_harness_v2.py): all processes share one origin
// T0 (CLOCK_MONOTONIC ns, --t0-ns, the launcher's value). At T0 the wall timer is created (first firing T0 + P, so
// release k is T0 + k P), instance 0 runs inline, then the executor spins; each timer callback runs the next
// undelivered instance until all N are delivered (rcl skips missed periods; nothing is dropped, a late instance runs
// at a later firing). The aperiodic network (--period-ms 0) runs once from T0, without a timer.
//
// usage: ros2_synth --node NAME --period-ms P --n-inst N --deadline-ms D --t0-ns T0 --trace FILE [--mw-cpus 0-7]
// (no --mw-cpus and no k3ir --cpus: the A5 default ROS 2 arm, no affinity, k3ir default one unplaced worker;
//  OBSERVED lines read the thread count and Cpus_allowed_list of every thread back from /proc)
//                   -- <k3ir args: run|ddpm|chunk ... --cpus C --backend B ... --period-ms X [--out DUMP]>
// Trace: node,inst,release_ns,start_ns,end_ns (CLOCK_MONOTONIC).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <errno.h>
#include <sched.h>
#include <dirent.h>
#include <map>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include "rclcpp/rclcpp.hpp"

extern "C" {
int k3ir_main(int argc, char **argv);
extern int (*k3x_periodic_hook)(void (*fn)(void *), void *ctx, const char *name);
}

static inline int64_t mono_ns() {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static std::vector<int> parse_cpus(const std::string &s) {
  std::vector<int> v; size_t i = 0;
  while (i < s.size()) {
    char *e; long lo = strtol(s.c_str() + i, &e, 10), hi = lo; i = e - s.c_str();
    if (i < s.size() && s[i] == '-') { hi = strtol(s.c_str() + i + 1, &e, 10); i = e - s.c_str(); }
    for (long c = lo; c <= hi; c++) v.push_back((int)c);
    if (i < s.size() && s[i] == ',') i++;
  }
  return v;
}

static std::string proc_field(const std::string &path, const char *key) {
  FILE *f = fopen(path.c_str(), "r"); char line[512]; std::string v = "?";
  if (!f) return v;
  size_t kl = strlen(key);
  while (fgets(line, sizeof line, f)) if (!strncmp(line, key, kl)) { v = line + kl; while (!v.empty() && (v.back() == '\n' || v.back() == ' ' || v.back() == '\t')) v.pop_back();
    size_t i = v.find_first_not_of(" \t"); v = i == std::string::npos ? "" : v.substr(i); break; }
  fclose(f); return v;
}
static std::string g_obs_pre, g_obs_post;
static std::string observe() {   // executor thread's allowed CPUs + every thread of the process (count, allowed CPUs)
  const long tid = (long)syscall(SYS_gettid);
  std::string r = "threads=" + proc_field("/proc/self/status", "Threads:") + " exec_tid=" + std::to_string(tid) +
                  " exec_cpus_allowed=" + proc_field("/proc/self/task/" + std::to_string(tid) + "/status", "Cpus_allowed_list:") +
                  " proc_cpus_allowed=" + proc_field("/proc/self/status", "Cpus_allowed_list:") + " task_masks=";
  DIR *d = opendir("/proc/self/task"); std::map<std::string, int> m;
  if (d) { struct dirent *e; while ((e = readdir(d))) { if (e->d_name[0] == '.') continue;
      m[proc_field(std::string("/proc/self/task/") + e->d_name + "/status", "Cpus_allowed_list:")]++; } closedir(d); }
  for (auto &kv : m) r += kv.first + "x" + std::to_string(kv.second) + ";";
  return r;
}
static std::string g_name, g_trace;
static double g_P = 0, g_D = 0;
static int g_N = 1;
static int64_t g_T0 = 0;
static std::shared_ptr<rclcpp::Node> g_node;
static std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> g_exec;
static std::vector<int64_t> g_rel, g_st, g_en;
static std::vector<int> g_cpu;
static int64_t g_ready_slack = 0;

static int hook(void (*fn)(void *), void *ctx, const char *) {
  g_rel.assign(g_N, 0); g_st.assign(g_N, 0); g_en.assign(g_N, 0); g_cpu.assign(g_N, -1);
  g_obs_pre = observe();
  g_ready_slack = g_T0 - mono_ns();
  if (g_ready_slack > 0) {
    struct timespec ts = {(time_t)(g_T0 / 1000000000LL), (long)(g_T0 % 1000000000LL)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
  }
  const int64_t P = (int64_t)(g_P * 1e6);
  auto run = [&](int k) {
    g_rel[k] = g_T0 + (int64_t)k * P;
    g_st[k] = mono_ns(); g_cpu[k] = sched_getcpu();
    fn(ctx);
    g_en[k] = mono_ns();
  };
  if (g_P <= 0) { run(0); g_obs_post = observe(); return 0; }
  std::atomic<int> next{1};
  rclcpp::TimerBase::SharedPtr timer;
  timer = g_node->create_wall_timer(std::chrono::nanoseconds(P), [&]() {
    int k = next.load();
    if (k >= g_N) { timer->cancel(); g_exec->cancel(); return; }
    run(k);
    next.store(k + 1);
    if (k + 1 >= g_N) { timer->cancel(); g_exec->cancel(); }
  });
  run(0);
  if (g_N > 1) g_exec->spin();
  g_obs_post = observe();
  return 0;
}

int main(int argc, char **argv) {
  std::string mw;   // empty (default): no affinity set by the process (A5 default ROS 2)
  int k3a = -1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
    if (a == "--") { k3a = i + 1; break; }
    else if (a == "--node") g_name = nx(); else if (a == "--period-ms") g_P = atof(nx().c_str());
    else if (a == "--n-inst") g_N = atoi(nx().c_str()); else if (a == "--deadline-ms") g_D = atof(nx().c_str());
    else if (a == "--t0-ns") g_T0 = strtoll(nx().c_str(), nullptr, 10); else if (a == "--trace") g_trace = nx();
    else if (a == "--mw-cpus") mw = nx();
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  if (k3a < 0 || g_name.empty() || !g_T0 || g_N < 1) { fprintf(stderr, "usage: see source\n"); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  // middleware threads (created by rclcpp below) inherit this thread's affinity; SCHED_OTHER throughout
  if (!mw.empty()) { cpu_set_t cs; CPU_ZERO(&cs); for (int c : parse_cpus(mw)) CPU_SET(c, &cs); sched_setaffinity(0, sizeof cs, &cs); }
  int rargc = 1; char *rargv[] = {argv[0], nullptr};
  rclcpp::init(rargc, rargv);
  rclcpp::NodeOptions opts; opts.start_parameter_services(false); opts.start_parameter_event_publisher(false);
  opts.enable_rosout(false);
  g_node = std::make_shared<rclcpp::Node>(g_name, opts);
  g_exec = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  g_exec->add_node(g_node);
  k3x_periodic_hook = hook;
  std::vector<char *> kv; static char k3name[] = "k3ir"; kv.push_back(k3name);
  for (int i = k3a; i < argc; i++) kv.push_back(argv[i]);
  kv.push_back(nullptr);
  const int rc = k3ir_main((int)kv.size() - 1, kv.data());
  int miss = 0, ran = 0;
  for (int k = 0; k < (int)g_en.size(); k++) if (g_en[k]) { ran++; if (g_P > 0 && g_en[k] - g_rel[k] > (int64_t)(g_D * 1e6)) miss++; }
  printf("RESULT ros2 node=%s rc=%d n_inst=%d ran=%d misses=%d ready_slack_ms=%.1f rmw=%s\n", g_name.c_str(), rc, g_N, ran,
         miss, g_ready_slack / 1e6, getenv("RMW_IMPLEMENTATION") ? getenv("RMW_IMPLEMENTATION") : "(default)");
  printf("OBSERVED node=%s at_ready: %s\n", g_name.c_str(), g_obs_pre.c_str());
  printf("OBSERVED node=%s at_end: %s\n", g_name.c_str(), g_obs_post.c_str());
  if (!g_trace.empty()) {
    FILE *f = fopen(g_trace.c_str(), "w");
    if (f) {
      fprintf(f, "node,inst,release_ns,start_ns,end_ns,cpu\n");
      for (int k = 0; k < (int)g_en.size(); k++)
        fprintf(f, "%s,%d,%lld,%lld,%lld,%d\n", g_name.c_str(), k, (long long)g_rel[k], (long long)g_st[k],
                (long long)g_en[k], g_cpu[k]);
      fclose(f);
    }
  }
  fflush(stdout); fflush(stderr);
  _exit(rc ? rc : (ran == g_N ? 0 : 3));   // no middleware teardown (as k3_ros2: a teardown crash must not lose the run)
}
