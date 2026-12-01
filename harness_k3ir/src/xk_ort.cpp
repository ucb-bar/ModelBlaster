// xk_ort.cpp -- vendor ONNX Runtime sessions (SpaceMIT EP 2.0.7) as a unit kind of the k3ir mm walker
// (PREDECLARE A30, K3: "XPU-RT over vendor EP"; see xk_ort.h).
//
// One ORT model = one network job = one unit (U_ORT in k3mm.c). Sessions are created at load, one per width
// w in {1, 2, 4, 8} (SPACEMIT_EP_INTRA_THREAD_NUM = w, INTER_THREAD_NUM = 1; ORT intra_op_num_threads = 1, so ORT
// itself creates no pool threads), each warmed with 2 Runs (the first Run pays one-time setup; ORT plans its memory
// pattern from the first Run). On the K3 the EP keeps ONE process-wide pool of 8 workers pinned to A100 harts 8-15
// whatever affinity is requested (A30 probe 466f17); width w uses workers 8..8+w-1, and a Run's caller is moved off
// the A100 by the EP. So every Run is issued by one proxy thread pinned to the reserved X100 caller hart (the table
// never uses it): the walker master posts the job and futex-waits, freeing its own hart for the EP workers.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <climits>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include "onnxruntime_cxx_api.h"
#include "spacemit_ort_env_c_api.h"
#include "xk_ort.h"

namespace {
const int WIDTHS[4] = {1, 2, 4, 8};
struct Sess {   // inputs: every graph input, packed in graph order in the input file (fp32), as A7's harnesses
  std::unique_ptr<Ort::Session> s; std::vector<std::string> ins; std::vector<const char *> inp;
  std::vector<std::vector<int64_t>> shps; std::vector<size_t> iszs; size_t isz = 0;
  std::vector<std::string> on; std::vector<const char *> onp; size_t osz = 0;
};
Ort::Env *g_env;
long fx(std::atomic<uint32_t> *w, int op, uint32_t v) { return syscall(SYS_futex, (uint32_t *)w, op, v, nullptr, nullptr, 0); }
}  // namespace

struct xk_ort_model {
  char name[64];
  Sess sess[4];
  std::vector<float> in, out;
  std::atomic<long> runs{0};
};

// ---- proxy: the one thread that issues every Run --------------------------------------------------------------
static struct {
  std::atomic<uint32_t> seq{0}, done{0};
  xk_ort_model *m = nullptr;
  int wi = 0;
  int hart = 7;
  long spin_ns = 20000;
  std::atomic<long> moved{0};
  pthread_t th;
  bool started = false;
} P;

static inline long now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }

static void run_session(xk_ort_model *m, int wi) {
  Sess &S = m->sess[wi];
  Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<Ort::Value> xs; size_t off0 = 0;
  for (size_t i = 0; i < S.ins.size(); i++) {
    xs.push_back(Ort::Value::CreateTensor<float>(mi, m->in.data() + off0, S.iszs[i], S.shps[i].data(), S.shps[i].size()));
    off0 += S.iszs[i]; }
  auto o = S.s->Run(Ort::RunOptions{nullptr}, S.inp.data(), xs.data(), xs.size(), S.onp.data(), S.onp.size());
  size_t off = 0;
  for (auto &v : o) { size_t c = v.GetTensorTypeAndShapeInfo().GetElementCount(); memcpy(m->out.data() + off, v.GetTensorData<float>(), 4 * c); off += c; }
  m->runs++;
}

static void *proxy_main(void *) {
  cpu_set_t c; CPU_ZERO(&c); CPU_SET(P.hart, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c);
  uint32_t seen = 0;
  for (;;) {
    uint32_t s;
    const long t0 = now_ns();
    while ((s = P.seq.load(std::memory_order_acquire)) == seen) {
      if (now_ns() - t0 < P.spin_ns) continue;
      fx(&P.seq, FUTEX_WAIT_PRIVATE, seen);
    }
    seen = s;
    try { run_session(P.m, P.wi); }
    catch (const std::exception &e) { fprintf(stderr, "xk_ort FATAL run %s: %s\n", P.m->name, e.what()); _exit(7); }
    cpu_set_t a; CPU_ZERO(&a); sched_getaffinity(0, sizeof a, &a);
    if (CPU_COUNT(&a) != 1 || !CPU_ISSET(P.hart, &a)) { pthread_setaffinity_np(pthread_self(), sizeof c, &c); P.moved++; }
    P.done.store(s, std::memory_order_release);
    fx(&P.done, FUTEX_WAKE_PRIVATE, INT_MAX);
  }
  return nullptr;
}

extern "C" void xk_ort_init(int caller_hart, long spin_ns) {
  if (P.started) return;
  P.hart = caller_hart; P.spin_ns = spin_ns;
  g_env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "xk_ort");
  pthread_create(&P.th, nullptr, proxy_main, nullptr);
  P.started = true;
}

static std::vector<float> readf(const char *p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate); std::vector<float> v; if (!f) return v;
  size_t n = (size_t)f.tellg(); f.seekg(0); v.resize(n / 4); f.read((char *)v.data(), n); return v;
}

extern "C" xk_ort_model *xk_ort_load(const char *name, const char *onnx, const char *inbin) {
  if (!g_env) { fprintf(stderr, "xk_ort: xk_ort_init first\n"); exit(2); }
  auto *m = new xk_ort_model;
  snprintf(m->name, sizeof m->name, "%s", name);
  m->in = readf(inbin);
  try {
    for (int k = 0; k < 4; k++) {
      Ort::SessionOptions so;
      std::string n = std::to_string(WIDTHS[k]);
      const char *ks[] = {"SPACEMIT_EP_INTRA_THREAD_NUM", "SPACEMIT_EP_INTER_THREAD_NUM"};
      const char *vs[] = {n.c_str(), "1"};
      OrtStatus *st = OrtSessionOptionsSpaceMITEnvInit(so, ks, vs, 2);
      if (st) { fprintf(stderr, "xk_ort FATAL ep_init %s: %s\n", name, Ort::GetApi().GetErrorMessage(st)); exit(5); }
      so.SetIntraOpNumThreads(1);
      Sess &S = m->sess[k];
      S.s.reset(new Ort::Session(*g_env, onnx, so));        // one at a time (concurrent construction crashed, A7)
      Ort::AllocatorWithDefaultOptions al;
      for (size_t i = 0; i < S.s->GetInputCount(); i++) {
        S.ins.push_back(S.s->GetInputNameAllocated(i, al).get());
        S.shps.push_back(S.s->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
        size_t c = 1; for (auto d : S.shps.back()) c *= d; S.iszs.push_back(c); S.isz += c; }
      for (auto &x : S.ins) S.inp.push_back(x.c_str());
      S.osz = 0;
      for (size_t i = 0; i < S.s->GetOutputCount(); i++) {
        S.on.push_back(S.s->GetOutputNameAllocated(i, al).get());
        auto sh = S.s->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape(); size_t c = 1; for (auto d : sh) c *= d; S.osz += c; }
      for (auto &x : S.on) S.onp.push_back(x.c_str());
      if (m->in.size() < S.isz) { fprintf(stderr, "xk_ort FATAL %s: input %zu < %zu\n", name, m->in.size(), S.isz); exit(5); }
      m->out.assign(S.osz, 0.f);
      for (int r = 0; r < 2; r++) run_session(m, k);          // warm-up on the loading thread (before t0)
    }
  } catch (const std::exception &e) { fprintf(stderr, "xk_ort FATAL session %s: %s\n", name, e.what()); exit(5); }
  m->runs = 0;
  printf("XKORT %s onnx=%s in=%zu out=%zu sessions=1,2,4,8 caller_hart=%d\n", name, onnx, m->sess[0].isz, m->sess[0].osz, P.hart);
  return m;
}

extern "C" void xk_ort_run(xk_ort_model *m, int width) {
  int wi = width >= 8 ? 3 : width >= 4 ? 2 : width >= 2 ? 1 : 0;
  if (WIDTHS[wi] != width) { fprintf(stderr, "xk_ort FATAL %s: width %d has no session\n", m->name, width); _exit(6); }
  P.m = m; P.wi = wi;
  const uint32_t s = P.seq.load(std::memory_order_relaxed) + 1;
  P.seq.store(s, std::memory_order_release);
  fx(&P.seq, FUTEX_WAKE_PRIVATE, INT_MAX);
  const long t0 = now_ns();
  uint32_t d;
  while ((d = P.done.load(std::memory_order_acquire)) != s) {
    if (now_ns() - t0 < P.spin_ns) continue;
    fx(&P.done, FUTEX_WAIT_PRIVATE, d);
  }
}

extern "C" const float *xk_ort_out(const xk_ort_model *m, size_t *n) { *n = m->out.size(); return m->out.data(); }
extern "C" long xk_ort_runs(const xk_ort_model *m) { return m->runs.load(); }
extern "C" long xk_ort_moved(void) { return P.moved.load(); }
