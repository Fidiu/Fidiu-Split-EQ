// Standalone check of Source/DSP/NodeSpectral.h (no JUCE): delay alignment, resonance cut per stream, Mid / Side, sidechain.
#include "DSP/NodeSpectral.h"
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace fidiu;
static int fails = 0;
static void check(bool ok, const char* what, double v) { std::printf("%s %-58s %.3f\n", ok ? "ok  " : "FAIL", what, v); if (!ok) ++fails; }
static double goertzelDb(const std::vector<double>& x, size_t a, size_t b, double f, double sr) {
    double re = 0, im = 0; for (size_t i = a; i < b; ++i) { const double ph = 6.283185307179586 * f * (double) i / sr; const double win = 0.5 - 0.5 * std::cos(6.283185307179586 * (double) (i - a) / (double) (b - a)); re += x[i] * win * std::cos(ph); im += x[i] * win * std::sin(ph); }
    return 20.0 * std::log10(std::sqrt(re * re + im * im) / (double) (b - a) * 4.0 + 1e-12);
}
struct Sig { std::vector<double> tl, tr, nl, nr, sl, sr; };
static Sig makeSig(size_t n, double sine, double noise, bool inT, bool side, double scSine, unsigned seed) {
    Sig s; for (auto* v : { &s.tl, &s.tr, &s.nl, &s.nr, &s.sl, &s.sr }) v->assign(n, 0.0);
    std::mt19937 g(seed); std::normal_distribution<double> nd(0.0, 1.0);
    for (size_t i = 0; i < n; ++i) {
        const double t = (double) i / 48000.0;
        const double a = noise * nd(g), b = noise * nd(g), c = sine * std::sin(6.283185307179586 * 1000.0 * t);
        const double l = a + (side ? c : c), r = b + (side ? -c : c);
        auto& L = inT ? s.tl : s.nl; auto& R = inT ? s.tr : s.nr; L[i] = l; R[i] = r;
        const double cs = scSine * std::sin(6.283185307179586 * 1000.0 * t + 0.7) + 0.02 * nd(g);
        s.sl[i] = cs; s.sr[i] = cs;
    }
    return s;
}
static std::vector<double> run(NodeSpectral& e, const Sig& s, const NodeSpectral::Params& p, bool useSc, std::vector<double>* outR = nullptr, std::vector<double>* inY = nullptr) {
    const size_t n = s.tl.size(); std::vector<double> L(n), R(n);
    for (size_t i = 0; i < n; ++i) { L[i] = s.tl[i] + s.nl[i]; R[i] = s.tr[i] + s.nr[i]; }
    if (inY) *inY = L;
    const int blk = 512;
    for (size_t o = 0; o < n; o += blk) { const int m = (int) std::min<size_t>(blk, n - o);
        e.process(&L[o], &R[o], &s.tl[o], &s.tr[o], &s.nl[o], &s.nr[o], useSc ? &s.sl[o] : nullptr, useSc ? &s.sr[o] : nullptr, m, p); }
    if (outR) *outR = R; return L;
}
int main() {
    const double sr = 48000.0; const size_t n = (size_t) (3.0 * sr);
    NodeSpectral e; e.prepare(sr);
    // A) idle: the output is the input delayed by kLatency
    { NodeSpectral::Params p; Sig s = makeSig(n, 0.0, 0.1, false, false, 0.0, 1); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      double md = 0; for (size_t i = NodeSpectral::kLatency; i < n; ++i) md = std::max(md, std::abs(o[i] - y[i - NodeSpectral::kLatency])); check(md < 1e-12, "idle: exact delay of kLatency samples (max error)", md); }
    // B) Tonal resonance, Range -9 on the Tonal stream (source Split)
    auto node = [](int type, float f, float q, float rT, float rN, int src, int st) { NodeSpectral::Node nd; nd.active = true; nd.type = type; nd.freq = f; nd.q = q; nd.range = { { rT, rN } }; nd.source = src; nd.stereo = st; return nd; };
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, -9, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 2); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d1k = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      const double d200 = goertzelDb(o, a, b, 6000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 6000, sr);
      check(d1k < -6.0 && d1k > -10.0, "Tonal range -9: sine at 1 kHz is reduced (dB)", d1k);
      check(std::abs(d200) < 0.5, "outside the region (6 kHz) nothing changes (dB)", d200); }
    // B2) positive Range = expansion: the resonance is raised, a value above kMaxBoost is limited
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, 6, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 2); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d1k = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      const double d6k = goertzelDb(o, a, b, 6000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 6000, sr);
      check(d1k > 4.0 && d1k < 7.0, "Tonal range +6: sine at 1 kHz is raised (dB)", d1k);
      check(std::abs(d6k) < 0.5, "boost: outside the region nothing changes (dB)", d6k); }
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, 30, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 2); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d1k = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(d1k > 24.0 && d1k < 30.6, "Range +30: the boost reaches the full range, no more (dB)", d1k); }
    // B3) Transient cut and Tonal boost on the same node at the same time
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, -6, 6, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 2); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d1k = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(d1k > 4.0 && d1k < 7.0, "Tonal boost with a Transient cut on the node (dB)", d1k); }
    // slope: the region follows the real node shape; 12 dB/oct is the plain bell, 96 dB/oct is nearly a box
    { const double w12 = NodeSpectral::regionWeight(0, 1000, 1.0, 1, 12.0, 1600.0), w96 = NodeSpectral::regionWeight(0, 1000, 1.0, 8, 12.0, 1600.0);
      const double c12 = NodeSpectral::regionWeight(0, 1000, 1.0, 1, 12.0, 1000.0), c96 = NodeSpectral::regionWeight(0, 1000, 1.0, 8, 12.0, 1000.0);
      check(std::abs(c12 - 1.0) < 1e-6 && std::abs(c96 - 1.0) < 1e-6, "region is 1 at the node frequency (12 and 96 dB/oct)", c96);
      const double f12 = NodeSpectral::regionWeight(0, 1000, 1.0, 1, 12.0, 6000.0), f96 = NodeSpectral::regionWeight(0, 1000, 1.0, 8, 12.0, 6000.0);
      check(w96 > w12 && f96 < 0.2, "96 dB/oct: flatter top, steeper edge than 12 dB/oct", w96 - w12);
      (void) f12;
      check(NodeSpectral::regionWeight(1, 500, 1.0, 1, 12.0, 100.0) > 0.9 && NodeSpectral::regionWeight(1, 500, 1.0, 1, 12.0, 5000.0) < 0.1, "low shelf region: 1 below, 0 above", 0.0); }
    // B4) static gain: a flat-topped boost inside the region, and the Range hangs from it (total = gain + range on what stands out)
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, 0, 1, 0); p.node[3].gain = { { 0.0f, 6.0f } };
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 2); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d1k = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      const double d6k = goertzelDb(o, a, b, 6000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 6000, sr);
      check(d1k > 5.7 && d1k < 6.3, "static gain +6 (no Range): 1 kHz is raised by 6 dB", d1k);
      check(std::abs(d6k) < 0.5, "static gain: outside the region nothing changes (dB)", d6k); }
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, -6, 1, 0); p.node[3].gain = { { 0.0f, 6.0f } };
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 2); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d1k = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(std::abs(d1k) < 0.6, "gain +6 with Range -6: the resonance is brought back to 0 (dB)", d1k); }
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, 0, 1, 0); p.node[3].gain = { { 0.0f, -6.0f } };
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 2); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d1k = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(d1k < -5.7 && d1k > -6.3, "static gain -6: 1 kHz is cut by 6 dB", d1k); }
    // C) the same resonance sits in the Transient stream, only the Tonal range is set: no cut
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, -9, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, true, false, 0.0, 3); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(std::abs(d) < 0.3, "resonance in Transient, only Tonal range set: untouched (dB)", d); }
    // D) Transient range cuts the Transient stream
    { e.reset(); NodeSpectral::Params p; p.node[0] = node(0, 1000, 1.0f, -6, 0, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, true, false, 0.0, 4); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(d < -4.0 && d > -7.0, "Transient range -6: Transient resonance reduced (dB)", d); }
    // E) Mid / Side: a Side-only sine
    { e.reset(); NodeSpectral::Params p; p.node[1] = node(0, 1000, 1.0f, 0, -9, 1, 1);
      Sig s = makeSig(n, 0.2, 0.03, false, true, 0.0, 5); std::vector<double> y, oR; auto o = run(e, s, p, false, &oR, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      std::vector<double> sd(n), sy(n); for (size_t i = 0; i < n; ++i) { sd[i] = o[i] - oR[i]; sy[i] = y[i] - (s.tr[i] + s.nr[i]); }
      const double d = goertzelDb(sd, a, b, 1000, sr) - goertzelDb(sy, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(std::abs(d) < 0.5, "Side-only sine, node on Mid: untouched (dB)", d);
      e.reset(); NodeSpectral::Params q; q.node[1] = node(0, 1000, 1.0f, 0, -9, 1, 2); o = run(e, s, q, false, &oR, &y);
      for (size_t i = 0; i < n; ++i) sd[i] = o[i] - oR[i];
      const double d2 = goertzelDb(sd, a, b, 1000, sr) - goertzelDb(sy, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(d2 < -6.0, "Side-only sine, node on Side: reduced (dB)", d2); }
    // F) External sidechain: cut only while the sidechain is present
    { e.reset(); NodeSpectral::Params p; p.node[5] = node(0, 1000, 1.0f, 0, -9, 2, 0);
      Sig s = makeSig(n, 0.1, 0.01, false, false, 0.4, 6); std::vector<double> y; auto o = run(e, s, p, true, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(d < -4.0, "External: sidechain louder at 1 kHz, this track reduced (dB)", d);
      e.reset(); o = run(e, s, p, false, nullptr, &y);
      const double d0 = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(std::abs(d0) < 0.3, "External without sidechain: untouched (dB)", d0); }
    // G) region: Q narrow keeps the cut near the node, a sine far from it stays
    { e.reset(); NodeSpectral::Params p; p.node[2] = node(0, 300, 4.0f, 0, -9, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 7); std::vector<double> y; auto o = run(e, s, p, false, nullptr, &y);
      const size_t a = (size_t) (2.0 * sr), b = (size_t) (2.9 * sr);
      const double d = goertzelDb(o, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(std::abs(d) < 0.5, "region at 300 Hz (Q 4): the 1 kHz sine is outside (dB)", d); }
    // H) a released node: the cut goes away
    { e.reset(); NodeSpectral::Params p; p.node[3] = node(0, 1000, 1.0f, 0, -9, 1, 0);
      Sig s = makeSig(n, 0.2, 0.03, false, false, 0.0, 8); std::vector<double> y; std::vector<double> L(n), R(n);
      for (size_t i = 0; i < n; ++i) { L[i] = s.nl[i]; R[i] = s.nr[i]; }
      NodeSpectral::Params off; for (size_t o2 = 0; o2 < n; o2 += 512) { const int m = (int) std::min<size_t>(512, n - o2); e.process(&L[o2], &R[o2], &s.tl[o2], &s.tr[o2], &s.nl[o2], &s.nr[o2], nullptr, nullptr, m, (o2 < (size_t) (1.5 * sr)) ? p : off); }
      y.assign(n, 0.0); for (size_t i = 0; i < n; ++i) y[i] = s.nl[i];
      const size_t a = (size_t) (2.4 * sr), b = (size_t) (2.95 * sr);
      const double d = goertzelDb(L, a, b, 1000, sr) - goertzelDb(y, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, 1000, sr);
      check(std::abs(d) < 0.5, "node switched off: the cut is released (dB)", d); }
    std::printf(fails == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", fails);
    return fails == 0 ? 0 : 1;
}
