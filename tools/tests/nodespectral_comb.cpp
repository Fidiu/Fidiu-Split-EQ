// Comb check: a harmonic series (60 Hz spacing) over noise, Tonal stream. The cut must follow every harmonic (resolve the comb), not one broad blob.
#include "DSP/NodeSpectral.h"
#include <cstdio>
#include <random>
using namespace fidiu;
static double gdb(const std::vector<double>& x, size_t a, size_t b, double f, double sr) {
    double re = 0, im = 0; for (size_t i = a; i < b; ++i) { const double ph = 6.283185307179586 * f * (double) i / sr; const double w = 0.5 - 0.5 * std::cos(6.283185307179586 * (double) (i - a) / (double) (b - a)); re += x[i] * w * std::cos(ph); im += x[i] * w * std::sin(ph); }
    return 20.0 * std::log10(std::sqrt(re * re + im * im) / (double) (b - a) * 4.0 + 1e-12);
}
int main(int argc, char** argv) {
    const double sr = 48000.0, spacing = argc > 1 ? std::atof(argv[1]) : 60.0; const size_t n = (size_t) (4.0 * sr);
    const float detail = argc > 2 ? (float) std::atof(argv[2]) / 100.0f : 0.55f;
    std::vector<double> t(n), z(n, 0.0); std::mt19937 g(5); std::normal_distribution<double> nd(0.0, 1.0);
    for (size_t i = 0; i < n; ++i) { double v = 0.004 * nd(g); for (int h = 3; h < 60; ++h) { const double f = h * spacing; if (f > 4000) break; v += 0.03 * std::sin(6.283185307179586 * f * (double) i / sr + h); } t[i] = v; }
    NodeSpectral e; e.prepare(sr); NodeSpectral::Params p; auto& nn = p.node[0]; nn.active = true; nn.type = 0; nn.freq = 900; nn.q = 0.13f; nn.range = { { 0.0f, -12.0f } }; nn.source = 1; nn.detail = detail;
    std::vector<double> L = t, R = t; const int blk = 512;
    for (size_t o = 0; o < n; o += blk) { const int m = (int) std::min<size_t>(blk, n - o); e.process(&L[o], &R[o], &z[o], &z[o], &t[o], &t[o], nullptr, nullptr, m, p); }
    if (argc > 3) for (int i = 0; i < NodeSpectral::kCurvePts; ++i) { const double f = 20.0 * std::pow(1000.0, (double) i / (NodeSpectral::kCurvePts - 1)); if (f > 400 && f < 1600) std::printf("%7.0f %.2f\n", f, e.curveAt(0, 1, i)); }
    const size_t a = (size_t) (3.0 * sr), b = (size_t) (3.9 * sr); double sumP = 0, sumV = 0; int c = 0;
    for (int h = 6; h < 28; ++h) { const double fp = h * spacing, fv = (h + 0.5) * spacing;
        const double dp = gdb(L, a, b, fp, sr) - gdb(t, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, fp, sr);
        const double dv = gdb(L, a, b, fv, sr) - gdb(t, a - NodeSpectral::kLatency, b - NodeSpectral::kLatency, fv, sr);
        sumP += dp; sumV += dv; ++c; if (h % 4 == 0) std::printf("h%2d %6.0f Hz  peak %.2f dB  valley %.2f dB\n", h, fp, dp, dv); }
    std::printf("mean at harmonics %.2f dB, between %.2f dB, contrast %.2f dB\n", sumP / c, sumV / c, sumV / c - sumP / c);
}
// (debug) curve dump is appended by the caller
