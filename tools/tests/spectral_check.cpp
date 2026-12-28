// Spectral Unmask: synthetic checks, no audio device and no JUCE.
// Build (from the project root):  g++ -std=c++17 -O2 -Wall -Wextra -ISource tools/tests/spectral_check.cpp -o /tmp/spectral_check && /tmp/spectral_check
#include "DSP/SpectralUnmask.h"
#include <chrono>
#include <cstdio>
#include <random>

using fidiu::SpectralUnmask;
static int failures = 0;
static void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what); if (!ok) ++failures; }
static const double kPi2 = 6.283185307179586, kFs = 48000.0;

// level in dB of a sine component at f inside x[a..b)
static double levelAt(const std::vector<double>& x, double f, int a, int b) {
    double re = 0, im = 0; for (int i = a; i < b; ++i) { const double ph = kPi2 * f * (double) i / kFs; re += x[(size_t) i] * std::cos(ph); im += x[(size_t) i] * std::sin(ph); }
    const double amp = 2.0 * std::sqrt(re * re + im * im) / (double) (b - a); return 20.0 * std::log10(amp + 1.0e-12);
}
struct Sig { std::vector<double> L, R, sL, sR; };
static void run(SpectralUnmask& e, Sig& s, const SpectralUnmask::Params& p, bool useSc, std::vector<double>& oL, std::vector<double>& oR) {
    oL = s.L; oR = s.R; const int n = (int) s.L.size();
    for (int i = 0; i < n; i += 256) { const int m = std::min(256, n - i); e.process(oL.data() + i, oR.data() + i, useSc ? s.sL.data() + i : nullptr, useSc ? s.sR.data() + i : nullptr, m, p); }
}
int main() {
    std::mt19937 g(3); std::normal_distribution<double> nd(0.0, 1.0);
    const int N = (int) (kFs * 4.0);
    auto lpNoise = [&](double amp, double c, std::vector<double>& v) { double z = 0; for (auto& x : v) { z += c * (nd(g) - z); x = amp * z; } };
    std::printf("1. depth 0 = a clean delay of kLatency samples\n");
    {
        Sig s; s.L.assign((size_t) N, 0); s.R = s.L; s.sL = s.L; s.sR = s.L; lpNoise(0.2, 0.2, s.L); lpNoise(0.2, 0.2, s.R); s.sL = s.L;
        SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.depthDb = 0.0f; std::vector<double> oL, oR; run(e, s, p, true, oL, oR);
        double err = 0, ref = 0; for (int i = 20000; i < N - 4000; ++i) { const double d = oL[(size_t) i] - s.L[(size_t) (i - SpectralUnmask::kLatency)]; err += d * d; ref += s.L[(size_t) i] * s.L[(size_t) i]; }
        char b[100]; std::snprintf(b, sizeof b, "error %.1f dB below the signal", 10.0 * std::log10(ref / (err + 1.0e-30))); check(err < ref * 1.0e-8, b);
        double errR = 0; for (int i = 20000; i < N - 4000; ++i) { const double d = oR[(size_t) i] - s.R[(size_t) (i - SpectralUnmask::kLatency)]; errR += d * d; } check(errR < ref * 1.0e-8, "right channel is a clean delay too");
    }
    std::printf("2. this track: a strong resonance at 1 kHz is reduced, the rest is not\n");
    {
        Sig s; s.L.assign((size_t) N, 0); lpNoise(0.1, 0.25, s.L); for (int i = 0; i < N; ++i) s.L[(size_t) i] += 0.15 * std::sin(kPi2 * 1000.0 * (double) i / kFs); s.R = s.L;
        SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.selfMode = true; p.depthDb = 9.0f; std::vector<double> oL, oR; run(e, s, p, false, oL, oR);
        const int a = N / 2, b = N - 4000; const double d1k = levelAt(oL, 1000.0, a + SpectralUnmask::kLatency, b + SpectralUnmask::kLatency) - levelAt(s.L, 1000.0, a, b);
        const double d300 = levelAt(oL, 300.0, a + SpectralUnmask::kLatency, b + SpectralUnmask::kLatency) - levelAt(s.L, 300.0, a, b), d4k = levelAt(oL, 4000.0, a + SpectralUnmask::kLatency, b + SpectralUnmask::kLatency) - levelAt(s.L, 4000.0, a, b);
        std::printf("      change at 1 kHz %.1f dB, 300 Hz %.1f dB, 4 kHz %.1f dB\n", d1k, d300, d4k);
        check(d1k < -4.0, "1 kHz reduced by more than 4 dB"); check(std::abs(d300) < 1.5 && std::abs(d4k) < 1.5, "300 Hz and 4 kHz within 1.5 dB");
    }
    std::printf("3. sidechain: cut only where the sidechain is loud (800 Hz), nothing when the sidechain is silent\n");
    {
        Sig s; s.L.assign((size_t) N, 0); lpNoise(0.12, 0.3, s.L); for (int i = 0; i < N; ++i) s.L[(size_t) i] += 0.08 * std::sin(kPi2 * 800.0 * (double) i / kFs) + 0.08 * std::sin(kPi2 * 3000.0 * (double) i / kFs); s.R = s.L;
        s.sL.assign((size_t) N, 0); for (int i = 0; i < N; ++i) s.sL[(size_t) i] = 0.2 * std::sin(kPi2 * 810.0 * (double) i / kFs) + 0.002 * nd(g); s.sR = s.sL;
        SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.depthDb = 9.0f; std::vector<double> oL, oR; run(e, s, p, true, oL, oR);
        const int a = N / 2, b = N - 4000, la = a + SpectralUnmask::kLatency, lb = b + SpectralUnmask::kLatency;
        const double d800 = levelAt(oL, 800.0, la, lb) - levelAt(s.L, 800.0, a, b), d3k = levelAt(oL, 3000.0, la, lb) - levelAt(s.L, 3000.0, a, b);
        std::printf("      change at 800 Hz %.1f dB, 3 kHz %.1f dB\n", d800, d3k);
        check(d800 < -3.0, "800 Hz reduced by more than 3 dB"); check(std::abs(d3k) < 1.0, "3 kHz untouched (within 1 dB)");
        SpectralUnmask e2; e2.prepare(kFs); std::vector<double> o2L, o2R; run(e2, s, p, false, o2L, o2R);
        const double dn = levelAt(o2L, 800.0, la, lb) - levelAt(s.L, 800.0, a, b); check(std::abs(dn) < 0.5, "no sidechain input: nothing is cut");
    }
    std::printf("4. Mid / Side: content only in Side\n");
    {
        Sig s; s.L.assign((size_t) N, 0); s.R = s.L; for (int i = 0; i < N; ++i) { const double v = 0.15 * std::sin(kPi2 * 1000.0 * (double) i / kFs) + 0.02 * nd(g); s.L[(size_t) i] = v; s.R[(size_t) i] = -v; }
        s.sL = s.L; s.sR = s.R;
        const int a = N / 2, b = N - 4000, la = a + SpectralUnmask::kLatency, lb = b + SpectralUnmask::kLatency; std::vector<double> oL, oR;
        { SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.selfMode = true; p.depthDb = 12.0f; p.stereo = 1; run(e, s, p, false, oL, oR); const double d = levelAt(oL, 1000.0, la, lb) - levelAt(s.L, 1000.0, a, b); std::printf("      Mid only: %.1f dB\n", d); check(std::abs(d) < 0.5, "Mid only leaves a Side-only signal alone"); }
        { SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.selfMode = true; p.depthDb = 12.0f; p.stereo = 2; p.detail = 0.2f; run(e, s, p, false, oL, oR); const double d = levelAt(oL, 1000.0, la, lb) - levelAt(s.L, 1000.0, a, b); std::printf("      Side only: %.1f dB\n", d); check(d < -3.0, "Side only cuts it"); }
        { SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.selfMode = true; p.depthDb = 12.0f; p.stereo = 3; p.balance = -1.0f; p.detail = 0.2f; run(e, s, p, false, oL, oR); const double d = levelAt(oL, 1000.0, la, lb) - levelAt(s.L, 1000.0, a, b); std::printf("      Both, balance fully on Mid: %.1f dB\n", d); check(std::abs(d) < 0.5, "Both with balance fully on Mid leaves Side alone"); }
        { SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.selfMode = true; p.stereo = 3; run(e, s, p, false, oL, oR); check(e.monoWarning() == 0, "no mono warning for a Side signal"); }
    }
    std::printf("5. mono source with Side mode warns\n");
    { Sig s; s.L.assign((size_t) N, 0); lpNoise(0.1, 0.2, s.L); s.R = s.L; s.sL = s.L; s.sR = s.L; SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.stereo = 2; std::vector<double> oL, oR; run(e, s, p, true, oL, oR); check(e.monoWarning() == 1, "warning 1 (this track is mono)"); }
    std::printf("6. cost\n");
    { Sig s; s.L.assign((size_t) N, 0); lpNoise(0.1, 0.2, s.L); lpNoise(0.1, 0.2, s.R = s.L); s.sL = s.L; s.sR = s.R; SpectralUnmask e; e.prepare(kFs); SpectralUnmask::Params p; p.stereo = 3; std::vector<double> oL, oR;
      const auto t0 = std::chrono::steady_clock::now(); run(e, s, p, true, oL, oR); const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("  4 s of audio in %.1f ms = %.2f %% of one core\n", ms, ms / 40.0); }
    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASSED" : "FAILED", failures, failures == 1 ? "" : "s"); return failures == 0 ? 0 : 1;
}
