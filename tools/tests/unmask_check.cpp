// Unmask: finds the bands where a sidechain signal masks this track (synthetic signals, no audio device, no JUCE).
// Build (from the project root):  g++ -std=c++17 -O2 -Wall -Wextra -ISource tools/tests/unmask_check.cpp -o /tmp/unmask_check && /tmp/unmask_check
#include "DSP/UnmaskEngine.h"
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>

using fidiu::UnmaskEngine;
static int failures = 0;
static void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what); if (!ok) ++failures; }

struct Noise { std::mt19937 g{ 1 }; std::normal_distribution<double> n{ 0.0, 1.0 }; double z = 0; double next(double a) { z += a * (n(g) - z * 0.0) ; return z; } };
// run the engine for `seconds`; gens return (this, sc)
static UnmaskEngine::State runEngine(UnmaskEngine& e, double fs, double seconds, const std::function<void(double, double&, double&)>& gen, bool scConnected = true) {
    e.prepare(fs); e.start(seconds);
    const long n = (long) (seconds * fs) + 10;
    for (long i = 0; i < n; ++i) { double a = 0, b = 0; gen((double) i / fs, a, b); e.push(a, b, scConnected); }
    return e.state();
}
static double lp(double& z, double x, double c) { z += c * (x - z); return z; }

int main() {
    const double PI2 = 6.283185307179586, fs = 48000.0;
    std::mt19937 g(5); std::normal_distribution<double> nd(0.0, 1.0);
    std::printf("1. two real masking zones (250 Hz and 950 Hz): this track and the sidechain both loud there; 2300 Hz only in the sidechain\n");
    {
        UnmaskEngine e; double z1 = 0, z2 = 0, z3 = 0, z4 = 0;
        const auto st = runEngine(e, fs, 5.0, [&](double t, double& a, double& b) {
            const double n1 = lp(z1, nd(g), 0.05), n2 = lp(z2, nd(g), 0.05);   // low-passed noise: a "musical" tilt
            a = 0.10 * n1 + 0.10 * std::sin(PI2 * 250.0 * t) + 0.10 * std::sin(PI2 * 950.0 * t) + 0.01 * nd(g);
            b = 0.10 * n2 + 0.12 * std::sin(PI2 * 255.0 * t + 1.0) + 0.12 * std::sin(PI2 * 940.0 * t + 2.0) + 0.12 * std::sin(PI2 * 2300.0 * t + 0.5) + 0.01 * nd(g);
            (void) z3; (void) z4; });
        check(st == UnmaskEngine::State::Done, "state is Done");
        const auto r = e.analyse(6);
        for (int i = 0; i < r.count; ++i) std::printf("      band %d: %.0f Hz  Q %.2f  score %.2f  width %.2f oct\n", i + 1, r.peaks[(size_t) i].freqHz, r.peaks[(size_t) i].q, r.peaks[(size_t) i].score, r.peaks[(size_t) i].widthOct);
        auto has = [&](double f, double tol) { for (int i = 0; i < r.count; ++i) if (std::abs(std::log2(r.peaks[(size_t) i].freqHz / f)) < tol) return true; return false; };
        check(has(250.0, 0.2), "a band near 250 Hz");
        check(has(950.0, 0.2), "a band near 950 Hz");
        check(!has(2300.0, 0.25), "no band at 2300 Hz (this track is quiet there: nothing to unmask)");
    }
    std::printf("2. no sidechain bus: NoSidechain\n");
    { UnmaskEngine e; double z = 0; const auto st = runEngine(e, fs, 2.0, [&](double, double& a, double& b) { a = 0.1 * lp(z, nd(g), 0.1); b = 0.0; }, false); check(st == UnmaskEngine::State::NoSidechain, "state NoSidechain"); }
    std::printf("3. sidechain bus connected but silent: TooQuiet\n");
    { UnmaskEngine e; double z = 0; const auto st = runEngine(e, fs, 2.0, [&](double, double& a, double& b) { a = 0.1 * lp(z, nd(g), 0.1); b = 0.0; }, true); check(st == UnmaskEngine::State::TooQuiet, "state TooQuiet"); }
    std::printf("4. sidechain 25 dB below this track everywhere: nothing to unmask\n");
    { UnmaskEngine e; double z1 = 0, z2 = 0; const auto st = runEngine(e, fs, 4.0, [&](double, double& a, double& b) { a = 0.2 * lp(z1, nd(g), 0.05); b = 0.0112 * lp(z2, nd(g), 0.05); });
      check(st == UnmaskEngine::State::Done, "Done"); const auto r = e.analyse(6); char b[80]; std::snprintf(b, sizeof b, "bands found: %d (expected 0)", r.count); check(r.count == 0, b); }
    std::printf("5. sidechain far louder, same colour as this track: broad masking, at most the requested number of bands, 1/3 octave apart\n");
    { UnmaskEngine e; double z1 = 0, z2 = 0; runEngine(e, fs, 4.0, [&](double t, double& a, double& b) { a = 0.1 * lp(z1, nd(g), 0.05) + 0.05 * std::sin(PI2 * 400.0 * t) + 0.05 * std::sin(PI2 * 1500.0 * t); b = 0.3 * lp(z2, nd(g), 0.05) + 0.15 * std::sin(PI2 * 400.0 * t + 1.0) + 0.15 * std::sin(PI2 * 1500.0 * t + 1.0); });
      const auto r = e.analyse(4); char b[100]; std::snprintf(b, sizeof b, "count %d <= 4", r.count); check(r.count >= 1 && r.count <= 4, b);
      bool spaced = true; for (int i = 1; i < r.count; ++i) if (std::log2(r.peaks[(size_t) i].freqHz / r.peaks[(size_t) i - 1].freqHz) < 0.3) spaced = false; check(spaced, "bands at least about 1/3 octave apart");
      bool qok = true; for (int i = 0; i < r.count; ++i) if (r.peaks[(size_t) i].q < 0.9 || r.peaks[(size_t) i].q > 3.0) qok = false; check(qok, "Q inside 0.9 .. 3.0"); }
    std::printf("6. cost of one analysis frame (information)\n");
    { UnmaskEngine e; e.prepare(48000.0); e.start(10.0); const long n = 480000; double z = 0; const auto t0 = std::chrono::steady_clock::now();
      for (long i = 0; i < n; ++i) { const double s = lp(z, nd(g), 0.1); e.push(0.1 * s, 0.1 * s, true); }
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); std::printf("  10 s of audio in %.1f ms = %.2f %% of one core while listening\n", ms, ms / 100.0); }
    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASSED" : "FAILED", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
