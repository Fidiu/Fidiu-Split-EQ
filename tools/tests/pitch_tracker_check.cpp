// Pitch Follow: accuracy / lock time / robustness of fidiu::PitchTracker on synthetic signals (no audio device, no JUCE).
// Build (from the project root):  g++ -std=c++17 -O2 -Wall -Wextra -ISource tools/tests/pitch_tracker_check.cpp -o /tmp/pitch_check && /tmp/pitch_check
#include "DSP/PitchTracker.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>

using fidiu::PitchTracker;
static int failures = 0;
static void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what); if (!ok) ++failures; }
static double cents(double f, double ref) { return 1200.0 * std::log2(f / ref); }

struct Run { std::vector<float> f0; std::vector<float> conf; double fs; };
// generator g(t) -> sample; also returns the true f0 through ref(t)
static Run run(double fs, int range, double seconds, const std::function<double(double)>& gen, float sens = 70.0f) {
    PitchTracker pt; pt.prepare(fs); pt.setRange(range); pt.setSensitivity(sens);
    Run r; r.fs = fs; const long n = (long) (seconds * fs); r.f0.reserve((size_t) n / 64 + 1);
    for (long i = 0; i < n; ++i) { pt.push(gen((double) i / fs)); if ((i & 63) == 0) { r.f0.push_back(pt.f0()); r.conf.push_back(pt.confidence()); } }
    return r;
}
static double harmonicTone(double ph, const std::vector<double>& amps) { double s = 0; for (size_t k = 0; k < amps.size(); ++k) s += amps[k] * std::sin((double) (k + 1) * ph); return s; }

int main() {
    const double PI2 = 6.283185307179586;
    // ---- 1. steady bass notes, rich harmonics, several sample rates
    std::printf("1. steady bass notes (harmonic-rich), error in cents:\n");
    for (double fs : { 44100.0, 48000.0, 96000.0 }) {
        for (double f : { 31.0, 41.2, 55.0, 82.4, 110.0, 196.0, 293.0 }) {
            const auto r = run(fs, 0, 1.0, [&](double t) { return 0.4 * harmonicTone(PI2 * f * t, { 1.0, 0.7, 0.5, 0.35, 0.2, 0.1 }); });
            double worst = 0; int voiced = 0, tot = 0;
            for (size_t i = r.f0.size() / 3; i < r.f0.size(); ++i) { ++tot; if (r.f0[i] > 0) { ++voiced; worst = std::max(worst, std::abs(cents(r.f0[i], f))); } }
            char b[160]; std::snprintf(b, sizeof b, "fs %.0f  %.1f Hz  voiced %d/%d  worst error %.1f cents", fs, f, voiced, tot, worst);
            check(voiced > tot * 0.97 && worst < 12.0, b);
        }
    }
    // ---- 2. missing fundamental (only harmonics 2..6 present): the period is still 1/f0
    std::printf("2. missing fundamental (bass, harmonics 2-6 only):\n");
    for (double f : { 41.2, 55.0, 73.4 }) {
        const auto r = run(48000.0, 0, 1.0, [&](double t) { const double ph = PI2 * f * t; double s = 0; for (int k = 2; k <= 6; ++k) s += std::sin(k * ph) / k; return 0.4 * s; });
        double worst = 0; int voiced = 0, tot = 0; for (size_t i = r.f0.size() / 3; i < r.f0.size(); ++i) { ++tot; if (r.f0[i] > 0) { ++voiced; worst = std::max(worst, std::abs(cents(r.f0[i], f))); } }
        char b[160]; std::snprintf(b, sizeof b, "%.1f Hz  voiced %d/%d  worst %.1f cents (an octave error would be 1200)", f, voiced, tot, worst);
        check(voiced > tot * 0.9 && worst < 25.0, b);
    }
    // ---- 3. bass line with note changes: lock time after each change
    std::printf("3. note changes (bass line E1 -> G1 -> A1 -> D2 -> E1), lock time to within 30 cents:\n");
    {
        const double notes[5] = { 41.2, 49.0, 55.0, 73.4, 41.2 }; const double dur = 0.4;
        double ph = 0.0;
        const auto r = run(48000.0, 0, 5 * dur, [&](double t) { const int k = std::min(4, (int) (t / dur)); ph += PI2 * notes[k] / 48000.0; return 0.4 * harmonicTone(ph, { 1.0, 0.6, 0.4, 0.25, 0.12 }); });
        for (int k = 1; k < 5; ++k) {
            double lockMs = -1; const double t0 = k * dur;
            for (size_t i = 0; i < r.f0.size(); ++i) { const double t = (double) (i * 64) / 48000.0; if (t < t0) continue; if (r.f0[i] > 0 && std::abs(cents(r.f0[i], notes[k])) < 30.0) { lockMs = (t - t0) * 1000.0; break; } }
            char b[160]; std::snprintf(b, sizeof b, "change %d (%.1f -> %.1f Hz): locked after %.1f ms", k, notes[k - 1], notes[k], lockMs);
            check(lockMs >= 0 && lockMs < 90.0, b);
        }
    }
    // ---- 4. octave jump
    std::printf("4. octave jump E1 -> E2:\n");
    {
        double ph = 0.0;
        const auto r = run(48000.0, 0, 0.8, [&](double t) { const double f = t < 0.4 ? 41.2 : 82.4; ph += PI2 * f / 48000.0; return 0.4 * harmonicTone(ph, { 1.0, 0.6, 0.4, 0.2 }); });
        double lockMs = -1; for (size_t i = 0; i < r.f0.size(); ++i) { const double t = (double) (i * 64) / 48000.0; if (t < 0.4) continue; if (r.f0[i] > 0 && std::abs(cents(r.f0[i], 82.4)) < 30.0) { lockMs = (t - 0.4) * 1000.0; break; } }
        char b[120]; std::snprintf(b, sizeof b, "locked on the new octave after %.1f ms", lockMs); check(lockMs >= 0 && lockMs < 100.0, b);
    }
    // ---- 5. voice with vibrato (Voice range)
    std::printf("5. voice with vibrato (220 Hz, +-35 cents at 5.5 Hz), Voice range:\n");
    {
        double ph = 0.0; std::vector<double> truth;
        const auto r = run(48000.0, 1, 1.5, [&](double t) { const double f = 220.0 * std::exp2(35.0 * std::sin(PI2 * 5.5 * t) / 1200.0); ph += PI2 * f / 48000.0; return 0.3 * harmonicTone(ph, { 1.0, 0.8, 0.6, 0.4, 0.3, 0.2 }); });
        double worst = 0; int voiced = 0, tot = 0;
        for (size_t i = r.f0.size() / 3; i < r.f0.size(); ++i) { ++tot; if (r.f0[i] > 0) { ++voiced; worst = std::max(worst, std::abs(cents(r.f0[i], 220.0))); } }
        char b[160]; std::snprintf(b, sizeof b, "voiced %d/%d  largest deviation from 220 Hz %.1f cents (vibrato is +-35)", voiced, tot, worst);
        check(voiced > tot * 0.95 && worst < 60.0, b);
    }
    // ---- 6. 808: sine with a pitch drop 70 -> 45 Hz and an exponential decay
    std::printf("6. 808 kick-bass (pitch glide 70 -> 45 Hz in 120 ms, long decay):\n");
    {
        double ph = 0.0; std::vector<double> ft;
        const auto r = run(48000.0, 0, 1.2, [&](double t) { const double f = 45.0 + 25.0 * std::exp(-t / 0.04); ph += PI2 * f / 48000.0; return 0.7 * std::exp(-t / 0.5) * std::sin(ph); });
        int voiced = 0, tot = 0; double worst = 0;
        for (size_t i = 0; i < r.f0.size(); ++i) { const double t = (double) (i * 64) / 48000.0; if (t < 0.25 || t > 1.0) continue; ++tot; const double f = 45.0 + 25.0 * std::exp(-t / 0.04); if (r.f0[i] > 0) { ++voiced; worst = std::max(worst, std::abs(cents(r.f0[i], f))); } }
        char b[160]; std::snprintf(b, sizeof b, "voiced %d/%d between 0.25 and 1.0 s  worst %.1f cents", voiced, tot, worst);
        check(voiced > tot * 0.9 && worst < 40.0, b);
    }
    // ---- 7. noise / silence must not give a pitch
    std::printf("7. noise and silence:\n");
    {
        std::mt19937 rng(1); std::uniform_real_distribution<double> u(-1.0, 1.0);
        for (int rg = 0; rg < 3; ++rg) {
            const auto r = run(48000.0, rg, 1.0, [&](double) { return 0.3 * u(rng); });
            int v = 0; for (float f : r.f0) if (f > 0) ++v; char b[100]; std::snprintf(b, sizeof b, "white noise, range %s: voiced %d of %zu frames", PitchTracker::rangeName(rg), v, r.f0.size());
            check(v < (int) r.f0.size() * 0.06, b);
        }
        const auto s = run(48000.0, 0, 0.5, [&](double) { return 0.0; }); int v = 0; for (float f : s.f0) if (f > 0) ++v; check(v == 0, "digital silence: never voiced");
    }
    // ---- 8. tone + noise (about 12 dB SNR) still tracked
    std::printf("8. tone in noise (12 dB SNR), bass 55 Hz:\n");
    {
        std::mt19937 rng(2); std::normal_distribution<double> nd(0.0, 1.0); const double sig = 0.3, noiseRms = sig / std::sqrt(2.0) / std::pow(10.0, 12.0 / 20.0);
        const auto r = run(48000.0, 0, 1.0, [&](double t) { return sig * harmonicTone(PI2 * 55.0 * t, { 1.0, 0.5, 0.3 }) / 1.2 + noiseRms * nd(rng); });
        double worst = 0; int voiced = 0, tot = 0; for (size_t i = r.f0.size() / 3; i < r.f0.size(); ++i) { ++tot; if (r.f0[i] > 0) { ++voiced; worst = std::max(worst, std::abs(cents(r.f0[i], 55.0))); } }
        char b[140]; std::snprintf(b, sizeof b, "voiced %d/%d  worst %.1f cents", voiced, tot, worst); check(voiced > tot * 0.8 && worst < 40.0, b);
    }
    // ---- 9. chord (three unrelated notes): report only
    std::printf("9. chord C2 + E2 + G2 (information only, monophonic tracking is not expected to work):\n");
    {
        const auto r = run(48000.0, 0, 1.0, [&](double t) { return 0.2 * (std::sin(PI2 * 65.4 * t) + std::sin(PI2 * 82.4 * t) + std::sin(PI2 * 98.0 * t)); });
        int v = 0; for (float f : r.f0) if (f > 0) ++v; std::printf("  voiced %d of %zu frames (no assertion)\n", v, r.f0.size());
    }
    // ---- 10. sensitivity: a weak, noisy tone is accepted at high sensitivity and rejected at 0 %
    std::printf("10. sensitivity control:\n");
    {
        std::mt19937 rng(3); std::normal_distribution<double> nd(0.0, 1.0);
        auto gen = [&](double t) { return 0.12 * std::sin(PI2 * 60.0 * t) + 0.10 * nd(rng); };
        const auto hi = run(48000.0, 0, 1.0, gen, 100.0f); rng.seed(3); const auto lo = run(48000.0, 0, 1.0, gen, 0.0f);
        int vh = 0, vl = 0; for (float f : hi.f0) if (f > 0) ++vh; for (float f : lo.f0) if (f > 0) ++vl;
        char b[120]; std::snprintf(b, sizeof b, "voiced frames: 100 %% -> %d, 0 %% -> %d", vh, vl); check(vh > vl, b);
    }
    // ---- 11. cost
    std::printf("11. cost (information):\n");
    for (int rg = 0; rg < 3; ++rg) {
        PitchTracker pt; pt.prepare(48000.0); pt.setRange(rg); const long n = 48000L * 10; double acc = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (long i = 0; i < n; ++i) { pt.push(0.3 * std::sin(PI2 * 80.0 * (double) i / 48000.0)); acc += pt.f0(); }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  range %-5s: %.1f ms for 10 s of audio = %.2f %% of one core (window %.0f ms, hop %.1f ms) [%.0f]\n", PitchTracker::rangeName(rg), ms, ms / 100.0, pt.windowSeconds() * 1000.0, pt.hopSeconds() * 1000.0, acc * 0.0);
    }
    // ---- 12. sub bass (Bass range, below 30 Hz): E0 20.6, G0 24.5, A0 27.5, B0 30.9, C#1 34.6, D1 36.7; pure sine, sine + strong 2nd harmonic, "2nd stronger than the fundamental"
    std::printf("12. sub notes (20-37 Hz): steady error, octave errors, lock time from silence:\n");
    {
        struct Timbre { const char* name; std::vector<double> amps; };
        const Timbre tims[3] = { { "pure sine", { 1.0 } }, { "sine + 2nd (0.8) + 3rd (0.4)", { 1.0, 0.8, 0.4 } }, { "2nd stronger than fundamental", { 0.6, 1.0, 0.5, 0.25 } } };
        for (double fs : { 44100.0, 48000.0, 96000.0 }) {
            for (const auto& tm : tims) {
                for (double f : { 20.6, 24.5, 27.5, 30.9, 34.6, 36.7 }) {
                    const double silence = 0.3, dur = 1.2; double ph = 0.0;
                    const auto r = run(fs, 0, dur, [&](double t) { if (t < silence) return 0.0; ph += PI2 * f / fs; return 0.4 * harmonicTone(ph, tm.amps); });
                    double worst = 0, lockMs = -1; int voiced = 0, tot = 0, octErr = 0;
                    for (size_t i = 0; i < r.f0.size(); ++i) {
                        const double t = (double) (i * 64) / fs; if (t < silence) continue;
                        if (lockMs < 0 && r.f0[i] > 0 && std::abs(cents(r.f0[i], f)) < 30.0) lockMs = (t - silence) * 1000.0;
                        if (t < silence + 0.45) continue;   // steady part
                        ++tot; if (r.f0[i] > 0) { ++voiced; const double ce = cents(r.f0[i], f); worst = std::max(worst, std::abs(ce)); if (std::abs(std::abs(ce) - 1200.0) < 150.0) ++octErr; }
                    }
                    char b[220]; std::snprintf(b, sizeof b, "fs %.0f  %-30s %.1f Hz  voiced %d/%d  worst %.1f cents  octave errors %d  lock %.0f ms", fs, tm.name, f, voiced, tot, worst, octErr, lockMs);
                    check(voiced > tot * 0.95 && worst < 25.0 && octErr == 0 && lockMs >= 0 && lockMs < 160.0, b);
                }
            }
        }
        // sub notes with note changes: A0 27.5 -> E0 20.6 -> B0 30.9 -> E1 41.2 (the last one is handled by the short window again)
        const double notes[4] = { 27.5, 20.6, 30.9, 41.2 }; const double dur = 0.5; double ph = 0.0;
        const auto r = run(48000.0, 0, 4 * dur, [&](double t) { const int k = std::min(3, (int) (t / dur)); ph += PI2 * notes[k] / 48000.0; return 0.4 * harmonicTone(ph, { 1.0, 0.8, 0.4 }); });
        for (int k = 1; k < 4; ++k) {
            double lockMs = -1; const double t0 = k * dur;
            for (size_t i = 0; i < r.f0.size(); ++i) { const double t = (double) (i * 64) / 48000.0; if (t < t0) continue; if (r.f0[i] > 0 && std::abs(cents(r.f0[i], notes[k])) < 30.0) { lockMs = (t - t0) * 1000.0; break; } }
            char b[160]; std::snprintf(b, sizeof b, "change %d (%.1f -> %.1f Hz): locked after %.1f ms", k, notes[k - 1], notes[k], lockMs);
            check(lockMs >= 0 && lockMs < 200.0, b);
        }
    }
    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASSED" : "FAILED", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
