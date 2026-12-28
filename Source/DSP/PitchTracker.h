#pragma once
// Monophonic pitch tracker for "Pitch Follow" (V3): YIN (de Cheveigne & Kawahara, 2002) on a decimated, band-limited copy of the signal.
//  - three search ranges: Bass 20-300 Hz, Voice 80-1000 Hz, Lead 200-2000 Hz (each runs at its own decimated rate, so the cost stays tiny)
//  - Bass uses two analysis windows: the short one (67 ms, notes from 30 Hz up, fast lock) and a long one (100 ms) that only decides for notes below 34 Hz
//    (and corrects the short window when it took the 2nd harmonic of such a note for the fundamental)
//  - one analysis every ~5.3 ms; a jump of more than 100 cents has to be confirmed by a second frame (rejects single-frame octave errors)
//  - a short hold (60 ms) bridges dropouts; after that the tracker reports "no pitch" (f0() == 0)
// Pure C++ (no JUCE): used on the audio thread, all buffers are allocated in prepare(); setRange() / reset() never allocate.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace fidiu {

class PitchTracker {
public:
    static constexpr int kRanges = 3;

    void prepare(double sampleRate) {
        sr = sampleRate > 8000.0 ? sampleRate : 48000.0;
        int cap = 0, tauCap = 0;
        for (int r = 0; r < kRanges; ++r) { const auto g = geometry(r); cap = std::max({ cap, g.frame, g.frameL }); tauCap = std::max({ tauCap, g.tauMax, g.tauMaxL }); }
        ring.assign((size_t) cap + 8, 0.0f); work.assign((size_t) cap + 8, 0.0f);
        dRaw.assign((size_t) tauCap + 4, 0.0f); dNorm.assign((size_t) tauCap + 4, 1.0f);
        prepared = true; applyRange(range);
    }
    void setRange(int r) { r = std::clamp(r, 0, kRanges - 1); if (!prepared) { range = r; return; } if (r != range) { range = r; applyRange(r); } }
    int getRange() const noexcept { return range; }
    // 0..100 %: higher = accepts less clear sounds (YIN threshold 0.06 .. 0.28)
    void setSensitivity(float pct) noexcept { thr = 0.06f + 0.0022f * std::clamp(pct, 0.0f, 100.0f); }
    void reset() noexcept { applyRange(range); }

    // one input sample (mono). Audio thread, no allocation.
    inline void push(double x) noexcept {
        if (!prepared) return;
        double y = lp1.process(x); y = lp2.process(y);
        if (++decCount < dec) return;
        decCount = 0;
        const double hp = y - hpX1 + hpR * hpY1; hpX1 = y; hpY1 = hp;   // DC / rumble blocker
        ring[(size_t) wp] = (float) hp; if (++wp >= (int) ring.size()) wp = 0; if (filled < (int) ring.size()) ++filled;
        if (++hopCount >= hopDec && filled >= frame) { hopCount = 0; analyse(); }   // (the long window joins in once its own, longer frame is full)
    }

    float f0() const noexcept { return f0Hz; }             // 0 = no pitch (silence, noise, chord, after the hold time)
    float confidence() const noexcept { return confOut; }  // 0..1 (1 - cumulative-mean-normalised difference)
    bool voiced() const noexcept { return f0Hz > 0.0f; }
    double hopSeconds() const noexcept { return (double) hopDec * (double) dec / sr; }
    double windowSeconds() const noexcept { return (double) frame * (double) dec / sr; }

    static const char* rangeName(int r) noexcept { return r == 0 ? "Bass" : (r == 1 ? "Voice" : "Lead"); }
    static float rangeLoHz(int r) noexcept { return r == 0 ? 20.0f : (r == 1 ? 80.0f : 200.0f); }
    static float shortLoHz(int r) noexcept { return r == 0 ? 30.0f : rangeLoHz(r); }   // lowest note the short window sees (Bass: below it the long window decides)
    static float rangeHiHz(int r) noexcept { return r == 0 ? 300.0f : (r == 1 ? 1000.0f : 2000.0f); }

private:
    struct Biquad {
        double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
        void lowpass(double fs, double fc, double q) {
            const double w0 = 2.0 * 3.14159265358979323846 * fc / fs, c = std::cos(w0), al = std::sin(w0) / (2.0 * q), a0 = 1.0 + al;
            b0 = (1.0 - c) * 0.5 / a0; b1 = (1.0 - c) / a0; b2 = b0; a1 = -2.0 * c / a0; a2 = (1.0 - al) / a0; z1 = z2 = 0.0;
        }
        inline double process(double x) noexcept { const double y = b0 * x + z1; z1 = b1 * x - a1 * y + z2; z2 = b2 * x - a2 * y; return y; }
        void clear() noexcept { z1 = z2 = 0.0; }
    };
    struct Geo { int dec, tauMin, tauMax, win, frame, hop, tauMinL, tauMaxL, winL, frameL; double fsd; };
    Geo geometry(int r) const {
        static constexpr double targetFs[kRanges] = { 4800.0, 8000.0, 16000.0 };
        Geo g{}; g.dec = std::max(1, (int) std::lround(sr / targetFs[r])); g.fsd = sr / (double) g.dec;
        g.tauMin = std::max(2, (int) std::floor(g.fsd / (double) rangeHiHz(r)));
        g.tauMax = (int) std::ceil(g.fsd / (double) shortLoHz(r)); g.win = g.tauMax; g.frame = g.win + g.tauMax + 2;
        g.tauMinL = g.tauMaxL = g.winL = g.frameL = 0;
        if (r == 0) { g.tauMinL = std::max(2, (int) std::floor(g.fsd / 70.0)); g.tauMaxL = (int) std::ceil(g.fsd / (double) rangeLoHz(r)); g.winL = g.tauMaxL; g.frameL = g.winL + g.tauMaxL + 2; }
        g.hop = std::max(4, (int) std::lround(g.fsd * 0.0053)); return g;
    }
    void applyRange(int r) {
        const auto g = geometry(r);
        dec = g.dec; tauMin = g.tauMin; tauMax = g.tauMax; win = g.win; frame = g.frame; hopDec = g.hop; fsd = g.fsd;
        tauMinL = g.tauMinL; tauMaxL = g.tauMaxL; winL = g.winL; frameL = g.frameL; dual = g.frameL > 0;
        const double cut = std::min(0.42 * fsd, 4.0 * (double) rangeHiHz(r));
        lp1.lowpass(sr, cut, 0.5412); lp2.lowpass(sr, cut, 1.3066);
        hpR = std::exp(-2.0 * 3.14159265358979323846 * 12.0 / fsd); hpX1 = hpY1 = 0.0;
        std::fill(ring.begin(), ring.end(), 0.0f); wp = 0; filled = 0; hopCount = 0; decCount = 0;
        have = false; curLog2 = 0.0; pendCount = 0; pendLog2 = 0.0; unvoicedHops = 0; f0Hz = 0.0f; confOut = 0.0f;
        holdHops = std::max(2, (int) std::ceil(0.060 / ((double) hopDec / fsd)));
    }

    // YIN on x[0 .. w + tMax]: first dip of the normalised difference below the threshold, octave-down guard, parabolic interpolation
    bool yin(const float* x, int tMin, int tMax, int w, double loHz, double hiHz, double& f, double& conf) noexcept {
        for (int tau = 1; tau <= tMax; ++tau) {
            const float* b = x + tau; float s = 0.0f;
            for (int j = 0; j < w; ++j) { const float d = x[j] - b[j]; s += d * d; }
            dRaw[(size_t) tau] = s;
        }
        dNorm[0] = 1.0f; double run = 0.0;
        for (int tau = 1; tau <= tMax; ++tau) { run += dRaw[(size_t) tau]; dNorm[(size_t) tau] = run > 1.0e-20 ? (float) ((double) dRaw[(size_t) tau] * (double) tau / run) : 1.0f; }
        int best = -1;
        for (int tau = tMin; tau <= tMax; ++tau) {
            if (dNorm[(size_t) tau] < thr) { while (tau + 1 <= tMax && dNorm[(size_t) tau + 1] < dNorm[(size_t) tau]) ++tau; best = tau; break; }
        }
        if (best < 0) return false;
        // octave-down guard: when half of the chosen period is almost as good a dip, the true period is the shorter one
        for (int k = 3; k >= 2; --k) {
            const int th = (int) std::lround((double) best / (double) k);
            if (th < tMin || th + 1 > tMax) continue;
            int bi = th; for (int t = th - 1; t <= th + 1; ++t) if (dNorm[(size_t) t] < dNorm[(size_t) bi]) bi = t;
            if (dNorm[(size_t) bi] < dNorm[(size_t) best] + 0.10f && dNorm[(size_t) bi] < 0.5f) { best = bi; break; }
        }
        double tauF = (double) best;
        if (best > 1 && best < tMax) {
            const double a = dNorm[(size_t) best - 1], b = dNorm[(size_t) best], c = dNorm[(size_t) best + 1], den = a - 2.0 * b + c;
            if (std::abs(den) > 1.0e-12) tauF += std::clamp(0.5 * (a - c) / den, -1.0, 1.0);
        }
        f = fsd / tauF; conf = std::clamp(1.0 - (double) dNorm[(size_t) best], 0.0, 1.0);
        return f >= loHz && f <= hiHz;
    }

    void analyse() noexcept {
        const bool useLong = dual && filled >= frameL;
        const int N = useLong ? frameL : frame, cap = (int) ring.size();
        int idx = wp - N; if (idx < 0) idx += cap;
        for (int i = 0; i < N; ++i) { work[(size_t) i] = ring[(size_t) idx]; if (++idx >= cap) idx = 0; }
        const float* xs = work.data() + (N - frame);   // the short window = the newest `frame` samples
        double e = 0.0; for (int i = frame - win; i < frame; ++i) e += (double) xs[i] * (double) xs[i];
        e /= (double) win;
        if (e < 1.0e-8) { frameResult(false, 0.0, 0.0); return; }   // below about -80 dBFS RMS
        double fS = 0.0, cS = 0.0, fL = 0.0, cL = 0.0;
        const bool okS = yin(xs, tauMin, tauMax, win, 0.9 * (double) shortLoHz(range), 1.1 * (double) rangeHiHz(range), fS, cS);
        bool okL = false;
        if (useLong) okL = yin(work.data(), tauMinL, tauMaxL, winL, 0.9 * (double) rangeLoHz(range), 40.0, fL, cL);   // the long window only claims notes below ~34 Hz
        if (okL && fL <= 34.0) {
            if (!okS) { frameResult(true, fL, cL); return; }
            if (fS <= 36.0) { frameResult(true, fL, cL); return; }   // both see a low note: the long window is the accurate one (the short one saturates at its 30 Hz limit)
            if (std::abs(std::log2(fS / (2.0 * fL))) < 0.06) { frameResult(true, fL, cL); return; }   // the short window took the 2nd harmonic of a sub note for the fundamental
        }
        if (okS) frameResult(true, fS, cS); else frameResult(false, 0.0, 0.0);
    }

    void frameResult(bool v, double f, double conf) noexcept {
        if (!v) {
            pendCount = 0;
            if (++unvoicedHops > holdHops) { have = false; f0Hz = 0.0f; confOut = 0.0f; }
            return;
        }
        unvoicedHops = 0; const double lg = std::log2(f);
        if (!have) {
            if (pendCount > 0 && std::abs(lg - pendLog2) < 0.05) { have = true; curLog2 = lg; pendCount = 0; }
            else { pendLog2 = lg; pendCount = 1; }
        } else if (std::abs(lg - curLog2) < (100.0 / 1200.0)) { curLog2 = lg; pendCount = 0; }
        else if (pendCount > 0 && std::abs(lg - pendLog2) < 0.05) { curLog2 = lg; pendCount = 0; }   // a jump is accepted when two frames in a row agree
        else { pendLog2 = lg; pendCount = 1; }
        if (have) { f0Hz = (float) std::exp2(curLog2); confOut = (float) conf; }
    }

    double sr = 48000.0, fsd = 4800.0, hpR = 0.99, hpX1 = 0.0, hpY1 = 0.0;
    int tauMinL = 0, tauMaxL = 0, winL = 0, frameL = 0; bool dual = false;
    int range = 0, dec = 10, tauMin = 16, tauMax = 160, win = 160, frame = 322, hopDec = 25, decCount = 0, hopCount = 0, wp = 0, filled = 0, holdHops = 12;
    float thr = 0.2f; bool prepared = false;
    Biquad lp1, lp2;
    std::vector<float> ring, work, dRaw, dNorm;
    bool have = false; double curLog2 = 0.0, pendLog2 = 0.0; int pendCount = 0, unvoicedHops = 0;
    float f0Hz = 0.0f, confOut = 0.0f;
};

}  // namespace fidiu
