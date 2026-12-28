#pragma once
// Unmask (V3): finds where this track is masked by the track that feeds the plugin's external sidechain, and proposes up to 8 dynamic cuts.
//
//  1. Listening (audio thread, ~5 s): one FFT of 16384 samples every 8192 samples; "this track" (the plugin input, mono) and the sidechain (mono) are packed into ONE
//     complex FFT (re = this, im = sidechain) and separated again by symmetry. Their power spectra are averaged on a log grid of 12 bins per octave, 20 Hz - 16 kHz.
//     Only frames where BOTH signals are above about -80 dBFS RMS count: silence on either side does not skew the average.
//  2. Analysis (message thread): in every bin the sidechain level is compared with this track's level. Masking = both are among the loud parts of their own spectrum
//     (within 40 dB of their own peak) and the sidechain is level with or louder than this track in that bin. The score is smoothed over 1/3 octave, then the best
//     peaks (at least 1/3 octave apart) become bands: centre = the peak, Q from the width of the peak, depth from its score.
// Pure C++ (no JUCE): the push() path allocates nothing; prepare() / start() / analyse() are for the message thread.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fidiu {

class UnmaskEngine {
public:
    static constexpr int kFft = 16384, kHop = 8192, kPerOct = 12, kMaxPeaks = 8;
    static constexpr double kLoHz = 20.0, kHiHz = 16000.0;
    static constexpr int kBins = 118;   // ceil(log2(16000 / 20) * 12) + 1 = 117, one spare
    enum class State : int { Idle = 0, Listening, Done, NoSidechain, TooQuiet };

    struct Peak { double freqHz = 1000.0, q = 1.4, score = 0.0, widthOct = 0.33; };
    struct Result {
        int count = 0; std::array<Peak, kMaxPeaks> peaks{};
        std::array<float, kBins> thisDb{}, scDb{}, score{};   // for display / tests
    };

    static double binFreq(int b) noexcept { return kLoHz * std::exp2((double) b / (double) kPerOct); }

    // message thread: allocates everything
    void prepare(double sampleRate) {
        sr = sampleRate > 8000.0 ? sampleRate : 48000.0;
        win.resize((size_t) kFft); for (int i = 0; i < kFft; ++i) win[(size_t) i] = 0.5 - 0.5 * std::cos(6.283185307179586 * (double) i / (double) kFft);
        ringA.assign((size_t) kFft, 0.0f); ringB.assign((size_t) kFft, 0.0f);
        re.assign((size_t) kFft, 0.0); im.assign((size_t) kFft, 0.0);
        cosT.resize((size_t) kFft / 2); sinT.resize((size_t) kFft / 2);
        for (int i = 0; i < kFft / 2; ++i) { const double a = -6.283185307179586 * (double) i / (double) kFft; cosT[(size_t) i] = std::cos(a); sinT[(size_t) i] = std::sin(a); }
        rev.resize((size_t) kFft); { int bits = 0; while ((1 << bits) < kFft) ++bits; for (int i = 0; i < kFft; ++i) { int r = 0; for (int b = 0; b < bits; ++b) if (i & (1 << b)) r |= 1 << (bits - 1 - b); rev[(size_t) i] = r; } }
        binOf.assign((size_t) kFft / 2 + 1, -1);
        for (int k = 1; k <= kFft / 2; ++k) { const double f = (double) k * sr / (double) kFft; if (f < kLoHz || f >= kHiHz) continue; const int b = (int) std::floor(std::log2(f / kLoHz) * (double) kPerOct); binOf[(size_t) k] = std::clamp(b, 0, kBins - 1); }
        sumA.fill(0.0); sumB.fill(0.0); cnt.fill(0.0);
        prepared = true; st.store((int) State::Idle, std::memory_order_relaxed);
    }

    // message thread: ask for a new listening period (picked up by the audio thread at its next sample)
    void start(double seconds) noexcept { if (!prepared) return; targetSamples = (long) std::max(1.0, seconds) * (long) sr; st.store((int) State::Listening, std::memory_order_release); startReq.store(true, std::memory_order_release); }
    void cancel() noexcept { startReq.store(false, std::memory_order_release); capturing = false; st.store((int) State::Idle, std::memory_order_release); }
    bool isListening() const noexcept { return st.load(std::memory_order_acquire) == (int) State::Listening; }
    State state() const noexcept { return (State) st.load(std::memory_order_acquire); }
    float progress() const noexcept { return progressOut.load(std::memory_order_relaxed); }   // 0..1
    void setIdle() noexcept { st.store((int) State::Idle, std::memory_order_release); }

    // audio thread. thisMono = the plugin input (mono), scMono = the sidechain (mono), scConnected = the host has the sidechain bus enabled
    inline void push(double thisMono, double scMono, bool scConnected) noexcept {
        if (!prepared) return;
        if (startReq.load(std::memory_order_acquire)) {   // a new listening period begins: clear everything
            startReq.store(false, std::memory_order_relaxed);
            sumA.fill(0.0); sumB.fill(0.0); cnt.fill(0.0); frames = activeFrames = scActiveFrames = 0; sawSc = false; samples = 0; hopCount = 0; wp = 0; filled = 0;
            std::fill(ringA.begin(), ringA.end(), 0.0f); std::fill(ringB.begin(), ringB.end(), 0.0f); capturing = true; progressOut.store(0.0f, std::memory_order_relaxed);
        }
        if (!capturing) return;
        if (scConnected) sawSc = true;
        ringA[(size_t) wp] = (float) thisMono; ringB[(size_t) wp] = (float) scMono; if (++wp >= kFft) wp = 0; if (filled < kFft) ++filled;
        ++samples; if ((samples & 1023) == 0) progressOut.store((float) std::min(1.0, (double) samples / (double) targetSamples), std::memory_order_relaxed);
        if (++hopCount >= kHop && filled >= kFft) { hopCount = 0; frame(); }
        if (samples >= targetSamples) {
            capturing = false; progressOut.store(1.0f, std::memory_order_relaxed);
            State s = State::Done;
            if (!sawSc) s = State::NoSidechain; else if (activeFrames < 6) s = State::TooQuiet;
            st.store((int) s, std::memory_order_release);
        }
    }

    // message thread, only when state() == Done
    Result analyse(int maxBands) const {
        Result r;
        std::array<double, kBins> A{}, B{};
        std::array<bool, kBins> okA{};
        for (int b = 0; b < kBins; ++b) {
            okA[(size_t) b] = cnt[(size_t) b] > 0.0;
            if (okA[(size_t) b]) { A[(size_t) b] = 10.0 * std::log10(sumA[(size_t) b] / cnt[(size_t) b] + 1.0e-20); B[(size_t) b] = 10.0 * std::log10(sumB[(size_t) b] / cnt[(size_t) b] + 1.0e-20); }
        }
        fillGaps(A, okA); fillGaps(B, okA);
        smooth3(A); smooth3(B);
        const int nb = usedBins();
        double maxA = -300.0, maxB = -300.0; for (int b = 0; b < nb; ++b) { maxA = std::max(maxA, A[(size_t) b]); maxB = std::max(maxB, B[(size_t) b]); }
        auto ss = [](double lo, double hi, double x) { const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); };
        std::array<double, kBins> sc{};
        for (int b = 0; b < nb; ++b) {
            const double wa = ss(-40.0, -20.0, A[(size_t) b] - maxA), wb = ss(-40.0, -20.0, B[(size_t) b] - maxB);
            const double comp = std::clamp((B[(size_t) b] - A[(size_t) b] + 8.0) / 14.0, 0.0, 1.0);   // 0 when the sidechain is 8 dB or more below this track, 1 when it is 6 dB or more above
            sc[(size_t) b] = comp * wa * wb;
        }
        std::array<double, kBins> sm{};
        for (int b = 0; b < nb; ++b) { double s = 0.0, w = 0.0; for (int k = -2; k <= 2; ++k) { const int j = b + k; if (j < 0 || j >= nb) continue; const double ww = 3.0 - std::abs((double) k); s += sc[(size_t) j] * ww; w += ww; } sm[(size_t) b] = s / std::max(1.0, w); }
        for (int b = 0; b < kBins; ++b) { r.thisDb[(size_t) b] = (float) A[(size_t) b]; r.scDb[(size_t) b] = (float) B[(size_t) b]; r.score[(size_t) b] = (float) sm[(size_t) b]; }
        // peaks
        struct Cand { int b; double s; };
        std::vector<Cand> cands;
        for (int b = 1; b + 1 < nb; ++b) if (sm[(size_t) b] >= 0.20 && sm[(size_t) b] >= sm[(size_t) b - 1] && sm[(size_t) b] > sm[(size_t) b + 1]) cands.push_back({ b, sm[(size_t) b] });
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.s > y.s; });
        std::vector<int> taken;
        for (const auto& c : cands) {
            if (r.count >= std::min(maxBands, kMaxPeaks)) break;
            bool near = false; for (int t : taken) if (std::abs(t - c.b) < 4) { near = true; break; }
            if (near) continue;
            taken.push_back(c.b);
            // parabolic refinement of the centre, width at half height
            const double a = sm[(size_t) c.b - 1], m = sm[(size_t) c.b], d = sm[(size_t) c.b + 1], den = a - 2.0 * m + d;
            const double off = std::abs(den) > 1.0e-9 ? std::clamp(0.5 * (a - d) / den, -0.5, 0.5) : 0.0;
            int l = c.b, rr = c.b; const double half = 0.5 * m;
            while (l > 0 && sm[(size_t) l - 1] > half && sm[(size_t) l - 1] <= sm[(size_t) l] + 1.0e-12) --l;
            while (rr + 1 < nb && sm[(size_t) rr + 1] > half && sm[(size_t) rr + 1] <= sm[(size_t) rr] + 1.0e-12) ++rr;
            const double bw = std::max(2.0, (double) (rr - l + 2)) / (double) kPerOct;   // octaves
            Peak p; p.freqHz = binFreq(0) * std::exp2(((double) c.b + off) / (double) kPerOct); p.widthOct = bw; p.score = m;
            p.q = std::clamp(1.0 / (2.0 * std::sinh(0.34657359 * bw)), 0.9, 3.0);   // bell Q (true Q) from the -3 dB width in octaves
            r.peaks[(size_t) r.count++] = p;
        }
        std::sort(r.peaks.begin(), r.peaks.begin() + r.count, [](const Peak& x, const Peak& y) { return x.freqHz < y.freqHz; });
        return r;
    }

private:
    static int usedBins() noexcept { return (int) std::ceil(std::log2(kHiHz / kLoHz) * (double) kPerOct); }
    static void fillGaps(std::array<double, kBins>& v, const std::array<bool, kBins>& ok) noexcept {
        const int nb = usedBins(); int prev = -1;
        for (int b = 0; b < nb; ++b) {
            if (!ok[(size_t) b]) continue;
            if (prev >= 0 && b - prev > 1) for (int k = prev + 1; k < b; ++k) v[(size_t) k] = v[(size_t) prev] + (v[(size_t) b] - v[(size_t) prev]) * (double) (k - prev) / (double) (b - prev);
            else if (prev < 0) for (int k = 0; k < b; ++k) v[(size_t) k] = v[(size_t) b];
            prev = b;
        }
        if (prev >= 0) for (int k = prev + 1; k < nb; ++k) v[(size_t) k] = v[(size_t) prev];
    }
    static void smooth3(std::array<double, kBins>& v) noexcept { const auto c = v; const int nb = usedBins(); for (int b = 0; b < nb; ++b) { const double l = c[(size_t) std::max(0, b - 1)], r = c[(size_t) std::min(nb - 1, b + 1)]; v[(size_t) b] = 0.25 * l + 0.5 * c[(size_t) b] + 0.25 * r; } }

    void fft() noexcept {   // in-place radix-2 on re / im (input bit-reversed)
        for (int i = 0; i < kFft; ++i) { const int j = rev[(size_t) i]; if (j > i) { std::swap(re[(size_t) i], re[(size_t) j]); std::swap(im[(size_t) i], im[(size_t) j]); } }
        for (int len = 2; len <= kFft; len <<= 1) {
            const int half = len >> 1, step = kFft / len;
            for (int i = 0; i < kFft; i += len) for (int k = 0; k < half; ++k) {
                const double wr = cosT[(size_t) (k * step)], wi = sinT[(size_t) (k * step)];
                const size_t p = (size_t) (i + k), q = p + (size_t) half;
                const double tr = re[q] * wr - im[q] * wi, ti = re[q] * wi + im[q] * wr;
                re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti;
            }
        }
    }
    void frame() noexcept {
        ++frames;
        int idx = wp; double eA = 0.0, eB = 0.0;
        for (int i = 0; i < kFft; ++i) {
            const double a = (double) ringA[(size_t) idx], b = (double) ringB[(size_t) idx]; eA += a * a; eB += b * b;
            re[(size_t) i] = a * win[(size_t) i]; im[(size_t) i] = b * win[(size_t) i]; if (++idx >= kFft) idx = 0;
        }
        eA /= (double) kFft; eB /= (double) kFft;
        if (eB > 1.0e-8) ++scActiveFrames;
        if (eA < 1.0e-8 || eB < 1.0e-8) return;   // about -80 dBFS RMS: a silent side does not count
        ++activeFrames;
        fft();
        for (int k = 1; k <= kFft / 2; ++k) {
            const int b = binOf[(size_t) k]; if (b < 0) continue;
            const size_t kk = (size_t) k, nk = (size_t) (kFft - k);
            const double ar = 0.5 * (re[kk] + re[nk]), ai = 0.5 * (im[kk] - im[nk]);   // spectrum of this track (re input)
            const double br = 0.5 * (im[kk] + im[nk]), bi = -0.5 * (re[kk] - re[nk]);  // spectrum of the sidechain (im input)
            sumA[(size_t) b] += ar * ar + ai * ai; sumB[(size_t) b] += br * br + bi * bi; cnt[(size_t) b] += 1.0;
        }
    }

    double sr = 48000.0; bool prepared = false;
    std::vector<double> win, re, im, cosT, sinT; std::vector<int> rev, binOf; std::vector<float> ringA, ringB;
    std::array<double, kBins> sumA{}, sumB{}, cnt{};
    long targetSamples = 240000, samples = 0; int wp = 0, filled = 0, hopCount = 0, frames = 0, activeFrames = 0, scActiveFrames = 0; bool capturing = false, sawSc = false;
    std::atomic<bool> startReq{ false }; std::atomic<int> st{ 0 }; std::atomic<float> progressOut{ 0.0f };
};

}  // namespace fidiu
