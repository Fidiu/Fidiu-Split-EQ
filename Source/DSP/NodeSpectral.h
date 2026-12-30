#pragma once
// Spectral nodes (V3): a node switched to Spectral no longer cuts with a filter. Its frequency, Q and type draw a REGION, its Range
// (one per stream: Transient and Tonal) is the deepest cut allowed inside that region, and the cut itself is decided per frequency
// bin, live, by the detector (STFT 4096 points, hop 1024).
//
// The engine works as a correction added to the finished output: the output is delayed by kLatency samples and the correction
// (what the Transient and the Tonal stream lose in the spectrum) is added to it, so Delta, Bypass, Solo and Audition keep working
// without any change. Pure C++ (no JUCE). Latency is kLatency samples (reported by the plugin while a spectral node exists).
//
// Detection per node and stream:
//  - source All: the whole signal (Transient + Tonal), Split: the stream itself, External: the sidechain
//  - Auto threshold: narrow peaks above the broad spectral shape are reduced (resonances); manual threshold: bins above the level
//  - External: this signal gives way only where the sidechain is louder at the same frequency
//  - the width of every cut and the attack / release depend on the frequency (wide and slow in the bass, narrow and fast in the highs)
//  - stereo: Stereo (one gain on both channels), Mid or Side
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <vector>

namespace fidiu {

class NodeSpectral {
public:
    static constexpr int kN = 4096, kHop = 1024, kHalf = kN / 2, kLatency = kN, kAcc = 2 * kN, kYRing = 8192, kNodes = 24, kCurvePts = 768;
    static constexpr double kMaxBoost = 30.0;

    struct Node {
        bool active = false;
        int type = 0;                                   // 0 Bell, 1 Low shelf, 2 High shelf
        int slope = 1;                                  // slope index of the band (0..8 = 6, 12, 18, 24, 36, 48, 30, 72, 96 dB/oct): the shape of the region
        float freq = 1000.0f, q = 1.0f;
        std::array<float, 2> range{ { 0.0f, 0.0f } };   // dB for the Transient and the Tonal stream: negative = spectral compression (cut), positive = spectral expansion (boost, limited to kMaxBoost); 0 = off
        std::array<float, 2> gain{ { 0.0f, 0.0f } };    // dB: the STATIC gain of the node (a flat-topped region filter done by this engine, so the Range hangs from it)
        float detail = 0.55f;                           // 0..1: broad and gentle ... narrow and selective
        int source = 1;                                 // 0 All, 1 Split (the stream itself), 2 External sidechain
        int stereo = 0;                                 // 0 Stereo, 1 Mid, 2 Side
        std::array<bool, 2> threshAuto{ { true, true } };
        std::array<float, 2> threshDb{ { -30.0f, -30.0f } };
        std::array<bool, 2> attAuto{ { true, true } }, relAuto{ { true, true } };
        std::array<float, 2> attackMs{ { 12.0f, 12.0f } }, releaseMs{ { 120.0f, 120.0f } };
    };
    struct Params { std::array<Node, kNodes> node{}; };

    // The allowed region of a node (0..1) at frequency f. Its base is the real 12 dB/oct shape of the node (a Bell / shelf whose gain is the depth, divided by the depth); the slope
    // then reshapes the edges like the reference does: 12 dB/oct = that plain bell, higher = a flatter bottom and steeper sides (96 dB/oct is nearly a box), 6 = pointed.
    // With d = distance to the half-depth points, w = 1 / (1 + d^p), p = slope / 6 (so p = 2 gives back the plain bell exactly). The plot draws the very same shape.
#ifndef FIDIU_ABSLO
#define FIDIU_ABSLO -100.0
#endif
#ifndef FIDIU_ABSHI
#define FIDIU_ABSHI -75.0
#endif
#ifndef FIDIU_MX
#define FIDIU_MX 0.35
#endif
#ifndef FIDIU_MXLO
#define FIDIU_MXLO -45.0
#endif
#ifndef FIDIU_MXHI
#define FIDIU_MXHI -30.0
#endif
#ifndef FIDIU_QSCALE
#define FIDIU_QSCALE 0.6
#endif
#ifndef FIDIU_SLOPE_K
#define FIDIU_SLOPE_K 1.0
#endif
    // exponent of the edge: 12 dB/oct = 2 (the plain bell); each further 6 dB/oct adds FIDIU_SLOPE_K
    static double slopeExponent(double slopeDb) noexcept { return slopeDb <= 12.0 ? slopeDb / 6.0 : 2.0 + (slopeDb - 12.0) / 6.0 * FIDIU_SLOPE_K; }
    static double regionWeight(int type, double f0, double q, int slope, double depthDb, double f) noexcept {
        static const int bSt1 = 1, sSt1 = 1; static const double bQs1 = FIDIU_QSCALE, sSc1 = FIDIU_QSCALE;
        static const double slopeDb[9] = { 6, 12, 18, 24, 36, 48, 30, 72, 96 };
        const double G = std::clamp(std::abs(depthDb), 3.0, 30.0), x = std::max(1.0, f) / std::max(1.0, f0), qq = std::clamp(q, 0.03, 40.0);
        double db = 0.0;
        if (type == 0) {
            const double qe = std::clamp(qq * bQs1, 0.01, 40.0), A = std::pow(10.0, G / (40.0 * bSt1));
            db = bSt1 * 20.0 * std::log10(std::hypot(1.0 - x * x, x * A / qe) / std::hypot(1.0 - x * x, x / (A * qe)));
        } else {
            const double qe = std::clamp(qq * sSc1, 0.01, 40.0), A = std::pow(10.0, G / (40.0 * sSt1)), r = std::sqrt(A) / qe;
            db = type == 1 ? sSt1 * 20.0 * std::log10(A * std::hypot(A - x * x, r * x) / std::hypot(1.0 - A * x * x, r * x))
                           : sSt1 * 20.0 * std::log10(A * std::hypot(1.0 - A * x * x, r * x) / std::hypot(A - x * x, r * x));
        }
        const double w1 = std::clamp(db / G, 1.0e-9, 1.0);
        const double d = std::sqrt((1.0 - w1) / w1), p = slopeExponent(slopeDb[std::clamp(slope, 0, 8)]);
        return 1.0 / (1.0 + std::pow(d, p));
    }

    // message thread
    void prepare(double sampleRate) {
        sr = sampleRate > 8000.0 ? sampleRate : 48000.0;
        win.resize((size_t) kN); for (int i = 0; i < kN; ++i) win[(size_t) i] = std::sin(3.141592653589793 * ((double) i + 0.5) / (double) kN);
        cosT.resize((size_t) kN / 2); sinT.resize((size_t) kN / 2);
        for (int i = 0; i < kN / 2; ++i) { const double a = -6.283185307179586 * (double) i / (double) kN; cosT[(size_t) i] = std::cos(a); sinT[(size_t) i] = std::sin(a); }
        rev.resize((size_t) kN); { int bits = 0; while ((1 << bits) < kN) ++bits; for (int i = 0; i < kN; ++i) { int r = 0; for (int b = 0; b < bits; ++b) if (i & (1 << b)) r |= 1 << (bits - 1 - b); rev[(size_t) i] = r; } }
        for (auto* v : { &tl, &tr, &nl, &nr, &scLr, &scRr }) v->assign((size_t) kN, 0.0);
        for (auto* v : { &accL, &accR }) v->assign((size_t) kAcc, 0.0);
        for (auto* v : { &yL, &yR }) v->assign((size_t) kYRing, 0.0);
        for (auto* v : { &xr, &xi, &yr, &yi, &zr, &zi }) v->assign((size_t) kN, 0.0);
        for (auto* v : { &pA, &pB, &redTmp, &prefix, &prefix2 }) v->assign((size_t) kHalf + 2, 0.0);
        for (auto* v : { &amt, &target }) v->assign((size_t) kHalf + 1, 0.0);
        for (auto& s : spec) s.size();
        for (auto& m : mag) for (auto& v : m) v.assign((size_t) kHalf + 1, 0.0);
        for (auto& a : accRed) for (auto& v : a) v.assign((size_t) kHalf + 1, 0.0);
        for (auto& v : gM) v.assign((size_t) kHalf + 1, 1.0);
        for (auto& v : gS) v.assign((size_t) kHalf + 1, 1.0);
        for (auto& n : state) for (auto& v : n) v.assign((size_t) kHalf + 1, 0.0);
        for (auto& r : regionW) for (auto& v : r) v.assign((size_t) kHalf + 1, 0.0f);
        for (auto& r : regionKey) for (auto& k : r) k = { { -1.0, -1.0, -1.0, -1.0, -1.0 } };
        lowness.resize((size_t) kHalf + 1);
        for (int k = 0; k <= kHalf; ++k) { const double f = std::max(1.0, (double) k * sr / (double) kN); lowness[(size_t) k] = (float) std::clamp(1.0 - std::log2(f / 100.0) / std::log2(40.0), 0.0, 1.0); }
        reset();
        prepared = true;
    }
    void reset() noexcept {
        for (auto* v : { &tl, &tr, &nl, &nr, &scLr, &scRr, &accL, &accR, &yL, &yR }) std::fill(v->begin(), v->end(), 0.0);
        for (auto& n : state) for (auto& v : n) std::fill(v.begin(), v.end(), 0.0);
        for (auto& h : hot) h.fill(false);
        w = 0; hopCount = 0; tmod = 0; wy = 0; scActive = false;
        for (auto& c : curve) c.store(0.0f, std::memory_order_relaxed);
    }

    // live reading for the UI: the size of the cut (or of the boost, for a positive Range) of one stream of one node in dB (>= 0) on 128 log-spaced points 20 Hz .. 20 kHz
    float curveAt(int node, int stream, int i) const noexcept {
        return curve[(size_t) ((std::clamp(node, 0, kNodes - 1) * 2 + std::clamp(stream, 0, 1)) * kCurvePts + std::clamp(i, 0, kCurvePts - 1))].load(std::memory_order_relaxed);
    }

    // audio thread: L / R in place (delayed by kLatency, plus the correction). t* / n* = the Transient / Tonal stream as they reach the output, sc* may be null
    void process(double* L, double* R, const double* tL, const double* tR, const double* nL, const double* nR, const double* scL, const double* scR, int n, const Params& p) noexcept {
        if (!prepared) return;
        par = p; scActive = (scL != nullptr && scR != nullptr);
        needSc = false;
        if (scActive) for (const auto& nd : par.node) if (nd.active && nd.source == 2) { needSc = true; break; }
        for (int i = 0; i < n; ++i) {
            const double ly = std::isfinite(L[i]) ? L[i] : 0.0, ry = std::isfinite(R[i]) ? R[i] : 0.0;
            yL[(size_t) wy] = ly; yR[(size_t) wy] = ry;
            tl[(size_t) w] = std::isfinite(tL[i]) ? tL[i] : 0.0; tr[(size_t) w] = std::isfinite(tR[i]) ? tR[i] : 0.0;
            nl[(size_t) w] = std::isfinite(nL[i]) ? nL[i] : 0.0; nr[(size_t) w] = std::isfinite(nR[i]) ? nR[i] : 0.0;
            scLr[(size_t) w] = (scActive && std::isfinite(scL[i])) ? scL[i] : 0.0; scRr[(size_t) w] = (scActive && std::isfinite(scR[i])) ? scR[i] : 0.0;
            if (++w >= kN) w = 0;
            if (++tmod >= kAcc) tmod = 0;
            if (++hopCount >= kHop) { hopCount = 0; frame(); }
            const int ro = (tmod - 1 - kLatency + 2 * kAcc) % kAcc;
            const int yo = (wy - kLatency + kYRing) & (kYRing - 1);
            L[i] = yL[(size_t) yo] + accL[(size_t) ro]; R[i] = yR[(size_t) yo] + accR[(size_t) ro];
            accL[(size_t) ro] = 0.0; accR[(size_t) ro] = 0.0;
            wy = (wy + 1) & (kYRing - 1);
        }
    }

private:
    struct Spec {
        std::vector<double> Lr, Li, Rr, Ri, Mr, Mi, Sr, Si;
        void size() { for (auto* v : { &Lr, &Li, &Rr, &Ri, &Mr, &Mi, &Sr, &Si }) v->assign((size_t) kHalf + 1, 0.0); }
    };

    static double smooth01(double lo, double hi, double x) noexcept { const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }

    void fft(std::vector<double>& re, std::vector<double>& im) noexcept {
        for (int i = 0; i < kN; ++i) { const int j = rev[(size_t) i]; if (j > i) { std::swap(re[(size_t) i], re[(size_t) j]); std::swap(im[(size_t) i], im[(size_t) j]); } }
        for (int len = 2; len <= kN; len <<= 1) {
            const int half = len >> 1, step = kN / len;
            for (int i = 0; i < kN; i += len) for (int k = 0; k < half; ++k) {
                const double wr = cosT[(size_t) (k * step)], wi = sinT[(size_t) (k * step)];
                const size_t a = (size_t) (i + k), b = a + (size_t) half;
                const double tr2 = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr2; im[b] = im[a] - ti; re[a] += tr2; im[a] += ti;
            }
        }
    }
    // box smoothing in log frequency of v[0..kHalf]; octaves(k) is the full width at bin k. Works on a prefix sum, one pass
    template <typename WidthFn> void smoothLog(std::vector<double>& v, std::vector<double>& pre, WidthFn octaves, int capAbove = 400, int capFrom = 24) noexcept {
        pre[0] = 0.0; for (int k = 0; k <= kHalf; ++k) pre[(size_t) k + 1] = pre[(size_t) k] + v[(size_t) k];
        for (int k = 1; k <= kHalf; ++k) {
            const double bw = octaves(k);
            int hw = (int) std::ceil((double) k * (std::exp2(0.5 * bw) - 1.0)); hw = std::max(1, std::min(hw, k >= capFrom ? capAbove : 400));
            const int lo = std::max(1, k - hw), hi = std::min(kHalf, k + hw);
            v[(size_t) k] = (pre[(size_t) hi + 1] - pre[(size_t) lo]) / (double) (hi - lo + 1);
        }
    }
    // power average over +-hw bins (hw small): keeps the fine structure of the spectrum
    void smoothNarrow(std::vector<double>& v, std::vector<double>& pre, int hw) noexcept {
        pre[0] = 0.0; for (int k = 0; k <= kHalf; ++k) pre[(size_t) k + 1] = pre[(size_t) k] + v[(size_t) k];
        for (int k = 1; k <= kHalf; ++k) { const int lo = std::max(1, k - hw), hi = std::min(kHalf, k + hw); v[(size_t) k] = (pre[(size_t) hi + 1] - pre[(size_t) lo]) / (double) (hi - lo + 1); }
    }
    // packed spectrum (L + iR) -> L, R, Mid, Side
    void unpack(const std::vector<double>& re, const std::vector<double>& im, Spec& s) noexcept {
        for (int k = 0; k <= kHalf; ++k) {
            const int nk = (kN - k) & (kN - 1); const size_t a = (size_t) k, b = (size_t) nk;
            const double lr = 0.5 * (re[a] + re[b]), li = 0.5 * (im[a] - im[b]), rr = 0.5 * (im[a] + im[b]), ri = -0.5 * (re[a] - re[b]);
            s.Lr[a] = lr; s.Li[a] = li; s.Rr[a] = rr; s.Ri[a] = ri;
            s.Mr[a] = 0.5 * (lr + rr); s.Mi[a] = 0.5 * (li + ri); s.Sr[a] = 0.5 * (lr - rr); s.Si[a] = 0.5 * (li - ri);
        }
    }
    // magnitudes, set: 0 Transient, 1 Tonal, 2 both, 3 sidechain; ch: 0 total of L and R, 1 Mid, 2 Side. Computed once per frame when first asked for
    const std::vector<double>& getMag(int set, int ch) noexcept {
        auto& v = mag[(size_t) set][(size_t) ch];
        if (haveMag[(size_t) set][(size_t) ch]) return v;
        haveMag[(size_t) set][(size_t) ch] = true;
        for (int k = 0; k <= kHalf; ++k) {
            const size_t a = (size_t) k; double p = 0.0;
            auto sq = [](double x) { return x * x; };
            if (set == 2) {
                const Spec& T = spec[0]; const Spec& N = spec[1];
                if (ch == 0) p = sq(T.Lr[a] + N.Lr[a]) + sq(T.Li[a] + N.Li[a]) + sq(T.Rr[a] + N.Rr[a]) + sq(T.Ri[a] + N.Ri[a]);
                else if (ch == 1) p = sq(T.Mr[a] + N.Mr[a]) + sq(T.Mi[a] + N.Mi[a]);
                else p = sq(T.Sr[a] + N.Sr[a]) + sq(T.Si[a] + N.Si[a]);
            } else {
                const Spec& S = spec[(size_t) (set == 3 ? 2 : set)];
                if (ch == 0) p = sq(S.Lr[a]) + sq(S.Li[a]) + sq(S.Rr[a]) + sq(S.Ri[a]);
                else if (ch == 1) p = sq(S.Mr[a]) + sq(S.Mi[a]);
                else p = sq(S.Sr[a]) + sq(S.Si[a]);
            }
            v[a] = std::sqrt(p);
        }
        return v;
    }

    // reference level: a full-scale sine gives a bin magnitude of about 0.318 * kN with this window
    static constexpr double kRefDb = 62.3;
    // ceiling of an ordinary peak (0..1 of the Range) and the prominence (dB over the broad shape) from where a peak is treated in full
#ifndef FIDIU_PEAK_CEIL
#define FIDIU_PEAK_CEIL 1.0
#endif
#ifndef FIDIU_FULL_FROM
#define FIDIU_FULL_FROM 26.0
#endif
#ifndef FIDIU_THR0
#define FIDIU_THR0 2.5
#endif
#ifndef FIDIU_LOWCEIL
#define FIDIU_LOWCEIL 0.7
#endif
#ifndef FIDIU_BASSFROM
#define FIDIU_BASSFROM 0.72
#endif
#ifndef FIDIU_BASSTO
#define FIDIU_BASSTO 0.95
#endif
#ifndef FIDIU_LOWBASE
#define FIDIU_LOWBASE 1.0
#endif
#ifndef FIDIU_BUMP
#define FIDIU_BUMP 0.35
#endif
#ifndef FIDIU_BASSDROP
#define FIDIU_BASSDROP 0.0
#endif
#ifndef FIDIU_GLOB
#define FIDIU_GLOB 1.25
#endif
#ifndef FIDIU_GLOB0
#define FIDIU_GLOB0 15.0
#endif
#ifndef FIDIU_GLOBW
#define FIDIU_GLOBW 25.0
#endif
#ifndef FIDIU_GLOBF0
#define FIDIU_GLOBF0 60.0
#endif
#ifndef FIDIU_GLOBF1
#define FIDIU_GLOBF1 200.0
#endif
#ifndef FIDIU_BASE
#define FIDIU_BASE 0.2
#endif
    // part of the Range applied to the whole region (the reference treats the band as a whole, the valleys too, and the peaks on top of that)
    static constexpr double kPeakCeil = FIDIU_PEAK_CEIL, kFullFrom = FIDIU_FULL_FROM, kBase = FIDIU_BASE, kThr0 = FIDIU_THR0, kLowCeil = FIDIU_LOWCEIL, kBassFrom = FIDIU_BASSFROM, kBassTo = FIDIU_BASSTO, kLowBase = FIDIU_LOWBASE, kBump = FIDIU_BUMP, kBassDrop = FIDIU_BASSDROP, kGlob = FIDIU_GLOB, kGlob0 = FIDIU_GLOB0, kGlobW = FIDIU_GLOBW, kGlobF0 = FIDIU_GLOBF0, kAbsLo = FIDIU_ABSLO, kMx = FIDIU_MX, kMxLo = FIDIU_MXLO, kMxHi = FIDIU_MXHI, kAbsHi = FIDIU_ABSHI, kGlobF1 = FIDIU_GLOBF1;

    // amount 0..1 per bin of where this signal should be reduced. B != nullptr: competition with the sidechain
    void amount(const std::vector<double>& A, const std::vector<double>* B, std::vector<double>& out, double d, bool tAuto, double tDb, bool invert = false) noexcept {
        for (int k = 0; k <= kHalf; ++k) pA[(size_t) k] = A[(size_t) k] * A[(size_t) k];
        bool gate = true;
        if (B != nullptr) {
            for (int k = 0; k <= kHalf; ++k) pB[(size_t) k] = (*B)[(size_t) k] * (*B)[(size_t) k];
            smoothLog(pA, prefix, [&](int k) { return (0.55 * lowness[(size_t) k] + 0.14 * (1.0 - lowness[(size_t) k])) * (1.6 - d); });
            smoothLog(pB, prefix, [&](int k) { return (0.55 * lowness[(size_t) k] + 0.14 * (1.0 - lowness[(size_t) k])) * (1.6 - d); });
            double aMax = -300.0, bMax = -300.0;
            for (int k = 1; k <= kHalf; ++k) { pA[(size_t) k] = 10.0 * std::log10(pA[(size_t) k] + 1.0e-20); pB[(size_t) k] = 10.0 * std::log10(pB[(size_t) k] + 1.0e-20); aMax = std::max(aMax, pA[(size_t) k]); bMax = std::max(bMax, pB[(size_t) k]); }
            gate = (aMax - kRefDb > -85.0) && (bMax - kRefDb > -85.0);
            for (int k = 1; k <= kHalf; ++k) {
                if (!gate) { redTmp[(size_t) k] = 0.0; continue; }
                const double c = invert ? std::clamp((pA[(size_t) k] - pB[(size_t) k] + 6.0) / 12.0, 0.0, 1.0) : std::clamp((pB[(size_t) k] - pA[(size_t) k] + 6.0) / 12.0, 0.0, 1.0);
                const double wa = smooth01(-50.0, -20.0, pA[(size_t) k] - aMax), wb = smooth01(-40.0, -15.0, pB[(size_t) k] - bMax);
                redTmp[(size_t) k] = c * wa * wb;
            }
        } else {
            for (int k = 0; k <= kHalf; ++k) pB[(size_t) k] = pA[(size_t) k];
            // narrow shape: only a few bins, so every harmonic of a comb is resolved (a wider window would average a whole period away)
            smoothNarrow(pA, prefix, d < 0.35 ? 2 : 1);
            // the broad shape is averaged in dB (a peak barely lifts it), the narrow one in power
            for (int k = 1; k <= kHalf; ++k) pB[(size_t) k] = 10.0 * std::log10(pB[(size_t) k] + 1.0e-20);
            smoothLog(pB, prefix, [&](int k) { return 1.6 * lowness[(size_t) k] + 0.9 * (1.0 - lowness[(size_t) k]); });
            double aMax = -300.0;
            for (int k = 1; k <= kHalf; ++k) { pA[(size_t) k] = 10.0 * std::log10(pA[(size_t) k] + 1.0e-20); aMax = std::max(aMax, pA[(size_t) k]); }
            gate = (aMax - kRefDb > -85.0);
            // a peak is taken from about 3-5 dB above the broad shape and is treated in full from about 12-15 dB (comb peaks of 12 dB and more are cut completely)
            const double thr = kThr0 + 4.0 * d;
            // the overall level of the spectrum (mean of the narrow levels in dB over 60 Hz - 10 kHz, every octave counts the same): what stands far above it is treated even where it does not stand out locally (a sustained bass note)
            double gRef = 0.0, gW = 0.0;
            for (int k = 5; k <= 850 && k <= kHalf; ++k) { gRef += pA[(size_t) k] / (double) k; gW += 1.0 / (double) k; }
            gRef /= std::max(1.0e-9, gW);
            for (int k = 1; k <= kHalf; ++k) {
                if (!gate) { redTmp[(size_t) k] = 0.0; continue; }
                if (tAuto) {
                    // graded like a compressor with a ratio: the more a peak stands out, the more it is treated (it does not jump to the full Range at 6 dB); a loud broad area adds a little
                    const double prom = pA[(size_t) k] - pB[(size_t) k];
                    // an ordinary peak is treated only up to kPeakCeil of the Range (the reference does not dive to the bottom on every peak); only a very prominent one (a ringing resonance) goes to the full Range
                    // the bass keeps a lower ceiling: its peaks are wide and the reference leaves them nearly alone
                    const double bassW = smooth01(kBassFrom, kBassTo, (double) lowness[(size_t) k]);
                    const double lo2 = std::log2(std::max(1.0, (double) k * sr / (double) kN) / 320.0) / 0.45;
                    const double ceilK = std::clamp(kPeakCeil * (1.0 - kLowCeil * (double) lowness[(size_t) k]) + kBump * std::exp(-lo2 * lo2) - kBassDrop * bassW, 0.05, 1.0);
                    const double c0 = ceilK * std::clamp((prom - thr) / 9.0, 0.0, 1.0) + (1.0 - ceilK) * smooth01(kFullFrom, kFullFrom + 16.0, prom);
                    const double fHz = (double) k * sr / (double) kN;
                    const double cg = std::max(c0, kGlob * smooth01(kGlobF0, kGlobF1, fHz) * smooth01(kGlob0, kGlob0 + kGlobW, pA[(size_t) k] - gRef));
                    // a level not far below the loudest point of the spectrum is treated too (a dense synth: everything within a few tens of dB of the top is above the reference threshold)
                    const double c = std::max(cg, kMx * smooth01(kGlobF0, kGlobF1, fHz) * smooth01(kMxLo, kMxHi, pA[(size_t) k] - aMax));
                    const double broad = 0.12 * smooth01(-30.0, -6.0, pB[(size_t) k] - aMax);
                    redTmp[(size_t) k] = std::min(1.0, kBase * (1.0 - kLowBase * smooth01(kBassFrom, kBassTo, (double) lowness[(size_t) k])) + (1.0 - kBase) * (c + broad * (1.0 - c))) * smooth01(kAbsLo, kAbsHi, pA[(size_t) k] - kRefDb);
                } else {
                    redTmp[(size_t) k] = std::clamp((pA[(size_t) k] - kRefDb - tDb) / 14.0, 0.0, 1.0);
                }
            }
        }
        redTmp[0] = 0.0;
        // at every frequency the cut is kept as narrow as the analysis: it follows each peak instead of one wide trench in the bass (Detail low = a little wider)
        const int fineCap = d < 0.35 ? 2 : 0;
        // widen the peaks first (running maximum over half the smoothing width), then smooth: the cut keeps its depth and gets its width
        for (int k = 1; k <= kHalf; ++k) {
            const double bw = (0.60 * lowness[(size_t) k] + 0.12 * (1.0 - lowness[(size_t) k])) * (1.6 - 1.2 * d);
            int h2 = (int) std::ceil((double) k * (std::exp2(0.25 * bw) - 1.0)); h2 = std::min(h2, fineCap);
            double m = 0.0; for (int j = std::max(1, k - h2); j <= std::min(kHalf, k + h2); ++j) m = std::max(m, redTmp[(size_t) j]);
            pA[(size_t) k] = m;
        }
        for (int k = 1; k <= kHalf; ++k) redTmp[(size_t) k] = pA[(size_t) k];
        smoothLog(redTmp, prefix2, [&](int k) { return (0.60 * lowness[(size_t) k] + 0.12 * (1.0 - lowness[(size_t) k])) * (1.6 - 1.2 * d); }, fineCap + 1, 1);
        for (int k = 0; k <= kHalf; ++k) out[(size_t) k] = std::clamp(redTmp[(size_t) k], 0.0, 1.0);
    }

    void frame() noexcept {
        // anything to do? a node that is on (or still fading out)
        bool any = false;
        for (int ni = 0; ni < kNodes && !any; ++ni) if (par.node[(size_t) ni].active || hot[(size_t) ni][0] || hot[(size_t) ni][1]) any = true;
        if (!any) { for (auto& c : curve) c.store(0.0f, std::memory_order_relaxed); return; }

        int idx = w;
        for (int i = 0; i < kN; ++i) {
            const double wn = win[(size_t) i];
            xr[(size_t) i] = tl[(size_t) idx] * wn; xi[(size_t) i] = tr[(size_t) idx] * wn;
            yr[(size_t) i] = nl[(size_t) idx] * wn; yi[(size_t) i] = nr[(size_t) idx] * wn;
            zr[(size_t) i] = scLr[(size_t) idx] * wn; zi[(size_t) i] = scRr[(size_t) idx] * wn;
            if (++idx >= kN) idx = 0;
        }
        fft(xr, xi); fft(yr, yi); unpack(xr, xi, spec[0]); unpack(yr, yi, spec[1]);
        if (needSc) { fft(zr, zi); unpack(zr, zi, spec[2]); }
        for (auto& h : haveMag) h.fill(false);
        for (auto& a : accRed) for (auto& v : a) std::fill(v.begin(), v.end(), 0.0);

        const double hopSec = (double) kHop / sr;
        bool anyRed = false;
        for (int ni = 0; ni < kNodes; ++ni) {
            const Node& nd = par.node[(size_t) ni];
            for (int s = 0; s < 2; ++s) {
                auto& cur = state[(size_t) ni][(size_t) s];
                const double rg = (double) nd.range[(size_t) s];
                const bool boost = rg > 0.05;
                const double depth = (nd.active && std::abs(rg) > 0.05) ? (boost ? std::min(rg, kMaxBoost) : -rg) : 0.0;
                if (depth > 0.0) lastSgn[(size_t) ni][(size_t) s] = boost ? -1.0 : 1.0;
                const double sgn = lastSgn[(size_t) ni][(size_t) s];
                // the region of this stream, shared by the static gain and the Range (cached while type / frequency / Q / slope / size stay the same)
                const double sg = nd.active ? (double) nd.gain[(size_t) s] : 0.0;
                const double dReg = std::max(depth, std::abs(sg));
                if (dReg > 0.05) {
                    auto& key = regionKey[(size_t) ni][(size_t) s]; auto& rw = regionW[(size_t) ni][(size_t) s];
                    if (key[0] != (double) nd.type || key[1] != (double) nd.freq || key[2] != (double) nd.q || key[3] != (double) nd.slope || key[4] != dReg) {
                        key = { { (double) nd.type, (double) nd.freq, (double) nd.q, (double) nd.slope, dReg } };
                        for (int k = 0; k <= kHalf; ++k) rw[(size_t) k] = (float) regionWeight(nd.type, nd.freq, nd.q, nd.slope, dReg, std::max(1.0, (double) k * sr / (double) kN));
                    }
                }
                // the static gain: a fixed per-bin gain inside the region (positive = boost), added to the same accumulators
                if (std::abs(sg) > 0.05) {
                    const bool sM = (nd.stereo != 2), sS = (nd.stereo != 1);
                    for (int k = 1; k < kHalf; ++k) {
                        const double v = -sg * (double) regionW[(size_t) ni][(size_t) s][(size_t) k];
                        if (sM) accRed[(size_t) s][0][(size_t) k] += v;
                        if (sS) accRed[(size_t) s][1][(size_t) k] += v;
                    }
                    anyRed = true;
                }
                if (depth <= 0.0 && !hot[(size_t) ni][(size_t) s]) { zeroCurve(ni, s); continue; }
                if (depth > 0.0) {
                    const int ch = nd.stereo == 1 ? 1 : (nd.stereo == 2 ? 2 : 0);
                    const double d = std::clamp((double) nd.detail, 0.0, 1.0);
                    const bool ext = (nd.source == 2);
                    if (ext && !needSc) { std::fill(target.begin(), target.end(), 0.0); }
                    else {
                        const int set = (nd.source == 1) ? s : 2;
                        if (ext) amount(getMag(2, ch), &getMag(3, ch), amt, d, true, 0.0, boost);
                        else amount(getMag(set, ch), nullptr, amt, d, nd.threshAuto[(size_t) s], (double) nd.threshDb[(size_t) s]);
                        for (int k = 0; k <= kHalf; ++k) target[(size_t) k] = depth * (double) regionW[(size_t) ni][(size_t) s][(size_t) k] * amt[(size_t) k];
                    }
                } else std::fill(target.begin(), target.end(), 0.0);
                // time smoothing: attack faster in the highs, release a little slower in the bass
                bool alive = false;
                for (int k = 1; k < kHalf; ++k) {
                    const double lw = (double) lowness[(size_t) k];
                    const double attMs = nd.attAuto[(size_t) s] ? 3.0 + 9.0 * lw : std::clamp((double) nd.attackMs[(size_t) s], 1.0, 250.0);
                    const double relMs = nd.relAuto[(size_t) s] ? 120.0 * (0.7 + 0.8 * lw) : std::clamp((double) nd.releaseMs[(size_t) s], 5.0, 1500.0) * (0.8 + 0.4 * lw);
                    const double aA = std::exp(-hopSec / (attMs * 0.001)), aR = std::exp(-hopSec / (std::max(1.0, relMs) * 0.001));
                    double& c = cur[(size_t) k];
                    c += (target[(size_t) k] - c) * (1.0 - (target[(size_t) k] > c ? aA : aR));
                    if (c > 0.02) alive = true;
                }
                hot[(size_t) ni][(size_t) s] = alive || depth > 0.0;
                if (!alive && depth <= 0.0) std::fill(cur.begin(), cur.end(), 0.0);
                // accumulate into the stream's Mid / Side reductions
                const bool toM = (nd.stereo != 2), toS = (nd.stereo != 1);
                for (int k = 1; k < kHalf; ++k) {
                    const double c = cur[(size_t) k];
                    if (toM) accRed[(size_t) s][0][(size_t) k] += sgn * c;
                    if (toS) accRed[(size_t) s][1][(size_t) k] += sgn * c;
                }
                if (alive) anyRed = true;
                // display curve of this node and stream: interpolated between the analysis bins (they are ~12 Hz apart in the bass) and lightly smoothed, so the line is not stair-stepped
                {
                    float* dst = tmpCurve.data();
                    for (int i = 0; i < kCurvePts; ++i) {
                        const double f = 20.0 * std::pow(1000.0, (double) i / (double) (kCurvePts - 1));
                        const double kf = std::clamp(f * (double) kN / sr, 1.0, (double) kHalf - 2.0); const int k0 = (int) kf; const double fr = kf - (double) k0;
                        dst[i] = (float) (cur[(size_t) k0] * (1.0 - fr) + cur[(size_t) (k0 + 1)] * fr);
                    }
                    for (int pass = 0; pass < 1; ++pass) {
                        float prev = dst[0];
                        for (int i = 1; i < kCurvePts - 1; ++i) { const float cv = dst[i]; dst[i] = 0.25f * prev + 0.5f * cv + 0.25f * dst[i + 1]; prev = cv; }
                    }
                    for (int i = 0; i < kCurvePts; ++i) curve[(size_t) ((ni * 2 + s) * kCurvePts + i)].store(dst[i], std::memory_order_relaxed);
                }
            }
        }
        if (!anyRed) return;

        // linear gains per stream, then the correction = what each stream loses
        for (int s = 0; s < 2; ++s) for (int k = 0; k <= kHalf; ++k) {
            const bool edge = (k == 0 || k == kHalf);
            gM[(size_t) s][(size_t) k] = edge ? 1.0 : std::pow(10.0, -std::clamp(accRed[(size_t) s][0][(size_t) k], -60.0, 36.0) / 20.0);
            gS[(size_t) s][(size_t) k] = edge ? 1.0 : std::pow(10.0, -std::clamp(accRed[(size_t) s][1][(size_t) k], -60.0, 36.0) / 20.0);
        }
        for (int k = 0; k <= kHalf; ++k) {
            const size_t a = (size_t) k;
            const double tm = gM[0][a] - 1.0, nm = gM[1][a] - 1.0, ts = gS[0][a] - 1.0, ns = gS[1][a] - 1.0;
            const double cMr = spec[0].Mr[a] * tm + spec[1].Mr[a] * nm, cMi = spec[0].Mi[a] * tm + spec[1].Mi[a] * nm;
            const double cSr = spec[0].Sr[a] * ts + spec[1].Sr[a] * ns, cSi = spec[0].Si[a] * ts + spec[1].Si[a] * ns;
            const double lr = cMr + cSr, li = cMi + cSi, rr = cMr - cSr, ri = cMi - cSi;
            const size_t b = (size_t) ((kN - k) & (kN - 1));
            xr[a] = lr - ri; xi[a] = li + rr;
            if (k != 0 && k != kHalf) { xr[b] = lr + ri; xi[b] = -li + rr; }
        }
        // inverse FFT through the forward one: conjugate in, conjugate out
        for (int i = 0; i < kN; ++i) xi[(size_t) i] = -xi[(size_t) i];
        fft(xr, xi);
        const double scale = 1.0 / ((double) kN * 2.0);
        int o = (tmod - kN + kAcc) % kAcc;
        for (int i = 0; i < kN; ++i) {
            accL[(size_t) o] += xr[(size_t) i] * win[(size_t) i] * scale;
            accR[(size_t) o] += -xi[(size_t) i] * win[(size_t) i] * scale;
            if (++o >= kAcc) o = 0;
        }
    }
    void zeroCurve(int ni, int s) noexcept { for (int i = 0; i < kCurvePts; ++i) curve[(size_t) ((ni * 2 + s) * kCurvePts + i)].store(0.0f, std::memory_order_relaxed); }

    double sr = 48000.0; bool prepared = false, scActive = false, needSc = false; Params par;
    std::vector<double> win, cosT, sinT, tl, tr, nl, nr, scLr, scRr, accL, accR, yL, yR, xr, xi, yr, yi, zr, zi, pA, pB, redTmp, prefix, prefix2, amt, target;
    std::array<Spec, 3> spec;
    std::array<std::array<std::vector<double>, 3>, 4> mag; std::array<std::array<bool, 3>, 4> haveMag{};
    std::array<std::array<std::vector<double>, 2>, 2> accRed;
    std::array<std::array<double, 2>, kNodes> lastSgn{};
    std::array<std::vector<double>, 2> gM, gS;
    std::array<std::array<std::vector<double>, 2>, kNodes> state;
    std::array<std::array<bool, 2>, kNodes> hot{};
    std::array<std::array<std::vector<float>, 2>, kNodes> regionW; std::array<std::array<std::array<double, 5>, 2>, kNodes> regionKey{};
    std::vector<float> lowness; std::vector<int> rev;
    int w = 0, hopCount = 0, tmod = 0, wy = 0;
    std::array<std::atomic<float>, (size_t) kNodes * 2 * kCurvePts> curve{};
    std::array<float, (size_t) kCurvePts> tmpCurve{};
};

}  // namespace fidiu
