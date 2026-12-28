#pragma once
// Spectral Unmask (V3): a per-frequency dynamic cut on the whole signal (STFT, 4096 points, hop 1024).
//
// Two sources decide where to cut:
//  - Sidechain: this track gives way only where the external sidechain is loud at the same frequency
//  - This track: the track's own resonances (narrow peaks above its broad spectral shape) are reduced
// The stereo field is processed as Mid / Side: Stereo = one gain on both channels, Mid, Side, or Both with a balance between the two.
// The width of every cut and the attack / release depend on the frequency: wide and slow in the bass, narrower and faster in the highs.
// Pure C++ (no JUCE). Latency is kLatency samples (reported by the plugin while Spectral is on).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <vector>

namespace fidiu {

class SpectralUnmask {
public:
    static constexpr int kN = 4096, kHop = 1024, kHalf = kN / 2, kLatency = kN, kAcc = 2 * kN, kWeightBins = 118, kCurvePts = 128;

    struct Params {
        bool selfMode = false;      // false = listen to the sidechain, true = this track's own resonances
        int stereo = 0;             // 0 Stereo, 1 Mid, 2 Side, 3 Both
        float balance = 0.0f;       // Both only: -1 = Mid only ... +1 = Side only, 0 = equal
        float depthDb = 6.0f;       // largest cut
        float detail = 0.55f;       // 0..1: broad and gentle ... narrow and selective
        float releaseMs = 120.0f;
        bool bypass = false;        // keeps the delay, no cut
    };

    // message thread
    void prepare(double sampleRate) {
        sr = sampleRate > 8000.0 ? sampleRate : 48000.0;
        win.resize((size_t) kN); for (int i = 0; i < kN; ++i) win[(size_t) i] = std::sin(3.141592653589793 * ((double) i + 0.5) / (double) kN);
        cosT.resize((size_t) kN / 2); sinT.resize((size_t) kN / 2);
        for (int i = 0; i < kN / 2; ++i) { const double a = -6.283185307179586 * (double) i / (double) kN; cosT[(size_t) i] = std::cos(a); sinT[(size_t) i] = std::sin(a); }
        rev.resize((size_t) kN); { int bits = 0; while ((1 << bits) < kN) ++bits; for (int i = 0; i < kN; ++i) { int r = 0; for (int b = 0; b < bits; ++b) if (i & (1 << b)) r |= 1 << (bits - 1 - b); rev[(size_t) i] = r; } }
        for (auto* v : { &inL, &inR, &scLr, &scRr }) v->assign((size_t) kN, 0.0);
        for (auto* v : { &accL, &accR }) v->assign((size_t) kAcc, 0.0);
        for (auto* v : { &xr, &xi, &yr, &yi }) v->assign((size_t) kN, 0.0);
        for (auto* v : { &tmpA, &tmpB, &pA, &pB, &redTmp, &prefix, &prefix2 }) v->assign((size_t) kHalf + 2, 0.0);
        for (auto* v : { &redM, &redS, &curM, &curS }) v->assign((size_t) kHalf + 1, 0.0);
        for (auto* v : { &gMr, &gSr }) v->assign((size_t) kHalf + 1, 1.0);
        Mr.assign((size_t) kHalf + 1, 0.0); Mi = Si = Mr; Sr = Mr; Lr = Mr; Li = Mr; Rr = Mr; Ri = Mr; cMr = Mr; cMi = Mr; cSr = Mr; cSi = Mr;
        octPos.resize((size_t) kHalf + 1); lowness.resize((size_t) kHalf + 1);
        for (int k = 0; k <= kHalf; ++k) {
            const double f = std::max(1.0, (double) k * sr / (double) kN);
            octPos[(size_t) k] = (float) (std::log2(f / 20.0) / std::log2(1000.0));
            lowness[(size_t) k] = (float) std::clamp(1.0 - std::log2(f / 100.0) / std::log2(40.0), 0.0, 1.0);
        }
        reset();
        prepared = true;
    }
    void reset() noexcept {
        for (auto* v : { &inL, &inR, &scLr, &scRr, &accL, &accR, &curM, &curS }) std::fill(v->begin(), v->end(), 0.0);
        w = 0; hopCount = 0; tmod = 0; scActive = false;
        for (auto& c : curve) c.store(0.0f, std::memory_order_relaxed);
        warn.store(0, std::memory_order_relaxed);
    }
    // message thread: weights of where masking is likely (0..1 per log bin, 12 per octave from 20 Hz), from the Analyze step
    void setWeights(const float* w118) {
        const int target = 1 - wIdx.load(std::memory_order_relaxed);
        for (int i = 0; i < kWeightBins; ++i) weights[(size_t) target][(size_t) i] = std::clamp(w118[i], 0.0f, 1.0f);
        wIdx.store(target, std::memory_order_release); hasWeights.store(true, std::memory_order_release);
    }
    void clearWeights() noexcept { hasWeights.store(false, std::memory_order_release); }

    // live reading for the UI: the cut in dB (positive = reduction) on 128 log-spaced points 20 Hz .. 20 kHz
    float curveAt(int i) const noexcept { return curve[(size_t) std::clamp(i, 0, kCurvePts - 1)].load(std::memory_order_relaxed); }
    // 0 = fine, 1 = this track is (nearly) mono, 2 = the sidechain is (nearly) mono
    int monoWarning() const noexcept { return warn.load(std::memory_order_relaxed); }

    // audio thread: in place, latency kLatency. scL / scR may be null (no sidechain)
    void process(double* L, double* R, const double* scL, const double* scR, int n, const Params& p) noexcept {
        if (!prepared) return;
        par = p; scActive = (scL != nullptr && scR != nullptr);
        for (int i = 0; i < n; ++i) {
            inL[(size_t) w] = std::isfinite(L[i]) ? L[i] : 0.0; inR[(size_t) w] = std::isfinite(R[i]) ? R[i] : 0.0;
            scLr[(size_t) w] = (scActive && std::isfinite(scL[i])) ? scL[i] : 0.0; scRr[(size_t) w] = (scActive && std::isfinite(scR[i])) ? scR[i] : 0.0;
            if (++w >= kN) w = 0;
            if (++tmod >= kAcc) tmod = 0;
            if (++hopCount >= kHop) { hopCount = 0; frame(); }
            const int ro = (tmod - 1 - kLatency + 2 * kAcc) % kAcc;
            L[i] = accL[(size_t) ro]; R[i] = accR[(size_t) ro]; accL[(size_t) ro] = 0.0; accR[(size_t) ro] = 0.0;
        }
    }

private:
    static double smooth01(double lo, double hi, double x) noexcept { const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }

    void fft(std::vector<double>& re, std::vector<double>& im) noexcept {
        for (int i = 0; i < kN; ++i) { const int j = rev[(size_t) i]; if (j > i) { std::swap(re[(size_t) i], re[(size_t) j]); std::swap(im[(size_t) i], im[(size_t) j]); } }
        for (int len = 2; len <= kN; len <<= 1) {
            const int half = len >> 1, step = kN / len;
            for (int i = 0; i < kN; i += len) for (int k = 0; k < half; ++k) {
                const double wr = cosT[(size_t) (k * step)], wi = sinT[(size_t) (k * step)];
                const size_t a = (size_t) (i + k), b = a + (size_t) half;
                const double tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
            }
        }
    }

    // box smoothing in log frequency of v[0..kHalf]; octaves(k) is the full width at bin k. Works on a prefix sum, one pass
    template <typename WidthFn> void smoothLog(std::vector<double>& v, std::vector<double>& pre, WidthFn octaves) noexcept {
        pre[0] = 0.0; for (int k = 0; k <= kHalf; ++k) pre[(size_t) k + 1] = pre[(size_t) k] + v[(size_t) k];
        for (int k = 1; k <= kHalf; ++k) {
            const double bw = octaves(k);
            int hw = (int) std::ceil((double) k * (std::exp2(0.5 * bw) - 1.0)); hw = std::max(1, std::min(hw, 400));
            const int lo = std::max(1, k - hw), hi = std::min(kHalf, k + hw);
            v[(size_t) k] = (pre[(size_t) hi + 1] - pre[(size_t) lo]) / (double) (hi - lo + 1);
        }
    }
    double analysisWeight(int k) const noexcept {
        if (!hasWeights.load(std::memory_order_acquire)) return 1.0;
        const auto& wv = weights[(size_t) wIdx.load(std::memory_order_acquire)];
        const double pos = (double) octPos[(size_t) k] * std::log2(1000.0) * 12.0;   // log bins of 1/12 octave from 20 Hz
        const double fi = std::clamp(pos, 0.0, (double) kWeightBins - 1.001); const int i0 = (int) fi; const double fr = fi - (double) i0;
        const double s = (double) wv[(size_t) i0] * (1.0 - fr) + (double) wv[(size_t) i0 + 1] * fr;
        return smooth01(0.10, 0.50, s);
    }

    // magA / magB hold the magnitudes (bins 0..kHalf) of this track and of the sidechain for one channel set; out: reduction in dB (>= 0) before time smoothing
    void reduction(const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& out, bool gateOk) noexcept {
        const double d = par.detail;
        for (int k = 0; k <= kHalf; ++k) { pA[(size_t) k] = A[(size_t) k] * A[(size_t) k]; pB[(size_t) k] = B[(size_t) k] * B[(size_t) k]; }
        if (!par.selfMode) {
            smoothLog(pA, prefix, [&](int k) { return (0.55 * lowness[(size_t) k] + 0.14 * (1.0 - lowness[(size_t) k])) * (1.6 - d); });
            smoothLog(pB, prefix, [&](int k) { return (0.55 * lowness[(size_t) k] + 0.14 * (1.0 - lowness[(size_t) k])) * (1.6 - d); });
            double aMax = -300.0, bMax = -300.0;
            for (int k = 1; k <= kHalf; ++k) { pA[(size_t) k] = 10.0 * std::log10(pA[(size_t) k] + 1.0e-20); pB[(size_t) k] = 10.0 * std::log10(pB[(size_t) k] + 1.0e-20); aMax = std::max(aMax, pA[(size_t) k]); bMax = std::max(bMax, pB[(size_t) k]); }
            for (int k = 1; k <= kHalf; ++k) {
                if (!gateOk) { redTmp[(size_t) k] = 0.0; continue; }
                const double c = std::clamp((pB[(size_t) k] - pA[(size_t) k] + 6.0) / 12.0, 0.0, 1.0);
                const double wa = smooth01(-50.0, -20.0, pA[(size_t) k] - aMax), wb = smooth01(-40.0, -15.0, pB[(size_t) k] - bMax);
                redTmp[(size_t) k] = (double) par.depthDb * c * wa * wb * std::pow(analysisWeight(k), 1.0 + 1.5 * d);
            }
        } else {
            for (int k = 0; k <= kHalf; ++k) pB[(size_t) k] = pA[(size_t) k];
            smoothLog(pA, prefix, [&](int k) { return (0.30 * lowness[(size_t) k] + 0.09 * (1.0 - lowness[(size_t) k])) * (1.6 - d); });
            // the broad shape is averaged in dB (a peak barely lifts it), the narrow one in power
            for (int k = 1; k <= kHalf; ++k) pB[(size_t) k] = 10.0 * std::log10(pB[(size_t) k] + 1.0e-20);
            smoothLog(pB, prefix, [&](int k) { return 1.6 * lowness[(size_t) k] + 0.9 * (1.0 - lowness[(size_t) k]); });
            double aMax = -300.0;
            for (int k = 1; k <= kHalf; ++k) { pA[(size_t) k] = 10.0 * std::log10(pA[(size_t) k] + 1.0e-20); aMax = std::max(aMax, pA[(size_t) k]); }
            const double thr = 3.0 + 6.0 * d;
            for (int k = 1; k <= kHalf; ++k) {
                if (!gateOk) { redTmp[(size_t) k] = 0.0; continue; }
                const double c = std::clamp((pA[(size_t) k] - pB[(size_t) k] - thr) / 6.0, 0.0, 1.0);
                const double wa = smooth01(-50.0, -20.0, pA[(size_t) k] - aMax);
                redTmp[(size_t) k] = (double) par.depthDb * c * wa;
            }
        }
        redTmp[0] = 0.0;
        // widen the peaks first (running maximum over half the smoothing width), then smooth: the cut keeps its depth and gets its width
        for (int k = 1; k <= kHalf; ++k) {
            const double bw = (0.60 * lowness[(size_t) k] + 0.12 * (1.0 - lowness[(size_t) k])) * (1.6 - 1.2 * d);
            int h2 = (int) std::ceil((double) k * (std::exp2(0.25 * bw) - 1.0)); h2 = std::max(1, std::min(h2, 200));
            double m = 0.0; for (int j = std::max(1, k - h2); j <= std::min(kHalf, k + h2); ++j) m = std::max(m, redTmp[(size_t) j]);
            pA[(size_t) k] = m;
        }
        for (int k = 1; k <= kHalf; ++k) redTmp[(size_t) k] = pA[(size_t) k];
        smoothLog(redTmp, prefix2, [&](int k) { return (0.60 * lowness[(size_t) k] + 0.12 * (1.0 - lowness[(size_t) k])) * (1.6 - 1.2 * d); });
        for (int k = 0; k <= kHalf; ++k) out[(size_t) k] = std::clamp(redTmp[(size_t) k], 0.0, (double) par.depthDb);
    }

    void frame() noexcept {
        // gather the last kN samples, oldest first, windowed; this track packed as L + iR, the sidechain the same
        int idx = w; double eL = 0, eR = 0, eMid = 0, eSide = 0, sMid = 0, sSide = 0, eSc = 0;
        for (int i = 0; i < kN; ++i) {
            const double a = inL[(size_t) idx], b = inR[(size_t) idx], c = scLr[(size_t) idx], e = scRr[(size_t) idx];
            eL += a * a; eR += b * b; eMid += 0.25 * (a + b) * (a + b); eSide += 0.25 * (a - b) * (a - b);
            sMid += 0.25 * (c + e) * (c + e); sSide += 0.25 * (c - e) * (c - e); eSc += c * c + e * e;
            xr[(size_t) i] = a * win[(size_t) i]; xi[(size_t) i] = b * win[(size_t) i];
            yr[(size_t) i] = c * win[(size_t) i]; yi[(size_t) i] = e * win[(size_t) i];
            if (++idx >= kN) idx = 0;
        }
        const double thrE = 1.0e-8 * (double) kN;   // about -80 dBFS RMS
        const bool thisOk = (eL + eR) > 2.0 * thrE, scOk = scActive && eSc > 2.0 * thrE;
        warn.store(((par.stereo == 2 || par.stereo == 3) && eSide < 1.0e-6 * std::max(eMid, 1.0e-20)) ? 1 : (((par.stereo == 2 || par.stereo == 3) && !par.selfMode && scOk && sSide < 1.0e-6 * std::max(sMid, 1.0e-20)) ? 2 : 0), std::memory_order_relaxed);
        fft(xr, xi);
        const bool needSc = !par.selfMode;
        if (needSc) fft(yr, yi);
        // split the packed spectra into L, R and then Mid, Side
        for (int k = 0; k <= kHalf; ++k) {
            const int nk = (kN - k) & (kN - 1); const size_t a = (size_t) k, b = (size_t) nk;
            const double lr = 0.5 * (xr[a] + xr[b]), li = 0.5 * (xi[a] - xi[b]), rr = 0.5 * (xi[a] + xi[b]), ri = -0.5 * (xr[a] - xr[b]);
            Lr[a] = lr; Li[a] = li; Rr[a] = rr; Ri[a] = ri;
            Mr[a] = 0.5 * (lr + rr); Mi[a] = 0.5 * (li + ri); Sr[a] = 0.5 * (lr - rr); Si[a] = 0.5 * (li - ri);
        }
        // magnitudes for the analysis
        auto fillMag = [&](std::vector<double>& dst, const std::vector<double>& re, const std::vector<double>& im) { for (int k = 0; k <= kHalf; ++k) dst[(size_t) k] = std::sqrt(re[(size_t) k] * re[(size_t) k] + im[(size_t) k] * im[(size_t) k]); };
        // sidechain Mid / Side spectra (scratch arrays cMr .. cSi)
        if (needSc) {
            for (int k = 0; k <= kHalf; ++k) {
                const int nk = (kN - k) & (kN - 1); const size_t a = (size_t) k, b = (size_t) nk;
                const double lr = 0.5 * (yr[a] + yr[b]), li = 0.5 * (yi[a] - yi[b]), rr = 0.5 * (yi[a] + yi[b]), ri = -0.5 * (yr[a] - yr[b]);
                cMr[a] = 0.5 * (lr + rr); cMi[a] = 0.5 * (li + ri); cSr[a] = 0.5 * (lr - rr); cSi[a] = 0.5 * (li - ri);
            }
        }
        std::fill(redM.begin(), redM.end(), 0.0); std::fill(redS.begin(), redS.end(), 0.0);
        std::vector<double>& A = tmpA; std::vector<double>& B = tmpB;
        const bool gate = par.selfMode ? thisOk : (thisOk && scOk);
        if (par.stereo == 0) {
            // one gain on both channels: detection on the total power of L and R
            for (int k = 0; k <= kHalf; ++k) { A[(size_t) k] = std::sqrt(Lr[(size_t) k] * Lr[(size_t) k] + Li[(size_t) k] * Li[(size_t) k] + Rr[(size_t) k] * Rr[(size_t) k] + Ri[(size_t) k] * Ri[(size_t) k]);
                B[(size_t) k] = needSc ? std::sqrt(cMr[(size_t) k] * cMr[(size_t) k] + cMi[(size_t) k] * cMi[(size_t) k] + cSr[(size_t) k] * cSr[(size_t) k] + cSi[(size_t) k] * cSi[(size_t) k]) : 0.0; }
            reduction(A, B, redM, gate);
            redS = redM;
        } else {
            if (par.stereo != 2) {
                fillMag(A, Mr, Mi); if (needSc) fillMag(B, cMr, cMi); else std::fill(B.begin(), B.end(), 0.0);
                reduction(A, B, redM, gate);
            }
            if (par.stereo != 1) {
                fillMag(A, Sr, Si); if (needSc) fillMag(B, cSr, cSi); else std::fill(B.begin(), B.end(), 0.0);
                reduction(A, B, redS, gate);
            }
            if (par.stereo == 3) {
                const double b = std::clamp((double) par.balance, -1.0, 1.0);
                const double wm = b > 0.0 ? 1.0 - b : 1.0, ws = b < 0.0 ? 1.0 + b : 1.0;
                for (int k = 0; k <= kHalf; ++k) { redM[(size_t) k] *= wm; redS[(size_t) k] *= ws; }
            }
        }
        if (par.bypass) { std::fill(redM.begin(), redM.end(), 0.0); std::fill(redS.begin(), redS.end(), 0.0); }
        // time smoothing: attack faster in the highs, release a little slower in the bass
        const double hopSec = (double) kHop / sr;
        for (int k = 1; k < kHalf; ++k) {
            const double lw = (double) lowness[(size_t) k];
            const double attMs = 3.0 + 9.0 * lw, relMs = (double) par.releaseMs * (0.7 + 0.8 * lw);
            const double aA = std::exp(-hopSec / (attMs * 0.001)), aR = std::exp(-hopSec / (std::max(1.0, relMs) * 0.001));
            double& cm = curM[(size_t) k]; double& cs = curS[(size_t) k];
            cm += (redM[(size_t) k] - cm) * (1.0 - (redM[(size_t) k] > cm ? aA : aR));
            cs += (redS[(size_t) k] - cs) * (1.0 - (redS[(size_t) k] > cs ? aA : aR));
        }
        // gains (linear). Stereo: the same gain on Mid and Side
        for (int k = 0; k <= kHalf; ++k) {
            const double dm = (k == 0 || k == kHalf) ? 0.0 : curM[(size_t) k], ds = (k == 0 || k == kHalf) ? 0.0 : (par.stereo == 0 ? curM[(size_t) k] : curS[(size_t) k]);
            gMr[(size_t) k] = std::pow(10.0, -dm / 20.0); gSr[(size_t) k] = std::pow(10.0, -ds / 20.0);
        }
        // display curve
        for (int i = 0; i < kCurvePts; ++i) {
            const double f = 20.0 * std::pow(1000.0, (double) i / (double) (kCurvePts - 1));
            const int k = std::clamp((int) std::lround(f * (double) kN / sr), 1, kHalf - 1);
            const double v = par.stereo == 2 ? curS[(size_t) k] : (par.stereo == 3 ? std::max(curM[(size_t) k], curS[(size_t) k]) : curM[(size_t) k]);
            curve[(size_t) i].store((float) v, std::memory_order_relaxed);
        }
        // rebuild L', R' = M' + S', M' - S', pack as L' + iR' with Hermitian symmetry and go back
        for (int k = 0; k <= kHalf; ++k) {
            const double mr = Mr[(size_t) k] * gMr[(size_t) k], mi = Mi[(size_t) k] * gMr[(size_t) k], sr2 = Sr[(size_t) k] * gSr[(size_t) k], si = Si[(size_t) k] * gSr[(size_t) k];
            const double lr = mr + sr2, li = mi + si, rr = mr - sr2, ri = mi - si;
            const size_t a = (size_t) k, b = (size_t) ((kN - k) & (kN - 1));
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

    double sr = 48000.0; bool prepared = false, scActive = false; Params par;
    std::vector<double> win, cosT, sinT, inL, inR, scLr, scRr, accL, accR, xr, xi, yr, yi, pA, pB, redTmp, prefix, prefix2, redM, redS, curM, curS, gMr, gSr;
    std::vector<double> Mr, Mi, Sr, Si, Lr, Li, Rr, Ri, cMr, cMi, cSr, cSi, tmpA, tmpB;
    std::vector<float> octPos, lowness; std::vector<int> rev;
    int w = 0, hopCount = 0, tmod = 0;
    std::array<std::array<float, kWeightBins>, 2> weights{}; std::atomic<int> wIdx{ 0 }; std::atomic<bool> hasWeights{ false };
    std::array<std::atomic<float>, kCurvePts> curve{}; std::atomic<int> warn{ 0 };
};

}  // namespace fidiu
