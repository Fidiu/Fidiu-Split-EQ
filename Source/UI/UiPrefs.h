#pragma once
// Per-user UI preferences (language, GPU on/off, analyzer options). Stored next to the processor settings.
#include <juce_core/juce_core.h>
#include <juce_data_structures/juce_data_structures.h>

namespace fidiu::ui {

struct UiPrefs {
    bool ro = false;            // Romanian UI
    bool gpu = false;           // OpenGL hardware rendering (opt-in: CPU rendering is the safe default next to other plugins' GL contexts)
    bool gpuAutoOff = false;    // the GPU was switched off by the plug-in itself after a problem; stays off until the user turns it on again in Analyzer > Render
    bool anPre = true, anPost = true, anSC = false;
    bool grabOn = true;         // Spectrum Grab enabled
    bool showT = true, showN = true;
    bool piano = false;
    bool reducedAnim = false;   // 'Reduced animations': no live gain-reduction animation (node arcs, dynamic ribbons), no cursor glow, coarser spectrum
    bool freeze = false;
    bool anPeak = false;        // peak-hold line on the main analyzer curve (hold 1.8 s, then falls 20 dB/s)
    float tilt = 4.5f;          // analyzer tilt dB/oct
    int uiScalePct = 0;         // interface scale: 0 = Auto (from the display's usable height), else 100..200 %
    bool autoRange = true;      // Auto-Adjust Display Range (the reference): a fixed range expands while a band goes past it
    int rangeMode = 3;          // default 12 dB like the reference; 0 auto, 1 3dB, 2 6dB, 3 12dB, 4 30dB

    static juce::File file() {
        auto dir = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                       .getChildFile("Fidiu Audio").getChildFile("Fidiu Split EQ");
        if (!dir.exists()) dir.createDirectory();
        return dir.getChildFile("ui_v204.xml");
    }
    void load() {
        std::unique_ptr<juce::XmlElement> x(juce::XmlDocument::parse(file()));
        if (!x || !x->hasTagName("FidiuUi")) return;
        ro = x->getBoolAttribute("ro", ro);       gpu = x->getBoolAttribute("gpu", gpu); gpuAutoOff = x->getBoolAttribute("gpuAutoOff", gpuAutoOff);
        anPre = x->getBoolAttribute("anPre", anPre); anPost = x->getBoolAttribute("anPost", anPost); anSC = x->getBoolAttribute("anSC", anSC);
        grabOn = x->getBoolAttribute("grab", grabOn); anPeak = x->getBoolAttribute("peak", anPeak); piano = x->getBoolAttribute("piano", piano); reducedAnim = x->getBoolAttribute("reducedAnim", reducedAnim);
        tilt = (float) juce::jlimit(0.0, 9.0, x->getDoubleAttribute("tilt", tilt));
        rangeMode = juce::jlimit(0, 4, x->getIntAttribute("range", rangeMode)); autoRange = x->getBoolAttribute("autoRange", autoRange);
        uiScalePct = x->getIntAttribute("uiScalePct", uiScalePct); if (uiScalePct != 0) uiScalePct = juce::jlimit(100, 200, uiScalePct);
    }
    void save() const {
        juce::XmlElement x("FidiuUi");
        x.setAttribute("ro", ro); x.setAttribute("gpu", gpu); x.setAttribute("gpuAutoOff", gpuAutoOff); x.setAttribute("anPre", anPre); x.setAttribute("anPost", anPost);
        x.setAttribute("anSC", anSC); x.setAttribute("grab", grabOn); x.setAttribute("peak", anPeak); x.setAttribute("piano", piano); x.setAttribute("reducedAnim", reducedAnim);
        x.setAttribute("tilt", (double) tilt); x.setAttribute("range", rangeMode); x.setAttribute("autoRange", autoRange); x.setAttribute("uiScalePct", uiScalePct);
        x.writeTo(file());
    }
};

// OpenGL crash sentinel. A small marker file is written right before an OpenGL context is attached to the editor and is removed
// once the renderer has produced healthy frames for a few seconds. While it exists, it is refreshed every ~2 s (heartbeat) with
// the id of this host process and the time. If the host dies in between (driver / DPI / window-hierarchy problems), the heartbeat
// stops: at the next start a marker from ANOTHER process whose last heartbeat is older than 6 s means the previous session crashed,
// and GPU drawing is switched off for good (until the user turns it on again). A marker of this same process, or one that is still
// beating (another live host), is ignored. There is no fixed waiting time any more, so a quick restart after a crash is caught too.
struct GlGuard {
    static juce::File file() { return UiPrefs::file().getSiblingFile("gl_init.guard"); }
    static juce::int64 sessionId() { static const juce::int64 id = juce::Random::getSystemRandom().nextInt64(); return id; }
    static void beat() { const auto f = file(); f.replaceWithText(juce::String(sessionId()) + "\n" + juce::String(juce::Time::currentTimeMillis())); }
    static bool crashedLastTime() {
        const auto f = file(); if (!f.existsAsFile()) return false;
        const auto lines = juce::StringArray::fromLines(f.loadFileAsString());
        if (lines.size() >= 2) {
            if (lines[0].getLargeIntValue() == sessionId()) return false;
            return (juce::Time::currentTimeMillis() - lines[1].getLargeIntValue()) > 6000;
        }
        return (juce::Time::getCurrentTime() - f.getLastModificationTime()).inSeconds() > 20.0;
    }
    static void arm() { beat(); }
    static void disarm() { const auto f = file(); if (f.existsAsFile()) f.deleteFile(); }
};

inline UiPrefs& prefs() {
    // never destroyed (see fonts()): avoids unload-time destruction order problems when several plugin DLLs live in one host
    static UiPrefs& p = *[] { auto* q = new UiPrefs(); q->load(); return q; }();
    return p;
}

// Inline translation helper: English / Romanian (UTF-8 literals).
inline juce::String tr(const char* en, const char* ro) { return juce::String::fromUTF8(prefs().ro ? ro : en); }

} // namespace fidiu::ui
