# Fidiu Split EQ V3.0.0 (VST3 + Windows Installer)

64-bit double-precision Transient / Tonal Dynamic Equalizer built with **JUCE 8** and **C++20**, featuring the full Fidiu Dark Studio GUI (interactive FFT + Masking plot, 8 dynamic bands with targeted stereo & 6-mode sidechain, Source Tuning with 7 new source models, Pre/Post Global Dynamics, 300 factory presets, A/B compare, RO/EN switch, and 3-second bilingual tooltips).

## Windows Installer (Common Files\VST3)
- Script: `installer/FidiuSplitEQ_Setup.iss` (Inno Setup 6 + bundled `installer/Languages/Romanian.isl`)
- Destination: `C:\Program Files\Common Files\VST3\Fidiu Split EQ.vst3`
- Built automatically by GitHub Actions on `windows-latest` as `Fidiu-Split-EQ-V3.0.0-Windows-Setup.exe`


## V3.0.0 - what's new
- **Unmask** (external sidechain): Nodes mode places dynamic bands where another track masks this one; Spectral mode cuts per frequency on the whole signal. Respects manual adjustments, live Max bands.
- **Spectral nodes**: a band can be switched to Spectral (Broadband | In-Band | Spectral). It cuts live, per frequency, only inside its own region (Freq + Q); the two gains become the Ranges of the Transient and Tonal streams; Detail sets selectivity. Adds latency while at least one node is Spectral.
- **Spectral detection** (Auto threshold, source All by default): finds peaks and sustained loud regions per frequency, at any width of the node (Q down to 0.03); tuned against measurements on bass and synth material.
- **Pitch Follow**: a band follows the note that is playing (with harmonics and limits).
- **GPU safety**: stricter check at every start; at the first sign of trouble the GPU switches itself off until you choose it again in Analyzer > Render.
- Linear-Phase warning, new per-band parameters appended (old projects load unchanged).

## V2.2.1 - what's new
- Bottom bar, right side: two groups `[Bypass | Bypass all | 1:1]` and `[Delta | Listen]`. New **Bypass** = this instance only (not saved with the project, delay-compensated in Linear Phase). **1:1** (Level Match) applies to both bypasses. Mini LEDs; while Delta is on, the Listen button and the bar turn red, and a toast shows when the editor opens with Delta on. Shortcuts D, B, Shift+B (if the host passes the keys).
- Smart Analyze: **Dynamic corrections** (violet; Normal and Deep only): a band that compresses one stream (Tonal or Transient) only on level peaks, with Auto threshold and attack / release by zone, for sibilance, boom and harshness that is fine on average but jumps. Per-stream statistics are captured for it.
- Security hardening: fixed installer folder (uninstall can no longer wipe a chosen folder), least-privilege workflow token, safe preset names (Windows device names, length), atomic preset save, size caps for presets / settings / project state, Control Flow Guard.
- Listen window: large Output ring (100 px) with a big dB value; Transient / Tonal stacked beside it.

## V2.2.0 - what's new
- **Smart Analyze rebuilt**: it now measures the spectrum over time (median levels, loud parts count more), compares it with a target curve for the detected source and builds a plan from the problems it actually finds: narrow steady resonances, broad tonal imbalances, rumble, too wide bass (mono bass on Side), Transient / Tonal balance and dynamics. Every correction is verified against the measurement and listed with its numbers and an on/off switch. Up to 12 bands (1-12) are used; a clean sound gets few corrections or none.
- **Listening modes**: Rapid (fixed window), Normal (stops by itself when the result is stable, ~6-30 s), Deep (~15-60 s). A Stability bar replaces the plain timer.
- **Source detection** with confidence: top-3 candidates (similar profiles merged), "Unclear source" below 60 % (neutral target, only safe cuts), limited-master detection (gentle mode). New features: spectral flux, peakiness, peak level.
- **Style** (Neutral / Bright / Warm), **Save as preset** ("Smart - <source>"), graph of measured / target / result.
- Cross-instance unmasking now writes bands 21-22 of the other instances (bands 1-12 belong to the plan).
- Help updated (EN + RO); version 2.2.0.

## V2.1.0 - what's new

- New factory preset library: 16 genres (EDM, Techno & Bass, Drum & Bass, Dubstep & Future Bass, Trance, Afro & Amapiano, Hip-Hop & Trap, R&B & Soul, Pop, Reggaeton & Latin, Rock & Metal, Acoustic & Jazz, Lo-fi & Chill, Synthwave, Cinematic, Romanian Music), each with three Master and three Mix Bus presets plus the instruments of the genre; categories 808, Fix and Spoken Voice. Every preset is written for its job. Projects saved with an older version keep their sound; their preset name shows as *Default (modified).
- The windows of the bottom bar (Source, Analyzer, Global Dynamics, Listen) preview on hover and stay open once you act in them, until their own button is clicked.
- Source / Smart Analyze: the menus are labelled (Separator profile, Analyze as), "Master" became "General", "Full Mix / Master" became "Full mix (master bus)", the status line shows which separator profile Analyze chose, and the Help explains every control.

## V2.0.4 - new interface

- New "Pro Studio" theme (default), floating band panel, popovers, Spectrum Grab, EQ Sketch, piano display.
- GPU-accelerated display (OpenGL via `juce_opengl`) with automatic CPU fallback; toggle with the GPU chip.
- Help includes a separate **Mix & Mastering** category with concrete use cases (EN/RO).
- Audio processing (`Source/DSP`, `PluginProcessor`) is unchanged from V1.0.3.
- Legacy V1.x theme indices (0-27) are mapped to Pro Studio on load.
- Build: push to GitHub; the workflow builds VST3 for Windows/macOS/Linux and the Windows installer.
  Linux build deps: ALSA, freetype, fontconfig, X11 dev packages and `libgl1-mesa-dev` (see the workflow).

### Processing modes (new in V2.0.4)

| Mode | Latency | Description |
|---|---|---|
| Zero Latency | 0 | classic IIR filters |
| Natural Phase | 0 | analog-matched (cramping-free) IIR, minimum phase |
| Linear Phase | 1791 samples (reported to the host) | symmetric FIR built every few ms from the exact band responses (all filter types, slopes, Mid/Side/Left/Right, live dynamics), 64-bit partitioned FFT convolution, cross-faded kernel updates |

Band dynamics detection keeps running on the un-delayed signal (acts as look-ahead in Linear Phase). Pan/Width band targeting is treated as Stereo in Linear Phase. Mode switches fade over 10 ms. The plug-in starts flat (no bands, GPU on).
