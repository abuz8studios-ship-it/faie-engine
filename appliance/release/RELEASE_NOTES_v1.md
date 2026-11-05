# FAIE2 v1.0 — one-click local brain (Qwen3.8-Flash-Next on your GPUs)

FAIE2 is a from-scratch CUDA inference engine for Qwen3.8-Flash-Next,
served through an OpenAI-compatible endpoint with a built-in Studio.
This release is the appliance shell: installer, launcher, watchdog,
model manager, console. The engine DLL is a prebuilt binary; shell
code is MIT (see LICENSE).

## Install

1. You need: Windows 10/11 x64, NVIDIA driver, two RTX 5090-class GPUs
   (one works, slower), ~128 GB RAM, ~120 GB free disk for weights.
2. Run the installer (or unzip the portable). First launch opens the
   model wizard: it scans YOUR disks first and fetches only what's
   missing from Hugging Face (Qwen weights, Apache-2.0, theirs).
3. Open the console, press Start, chat. Any OpenAI client plugs into
   `http://127.0.0.1:8310/v1`.

Windows SmartScreen: v1.0 is unsigned ("More info → Run anyway").
Signed builds follow via Azure Trusted Signing.

## Verify

Every file is pinned in `checksums.sha256` (in the zip and below).
The exit test (`appliance/exit_test.ps1`) proves a fresh-folder,
stripped-PATH install boots and answers; its log ships in the release.

## Honest limits (v1.0)

- One request decodes at a time (continuous batching = v1.1).
- Two Qwen3.8 models on RTX 5090-class cards; nothing else yet.
- Loopback only, no auth (LAN + auth = v1.1).

Measured numbers for this build are in `manifest.json` + the Studio
Bench tab — re-run them, don't take our word.
