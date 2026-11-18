FINISH LINE: Open FAIE Studio in one action, inspect live telemetry for both GPUs, and independently start/stop only registered controller-owned workers with tested admission and process ownership.
TARGET: Private Windows portable desktop launcher and integrated FAIE Studio GPU control center.
CORE FLOW: Open Studio -> inspect both GPUs -> inspect a registered profile and admission reason -> start/stop an owned worker -> keep existing model services untouched.
MONEY PATH: n/a; no spending, cloud deployment or external publication.
OUT OF SCOPE: Driver replacement, unsupported peer access, enforced hardware VRAM partitions, freeing unknown processes, model downloads, complete native generation, unmeasured auto-optimization, new vision/video/speech engines, public release/signing/update service.
ACCEPTANCE: Two passing backend gates; production TypeScript/Vite build; real controller CPU-child lifecycle through HTTP; browser inspection of the production app against live telemetry; packaged launcher opens it.
MODEL GATE: Existing GPU memory is nearly full. Model launch presets must remain disabled until their independent placement and peak budget are validated. CPU-worker gates validate control mechanics, not GPU inference isolation.
CONTINUATION: The broader FINISH.md objective remains in force. This is the first product milestone, not a declaration that the whole engine is complete.

LOCAL GATE STATUS: VERIFIED. 43software checks twice; 13real hardware checks twice (runs3/4); actual packaged UI start/chat/recall/stop/reload passed. Two native27B profiles enabled. Full engine and signed public-release gates remain incomplete.
