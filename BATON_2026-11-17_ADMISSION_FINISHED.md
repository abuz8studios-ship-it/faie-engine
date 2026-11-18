# FAIE admission closeout — 2026-11-17

Read the unchanged main FINISH.md before claiming project completion. The admission optimization and local package closeout are complete; original native model generation, Arabic-first training, general learning and modalities are NOT complete.

Runtime package remains C:\Users\wirec\Documents\Codex\2026-11-16\re\outputs\FAIE-Studio. Owning source is E:\ABU\FAIE2. Sidecar8340 uses backlog128; both owner profiles explicitly use50ms batch collection,8lanes/2048context. Up to30ms additional underfilled-batch collection latency relative to prior20ms. Existing DeepSeek defaults remain paused, not redirected. Scheduled task restrictions and prior rollback cautions in BATON_2026-11-17_GPU_AND_COMPARISON.md remain relevant.

Last live owned workers: [{"profile_id": "faie27b-gpu1", "state": "running", "pid": 43040, "endpoint_port": 8332}, {"profile_id": "faie27b-gpu0", "state": "running", "pid": 41320, "endpoint_port": 8331}]. Health/queues0 verified at closeout; recheck current ownership before acting. Do not trust these PIDs later.

Results: controlled temporary backlog-only crossover27.38% mean gain; real final dualGPU767.21/761.14e2e output tok/s on fixed335input/512output workload. Backlog-only reload regression576.87/575.45 preserved, resolved for tested burst by50ms profile window. Mixed contexts296–1848 tokens, all32concurrent results equal to their own perGPU isolated references across2repeats. No task-quality or weight-learning claim.

Final artifacts: C:\Users\wirec\Documents\Codex\2026-11-17\files-pasted-by-the-user-faie\outputs. Canonical archive FAIE-Studio-0.1.0-verified-Windows.zip;25declared files plus manifest, exact allowlist/hash verification, extracted HTTP18/18twice. Earlier ZIPs are historical; they included unmanifested cache files. Read FAIE_OPTIMIZATION_REPORT.md, COMPLETION_RECEIPT.md, FINAL_PACKAGE_VERIFICATION.json and mixed_context_gate_v2/result.json. Original failed context/admission receipts retained; do not overwrite frozen baseline or repeat old gates without a reason.

Exact rollback backups: this chat work/backlog_backup holds original two server copies/manifest; work/window20_backup holds original profile copies; work/closeout_backup holds prior package docs/manifest/RESUME. Stop owned workers through Studio before replacing runtime files. Preserve unrelated dirty main/beccd5c work. No commit/push authorized/performed.

Next main-engine action: read BATON_2026-11-16_NUMERICAL_RESEARCH.md and BATON_2026-11-16_NATIVE_FIRST_LAYER.md for original native layer0 boundary and numerical evidence, then inspect actual source/provenance before implementing the next native generation slice. Semantic learning is separate: BATON_2026-11-17_HANDOFF_SEMANTIC.md. Do not describe serving throughput tuning as model learning.
