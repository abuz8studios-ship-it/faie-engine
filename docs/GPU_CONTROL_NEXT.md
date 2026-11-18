# FAIE continuation requirements

- Extend beyond the now-verified two original FAIE27B workers: validate different
  models, longer contexts and smaller per-model budgets, with independent ports
  and repeatable generation/stop/reload gates.
- Add agent-aware bounded queues, priorities, cancellation and actual per-worker
  memory ownership telemetry; many agents should share model servers.
- Benchmark CUDA peer capability and pinned-host transfer fallback before choosing
  cross-card model partitioning; topology reports alone are not a bandwidth test.
- Add explicit owner-reviewed remember/correct/learn operations with provenance,
  checkpoint rollback and fixed-budget interference evaluation.
- Learn Arabic root/pattern/sense representations on validated unseen composition
  splits; preserve originals, ambiguity and non-triliteral roots.
- Add source-grounded document workspaces and text/speech/vision/video adapters;
  represent relationships between modalities without claiming new modality engines.
- Evaluate adaptive scheduling and geometric representations with frozen baselines;
  promote improvements only after correctness/quality/resource gates.
- Complete the independent native model generation path described in the main
  project FINISH.md; this desktop milestone does not supersede that finish line.
- Package signed installation and rollback updates after local functionality gates.
