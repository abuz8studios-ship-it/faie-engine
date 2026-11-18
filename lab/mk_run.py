"""Run mergekit's YAML entry point with one compatibility fix for transformers 5: a passthrough (layer-stacking)
merge changes num_hidden_layers, but the copied config still lists the old per-layer `layer_types`, and transformers 5
refuses to save it. Rebuild layer_types to the new depth (same type as the source, these models use one type)."""
import sys
import transformers

_orig = transformers.PretrainedConfig.save_pretrained


def _save(self, *a, **k):
    lt = getattr(self, "layer_types", None); n = getattr(self, "num_hidden_layers", None)
    if isinstance(lt, list) and n and len(lt) != n:
        kinds = set(lt)
        if len(kinds) != 1:
            raise SystemExit(f"layer_types has mixed kinds {kinds}; refusing to guess a stacked layout")
        object.__setattr__(self, "layer_types", [lt[0]] * n)
        if hasattr(self, "max_window_layers") and isinstance(self.max_window_layers, int) and self.max_window_layers > n:
            self.max_window_layers = n
        print(f"[faie-lab] layer_types {len(lt)} -> {n} ({lt[0]})", flush=True)
    return _orig(self, *a, **k)


transformers.PretrainedConfig.save_pretrained = _save
from mergekit.scripts.run_yaml import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
