"""FAIE: lets maya-vision read mmprojs written as projector type "glm5v" (community converter: clip.vision.swiglu_clamp
instead of ffn_clamp). Idempotent. Run after glm5next_patch.py.   python glm5v_alias_patch.py <llama.cpp dir>"""
import sys, pathlib
root = pathlib.Path(sys.argv[1]) / "tools" / "mtmd"
def sub(path, old, new, mark):
    t = path.read_text(encoding="utf-8")
    if mark in t: print("already:", path.name, mark); return
    if t.count(old) != 1: raise SystemExit(f"{path.name}: anchor found {t.count(old)} times")
    path.write_text(t.replace(old, new), encoding="utf-8"); print("patched:", path.name)
sub(root / "clip-impl.h",
    "static projector_type clip_projector_type_from_string(const std::string & str) {\n",
    "static projector_type clip_projector_type_from_string(const std::string & str) {\n    if (str == \"glm5v\") return PROJECTOR_TYPE_GLM5NEXT;   // FAIE alias glm5v\n",
    "FAIE alias glm5v")
sub(root / "clip.cpp",
    "                        get_f32(\"clip.vision.ffn_clamp\", hparams.ffn_clamp, false);\n",
    "                        get_f32(\"clip.vision.ffn_clamp\", hparams.ffn_clamp, false);\n                        if (hparams.ffn_clamp <= 0.0f) get_f32(\"clip.vision.swiglu_clamp\", hparams.ffn_clamp, false);   // FAIE alias glm5v\n",
    "FAIE alias glm5v")
