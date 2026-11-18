"""Select a local FAIE brain for Hermes and OpenClaw without global replacements.

Usage: python learning/point_agents.py MODEL CONTEXT [--make-default] [--dry-run]
Only --make-default replaces an unrelated Hermes default or disables its fallback
chain. Configuration backups stay next to their originals; secrets are never printed.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import tempfile
import urllib.parse

import yaml

MODELS = {
    'glm-5.3-flash': ('GLM-5.3-Flash on FAIE', 1048576, True),
    # Operational contexts = what the exclusive selector serves (registry/exclusive_models/selector.json), 2026-11-17.
    'deepseek-v4.1-flash': ('DeepSeek V4.1 Flash on FAIE', 1048576, True),
    'qwen3.8-27b-faie2': ('Qwen3.8 27B on FAIE', 81920, True),
    'qwen3.8-27b-faie2-262k': ('Qwen3.8 27B on FAIE (262K, host-RAM KV, slower)', 262144, True),
    'qwen3.8-flash-next-faie2fn': ('Qwen3.8 Flash-Next on FAIE', 262144, False),
}
HERMES = Path(r'E:\ABU\HERMES\home\config.yaml')
CLAW = Path(r'C:\Users\wirec\.openclaw-OPC-1\home\openclaw.json')


def local_url(value):
    u = urllib.parse.urlsplit(value)
    if (u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost', '::1')
            or u.username or u.password or u.query or u.fragment or u.path.rstrip('/') != '/v1'):
        raise ValueError('FAIE provider must have a local HTTP /v1 endpoint')
    return value.rstrip('/')


def transform(hermes, claw, model, context, make_default=False):
    if model not in MODELS:
        raise ValueError('Unknown FAIE model')
    label, operational_context, vision = MODELS[model]
    if not 16 <= context <= operational_context:
        raise ValueError('Context exceeds this serving profile; a separate context gate is required')
    h, c = copy.deepcopy(hermes), copy.deepcopy(claw)
    provider = h['providers']['faie-local']
    endpoint = local_url(provider.get('api') or provider.get('base_url') or '')
    provider['default_model'] = model
    provider['context_length'] = context
    provider.setdefault('models', {}).setdefault(model, {})['context_length'] = context
    ours = h.get('model', {}).get('default') in MODELS
    if make_default or ours:
        h.setdefault('model', {}).update(default=model, provider='faie-local',
            base_url=endpoint, api_mode='chat_completions')
    if make_default:
        h['fallback_providers'] = []
        if 'fallback_model' in h:
            h['fallback_model'] = []
    cp = c['models']['providers']['faie-local']
    local_url(cp['baseUrl'])
    old = cp.get('models') or [{}]
    entry = copy.deepcopy(next((m for m in old if m.get('id') == model), old[0]))
    entry.update(id=model, name=label, contextWindow=context, maxTokens=context // 2,
                 reasoning=True, input=['text', 'image'] if vision else ['text'])
    cp['models'] = [entry]
    c['agents']['defaults']['model'] = {'primary': 'faie-local/' + model, 'fallbacks': []}
    # Assert that no settings outside the designated sections changed.
    before_h, after_h = copy.deepcopy(hermes), copy.deepcopy(h)
    for obj in (before_h, after_h):
        obj.get('providers', {}).pop('faie-local', None)
        if make_default or ours:
            obj.pop('model', None)
        if make_default:
            obj.pop('fallback_providers', None); obj.pop('fallback_model', None)
    if before_h != after_h:
        raise ValueError('Unexpected Hermes configuration change')
    before_c, after_c = copy.deepcopy(claw), copy.deepcopy(c)
    for obj in (before_c, after_c):
        obj['models']['providers'].pop('faie-local', None)
        obj['agents']['defaults'].pop('model', None)
    if before_c != after_c:
        raise ValueError('Unexpected OpenClaw configuration change')
    return h, c


def atomic_bytes(path, data):
    fd, temp = tempfile.mkstemp(prefix=path.name + '.faie-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def apply_changes(changes):
    """Backup both originals before writing; roll back our own writes on failure."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    backups, applied = [], []
    for path, before, after in changes:
        if path.read_bytes() != before:
            raise RuntimeError('Configuration changed concurrently; nothing applied')
    for path, before, after in changes:
        backup = path.with_name(path.name + '.before_faie_' + stamp)
        with backup.open('xb') as f:
            f.write(before)
        backups.append(backup)
    try:
        for path, before, after in changes:
            if path.read_bytes() != before:
                raise RuntimeError('Configuration changed concurrently')
            atomic_bytes(path, after)
            applied.append((path, before, after))
    except Exception:
        for path, before, after in reversed(applied):
            if path.read_bytes() != after:
                raise RuntimeError('Rollback stopped: another writer changed the file; backups retained')
            atomic_bytes(path, before)
        raise
    return backups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('context', type=int)
    p.add_argument('--make-default', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    hb, cb = HERMES.read_bytes(), CLAW.read_bytes()
    h, c = transform(yaml.safe_load(hb.decode('utf-8-sig')), json.loads(cb.decode('utf-8-sig')),
                     a.model, a.context, a.make_default)
    hn = yaml.safe_dump(h, allow_unicode=True, sort_keys=False).encode('utf-8')
    cn = (json.dumps(c, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if not a.dry_run:
        apply_changes([(HERMES, hb, hn), (CLAW, cb, cn)])
    print(json.dumps({'status': 'dry_run' if a.dry_run else 'applied', 'model': a.model,
        'context': a.context, 'hermes_default': h.get('model', {}).get('default'),
        'openclaw_default': c['agents']['defaults']['model']['primary'],
        'cloud_fallbacks_disabled': a.make_default, 'backups_next_to_originals': not a.dry_run}))


if __name__ == '__main__':
    main()
