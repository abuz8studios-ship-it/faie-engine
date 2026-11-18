"""Validated FAIE runtime profiles plus a complete, separately labeled model inventory.

Profiles describe actual adapters; architecture names alone do not grant support.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('Catalog health redirects are disabled')


def validate_manifest(data):
    if data.get('schema_version') != 1:
        raise ValueError('Unsupported runtime registry version')
    profiles=data.get('profiles')
    if not isinstance(profiles,list) or not profiles:
        raise ValueError('Profiles must be a nonempty list')
    seen=set()
    for p in profiles:
        if not isinstance(p.get('model_id'),str) or p['model_id'] in seen:
            raise ValueError('Model IDs must be unique strings')
        seen.add(p['model_id'])
        for key in ('declared_context_tokens','configured_context_tokens'):
            if type(p.get(key)) is not int or p[key]<16:
                raise ValueError('Invalid context field')
        if p['configured_context_tokens']>p['declared_context_tokens']:
            raise ValueError('Configured context exceeds model-declared context')
        endpoint=urllib.parse.urlsplit(p['health_url'])
        if (endpoint.scheme!='http' or endpoint.hostname not in ('127.0.0.1','::1')
                or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
                or endpoint.path!='/health'):
            raise ValueError('Health endpoint must be explicit loopback HTTP /health')
        if not Path(p['binary']).is_file() or not Path(p['config']).is_file():
            raise ValueError('Runtime binary or configuration is missing')
        config=json.loads(Path(p['config']).read_text(encoding='utf-8-sig'))
        if (Path(config.get('exe','')).resolve()!=Path(p['binary']).resolve()
                or config.get('model_name')!=p['model_id']):
            raise ValueError('Profile does not match configured binary/model identity')
        args=config.get('args',[])
        if '--max-context' not in args or int(args[args.index('--max-context')+1])!=p['configured_context_tokens']:
            raise ValueError('Profile context does not match native configuration')
        if not isinstance(p.get('source_directories'),list) or not p['source_directories']:
            raise ValueError('A profile needs its exact model source directories')
        if not p.get('provenance') or not p.get('license'):
            raise ValueError('Runtime provenance and license are required')
    return profiles


def health(profile):
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        with opener.open(profile['health_url'],timeout=3) as r:
            body=json.loads(r.read(100000))
        if body.get('model')!=profile['model_id']:
            return {'status':'identity_mismatch','available':False}
        reported=body.get('max_context')
        expected=profile['configured_context_tokens']
        fields={'reported_context_tokens':reported,'images':body.get('images'),
                'unloaded':body.get('unloaded')}
        if type(reported) is not int:
            return {'available':False,'status':'context_unverified',
                    'context_matches_profile':False,**fields}
        if reported!=expected:
            return {'available':False,'status':'context_mismatch',
                    'context_matches_profile':False,**fields}
        return {'available':body.get('status')=='ok' and not body.get('unloaded',False),
                'status':body.get('status'),'context_matches_profile':True,**fields}
    except Exception as e:
        return {'available':False,'status':'unreachable','error_type':type(e).__name__}

def catalog(manifest, inventory, probe=False):
    profiles=validate_manifest(manifest)
    runtime=[]
    for p in profiles:
        row=dict(p)
        row['binary_sha256']=hashlib.sha256(Path(p['binary']).read_bytes()).hexdigest()
        row['config_sha256']=hashlib.sha256(Path(p['config']).read_bytes()).hexdigest()
        row['health']=health(p) if probe else {'status':'not_probed','available':None}
        runtime.append(row)
    rows=[]
    for e in inventory['models']:
        directory=str(Path(e['dir']).resolve()).casefold()
        profile=next((p for p in profiles if directory in
                      [str(Path(s).resolve()).casefold() for s in p['source_directories']]
                      and e['role'] in ('llm','vlm')),None)
        ctx=e.get('ctx')
        rows.append({'inventory_id':e['id'],'role':e['role'],'architecture':e.get('arch'),
            'directory':e['dir'],'logical_bytes':e['bytes'],'complete':e.get('complete'),
            'model_declared_context_tokens':ctx if type(ctx)is int and ctx>0 else None,
            'profile_model_id':profile['model_id'] if profile else None,
            'profile_status':'registered_runtime_profile' if profile else 'no_verified_profile_in_this_registry',
            'note':'A profile is not proof of trained-length quality. No profile does not mean no third-party runner exists.'})
    return {'schema_version':1,'profiles':runtime,'models':rows,
            'note':'Snapshot, not model-loading or download authorization. Health is direct, not front-door cached state. '
                   'Output limits, context capacity, quality, memory and speed need separate receipts. '
                   'Inventory role detection can misclassify components and fixtures.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    result=catalog(json.loads(a.manifest.read_text(encoding='utf8')),
                   json.loads(a.inventory.read_text(encoding='utf8')),a.probe)
    result['runtime_registry_sha256']=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    result['inventory_sha256']=hashlib.sha256(a.inventory.read_bytes()).hexdigest()
    with a.out.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({'profiles':len(result['profiles']),'inventory_entries':len(result['models']),
                      'available_models':[p['model_id'] for p in result['profiles'] if p['health']['available']]}))


if __name__=='__main__':main()
