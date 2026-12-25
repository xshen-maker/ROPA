"""One immutable, restartable paper protocol: two sources and four expansion settings."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from .experiment_utils import (ROOT, read, write, plan, identity, sha256, execute,
    target_config, parameter_count, same_source_plan, baseline, checkpoint_files)
from .experiment import code_record, inspect_machine, validate_prepared, versions, expand_if_needed


def settings(suite):
    for model, model_id in suite["models"].items():
        for setting in suite["settings"]:
            yield f"{model}_{setting['id']}", model_id, setting


def create_plan(root, config):
    suite=read(config)
    template=read(config.parent/suite["training_template"])
    if [(s['head_dim'],s['baseline']) for s in suite['settings']] != [(128,'cloning'),(224,'zero_padding')]:
        raise ValueError("This suite is specifically the 2x/3.5x protocol.")
    if suite.get('whitebox_sources') != ['official','trained']:
        raise ValueError('This protocol requires separate official and trained source diagnostics.')
    if any(not {6000,10000} <= set(s['export_steps']) for s in suite['settings']):
        raise ValueError('Keep the 6K/10K exports for the cross-ratio matched-budget report.')
    record=dict(suite=suite, template=template, code=code_record(), packages=versions())
    marker=root/'suite-plan.json'
    if marker.exists():
        existing=read(marker)
        for key in ('suite','template','packages'):
            if existing[key]!=record[key]:
                raise ValueError(f"Suite {key} changed. Use a new output root.")
        if existing['code']['code_hash']!=record['code']['code_hash']:
            raise ValueError("Research code changed during the suite; use a new output root.")
    else:
        write(marker,record)
    for name, model_id, s in settings(suite):
        p={**template,'model_id':model_id,'target_head_dim':s['head_dim'],
           'ropa_alpha':s['alpha'],'ropa_radius':s['radius'],
           'continuation_steps':s['continuation_steps'],
           'target_scratch_steps':template['source_steps']+s['continuation_steps'],
           'export_steps':s['export_steps'], 'report_steps':s['report_steps'],
           'data_steps':template['source_steps']+max(x['continuation_steps'] for x in suite['settings'])}
        path=root/name/'experiment-plan.json'
        if path.exists() and read(path)!=p:
            raise ValueError(f"Plan changed: {name}")
        write(path,p)
        plan(path)
    return suite


def link(path, target):
    path,target=Path(path),Path(target)
    if path.exists() or path.is_symlink():
        if not path.is_symlink() or path.resolve()!=target.resolve():
            raise ValueError(f"Refusing to replace {path}")
    else:
        path.symlink_to(os.path.relpath(target,path.parent),target_is_directory=target.is_dir())


def share_prepared(anchor, destination):
    """Reuse immutable token bytes/tokenizer, but keep setting-specific target manifests."""
    from transformers import AutoConfig, AutoTokenizer
    a,p=read(anchor/'experiment-plan.json'),read(destination/'experiment-plan.json')
    if not same_source_plan(a,p):
        raise ValueError("Cannot share data/source across different training protocols.")
    original=validate_prepared(anchor,a)
    if (destination/'data/manifest.json').exists():
        validate_prepared(destination,p)
        return
    link(destination/'source-config',anchor/'source-config')
    write(destination/'download-versions.json',read(anchor/'download-versions.json'))
    cfg=AutoConfig.from_pretrained(destination/'source-config',local_files_only=True)
    target=target_config(cfg,p)
    target.save_pretrained(destination/'target-config')
    AutoTokenizer.from_pretrained(destination/'source-config',local_files_only=True).save_pretrained(destination/'target-config')
    (destination/'data').mkdir(exist_ok=True)
    for split in ('train','validation'):
        link(destination/'data'/f'{split}.bin',anchor/'data'/f'{split}.bin')
    manifest={**original,'plan':p,'plan_hash':identity(p),'target_parameters':parameter_count(target),
              'target_config_sha256':sha256(destination/'target-config/config.json'),
              'shared_token_stream':str(anchor.resolve())}
    write(destination/'data/manifest.json',manifest)
    validate_prepared(destination,p)


def run_stage(root, stage, gpus, stop=0):
    path=root/stage
    summary=path/'summary.json'
    if summary.exists():
        info=read(summary)
        if info['status']=='complete' or (stop and info['step']>=stop):
            checkpoint_files(path/'final' if info['status']=='complete' else Path(read(path/'latest.json')['checkpoint'])/'model')
            print(f"Verified existing stage status: {root.name}/{stage}: {info['status']}",flush=True)
            return
    command=[sys.executable,'-m','ropa.experiment',stage,'--root',root,
             '--config',root/'experiment-plan.json','--gpus',gpus,'--acknowledge-padding']
    if (path/'run.json').exists():
        if not (path/'latest.json').exists():
            raise ValueError(f"{path} failed before its first checkpoint. Preserve logs; manual recovery required.")
        command+=['--resume','auto']
    if stop:
        command+=['--stop-after',stop]
    execute(command,root/f'{stage}-supervisor.log')


def prepare_official(root, suite):
    """Download pinned public weights only for diagnostics, never for source-scratch training."""
    from huggingface_hub import snapshot_download
    for model in suite['models']:
        anchor=root/f'{model}_integer'
        pinned=read(anchor/'download-versions.json')
        destination=root/'official-models'/model
        marker=destination/'official-complete.json'
        if not marker.exists():
            snapshot_download(pinned['model_id'],revision=pinned['model_revision'],local_dir=destination,
                allow_patterns=['config.json','*.safetensors','model.safetensors.index.json'],max_workers=2)
            files=checkpoint_files(destination)
            cfg=read(destination/'config.json'); prepared=read(anchor/'source-config/config.json')
            for key in ('model_type','hidden_size','intermediate_size','num_hidden_layers',
                        'num_attention_heads','num_key_value_heads','vocab_size','rope_theta'):
                if cfg.get(key)!=prepared.get(key):
                    raise ValueError(f'Official diagnostic config differs at {key}')
            write(marker,dict(model_id=pinned['model_id'],revision=pinned['model_revision'],
                              files={f.name:sha256(f) for f in files}))
        info=read(marker)
        if info['model_id']!=pinned['model_id'] or info['revision']!=pinned['model_revision']:
            raise ValueError('Official source revision changed')
        for name,digest in info['files'].items():
            if sha256(destination/name)!=digest:
                raise ValueError('Official source checksum mismatch')
        for setting in suite['settings']:
            source=root/f"{model}_{setting['id']}"/'official/source'
            source.mkdir(parents=True,exist_ok=True)
            link(source/'final',destination)


def whitebox(root, stage, suite, gpus, source_kind="trained"):
    # The training launcher checks all cards. Diagnostics use one and stream layers.
    p=read(root/'experiment-plan.json')
    machine=inspect_machine(gpus,root,'target',p)
    if source_kind=='official':
        expand_if_needed(root,stage,p,code_record(),source_override=root/'official/source/final')
    env=os.environ.copy()
    env['CUDA_VISIBLE_DEVICES']=machine['gpus'][0]['uuid']
    command=[sys.executable,'-m','ropa.paper_whitebox','--root',str(root),'--stage',stage,
             '--source-kind',source_kind,
             '--sequences',str(suite['whitebox_sequences']),'--lengths',*map(str,suite['whitebox_lengths'])]
    subprocess.run(command,cwd=ROOT,env=env,check=True)


def collect(root):
    """Portable review archive; no training weights, token streams, credentials or external paths."""
    from .paper_report import audit
    status=audit(root)
    write(root/'COMPLETENESS.json',status)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest=root/f'paper-results-{stamp}.tar.gz'
    selected=[]
    def walk(path):
        for f in path.iterdir():
            if f.is_symlink():
                continue
            if f.is_dir():
                if f.name in ('assets','source-config','target-config','samples','model','__pycache__'):
                    continue
                walk(f)
            elif f.name!='RESULTS_INDEX.json' and (f.suffix in ('.json','.jsonl','.csv','.log','.tex','.png','.pdf') or f.name=='paired-samples.json.gz'):
                selected.append(f)
    walk(root)
    index=root/'RESULTS_INDEX.json'
    write(index,dict(files={str(f.relative_to(root)):dict(bytes=f.stat().st_size,sha256=sha256(f)) for f in sorted(selected)},
                     excluded='Model/optimizer weights, token binaries, caches and symlinks. Retain the full server directory.'))
    selected.append(index)
    # source symlinks are omitted; suite names identify the single source owner for each model.
    with tarfile.open(dest,'x:gz') as archive:
        for f in sorted(selected):
            archive.add(f,arcname=str(f.relative_to(root)),recursive=False)
    print(f"Review archive: {dest}; complete={status['complete']}",flush=True)
    return status


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['plan','all','prepare','train','whitebox','harness','diagnostics','report','collect'])
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/paper_suite.json')
    ap.add_argument('--gpus',default='0,1,2,3')
    ap.add_argument('--acknowledge-padding',action='store_true')
    ap.add_argument('--allow-dataset-code',action='store_true')
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    if root==ROOT or root==Path('/') or root==Path.home():
        raise ValueError('Use a dedicated results subdirectory, not the repo/home/filesystem root.')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        suite=create_plan(root,args.config.resolve())
        if args.action=='plan':
            print(json.dumps(read(root/'suite-plan.json'),indent=2))
            return
        if args.action in ('all','train') and not args.acknowledge_padding:
            raise ValueError('Explicit --acknowledge-padding required: added zero FFN units can remain inactive.')
        if args.action=='all':
            if not args.allow_dataset_code:
                raise ValueError('Full Harness suite requires explicit --allow-dataset-code for legacy dataset loaders.')
            from .harness_experiments import backend_record
            backend_record()  # Fail now, not after weeks of training.
            if not (root/'resource-check.json').exists():
                largest=root/'tinyllama_noninteger'
                machine=inspect_machine(args.gpus,root,'target',read(largest/'experiment-plan.json'))
                if machine['free_disk_gib']<suite['minimum_free_disk_gib']:
                    raise ValueError(f"Reserve at least {suite['minimum_free_disk_gib']} GiB on the output volume, plus cache space.")
                write(root/'resource-check.json',machine)
        if args.action in ('all','prepare'):
            for model in suite['models']:
                anchor=root/f'{model}_integer'
                execute([sys.executable,'-m','ropa.experiment','prepare','--root',anchor,
                         '--config',anchor/'experiment-plan.json'],anchor/'prepare-supervisor.log')
                share_prepared(anchor,root/f'{model}_noninteger')
            if 'official' in suite['whitebox_sources']:
                prepare_official(root,suite)
        if args.action in ('all','train'):
            # Largest model first: same full LR schedule, automatic continuation from the pilot.
            run_stage(root/'tinyllama_noninteger','target',args.gpus,suite['pilot_steps'])
            for model in suite['models']:
                anchor=root/f'{model}_integer'
                run_stage(anchor,'source',args.gpus)
                link(root/f'{model}_noninteger'/'source',anchor/'source')
                if args.action=='all':
                    # Exercise the actual ten-task loaders before spending time on this family's targets.
                    execute([sys.executable,'-m','ropa.harness_experiments','run','--root',anchor,
                             '--output',anchor/'harness','--gpu',args.gpus.split(',')[0],
                             '--jobs','source_final','--allow-dataset-code'],anchor/'harness-supervisor.log')
                for setting in suite['settings']:
                    folder=root/f"{model}_{setting['id']}"
                    for stage in (setting['baseline'],'ropa','target'):
                        run_stage(folder,stage,args.gpus)
                        if args.action=='all' and stage!='target':
                            for source_kind in suite['whitebox_sources']:
                                whitebox(folder,stage,suite,args.gpus,source_kind)
        if args.action=='whitebox':
            if 'official' in suite['whitebox_sources']:
                prepare_official(root,suite)
            for name,_,s in settings(suite):
                for stage in (s['baseline'],'ropa'):
                    for source_kind in suite['whitebox_sources']:
                        whitebox(root/name,stage,suite,args.gpus,source_kind)
        if args.action in ('all','harness'):
            for name,_,_ in settings(suite):
                command=[sys.executable,'-m','ropa.harness_experiments','run','--root',root/name,
                         '--output',root/name/'harness','--gpu',args.gpus.split(',')[0]]
                if args.allow_dataset_code:
                    command+=['--allow-dataset-code']
                execute(command,root/name/'harness-supervisor.log')
        if args.action in ('all','diagnostics'):
            execute([sys.executable,'-m','ropa.paper_diagnostics','--output',root/'diagnostics'],root/'diagnostics.log')
        if args.action in ('all','report'):
            try:
                execute([sys.executable,'-m','ropa.paper_report','--root',root],root/'report.log')
            except Exception:
                collect(root)  # Preserve a reviewable partial archive, without inventing results.
                raise
        if args.action in ('all','report','collect'):
            status=collect(root)
            if not status['complete']:
                raise SystemExit('INCOMPLETE: inspect COMPLETENESS.json. Partial archive saved, not paper-ready.')


if __name__=='__main__':
    main()
