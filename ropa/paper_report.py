"""Strict completeness checks, reproducible tables, and single-column paper figures."""
import argparse
import csv
import json
from pathlib import Path
import math
import numpy as np
from .experiment_utils import read, write, sha256, baseline, identity
from .harness_experiments import jobs_for, read_completed, summarize as summarize_harness
from .paper_audit import training_contract, diagnostics_contract

MODELS=('qwen2','tinyllama')
SETTINGS=('integer','noninteger')
COLORS={'cloning':'#d95f02','zero_padding':'#d95f02','ropa':'#1b9e77','target':'#666666'}
LABELS={'cloning':'Cloning','zero_padding':'Zero-Padding','ropa':r'$\mathit{ROPA}$','target':'Target-Scratch'}


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def run_dir(root,name,stage):
    if stage=='source':
        return root/(name.split('_')[0]+'_integer')/'source'
    return root/name/stage


def trajectory(run, kind='train'):
    """Replay attempt history, discarding superseded steps but retaining all invocation costs."""
    kept={}
    previous_wall=0.
    attempts=sorted((run/'attempts').glob('*'))
    for folder in attempts:
        timing=read(folder/'command-timing.json')
        if (folder/'loaded.json').exists():
            loaded=read(folder/'loaded.json')
            resume=loaded['resume_step']
            kept={s:row for s,row in kept.items() if s<=resume}
            offset=max(0.,loaded.get('entered_unix',timing['started_unix'])-timing['started_unix'])
            for row in jsonl(folder/f'{kind}.jsonl'):
                elapsed=row['command_elapsed_seconds']
                if not math.isfinite(row['loss']) or elapsed<0 or elapsed>timing['wall_seconds']+1:
                    raise ValueError(f'Invalid timing/loss in {folder}')
                kept[row['step']]={**row,'invocation_wall_seconds_to_point':previous_wall+offset+elapsed}
        previous_wall+=timing['wall_seconds']
    return [kept[s] for s in sorted(kept)],previous_wall


def sustained_crossing(curve,threshold):
    good=True
    hit=None
    for row in reversed(curve):
        good=good and row['train_loss_ema']<=threshold
        if good:
            hit=row
    return hit


def audit(root):
    root=Path(root)
    errors=[]
    expected_params={'qwen2_integer':1975987968,'qwen2_noninteger':5336568384,
                     'tinyllama_integer':4137865216,'tinyllama_noninteger':12327906304}
    suite=read(root/'suite-plan.json')['suite']
    hardware=None
    paired_tokens={}
    paired_sources={}
    paired_harness={}
    for model in MODELS:
        for setting in SETTINGS:
            name=f'{model}_{setting}'
            folder=root/name
            try:
                p=read(folder/'experiment-plan.json')
                manifest=read(folder/'data/manifest.json')
                if manifest['target_parameters']!=expected_params[name]:
                    raise ValueError('Unexpected target architecture/parameter count')
                for stage in ('source',baseline(p),'ropa','target'):
                    run=run_dir(root,name,stage)
                    info=read(run/'run.json')
                    summary=read(run/'summary.json')
                    if info['cpu_test'] or summary['status']!='complete':
                        raise ValueError(f'{stage} incomplete/CPU-only')
                    rows,_=trajectory(run)
                    training_contract(p,stage,info,summary,rows)
                    n=info['spec']['steps']
                    if [r['step'] for r in rows]!=list(range(1,n+1)):
                        raise ValueError(f'{stage}: missing or duplicate effective train steps')
                    ema=None
                    for row in rows:
                        ema=row['loss'] if ema is None else .95*ema+.05*row['loss']
                        if not math.isclose(ema,row['train_loss_ema'],rel_tol=1e-10,abs_tol=1e-10):
                            raise ValueError(f'{stage}: EMA did not resume consistently')
                    vals,_=trajectory(run,'validation')
                    steps={v['step'] for v in vals}
                    if not {0,n,*range(p['eval_every'],n+1,p['eval_every'])}<=steps:
                        raise ValueError(f'{stage}: missing validation checkpoints')
                    for v in vals:
                        seq=v['sequence_losses']
                        if len(seq)!=p['validation_sequences'] or not np.isfinite(seq).all() or not np.isclose(np.mean(seq),v['loss']):
                            raise ValueError(f'{stage}: invalid per-sequence validation')
                    for attempt in (run/'attempts').glob('*'):
                        timing=read(attempt/'command-timing.json')
                        if (not math.isfinite(timing['wall_seconds']) or timing['wall_seconds']<0
                                or not math.isclose(timing['gpu_hours'],4*timing['wall_seconds']/3600)):
                            raise ValueError('Invalid invocation/GPU-hour accounting')
                        if not (attempt/'console.log').is_file() or not (attempt/'command.json').is_file():
                            raise ValueError('Missing invocation command/console provenance')
                        if timing['status'] in ('complete','paused'):
                            events=jsonl(attempt/'checkpoint-events.jsonl')
                            resumed_final=read(attempt/'loaded.json')['resume_step']==n
                            if (not events and not resumed_final) or any(not math.isfinite(e['seconds']) or e['seconds']<0 for e in events):
                                raise ValueError('Missing/invalid checkpoint timing events')
                        machine=read(attempt/'hardware.json')
                        current=(machine['hostname'],tuple((g['uuid'],g['name'],g['memory.total']) for g in machine['gpus']))
                        if hardware is not None and current!=hardware:
                            raise ValueError('Hardware changed across attempts/runs: timing comparison requires review')
                        hardware=current
                hp=folder/'harness'
                if read(hp/'protocol.json')['smoke_limit']:
                    raise ValueError('Harness smoke results cannot be used')
                for job in jobs_for(p):
                    marker,_,_=read_completed(hp,job)
                    if marker['protocol_hash']!=identity(read(hp/'protocol.json')):
                        raise ValueError('Harness protocol mismatch')
                    if model in paired_harness and paired_harness[model]!=marker['fingerprints']:
                        raise ValueError('Harness examples/prompts differ across expansion settings')
                    paired_harness[model]=marker['fingerprints']
                if not read(hp/'tables/status.json')['complete']:
                    raise ValueError('Harness incomplete')
                for source_kind,stage in ((k,s) for k in suite.get('whitebox_sources',['trained'])
                                          for s in (baseline(p),'ropa')):
                    wb=folder/('whitebox_official' if source_kind=='official' else 'whitebox')/stage
                    inputs=folder/'official' if source_kind=='official' else folder
                    marker=read(wb/'complete.json')
                    request=read(wb/'request.json')
                    if marker['signature']!=identity(request) or request['data_hash']!=manifest['validation']['sha256']:
                        raise ValueError('Whitebox inputs differ')
                    if request.get('source_kind','trained')!=source_kind:
                        raise ValueError('Whitebox source kind differs')
                    source_hash=request['model_hashes']['source']
                    source_key=(model,source_kind)
                    if source_key in paired_sources and paired_sources[source_key]!=source_hash:
                        raise ValueError('Whitebox branches use different source weights')
                    paired_sources[source_key]=source_hash
                    if source_kind=='official':
                        official=read(root/'official-models'/model/'official-complete.json')
                        if source_hash!=official['files']:
                            raise ValueError('Official diagnostic checkpoint differs from pinned download')
                    for file,digest in marker['files'].items():
                        if sha256(wb/file)!=digest:
                            raise ValueError('Whitebox result hash mismatch')
                    layers=24 if model=='qwen2' else 22
                    heads=14 if model=='qwen2' else 32
                    for length in suite['whitebox_lengths']:
                        b=wb/f'length-{length}'
                        count=suite['whitebox_sequences']
                        cells=read(b/'heads.json'); modules=read(b/'modules.json'); losses=read(b/'losses.json')
                        tokens=read(b/'tokens.json'); token_key=(model,length)
                        if len(tokens)!=count or any(len(t)!=length for t in tokens):
                            raise ValueError('Whitebox token count mismatch')
                        if token_key in paired_tokens and paired_tokens[token_key]!=tokens:
                            raise ValueError('Whitebox methods/settings use different sequences')
                        paired_tokens[token_key]=tokens
                        expected={(s,l,h,e) for s in range(count) for l in range(layers) for h in range(heads)
                                  for e in ('end_to_end','matched_input')}
                        if len(cells)!=len(expected) or {(x['sequence'],x['layer'],x['head'],x['evaluation']) for x in cells}!=expected:
                            raise ValueError('Missing layer/head/sequence/control cells')
                        expected_mod={(s,l,m,e) for s in range(count) for l in range(layers)
                                      for e in ('end_to_end','matched_input')
                                      for m in ('input_layernorm','self_attn','post_attention_layernorm','mlp','layer_output')
                                      if e=='end_to_end' or m!='layer_output'}
                        if len(modules)!=len(expected_mod) or {(x['sequence'],x['layer'],x['module'],x['evaluation']) for x in modules}!=expected_mod:
                            raise ValueError('Missing module measurements')
                        if (len(losses)!=count or any(not math.isfinite(x['relative_l2']) for x in modules)
                            or any(not math.isfinite(x[k]) for x in losses for k in ('source_loss','target_loss','loss_delta'))):
                            raise ValueError('Invalid whitebox losses/modules')
                        if {x['sequence'] for x in losses}!=set(range(count)) or any(
                                not math.isclose(x['target_loss']-x['source_loss'],x['loss_delta'],abs_tol=1e-10)
                                for x in losses):
                            raise ValueError('Missing sequence loss or inconsistent loss delta')
                        if any(not 0<=x['tv']<=1.00001 for x in cells):
                            raise ValueError('Invalid TV')
                        if any(not x['tv']-1e-7<=x['max_query_tv']<=1.00001 for x in cells):
                            raise ValueError('Invalid maximum query TV')
                        from .metrics import summarize as summarize_whitebox
                        calculated=summarize_whitebox(modules,cells,losses,layers)
                        saved=read(b/'summary.json')
                        for key in ('mean_tv','max_cell_tv','source_loss','target_loss','loss_delta','final_hidden_relative_l2'):
                            if not math.isclose(calculated[key],saved[key],rel_tol=1e-9,abs_tol=1e-12):
                                raise ValueError(f'Whitebox summary disagrees with raw data: {key}')
                    for f in ('construction-complete.json','expansion.json'):
                        read(inputs/'initializations'/stage/f)
            except (OSError,ValueError,KeyError,TypeError) as e:
                errors.append(dict(setting=name,error=str(e)))
    try:
        diagnostic_marker=read(root/'diagnostics/complete.json')
        if diagnostic_marker['status']!='complete':
            raise ValueError('Mathematical diagnostics incomplete')
        for file,digest in diagnostic_marker['files'].items():
            if sha256(root/'diagnostics'/file)!=digest:
                raise ValueError('Mathematical diagnostic checksum mismatch')
        for name in ('radius_small','radius_full','short_window_10000','short_window_1000000','locality_10000','locality_1000000'):
            if not read(root/'diagnostics'/f'{name}.json'):
                raise ValueError(f'Missing {name}')
        diagnostics_contract(root/'diagnostics')
    except (OSError,ValueError,KeyError,TypeError) as e:
        errors.append(dict(setting='diagnostics',error=str(e)))
    return dict(complete=not errors,errors=errors,training_runs=14,expansion_settings=4,
                note='No statistical equivalence claim from a single training seed. Missing data never replaced by estimates.')


def csvfile(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def table(path,caption,label,headers,rows):
    lines=[r'\begin{table}[t]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\label{'+label+'}',
           r'\setlength{\tabcolsep}{3pt}',r'\renewcommand{\arraystretch}{1.2}',
           r'\begin{tabular}{'+'l'*len(headers)+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    lines += [' & '.join(map(str,row))+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    path.write_text('\n'.join(lines)+'\n')


def savefig(fig,folder,name):
    import matplotlib.pyplot as plt
    fig.savefig(folder/f'{name}.pdf',bbox_inches='tight',pad_inches=.03)
    fig.savefig(folder/f'{name}.png',bbox_inches='tight',pad_inches=.03,dpi=300)
    plt.close(fig)


def render(root, source_kind='trained', report_name='report'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    matplotlib.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7,
                               'pdf.fonttype':42,'axes.spines.top':True,'axes.spines.right':True})
    wb_name='whitebox_official' if source_kind=='official' else 'whitebox'
    folder=root/report_name; folder.mkdir(exist_ok=True)
    figures=folder/'figures'; figures.mkdir(exist_ok=True)
    costs=[]; macros=[]; task_rows=[]; losses=[]
    for model in MODELS:
        model_label='Qwen2-0.5B' if model=='qwen2' else 'TinyLlama-1.1B'
        source_run=run_dir(root,f'{model}_integer','source')
        csvfile(folder/f'{model}_source_training.csv',trajectory(source_run)[0])
        csvfile(folder/f'{model}_source_validation.csv',trajectory(source_run,'validation')[0])
        for setting in SETTINGS:
            name=f'{model}_{setting}'; run=root/name; p=read(run/'experiment-plan.json'); base=baseline(p)
            source_wall=trajectory(run_dir(root,name,'source'))[1]
            curves={stage:trajectory(run/stage)[0] for stage in (base,'ropa','target')}
            threshold=curves[base][-1]['train_loss_ema']
            for stage,curve in curves.items():
                hit=sustained_crossing(curve,threshold)
                init=read(run/'initializations'/stage/'construction-complete.json')['construction_seconds'] if stage!='target' else 0.
                source=source_wall if stage!='target' else 0.
                train_command=source+hit['invocation_wall_seconds_to_point'] if hit else None
                costs.append(dict(model=model,setting=setting,method=stage,threshold=threshold,
                    baseline_final_step=p['continuation_steps'],
                    target_scratch_final_step=p['target_scratch_steps'],
                    crossing_step=hit['step'] if hit else None,source_seconds=source,construction_cpu_seconds=init,
                    training_command_seconds_to_threshold=train_command,
                    wall_hours_including_construction=(train_command+init)/3600 if hit else None,
                    training_gpu_hours=train_command*4/3600 if hit else None,
                    note='All preceding attempts included; 4-GPU command allocation excludes CPU construction and Harness.'))
                csvfile(folder/f'{name}_{stage}_training.csv',curve)
                vals,_=trajectory(run/stage,'validation'); csvfile(folder/f'{name}_{stage}_validation.csv',vals)
            fig,ax=plt.subplots(figsize=(3.5,2.8))
            for stage,curve in curves.items():
                points=[r for r in curve if r['step']<=p['continuation_steps']]
                ax.plot([r['step']/1000 for r in points],[r['train_loss_ema'] for r in points],
                        color=COLORS[stage],label=LABELS[stage],lw=1.1,ls='--' if stage==base else '-')
            ax.set(xlabel="Training step (K; each run's own steps)",ylabel='Training loss (EMA 0.95)')
            ax.legend(loc='upper right',frameon=True)
            inset=inset_axes(ax,width='46%',height='39%',loc='center right',borderpad=1.3)
            for stage in (base,'ropa'):
                points=[r for r in curves[stage] if r['step']>=3*p['continuation_steps']//5]
                inset.plot([r['step']/1000 for r in points],[r['train_loss_ema'] for r in points],color=COLORS[stage],lw=.8)
            inset.tick_params(labelsize=6)
            savefig(fig,figures,f'{name}_training')
            hp=run/'harness'
            for job in jobs_for(p):
                _,_,rows=read_completed(hp,job)
                mean=float(np.mean([r['score_pct'] for r in rows]))
                macros.append(dict(model=model,setting=setting,job=job['id'],stage=job['stage'],step=job['step'],
                                   continuation_step=job['continuation_step'],macro_accuracy_pct=mean))
                task_rows.extend(dict(model=model,setting=setting,job=job['id'],**r) for r in rows)
            for stage in (base,'ropa'):
                for length in (8,1024):
                    summary=read(run/wb_name/stage/f'length-{length}'/'summary.json')
                    losses.append(dict(model=model,setting=setting,method=stage,length=length,source_kind=source_kind,**{k:summary[k] for k in
                                 ('source_loss','target_loss','loss_delta','mean_tv','max_cell_tv')}))
        # Attention heatmaps: the four panels intentionally match the established Fig. 10 design.
        fig,axes=plt.subplots(2,2,figsize=(3.5,3.2),sharex=True,sharey=True)
        for row,setting in enumerate(SETTINGS):
            run=root/f'{model}_{setting}'; p=read(run/'experiment-plan.json')
            for col,stage in enumerate((baseline(p),'ropa')):
                cells=read(run/wb_name/stage/'length-1024/heads.json')
                cells=[r for r in cells if r['evaluation']=='end_to_end']
                layers=max(r['layer'] for r in cells)+1; heads=max(r['head'] for r in cells)+1
                matrix=np.array([[np.mean([r['tv'] for r in cells if r['layer']==l and r['head']==h])
                                  for h in range(heads)] for l in range(layers)])
                im=axes[row,col].imshow(np.maximum(matrix,1e-8),norm=LogNorm(1e-8,1),aspect='auto',origin='lower',cmap='viridis')
                axes[row,col].set_title(f"{'2x' if row==0 else '3.5x'}: {LABELS[stage]}",fontsize=8)
                if col==0: axes[row,col].set_ylabel('Layer (0-based)')
                if row==1: axes[row,col].set_xlabel('Head (0-based)')
        fig.subplots_adjust(right=.82,hspace=.3,wspace=.15)
        fig.colorbar(im,cax=fig.add_axes([.86,.15,.035,.7]),label='Mean TV')
        savefig(fig,figures,f'{model}_attention_heads')
        # Four methods on a single axes; matched-input bars have hatching.
        fig,ax=plt.subplots(figsize=(3.5,2.8)); layerfig,lax=plt.subplots(figsize=(3.5,2.8))
        mods=('input_layernorm','self_attn','post_attention_layernorm','mlp')
        for idx,(setting,stage) in enumerate((s,t) for s in SETTINGS for t in (baseline(read(root/f'{model}_{s}'/'experiment-plan.json')),'ropa')):
            rows=read(root/f'{model}_{setting}'/wb_name/stage/'length-1024/modules.json')
            color=('#d95f02','#1b9e77','#7570b3','#1f78b4')[idx]
            label=f"{'2x' if setting=='integer' else '3.5x'} {LABELS[stage]}"
            for control in (False,True):
                ev='matched_input' if control else 'end_to_end'; centers=[]; lows=[]; highs=[]
                for mod in mods:
                    selected=[r for r in rows if r['module']==mod and r['evaluation']==ev]
                    values=[np.mean([r['relative_l2'] for r in selected if r['sequence']==s]) for s in sorted({r['sequence'] for r in selected})]
                    centers.append(np.mean(values)); lows.append(min(values)); highs.append(max(values))
                x=np.arange(4)+(idx-1.5)*.2+(.045 if control else -.045)
                y=np.maximum(centers,1e-10)
                ax.bar(x,y,width=.085,color=color,alpha=.5 if control else 1,hatch='///' if control else '',
                       label=label if not control else None)
                ax.errorbar(x,y,yerr=[np.maximum(0,y-np.maximum(lows,1e-10)),np.maximum(0,np.maximum(highs,1e-10)-y)],fmt='none',ecolor=color,lw=.5,capsize=1)
                zero=np.array(centers)<1e-10
                ax.scatter(x[zero],np.full(zero.sum(),1e-10),marker='v',color=color,s=12,zorder=4)
            layers=sorted({r['layer'] for r in rows})
            data=np.array([[r['relative_l2'] for r in rows if r['module']=='layer_output' and r['layer']==l] for l in layers])
            lax.plot(np.array(layers)+1,np.maximum(data.mean(1),1e-10),label=label,color=color,lw=1.1)
            lax.fill_between(np.array(layers)+1,np.maximum(data.min(1),1e-10),np.maximum(data.max(1),1e-10),color=color,alpha=.25)
        ax.set(yscale='log',ylim=(5e-11,None),ylabel='Relative output error',xticks=range(4),xticklabels=['Norm1','Attention','Norm2','FFN'])
        ax.legend(loc='best',frameon=True,ncol=2); ax.set_title('Solid: end-to-end; hatched: matched input',fontsize=7)
        lax.set(yscale='log',xlabel='Layer',ylabel='Relative hidden-state error'); lax.legend(loc='best',frameon=True)
        savefig(fig,figures,f'{model}_module_outputs'); savefig(layerfig,figures,f'{model}_layer_outputs')
        # Fig. 2 is a focused view of the same saved per-sequence layer data, not another experiment.
        fig,ax=plt.subplots(figsize=(3.5,2.6))
        for stage in ('cloning','ropa'):
            rows=read(root/f'{model}_integer'/wb_name/stage/'length-1024/modules.json')
            selected=[r for r in rows if r['module']=='layer_output' and r['evaluation']=='end_to_end']
            layers=sorted({r['layer'] for r in selected})
            values=[[r['relative_l2'] for r in selected if r['layer']==l] for l in layers]
            ax.plot(np.array(layers)+1,np.maximum([np.mean(v) for v in values],1e-10),
                    color=COLORS[stage],label=LABELS[stage])
        ax.set(yscale='log',xlabel='Layer',ylabel='Relative hidden-state error')
        ax.legend(loc='best',frameon=True)
        savefig(fig,figures,f'{model}_motivation_challenge')
    for row in costs:
        reference=next(c for c in costs if c['model']==row['model'] and c['setting']==row['setting']
                       and c['method'] in ('cloning','zero_padding'))
        base_hours=reference['wall_hours_including_construction']
        hours=row['wall_hours_including_construction']
        row['wall_time_reduction_vs_baseline_pct']=100*(base_hours-hours)/base_hours if hours is not None and base_hours else None
    csvfile(folder/'table2_training_cost.csv',costs); csvfile(folder/'table3_macro.csv',macros)
    csvfile(folder/'task_scores_full.csv',task_rows); csvfile(folder/'step0_losses.csv',losses)
    display=lambda v:'--' if v is None else f'{v:.2f}'
    for model in MODELS:
        cs=[c for c in costs if c['model']==model]
        table(folder/f'table2_{model}.tex','Wall-clock hours to reach the corresponding baseline\'s final training loss.',
              f'tab:cost_{model}', ['Expansion','Scratch','Baseline',r'\textit{ROPA}'],
              [[s.title(),*[display(next(c['wall_hours_including_construction'] for c in cs if c['setting']==s and c['method']==m))
                           for m in ('target','cloning' if s=='integer' else 'zero_padding','ropa')]] for s in SETTINGS])
        loss_rows=[]
        for setting in SETTINGS:
            selected=[r for r in losses if r['model']==model and r['setting']==setting]
            for method in ('source','cloning' if setting=='integer' else 'zero_padding','ropa'):
                values=[]
                for length in (8,1024):
                    row=next(r for r in selected if r['length']==length and r['method']==('ropa' if method=='source' else method))
                    values.append(f"{row['source_loss' if method=='source' else 'target_loss']:.5f}")
                label='Source' if method=='source' else (r'\textit{ROPA}' if method=='ropa' else LABELS[method])
                loss_rows.append(['2x' if setting=='integer' else '3.5x',label,*values])
        table(folder/f'table4_{model}.tex',f'Initialization loss for {model} using the {source_kind} source; the same eight sequences and their prefixes.',
              f'tab:step0_{model}',['Expansion','Method','8 tokens','1024 tokens'],loss_rows)
    compact=[]
    for model in MODELS:
        for setting in SETTINGS:
            values=[]
            p=read(root/f'{model}_{setting}'/'experiment-plan.json')
            report_steps=p.get('report_steps',[6000,10000])
            for step in report_steps:
                r=next(x['macro_accuracy_pct'] for x in macros if x['model']==model and x['setting']==setting and x['stage']=='ropa' and x['step']==step)
                b=next(x['macro_accuracy_pct'] for x in macros if x['model']==model and x['setting']==setting and x['stage'] in ('cloning','zero_padding') and x['step']==step)
                values.append(r'\shortstack[r]{'+f'{b:.2f}/{r:.2f}'+r'\\'+f'{step//1000}K ({r-b:+.2f})'+r'}')
            compact.append([('Qwen2-0.5B' if model=='qwen2' else 'TinyLlama-1.1B'),setting.title(),*values])
    # Model names use section rows, avoiding a fourth wide column in a single-column table.
    lines=[r'\begin{table}[t]',r'\centering',r'\small',
           r'\caption{Ten-task macro accuracy (\%). Each cell shows baseline / \textit{ROPA}, followed by the continuation step and $\Delta$ (percentage points, before rounding). Budgets differ by expansion setting.}',
           r'\label{tab:harness_macro}',r'\setlength{\tabcolsep}{3pt}',r'\renewcommand{\arraystretch}{1.25}',
           r'\begin{tabular}{lrr}',r'\toprule',r'Expansion & 60\% budget & Final \\']
    last=None
    for model_label,setting,a,b in compact:
        if model_label!=last:
            lines += [r'\midrule',r'\multicolumn{3}{c}{'+model_label+r'} \\']
            last=model_label
        lines.append(f'{setting} & {a} & {b}'+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (folder/'table3_main.tex').write_text('\n'.join(lines)+'\n')
    matched=[]
    for model in MODELS:
        for setting in SETTINGS:
            for step in (6000,10000):
                selected=[x for x in macros if x['model']==model and x['setting']==setting and x['step']==step]
                r=next(x['macro_accuracy_pct'] for x in selected if x['stage']=='ropa')
                b=next(x['macro_accuracy_pct'] for x in selected if x['stage'] in ('cloning','zero_padding'))
                matched.append(dict(model=model,setting=setting,continuation_step=step,
                                    baseline_pct=b,ropa_pct=r,delta_pp=r-b))
    csvfile(folder/'table3_matched_budget.csv',matched)
    # Full task tables keep sample counts and standard errors in CSV; no invented seed variance.
    for model in MODELS:
        for setting in SETTINGS:
            name=f'{model}_{setting}'; p=read(root/name/'experiment-plan.json')
            for step in sorted(set(p['export_steps']) | {p['continuation_steps']}):
                bystage={}
                for stage,actual in ((baseline(p),step),('ropa',step),('target',p['source_steps']+step)):
                    bystage[stage]={r['task']:r['score_pct'] for r in task_rows if r['model']==model and r['setting']==setting and r['job']==f'{stage}_{actual}'}
                tasks=list(bystage['ropa'])
                table(folder/f'tasks_{name}_{step}.tex',f'Full task accuracy (\%): {model}, {setting}, {step//1000}K continuation.',
                      f'tab:tasks_{name}_{step}',['Task','Scratch','Baseline',r'\textit{ROPA}'],
                      [[t.replace('_',r'\_'),*[f'{bystage[stage][t]:.2f}' for stage in ('target',baseline(p),'ropa')]] for t in tasks])
    diagnostic_plots(root,figures)
    write(folder/'plot_protocol.json',dict(whitebox_source=source_kind,
        training='Own step axis; scratch truncated at continuation budget (2x:10K, 3.5x:30K); full scratch (30K/50K) retained in CSV. EMA=.95; inset final 40% of continuation, no extra smoothing.',
        budget_comparison='Compare ROPA/baseline/scratch within each setting. Final results across ratios have different token budgets; use retained 6K/10K checkpoints for matched-budget comparison.',
        module='Mean of per-sequence layer means; whiskers span those means; downward triangles mark values below 1e-10.',
        layer='After FFN residual addition; sequence mean and min/max band.',
        attention='Mean TV per layer/head; all panels share LogNorm(1e-8,1); indices zero-based.',
        cost='Earliest sustained crossing of baseline final EMA; source command + CPU initialization + target command. GPU-hours separately exclude CPU construction. Includes failed invocations. Harness/whitebox excluded.'))


def diagnostic_plots(root,figures):
    import matplotlib.pyplot as plt
    data=root/'diagnostics'
    rows=read(data/'radius_small.json'); radii=sorted({r['radius'] for r in rows})
    recovered=[sum(r['recovered'] for r in rows if r['radius']==v and r['repeat']==0) for v in radii]
    times=[np.median([sum(r['search_seconds'] for r in rows if r['radius']==v and r['repeat']==k) for k in range(3)]) for v in radii]
    fig,ax=plt.subplots(figsize=(3.5,2.6)); twin=ax.twinx(); x=np.arange(len(radii))
    bars=ax.bar(x,recovered,color='#4c78a8',label='Recovered optima')
    for b,n in zip(bars,recovered): ax.text(b.get_x()+b.get_width()/2,n+.3,f'{n}/22',ha='center',fontsize=7)
    twin.plot(x,times,'o-',color='#c62828',label='Search time')
    ax.set(xticks=x,xticklabels=[str(v) for v in radii],xlabel='Radius',ylabel='Recovered optima',ylim=(0,26))
    twin.set_ylabel('Total search time (s)',color='#c62828')
    twin.set_yscale('log')
    handles=[bars,twin.lines[0]]; ax.legend(handles,[h.get_label() for h in handles],loc='upper left',fontsize=6)
    savefig(fig,figures,'radius_tradeoff')
    for base in (10000,1000000):
        rows=read(data/f'short_window_{base}.json')
        fig,ax=plt.subplots(figsize=(3.5,2.6))
        for alpha in (0,.001):
            chosen=[r for r in rows if r['alpha']==alpha]
            ax.loglog([r['L'] for r in chosen],[max(r['raw_residual'],1e-30) for r in chosen],'o-',label=f'alpha={alpha:g}')
        ax.set(xlabel='Fitting-window length',ylabel='Raw residual'); ax.legend(loc='best')
        savefig(fig,figures,f'short_window_B{base}')
        rows=read(data/f'locality_{base}.json'); fig,axes=plt.subplots(2,2,figsize=(3.5,3.2),sharex=True,sharey=True)
        for row,contig in enumerate((True,False)):
            for col,alpha in enumerate((0,.001)):
                ax=axes[row,col]
                for size in range(1,6):
                    groups={}
                    for r in rows:
                        if r['contiguous']==contig and r['alpha']==alpha and r['size']==size:
                            groups.setdefault(r['mean_distance'],[]).append(r['raw_residual'])
                    if groups:
                        x=sorted(groups); ax.loglog(x,[max(np.mean(groups[v]),1e-30) for v in x],'o-',ms=2,lw=.7,label=str(size))
                ax.set_title(('Contiguous' if contig else 'Noncontiguous')+f', alpha={alpha:g}',fontsize=7)
                ax.legend(title='Group size',fontsize=5,title_fontsize=5,loc='best',ncol=2)
                if row==1: ax.set_xlabel('Mean distance')
                if col==0: ax.set_ylabel('Mean raw residual')
        fig.tight_layout(pad=.3); savefig(fig,figures,f'locality_B{base}')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args(); status=audit(args.root); write(args.root/'COMPLETENESS.json',status)
    if not status['complete']:
        raise SystemExit(json.dumps(status,indent=2))
    suite=read(args.root/'suite-plan.json')['suite']
    for source_kind in suite.get('whitebox_sources',['trained']):
        name='report' if source_kind==suite.get('whitebox_sources',['trained'])[0] else f'report_{source_kind}_source'
        render(args.root,source_kind,name)


if __name__=='__main__':
    main()
