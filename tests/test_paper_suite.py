"""Offline synthetic unit tests; no downloads, GPUs, or research results generated."""
import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from transformers import LlamaConfig, Qwen2Config, AutoModelForCausalLM
from test_core import toy, fixture as model_fixture
from ropa.expand import initialize
from ropa.metrics import streamed_pair
from ropa.experiment_utils import (ROOT, read, write, parameter_count, target_config,
                                   same_source_plan, baseline, sha256, plan, protected_exports, global_batch, identity)
from ropa.experiment import expand_if_needed, validate_prepared
from ropa.paper_suite import settings, share_prepared, run_stage, create_plan, prepare_official
from ropa.paper_report import trajectory, sustained_crossing, audit, diagnostic_plots, table, render
from ropa.paper_whitebox import run as whitebox
from ropa.harness_experiments import jobs_for, task_configs
from ropa.paper_diagnostics import fit_group


class PaperSuiteTests(unittest.TestCase):
    def test_counts_and_jobs(self):
        suite=read(ROOT/'configs/paper_suite.json')
        template=read(ROOT/'configs/llama11b.json')
        self.assertEqual(len(list(settings(suite))),4)
        configs=[Qwen2Config(hidden_size=896,intermediate_size=4864,num_hidden_layers=24,
                            num_attention_heads=14,num_key_value_heads=2,vocab_size=151936,tie_word_embeddings=True),
                 LlamaConfig(hidden_size=2048,intermediate_size=5632,num_hidden_layers=22,
                             num_attention_heads=32,num_key_value_heads=4,vocab_size=32000,tie_word_embeddings=False)]
        expected=((1975987968,5336568384),(4137865216,12327906304))
        for cfg,counts in zip(configs,expected):
            for s,count in zip(suite['settings'],counts):
                p={**template,'target_head_dim':s['head_dim']}
                target=target_config(cfg,p)
                with torch.device('meta'):
                    model=AutoModelForCausalLM.from_config(target)
                self.assertEqual(sum(x.numel() for x in model.parameters()),count)
                self.assertEqual(parameter_count(target),count)
                self.assertEqual(baseline(p),s['baseline'])
                jobs=jobs_for(p)
                self.assertEqual(len(jobs),7)
                self.assertEqual({j['step'] for j in jobs if j['stage']=='target'},{26000,30000})
                self.assertEqual({j['stage'] for j in jobs},{'source','target','ropa',s['baseline']})
        self.assertTrue(same_source_plan(template,{**template,'target_head_dim':128,'ropa_radius':1,'ropa_alpha':0}))
        self.assertFalse(same_source_plan(template,{**template,'seed':999}))

    def test_matched_input_and_streaming_both_models_and_ratios(self):
        ids=torch.tensor([[1,4,7,2,9,11,6,3]])
        for kind in ('llama','qwen2'):
            for dt in (16,28):
                with self.subTest(model=kind,head=dt):
                    src=toy(kind)
                    target,info=initialize(src,'ropa',dt,alpha=0 if dt==16 else .001,
                                           radius=1 if dt==16 else 2)
                    with torch.no_grad(): expected=target(ids).logits
                    rows,cells,logits=streamed_pair(src,target,ids,torch.device('cpu'),
                                                  mode=info['expansion_mode'],matched_input=True)
                    torch.testing.assert_close(logits[1],expected,atol=2e-6,rtol=2e-5)
                    self.assertEqual(len(rows),18)
                    self.assertEqual(len(cells),16)
                    self.assertTrue(all(np.isfinite(r['relative_l2']) for r in rows))
                    self.assertTrue(all(0<=r['tv']<=1.00001 for r in cells))
                    for r in rows:
                        if r['evaluation']=='matched_input' and r['module']!='self_attn':
                            self.assertLess(r['relative_l2'],2e-5)
                    if dt==16: self.assertLess(max(r['tv'] for r in cells),1e-5)

    def test_scaled_budget_plans_and_milestones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            create_plan(root,ROOT/'configs/paper_suite.json')
            for model in ('qwen2','tinyllama'):
                a=plan(root/f'{model}_integer/experiment-plan.json')
                b=plan(root/f'{model}_noninteger/experiment-plan.json')
                self.assertTrue(same_source_plan(a,b))
                self.assertEqual((a['continuation_steps'],b['continuation_steps']),(10000,30000))
                self.assertEqual((a['target_scratch_steps'],b['target_scratch_steps']),(30000,50000))
                self.assertEqual(a['data_steps'],b['data_steps'])
                self.assertEqual(b['data_steps']*global_batch(b)*b['sequence_length'],1638400000)
                self.assertEqual(protected_exports(b,'target'),{26000,30000,38000,50000})
                self.assertEqual(len(jobs_for(b)),13)
                self.assertEqual({j['step'] for j in jobs_for(b) if j['stage']=='target'},
                                 {26000,30000,38000,50000})
                self.assertFalse(same_source_plan(a,{**b,'source_lr':1e-3}))
                self.assertFalse(same_source_plan(a,{**b,'data_steps':60000}))
                write(root/'invalid.json',{**b,'data_steps':30000})
                with self.assertRaises(ValueError): plan(root/'invalid.json')
                write(root/'invalid.json',{**b,'report_steps':[6000,30000]})
                with self.assertRaises(ValueError): plan(root/'invalid.json')

    def test_official_download_is_pinned_and_shared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); suite=read(ROOT/'configs/paper_suite.json')
            def fake_download(model_id,revision,local_dir,**kwargs):
                self.assertEqual(revision,'test-pinned-revision')
                model='qwen2' if model_id.startswith('Qwen/') else 'tinyllama'
                src=toy('qwen2' if model=='qwen2' else 'llama')
                src.save_pretrained(local_dir)
                src.config.save_pretrained(root/f'{model}_integer/source-config')
            for model,model_id in suite['models'].items():
                write(root/f'{model}_integer/download-versions.json',
                      dict(model_id=model_id,model_revision='test-pinned-revision'))
            with patch('huggingface_hub.snapshot_download',side_effect=fake_download) as download:
                prepare_official(root,suite)
                prepare_official(root,suite)
                self.assertEqual(download.call_count,2)
            for model in suite['models']:
                self.assertEqual((root/f'{model}_integer/official/source/final').resolve(),
                                 (root/f'{model}_noninteger/official/source/final').resolve())
                self.assertFalse((root/f'{model}_integer/source/final').exists())

    def test_official_construction_uses_separate_weights_and_explicit_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source,_=model_fixture(root)
            target,metadata=initialize(toy(),'ropa',16,alpha=0,radius=1)
            target.config.save_pretrained(root/'target-config')
            p=dict(target_head_dim=16,ropa_length=8,ropa_alpha=0,ropa_radius=1)
            def fake_execute(command,log):
                self.assertIn('--tokenizer',command)
                self.assertEqual(command[command.index('--tokenizer')+1],root/'source-config')
                output=Path(command[command.index('--output')+1])
                target.save_pretrained(output)
                write(output/'expansion.json',metadata)
                return .1
            with patch('ropa.experiment.execute',side_effect=fake_execute) as execute:
                dest=expand_if_needed(root,'ropa',p,{'code_hash':'test'},source_override=source)
                self.assertEqual(dest,root/'official/initializations/ropa')
                expand_if_needed(root,'ropa',p,{'code_hash':'test'},source_override=source)
                self.assertEqual(execute.call_count,1)
            self.assertFalse((root/'initializations/ropa').exists())

    def test_shared_stream_covers_both_budgets_without_copying_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source,_=model_fixture(root)
            a=root/'a'; b=root/'b'
            for folder in (a,b): folder.mkdir()
            cfg=Qwen2Config(hidden_size=896,intermediate_size=4864,num_hidden_layers=24,
                            num_attention_heads=14,num_key_value_heads=2,vocab_size=32)
            shutil.copytree(source,a/'source-config'); cfg.save_pretrained(a/'source-config')
            base=read(ROOT/'configs/llama11b.json')
            base.update(model_id='test',data_steps=50,source_steps=20,sequence_length=8,
                        continuation_steps=10,target_scratch_steps=30,target_head_dim=128,
                        export_steps=[6,10],validation_sequences=4)
            other={**base,'target_head_dim':224,'continuation_steps':30,'target_scratch_steps':50,
                   'export_steps':[6,10,18,30]}
            write(a/'experiment-plan.json',base); write(b/'experiment-plan.json',other)
            write(a/'download-versions.json',{'test':True})
            target=target_config(cfg,base); target.save_pretrained(a/'target-config')
            (a/'data').mkdir()
            manifest=dict(status='complete',plan=base,plan_hash=identity(base),
                tokenizer_files={f.name:sha256(f) for f in (a/'source-config').iterdir() if f.is_file()},
                target_config_sha256=sha256(a/'target-config/config.json'))
            for split,n in [('train',50*global_batch(base)*8),('validation',32)]:
                path=a/'data'/f'{split}.bin'; np.zeros(n,dtype='<u4').tofile(path)
                manifest[split]=dict(file=path.name,tokens=n,bytes=4*n,sha256=sha256(path))
            write(a/'data/manifest.json',manifest)
            share_prepared(a,b)
            share_prepared(a,b)
            self.assertEqual((a/'data/train.bin').resolve(),(b/'data/train.bin').resolve())
            validate_prepared(b,other)
            bad=read(b/'data/manifest.json'); bad['train']['tokens']-=1
            write(b/'data/manifest.json',bad)
            with self.assertRaises(ValueError): validate_prepared(b,other)

    def test_whitebox_saved_artifacts_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src=toy('qwen2')
            # Save a tied-embedding source too: layer streaming must restore shared weights to CPU.
            src.config.tie_word_embeddings=True; src.tie_weights()
            target,_=initialize(src,'ropa',16,alpha=0,radius=1)
            src.save_pretrained(root/'source/final'); target.save_pretrained(root/'initializations/ropa')
            write(root/'experiment-plan.json',dict(validation_sequences=2,sequence_length=8))
            (root/'data').mkdir()
            np.array([1,4,7,2,9,11,6,3]*2,dtype='<u4').tofile(root/'data/validation.bin')
            write(root/'data/manifest.json',dict(validation={'sha256':sha256(root/'data/validation.bin')}))
            whitebox(root,'ropa',2,[4,8],'cpu')
            marker=read(root/'whitebox/ropa/complete.json')
            self.assertEqual(len(marker['files']),10)
            self.assertLess(read(root/'whitebox/ropa/length-8/summary.json')['mean_tv'],1e-5)
            whitebox(root,'ropa',2,[4,8],'cpu')
            self.assertEqual(marker,read(root/'whitebox/ropa/complete.json'))
            src.save_pretrained(root/'official/source/final')
            target.save_pretrained(root/'official/initializations/ropa')
            whitebox(root,'ropa',2,[4,8],'cpu','official')
            request=read(root/'whitebox_official/ropa/request.json')
            self.assertEqual(request['source_kind'],'official')
            self.assertIn('/official/source/final',request['source'])
            self.assertEqual(marker,read(root/'whitebox/ropa/complete.json'))
            write(root/'whitebox/ropa/length-8/heads.json',[])
            with self.assertRaises(ValueError): whitebox(root,'ropa',2,[4,8],'cpu')

    def test_resume_timing_keeps_wasted_work_and_discards_replayed_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,resume,steps,wall in [('01',0,[1,2,3],10),('02',2,[3,4],8)]:
                folder=root/'attempts'/name
                write(folder/'command-timing.json',dict(wall_seconds=wall,started_unix=100))
                write(folder/'loaded.json',dict(resume_step=resume,entered_unix=101))
                rows=[dict(step=s,loss=float(s),train_loss_ema=float(s),command_elapsed_seconds=k+1)
                      for k,s in enumerate(steps)]
                (folder/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            rows,wall=trajectory(root)
            self.assertEqual([r['step'] for r in rows],[1,2,3,4])
            self.assertEqual(wall,18)
            self.assertEqual(rows[2]['invocation_wall_seconds_to_point'],12)
            curve=[dict(step=i,train_loss_ema=x) for i,x in enumerate([5,3,4,2,1])]
            self.assertEqual(sustained_crossing(curve,3)['step'],3)
            self.assertIsNone(sustained_crossing(curve,.5))

    def test_pilot_reentry_uses_latest_not_retired_pilot_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=root/'target'; ckpt=run/'checkpoints/step-00002000'
            write(run/'summary.json',dict(status='paused',step=100,checkpoint=str(run/'checkpoints/step-00000100')))
            write(run/'latest.json',dict(step=2000,checkpoint=str(ckpt)))
            write(ckpt/'model/config.json',dict(test_only=True))
            (ckpt/'model/model.safetensors').write_bytes(b'test-only checkpoint validation')
            with patch('ropa.paper_suite.execute') as launch:
                run_stage(root,'target','0,1,2,3',stop=100)
                launch.assert_not_called()

    def test_harness_checkpoint_metadata(self):
        a={'configs':{'sciq':{'metadata':{'pretrained':'/a','other':'keep'}}}}
        b={'configs':{'sciq':{'metadata':{'pretrained':'/b','other':'keep'}}}}
        self.assertEqual(task_configs(a,'/a'),task_configs(b,'/b'))
        with self.assertRaises(ValueError): task_configs(a,'/b')
        self.assertEqual(a['configs']['sciq']['metadata']['pretrained'],'/a')

    def test_incomplete_suite_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); write(root/'suite-plan.json',dict(suite=read(ROOT/'configs/paper_suite.json')))
            result=audit(root)
            self.assertFalse(result['complete'])
            self.assertEqual(len(result['errors']),5)

    def test_math_and_plot_smoke(self):
        self.assertLess(fit_group(4,8,10000,8,1,[2],0)['raw_residual'],1e-60)
        import matplotlib
        matplotlib.use('Agg')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); d=root/'diagnostics'; figures=root/'figures'; figures.mkdir()
            # Synthetic plot-only fixtures, never a paper result.
            write(d/'radius_small.json',[dict(radius=r,repeat=k,recovered=True,search_seconds=r/100)
                                        for r in (.5,1) for k in range(3)])
            for base in (10000,1000000):
                write(d/f'short_window_{base}.json',[dict(L=l,alpha=a,raw_residual=l*.01)
                                                    for l in (4,8) for a in (0,.001)])
                write(d/f'locality_{base}.json',[dict(size=2,contiguous=c,alpha=a,mean_distance=x,raw_residual=x*.01)
                                               for c in (True,False) for a in (0,.001) for x in (1.,2.)])
            diagnostic_plots(root,figures)
            self.assertEqual(len(list(figures.glob('*.pdf'))),5)
            table(root/'table.tex','Test','tab:test',['A','B'],[['1','2']])
            self.assertIn(r'\begin{tabular}{ll}',(root/'table.tex').read_text())

    def test_all_report_outputs_with_synthetic_fixtures(self):
        from test_harness_experiments import fixture
        from ropa.harness_experiments import metric_rows
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p0=read(ROOT/'configs/llama11b.json')
            for model in ('qwen2','tinyllama'):
                for setting,dt in (('integer',128),('noninteger',224)):
                    budget=10000 if setting=='integer' else 30000
                    folder=root/f'{model}_{setting}'; p={**p0,'target_head_dim':dt,
                        'continuation_steps':budget,'target_scratch_steps':20000+budget,
                        'report_steps':[3*budget//5,budget],
                        'export_steps':[6000,10000] if setting=='integer' else [6000,10000,18000,30000]}
                    write(folder/'experiment-plan.json',p)
                    for method in (baseline(p),'ropa'):
                        write(folder/'initializations'/method/'construction-complete.json',dict(construction_seconds=1))
                        for length in (8,1024):
                            b=folder/'whitebox'/method/f'length-{length}'
                            write(b/'summary.json',dict(source_loss=3.,target_loss=3.01,loss_delta=.01,mean_tv=.01,max_cell_tv=.02))
                            write(b/'heads.json',[dict(layer=l,head=h,evaluation='end_to_end',tv=.01)
                                                  for l in range(2) for h in range(2)])
                            write(b/'modules.json',[dict(layer=l,sequence=s,module=m,evaluation=e,relative_l2=.001*(s+1))
                                for l in range(2) for s in range(2) for e in ('end_to_end','matched_input')
                                for m in ('input_layernorm','self_attn','post_attention_layernorm','mlp','layer_output')
                                if e=='end_to_end' or m!='layer_output'])
            def fake_trajectory(path,kind='train'):
                return [dict(step=s,loss=x,train_loss_ema=x,invocation_wall_seconds_to_point=float(s))
                        for s,x in ((1,5.),(6000,3.),(10000,2.9),(18000,2.8),(30000,2.7),(50000,2.6))],50000.
            def fake_completed(path,job):
                return {},None,metric_rows(fixture()[0])
            for model in ('qwen2','tinyllama'):
                for setting in ('integer','noninteger'):
                    folder=root/f'{model}_{setting}'
                    shutil.copytree(folder/'whitebox',folder/'whitebox_official')
            with patch('ropa.paper_report.trajectory',fake_trajectory), \
                 patch('ropa.paper_report.read_completed',fake_completed), \
                 patch('ropa.paper_report.diagnostic_plots'):
                render(root)
                render(root,'official','report_official_test')
            self.assertEqual(len(list((root/'report/figures').glob('*.pdf'))),12)
            self.assertTrue((root/'report/qwen2_source_training.csv').exists())
            self.assertTrue((root/'report/tinyllama_source_validation.csv').exists())
            self.assertTrue((root/'report/table4_qwen2.tex').exists())
            self.assertTrue((root/'report/table2_training_cost.csv').exists())
            main=(root/'report/table3_main.tex').read_text()
            self.assertIn(r'\begin{tabular}{lrr}',main)
            self.assertIn('30K (',main)
            self.assertTrue((root/'report/tasks_qwen2_noninteger_18000.tex').exists())
            self.assertTrue((root/'report/tasks_qwen2_noninteger_6000.tex').exists())
            self.assertTrue((root/'report/table3_matched_budget.csv').exists())
            self.assertEqual(read(root/'report_official_test/plot_protocol.json')['whitebox_source'],'official')
            for line in main.splitlines():
                if ' & ' in line: self.assertEqual(line.count(' & '),2)


if __name__=='__main__': unittest.main()
