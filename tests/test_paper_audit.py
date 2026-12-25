"""Deliberately incomplete synthetic artifacts must fail the paper data contracts."""
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ropa.experiment_utils import ROOT, read, write, sha256, stage_spec, global_batch
from ropa.paper_audit import diagnostics_contract, training_contract
from ropa.paper_diagnostics import CASES, RADII, WINDOWS, locality_groups
from ropa.paper_diagnostics import run as run_diagnostics
from ropa.paper_suite import collect


def diagnostic_fixture(root):
    write(root/'protocol.json',dict(Fs=32,Ft=112,L=8,alpha=.001,repetitions=3,
          threads={k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}))
    small=[dict(repeat=k,Fs=fs,Ft=ft,base=b,radius=r,objective=1.,exact_objective=1.,
                raw_residual=.5,search_seconds=.1,transitions=10,recovered=True)
           for k in range(3) for fs,ft in CASES for b in (10000,1000000) for r in RADII]
    write(root/'radius_small.json',small)
    write(root/'radius_full.json',[dict(base=b,radius=r,repeat=k,status='infeasible',reason='synthetic test')
          for b in (10000,1000000) for r in (.75,1,1.5,2) for k in range(3)])
    def fit(group):
        return dict(group=group,raw_residual=.5,objective=1.,coefficient_norm=1.,
                    coefficients=[dict(real=1.,imag=0.) for _ in group])
    for b in (10000,1000000):
        write(root/f'short_window_{b}.json',[dict(L=l,alpha=a,**fit([1,2,3])) for l in WINDOWS for a in (0,.001)])
        write(root/f'locality_{b}.json',[dict(alpha=a,**fit(g)) for g in locality_groups() for a in (0,.001)])


class PaperAuditTests(unittest.TestCase):
    def test_diagnostic_resume_rejects_changed_protocol_before_solving(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); write(root/'protocol.json',{'Fs':99})
            with patch('ropa.paper_diagnostics.solve_local') as solve:
                with self.assertRaises(ValueError): run_diagnostics(root)
                solve.assert_not_called()

    def test_diagnostics_reject_missing_duplicate_and_invalid_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); diagnostic_fixture(root)
            counts=diagnostics_contract(root)
            self.assertEqual(counts['small_radius_points'],396)
            self.assertEqual(counts['full_radius_points'],24)
            path=root/'radius_small.json'; rows=read(path)
            for bad in (rows[:-1],rows+[rows[0]], [{**rows[0],'recovered':False}]+rows[1:]):
                write(path,bad)
                with self.assertRaises(ValueError): diagnostics_contract(root)
            write(path,rows)
            p=root/'locality_10000.json'; write(p,read(p)[:-1])
            with self.assertRaises(ValueError): diagnostics_contract(root)

    def test_training_rejects_missing_fields_and_wrong_tokens(self):
        p=read(ROOT/'configs/llama11b.json'); spec=stage_spec(p,'ropa')
        row=dict(step=1,input_tokens=global_batch(p)*p['sequence_length'],
                 predicted_tokens=global_batch(p)*(p['sequence_length']-1))
        row.update({k:1. for k in ('loss','train_loss_ema','learning_rate','grad_norm','step_seconds',
                   'train_seconds','active_seconds','command_elapsed_seconds',
                   'max_rank_peak_allocated_gib','max_rank_peak_reserved_gib')})
        info={'spec':spec}; summary={'step':spec['steps']}
        training_contract(p,'ropa',info,summary,[row])
        with self.assertRaises(ValueError): training_contract(p,'ropa',info,summary,[{**row,'input_tokens':0}])
        del row['learning_rate']
        with self.assertRaises(KeyError): training_contract(p,'ropa',info,summary,[row])

    def test_review_archive_includes_logs_and_scores_but_not_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            required=['qwen2_integer/source/attempts/a/train.jsonl',
                      'qwen2_integer/source/attempts/a/checkpoint-events.jsonl',
                      'qwen2_noninteger/whitebox_official/ropa/length-1024/heads.json',
                      'report/table2_training_cost.csv','report/table3_matched_budget.csv',
                      'qwen2_noninteger/harness/ropa_30000/attempts/a/paired-samples.json.gz']
            for name in required:
                f=root/name; f.parent.mkdir(parents=True,exist_ok=True); f.write_text('synthetic archive test\n')
            (root/'model.safetensors').write_bytes(b'exclude me')
            (root/'train.bin').write_bytes(b'exclude me')
            with patch('ropa.paper_report.audit',return_value={'complete':False,'errors':['synthetic']}):
                collect(root)
            index=read(root/'RESULTS_INDEX.json')['files']
            with tarfile.open(next(root.glob('paper-results-*.tar.gz'))) as archive:
                names=set(archive.getnames())
                self.assertTrue(set(required)|{'RESULTS_INDEX.json'}<=names)
                self.assertNotIn('model.safetensors',names); self.assertNotIn('train.bin',names)
                for name in required:
                    self.assertEqual(index[name]['sha256'],sha256(root/name))


if __name__=='__main__': unittest.main()
