"""Data contracts for paper artifacts; missing data is an error, never an estimate."""
import math
from .experiment_utils import read, global_batch, stage_spec
from .paper_diagnostics import CASES, RADII, WINDOWS, locality_groups


def finite(row, keys, nonnegative=True):
    for key in keys:
        value=row[key]
        if not isinstance(value,(int,float)) or not math.isfinite(value) or (nonnegative and value<0):
            raise ValueError(f'Invalid {key}: {value}')


def training_contract(p, stage, info, summary, rows):
    expected=stage_spec(p,stage)
    if info['spec']!=expected or summary['step']!=expected['steps']:
        raise ValueError(f'{stage}: run does not match the planned budget')
    for row in rows:
        finite(row,('loss','train_loss_ema','learning_rate','grad_norm','step_seconds',
                    'train_seconds','active_seconds','command_elapsed_seconds',
                    'max_rank_peak_allocated_gib','max_rank_peak_reserved_gib'))
        inputs=row['step']*global_batch(p)*p['sequence_length']
        predicted=row['step']*global_batch(p)*(p['sequence_length']-1)
        if row['input_tokens']!=inputs or row['predicted_tokens']!=predicted:
            raise ValueError(f'{stage}: recorded tokens do not match step/batch/length')
        # V3 adds explicit loop clocks; V2 data remains usable with its declared command-time scope.
        if 'loop_elapsed_seconds' in row:
            finite(row,('loop_elapsed_seconds','evaluation_seconds','checkpoint_seconds'))
            start=expected['offset_sequences']+(row['step']-1)*global_batch(p)
            if row['data_first_sequence']!=start or row['data_next_sequence']!=start+global_batch(p):
                raise ValueError(f'{stage}: data cursor differs from the declared stream')


def exact_keys(rows, fields, expected, name):
    keys=[tuple(row[k] for k in fields) for row in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=expected:
        raise ValueError(f'{name}: missing, duplicate or unexpected experiment points')


def diagnostics_contract(folder):
    p=read(folder/'protocol.json')
    if (p['Fs'],p['Ft'],p['L'],p['alpha'],p['repetitions'])!=(32,112,8,.001,3):
        raise ValueError('Unexpected mathematical diagnostic protocol')
    if any(p['threads'].get(k)!='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')):
        raise ValueError('Radius timing must use the declared single-thread configuration')
    small=read(folder/'radius_small.json')
    expected={(k,fs,ft,b,r) for k in range(3) for fs,ft in CASES for b in (10000,1000000) for r in RADII}
    exact_keys(small,('repeat','Fs','Ft','base','radius'),expected,'small-radius experiment')
    for row in small:
        finite(row,('exact_objective','objective','raw_residual','search_seconds','transitions'))
        recovered=abs(row['objective']-row['exact_objective'])<=1e-9*max(abs(row['exact_objective']),1e-30)
        if row['recovered']!=recovered:
            raise ValueError('Recovered-optimum count disagrees with saved objective values')
    full=read(folder/'radius_full.json')
    expected={(b,r,k) for b in (10000,1000000) for r in (.75,1,1.5,2) for k in range(3)}
    exact_keys(full,('base','radius','repeat'),expected,'full-size radius experiment')
    for row in full:
        if row.get('status')=='infeasible':
            if not row.get('reason'): raise ValueError('Missing infeasibility explanation')
        else:
            finite(row,('objective','audited_objective','raw_residual','penalty','search_seconds','transitions'))
            if len(row['groups'])!=32 or sorted(j for group in row['groups'] for j in group)!=list(range(112)):
                raise ValueError('Full-size diagnostic partition incomplete')
            if len(row['coefficients'])!=112:
                raise ValueError('Full-size diagnostic coefficients incomplete')
    for base in (10000,1000000):
        windows=read(folder/f'short_window_{base}.json')
        exact_keys(windows,('L','alpha'),{(l,a) for l in WINDOWS for a in (0,.001)},'window experiment')
        locality=read(folder/f'locality_{base}.json')
        encoded=[{**r,'group':tuple(r['group'])} for r in locality]
        exact_keys(encoded,('group','alpha'),{(g,a) for g in locality_groups() for a in (0,.001)},'locality experiment')
        for row in windows+locality:
            finite(row,('raw_residual','objective','coefficient_norm'))
            if len(row['coefficients'])!=len(row['group']):
                raise ValueError('Fitting coefficients incomplete')
            for c in row['coefficients']: finite(c,('real','imag'),nonnegative=False)
    return dict(small_radius_points=len(small),full_radius_points=len(full),
                window_points_per_base=len(windows),locality_points_per_base=len(locality))
