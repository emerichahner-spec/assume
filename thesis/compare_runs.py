"""Compare ASSUME thesis runs from thesis/figures/<simulation>/ CSV exports.
Run from the repository root. See --help. No simulation is launched.
Plots are saved as PNG/SVG and opened in a navigable gallery by default.
Examples:
    python compare_runs.py --scenario 02a --allow-partial
    python compare_runs.py --scenario 02b --diagnostics --no-show
    python compare_runs.py --scenario 02a --comparison ln-placement --diagnostics
    python compare_runs.py --scenario 02a --comparison ln-placement --diagnostics --collect
"""
from pathlib import Path
import argparse
import csv
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
if '--no-show' in sys.argv or (sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))):
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

STANDARD_CASES = ['C1', 'C2', 'C3', 'C4']
LN_PLACEMENT_CASES = ['C1', 'C2', 'C2_ONLY_CRITIC', 'C2_ONLY_ACTOR']
ALL_CASES = STANDARD_CASES + ['C2_ONLY_CRITIC', 'C2_ONLY_ACTOR']
CASES = STANDARD_CASES.copy()
EXPECTED_SEEDS = 5
LABELS = {'C1':'Baseline', 'C2':'LN Actor + Critic', 'C3':'LN + Pink',
          'C4':'LN + Parameter', 'C2_ONLY_CRITIC':'LN Critic only',
          'C2_ONLY_ACTOR':'LN Actor only'}
COLORS = {'C1':'#555555','C2':'#0072B2','C3':'#D55E00','C4':'#009E73',
          'C2_ONLY_CRITIC':'#CC79A7','C2_ONLY_ACTOR':'#E69F00'}
CASE_ID = {'C1':'c1','C2':'c2','C3':'c3','C4':'c4',
           'C2_ONLY_CRITIC':'c2_only_critic','C2_ONLY_ACTOR':'c2_only_actor'}

def automatic_manifest(scenario, cases, n_seeds):
    """Build expected run IDs; final-policy status is deliberately unverified."""
    return pd.DataFrame([
        {'scenario': scenario, 'configuration': case, 'seed': f'{seed:02d}',
         'simulation': f'example_{scenario}_{CASE_ID[case]}_seed_{seed:02d}',
         'initial_episodes': 5, 'final_policy_verified': 'false'}
        for case in cases for seed in range(1, n_seeds+1)
    ])
plt.rcParams.update({'figure.dpi':150,'savefig.dpi':600,'font.size':11,
                     'axes.grid':True,'grid.alpha':.2,'svg.fonttype':'path'})



# Additional analyses: raw update data, equal agent and seed weights.
RAW_METRICS = {
    'actor_total_grad_norm': 'Actor gradient L2 norm',
    'critic_total_grad_norm': 'Critic gradient L2 norm',
    'critic_loss': 'Critic loss',
}
PHASES = [(6,10), (11,30), (31,70), (71,100)]
LOSS_EDGES = [0.010,0.015,0.020,0.025,0.030,0.040,0.050]


def show_gallery(paths, note):
    """Show every newly saved plot in one navigable Matplotlib GUI window."""
    if not paths:
        note('No plots to display.')
        return
    backend = str(matplotlib.get_backend()).lower()
    if backend in {'agg','pdf','svg','ps','cairo','template'} or 'inline' in backend:
        # --collect can import a script that forces Agg. Recover a desktop GUI
        # where available; do not try to open a display in CI/headless Linux.
        desktop = not sys.platform.startswith('linux') or bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
        if desktop:
            for candidate in ('TkAgg','QtAgg','MacOSX'):
                try:
                    plt.switch_backend(candidate)
                    backend=str(matplotlib.get_backend()).lower()
                    break
                except (ImportError,RuntimeError,ValueError):
                    continue
        if backend in {'agg','pdf','svg','ps','cairo','template'} or 'inline' in backend:
            note('No interactive Matplotlib backend available. Open the saved PNG/SVG plots instead.')
            return
    from matplotlib.widgets import Button
    from PIL import Image
    fig,ax=plt.subplots(figsize=(12,8))
    fig.canvas.manager.set_window_title('ASSUME – aggregated results')
    fig.subplots_adjust(left=.01,right=.99,top=.92,bottom=.10)
    ax.axis('off')
    state={'index':0}
    def draw():
        p=paths[state['index']]
        with Image.open(p) as im:
            im.thumbnail((1800,1200))
            preview=np.asarray(im.convert('RGB'))
        ax.clear();ax.axis('off');ax.imshow(preview)
        ax.set_title(f"{state['index']+1}/{len(paths)}  |  {p.stem}",fontsize=12)
        fig.canvas.draw_idle()
    def move(n):
        state['index']=(state['index']+n)%len(paths);draw()
    prev=Button(fig.add_axes([.32,.025,.14,.05]),'Previous')
    nxt=Button(fig.add_axes([.54,.025,.14,.05]),'Next')
    prev.on_clicked(lambda event:move(-1));nxt.on_clicked(lambda event:move(1))
    fig.canvas.mpl_connect('key_press_event',lambda e:move(1) if e.key=='right' else move(-1) if e.key=='left' else None)
    draw()
    plt.show()


def raw_run_metrics(raw, expected_agents, clip_threshold):
    """Per-run diagnostics; a seed is the independent replication."""
    metrics={}
    if raw.empty or 'unit' not in raw or raw.unit.nunique()!=expected_agents:
        return metrics
    for col,name in RAW_METRICS.items():
        if col not in raw: continue
        grouped=raw.groupby('unit')[col]
        n=grouped.count()
        if len(n)!=expected_agents or (n==0).any(): continue
        stem=col.replace('_total_grad_norm','_gradient')
        for stat in ['mean','std','median','max']:
            metrics[f'{stem}_raw_{stat}']=grouped.agg(stat).mean()
        if 'grad_norm' in col:
            vals=raw.dropna(subset=[col]).copy()
            vals['_above']=(vals[col]>clip_threshold).astype(float)*100
            metrics[f'{stem}_above_threshold_percent']=vals.groupby('unit')._above.mean().mean()
    return metrics


def seed_aggregate(data, x, value):
    """Input must contain at most one observation per run and x."""
    if data.empty:
        return pd.DataFrame(columns=['configuration',x,'mean','sd','n'])
    if data.duplicated(['configuration','seed',x]).any():
        raise ValueError(f'Duplicate seed-level points for {value} at {x}')
    return data.groupby(['configuration',x],observed=True)[value].agg(
        mean='mean',sd='std',n='count').reset_index()


def complete_points(stats, x, counts, partial):
    """Official comparisons use shared points with all requested seeds.
    In pilot mode the n column/legend discloses any available-data subset."""
    if stats.empty or partial: return stats
    full=stats[stats.n==EXPECTED_SEEDS]
    shared=set.intersection(*(set(full.loc[full.configuration==c,x]) for c in CASES))
    return full[full[x].isin(shared)]


def plot_seed_curve(ax,stats,x,ylabel,xlabel,*,zero=False):
    for case in CASES:
        g=stats[stats.configuration.eq(case)].sort_values(x)
        if g.empty: continue
        xx=g[x].to_numpy(); yy=g['mean'].to_numpy(float); sd=g.sd.to_numpy(float)
        label=f'{LABELS[case]} (n={g.n.min()})' if g.n.min()==g.n.max() else f'{LABELS[case]} (n={g.n.min()}–{g.n.max()})'
        ax.plot(xx,yy,color=COLORS[case],lw=1.8,label=label)
        if np.isfinite(sd).any():
            lo=yy-sd
            if zero: lo=np.maximum(lo,0)
            ax.fill_between(xx,lo,yy+sd,color=COLORS[case],alpha=.14)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    if zero: ax.set_ylim(bottom=0)
    if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
    else: ax.text(.5,.5,'No complete data',transform=ax.transAxes,ha='center',color='gray')


def grouped_seed_bars(ax,stats,key,labels,ylabel):
    """One bar per available configuration and group; no individual-seed plots."""
    active=[c for c in CASES if c in set(stats.configuration)]
    if not active:
        ax.text(.5,.5,'No complete data',transform=ax.transAxes,ha='center',color='gray');return
    x=np.arange(len(labels));width=.78/len(active)
    for i,c in enumerate(active):
        q=stats[stats.configuration.eq(c)].set_index(key).reindex(labels)
        v=q['mean'].to_numpy(float);sd=q.sd.to_numpy(float)
        mask=np.isfinite(v)
        xx=x+(i-(len(active)-1)/2)*width
        ax.bar(xx[mask],v[mask],width,yerr=np.nan_to_num(sd[mask]),capsize=3,
               color=COLORS[c],label=f'{LABELS[c]} (n={int(q.n.min())}–{int(q.n.max())})')
    ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend(fontsize=8)
    ax.axhline(0,color='#94a3b8',lw=.6)


def additional_plots(raw_frames, rewards, market_frames, runs, counts, expected_agents,
                     partial, threshold, early_updates, output, save, note):
    """Additional diagnostics from existing exports. Never starts simulations."""
    rows=[];phase=[];early=[];bins=[];distribution=[]
    if raw_frames:
        # First aggregate within each learning agent; then within run; then over seeds.
        for raw in raw_frames:
            c,seed=raw.configuration.iloc[0],raw.seed.iloc[0]
            tag={'configuration':c,'seed':seed}
            if 'unit' not in raw or raw.unit.nunique()!=expected_agents:
                note(f'{c}/{seed}: raw gradient exports missing agents; skipped.');continue
            if not {'episode','logged_update','critic_loss','critic_total_grad_norm'}<=set(raw):
                note(f'{c}/{seed}: incomplete raw gradient columns; skipped.');continue
            if raw.duplicated(['unit','logged_update']).any():
                note(f'{c}/{seed}: duplicate per-agent updates; raw diagnostics skipped.');continue
            raw=raw.sort_values(['unit','logged_update']).copy()
            raw['_agent_update']=raw.groupby('unit').cumcount()+1
            raw['_above']=(raw.critic_total_grad_norm>threshold).where(raw.critic_total_grad_norm.notna()).astype(float)*100
            mets={**RAW_METRICS,'_above':f'Critic norm > {threshold:g} (%)'}
            for metric,label in mets.items():
                if metric not in raw: continue
                q=raw.dropna(subset=[metric])
                # Episode means within each agent and then equal agent mean.
                v=q.groupby(['episode','unit'])[metric].mean().groupby('episode').agg(['mean','count'])
                for ep,r in v[v['count']==expected_agents].iterrows():
                    rows.append({**tag,'episode':ep,'metric':metric,'value':r['mean']})
                if metric in ['critic_loss','critic_total_grad_norm']:
                    e=q[q._agent_update<=early_updates].groupby(['_agent_update','unit'])[metric].mean().groupby('_agent_update').agg(['mean','count'])
                    for up,r in e[e['count']==expected_agents].iterrows():
                        early.append({**tag,'update':up,'metric':metric,'value':r['mean']})
                for lo,hi in PHASES:
                    p=q[q.episode.between(lo,hi)]
                    if p.empty: continue
                    # Omit truncated phases rather than averaging unequal budgets.
                    complete=p.groupby('unit').episode.nunique()
                    if len(complete)!=expected_agents or not (complete==hi-lo+1).all(): continue
                    phase.append({**tag,'phase':f'{lo}–{hi}','metric':metric,'value':p.groupby('unit')[metric].mean().mean()})
                if metric in ['critic_loss','critic_total_grad_norm']:
                    for u,agent in q.groupby('unit'):
                        distribution.append({**tag,'metric':metric,'unit':u,'values':agent[metric].to_numpy(float)})
            # Compare at comparable observed loss, not as a causal intervention.
            # Require all agents and at least 20 matching updates per agent.
            q=raw[raw.episode.between(31,100)&raw.critic_loss.notna()&raw.critic_total_grad_norm.notna()].copy()
            q['loss_bin']=pd.cut(q.critic_loss,LOSS_EDGES)
            for interval,p in q.groupby('loss_bin',observed=True):
                v=p.groupby('unit').critic_total_grad_norm.agg(['median','count'])
                if len(v)==expected_agents and v['count'].min()>=20:
                    bins.append({**tag,'loss_bin':f'{interval.left:.3f}–{interval.right:.3f}',
                                 'value':v['median'].mean(),'n_updates':int(v['count'].sum())})

    def stats_for(items,key,file):
        if not items:return pd.DataFrame()
        d=pd.DataFrame(items);parts=[]
        for metric,g in d.groupby('metric'):
            s=seed_aggregate(g,key,'value').assign(metric=metric)
            parts.append(s)
        t=pd.concat(parts,ignore_index=True);t.to_csv(output/file,index=False)
        return t

    if rows:
        t=stats_for(rows,'episode','raw_gradient_loss_episode_statistics.csv')
        fig,axes=plt.subplots(2,2,figsize=(11,8))
        for i,metric in enumerate(['critic_total_grad_norm','critic_loss']):
            d=complete_points(t[t.metric.eq(metric)],'episode',counts,partial)
            plot_seed_curve(axes[i,0],d,'episode',RAW_METRICS[metric],'Training episode',zero=True)
            plot_seed_curve(axes[i,1],d[d.episode>10],'episode',RAW_METRICS[metric],'Training episode',zero=True)
            axes[i,0].set_title('All observed episodes');axes[i,1].set_title('After episode 10 (zoom)')
        save('diagnostic_critic_loss_gradient_curves')
        d=complete_points(t[t.metric.eq('_above')],'episode',counts,partial)
        if not d.empty:
            fig,ax=plt.subplots(figsize=(9,5))
            plot_seed_curve(ax,d,'episode',f'Logged critic norm > {threshold:g} (%)','Training episode',zero=True)
            ax.set_ylim(0,100);ax.set_title('Norm threshold exceedance (not verified clipping)')
            save('diagnostic_critic_gradient_threshold')
        d=complete_points(t[t.metric.eq('actor_total_grad_norm')],'episode',counts,partial)
        if not d.empty:
            fig,ax=plt.subplots(figsize=(9,5));plot_seed_curve(ax,d,'episode','Actor gradient L2 norm','Training episode',zero=True)
            ax.set_title('Actor gradient: episode mean across runs');save('diagnostic_actor_gradient_mean')

    if early:
        t=stats_for(early,'update','early_update_statistics.csv')
        fig,axes=plt.subplots(1,2,figsize=(11,4.7))
        for ax,metric in zip(axes,['critic_total_grad_norm','critic_loss']):
            d=complete_points(t[t.metric.eq(metric)],'update',counts,partial)
            plot_seed_curve(ax,d,'update',RAW_METRICS[metric],'Per-agent logged update',zero=True)
            ax.set_title(f'First {early_updates} updates')
        save('diagnostic_first_critic_updates')

    if phase:
        t=stats_for(phase,'phase','training_phase_statistics.csv')
        fig,axes=plt.subplots(1,3,figsize=(14,4.7))
        for ax,metric in zip(axes,['critic_total_grad_norm','critic_loss','_above']):
            d=complete_points(t[t.metric.eq(metric)],'phase',counts,partial)
            labels=[f'{l}–{h}' for l,h in PHASES if f'{l}–{h}' in set(d.phase)]
            grouped_seed_bars(ax,d,'phase',labels,RAW_METRICS.get(metric,f'Norm > {threshold:g} (%)'))
            ax.set_xlabel('Training episode range')
        save('diagnostic_critic_training_phases')

    if bins:
        d=pd.DataFrame(bins)
        t=seed_aggregate(d,'loss_bin','value')
        t.to_csv(output/'similar_loss_statistics.csv',index=False)
        # Compare only intervals in which EVERY available run contributed;
        # official mode furthermore requires all requested runs in all cases.
        expected=counts if partial else pd.Series(EXPECTED_SEEDS,index=CASES)
        active=[c for c in CASES if expected[c]>0]
        shared=[b for b in sorted(t.loss_bin.unique()) if all(
            len(t[(t.configuration==c)&(t.loss_bin==b)&(t.n==expected[c])])==1 for c in active)]
        if shared:
            t=t[t.loss_bin.isin(shared)]
            fig,ax=plt.subplots(figsize=(10,5))
            grouped_seed_bars(ax,t,'loss_bin',shared,'Mean of run median critic gradient norms')
            ax.set_xlabel('Critic loss interval (episodes 31–100)')
            ax.set_title('Critic gradients at comparable loss; all available seeds')
            save('diagnostic_gradients_at_similar_loss')
        else: note('No shared loss interval contains sufficient updates in every run.')

    if distribution:
        fig,axes=plt.subplots(1,2,figsize=(11,4.7));export=[]
        for ax,metric in zip(axes,['critic_total_grad_norm','critic_loss']):
            ds=[r for r in distribution if r['metric']==metric]
            if not ds:continue
            all_values=np.concatenate([r['values'] for r in ds])
            pos=all_values[all_values>0]
            if len(pos)==0:continue
            grid=np.geomspace(pos.min()*.9,pos.max()*1.1,350)
            for c in CASES:
                seed_cdfs=[]
                for s in sorted({r['seed'] for r in ds if r['configuration']==c}):
                    agents=[r['values'] for r in ds if r['configuration']==c and r['seed']==s]
                    if len(agents)!=expected_agents:continue
                    seed_cdfs.append(np.mean([np.searchsorted(np.sort(v),grid,side='right')/len(v)*100 for v in agents],axis=0))
                n=len(seed_cdfs)
                if n==0 or (not partial and n!=EXPECTED_SEEDS):continue
                a=np.array(seed_cdfs);m=a.mean(axis=0);sd=a.std(axis=0,ddof=1) if n>1 else np.zeros(len(grid))
                ax.plot(grid,m,color=COLORS[c],label=f'{LABELS[c]} (n={n})')
                ax.fill_between(grid,np.maximum(m-sd,0),np.minimum(m+sd,100),color=COLORS[c],alpha=.14)
                export.extend({'metric':metric,'configuration':c,'threshold':x,'mean':y,'sd':z,'n':n}
                              for x,y,z in zip(grid,m,sd))
            ax.set(xscale='log',xlabel=RAW_METRICS[metric],ylabel='Cumulative share of updates (%)',ylim=(0,100))
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
        pd.DataFrame(export).to_csv(output/'critic_distribution_statistics.csv',index=False)
        save('diagnostic_critic_loss_gradient_distributions')

    # Reward variability between seeds vs consecutive validation errors within seed.
    if not rewards.empty:
        x='logged_environment_steps'
        s=seed_aggregate(rewards,x,'reward')
        full=complete_points(s,x,counts,partial)
        if not partial:
            rewards=rewards[rewards[x].isin(set(full[x]))]
        rewards=rewards.sort_values(['configuration','seed',x]).copy()
        rewards['absolute_change']=rewards.groupby(['configuration','seed']).reward.diff().abs()
        b=seed_aggregate(rewards.dropna(subset=['absolute_change']),x,'absolute_change')
        b=complete_points(b,x,counts,partial)
        s.to_csv(output/'between_seed_reward_variability.csv',index=False)
        b.to_csv(output/'successive_reward_change_statistics.csv',index=False)
        fig,axes=plt.subplots(1,2,figsize=(11,4.7))
        for c in CASES:
            g=full[full.configuration.eq(c)].sort_values(x)
            if not g.empty:axes[0].plot(g[x],g.sd,color=COLORS[c],label=f'{LABELS[c]} (n={g.n.min()}–{g.n.max()})')
        axes[0].set(xlabel='Logged environment steps',ylabel='Reward SD across seeds',title='Between-run variability')
        if axes[0].get_legend_handles_labels()[0]:axes[0].legend(fontsize=8)
        plot_seed_curve(axes[1],b,x,'Absolute consecutive reward change','Logged environment steps',zero=True)
        axes[1].set_title('Within-run variability')
        save('diagnostic_reward_variability')

    # Market diagnostics only in pilot mode when final-policy identity is
    # unverified. Keep these completely separate from verified final exports.
    if partial:
        for kind,items in market_frames.items():
            if not items:continue
            d=pd.concat(items,ignore_index=True)
            fig,ax=plt.subplots(figsize=(9,5)); exported=[]
            quantiles=np.linspace(.01,.99,99)
            for c in CASES:
                vals=[]
                for seed,g in d[d.configuration.eq(c)].groupby('seed'):
                    if 'unit_id' in g:
                        units=list(g.groupby('unit_id'))
                        if len(units)!=expected_agents:continue
                        vals.append(np.mean([np.quantile(v.value,quantiles) for _,v in units],axis=0))
                    else: vals.append(np.quantile(g.value,quantiles))
                if not vals:continue
                arr=np.array(vals);m=arr.mean(axis=0);sd=arr.std(axis=0,ddof=1) if len(arr)>1 else np.zeros(len(quantiles))
                ax.plot(quantiles*100,m,color=COLORS[c],label=f'{LABELS[c]} (n={len(arr)})')
                ax.fill_between(quantiles*100,m-sd,m+sd,color=COLORS[c],alpha=.14)
                exported.extend({'configuration':c,'percentile':p*100,'mean':y,'sd':z,'n':len(arr)} for p,y,z in zip(quantiles,m,sd))
            if not exported:plt.close(fig);continue
            ax.set(xlabel='Percentile within run',ylabel={'bid_price':'Bid price [€/MWh]','clearing_price':'Clearing price [€/MWh]','bid_cost_proxy':'Bid minus matched marginal cost [€/MWh]'}[kind])
            ax.set_title('Diagnostic export; final policy not verified' if kind!='bid_cost_proxy' else 'Diagnostic proxy; policy and cost definition not verified')
            ax.legend();pd.DataFrame(exported).to_csv(output/f'pilot_{kind}_quantiles.csv',index=False)
            save(f'pilot_{kind}_distribution')



# Sampled training diagnostics written by assume.reinforcement_learning.algorithms.diagnostics.
# Kept separate from full-update CSV metrics because sampling is non-uniform.
JSON_ID_COLUMNS = {
    'schema_version','simulation_id','run_id','update','local_update','step_in_call',
    'agent','completed_episodes','episode','learning_rate','clip_threshold','actor_updated'
}

def load_json_diagnostics(run, root, raw, expected_agents, session_policy, note):
    """Return records and an audit row; never merge different training sessions."""
    import json
    base = root / run.simulation / 'diagnostics'
    quality = {'configuration':run.configuration,'seed':run.seed,'simulation':run.simulation,
               'status':'missing','session_id':'','path':'','records':0,'critic_updates':np.nan,
               'actor_updates':np.nan,'csv_critic_updates_per_agent':np.nan,
               'session_candidates':0,'message':''}
    files = sorted(set(base.rglob('diagnostics.jsonl')) | set(base.rglob('diagnostics.json'))) if base.is_dir() else []
    quality['session_candidates'] = len(files)
    def reject(message, status='invalid'):
        quality.update(status=status,message=message)
        note(f'{run.simulation}: JSON diagnostics {status}: {message}')
        return None, quality
    if not files:
        return reject('No diagnostics.jsonl or diagnostics.json found under '+str(base),'missing')
    eligible = []
    rejected = []
    for path in files:
        try:
            meta = json.loads((path.parent/'metadata.json').read_text(encoding='utf-8-sig'))
            if not isinstance(meta,dict):
                raise ValueError('metadata is not an object')
            if meta.get('simulation_id') != run.simulation or not meta.get('run_id'):
                raise ValueError('metadata simulation/run ID mismatch')
            if meta.get('status') != 'returned':
                raise ValueError(f"session status={meta.get('status')!r}, not returned")
            if not meta.get('ended_utc'):
                raise ValueError('missing completion timestamp')
            eligible.append((path,meta))
        except (OSError,ValueError,TypeError) as exc:
            rejected.append(f'{path.parent.name}: {exc}')
    if not eligible:
        return reject('; '.join(rejected))
    if len(eligible)>1:
        if session_policy!='latest':
            return reject('Multiple completed sessions: '+', '.join(m['run_id'] for _,m in eligible)+
                          '. Select explicitly with --json-session latest or retain only the intended session.','ambiguous')
        # Explicit opt-in; a later completed session is not proof of DB/checkpoint identity.
        eligible.sort(key=lambda item:(str(item[1]['ended_utc']),str(item[0])))
        note(f'{run.simulation}: selected latest completed JSON session; DB identity is not independently verified.')
    path,meta=eligible[-1]
    quality.update(session_id=meta['run_id'],path=str(path),
                   critic_updates=meta.get('critic_updates',np.nan),
                   actor_updates=meta.get('actor_updates',np.nan),
                   sampling=meta.get('sampling',''),
                   started_utc=meta.get('started_utc',''),ended_utc=meta.get('ended_utc',''))
    try:
        if path.suffix=='.jsonl':
            with path.open(encoding='utf-8-sig') as file:
                records=[json.loads(line) for line in file if line.strip()]
        else:
            obj=json.loads(path.read_text(encoding='utf-8-sig'))
            records=obj if isinstance(obj,list) else obj.get('records') if isinstance(obj,dict) else None
        if not isinstance(records,list) or not records or not all(isinstance(r,dict) for r in records):
            raise ValueError('empty or invalid record list')
        if any(r.get('simulation_id')!=run.simulation or r.get('run_id')!=meta['run_id'] for r in records):
            raise ValueError('record simulation/run ID mismatch')
        if 'records' in meta and int(meta['records'])!=len(records):
            raise ValueError('metadata record count differs from actual count')
        df=pd.json_normalize(records,sep='.')
        if not {'update','agent','schema_version'}<=set(df):
            raise ValueError('missing update, agent or schema_version')
        if not df.schema_version.eq(2).all():
            raise ValueError('unsupported diagnostics schema (expected version 2)')
        df['update']=pd.to_numeric(df['update'],errors='raise')
        if (df['update'].isna().any() or (df['update']<1).any() or
                (df['update']%1!=0).any() or df.agent.isna().any()):
            raise ValueError('invalid update index or agent')
        if df.duplicated(['agent','update']).any():
            raise ValueError('duplicate agent/update records')
        if df.agent.nunique()!=expected_agents:
            raise ValueError(f'expected {expected_agents} learning agents, found {df.agent.nunique()}')
        if 'critic_updates' in meta and df['update'].max()>int(meta['critic_updates']):
            raise ValueError('sample update exceeds metadata critic update count')
        if raw is not None and not raw.empty and {'unit','logged_update'}<=set(raw):
            csv_counts=raw.groupby('unit').logged_update.nunique()
            if len(csv_counts)==expected_agents:
                quality['csv_critic_updates_per_agent']=';'.join(str(int(v)) for v in csv_counts)
                if set(df.agent.astype(str).unique())!=set(csv_counts.index.astype(str)):
                    raise ValueError('JSON and CSV learning-agent IDs differ')
                if 'critic_updates' in meta and (csv_counts!=int(meta['critic_updates'])).any():
                    raise ValueError('metadata critic update count differs from CSV exports; possibly a different run')
        quality.update(status='loaded',message='; '.join(rejected),records=len(df),
                       schema_version=2,first_update=int(df['update'].min()),last_update=int(df['update'].max()),
                       learning_agents=df.agent.nunique())
        return df,quality
    except (OSError,ValueError,TypeError,KeyError) as exc:
        return reject(str(exc))


def json_diagnostics_analysis(manifest, raw_frames, root, expected_agents, session_policy, output, save, note, make_plots):
    """Aggregate JSON measures within agents, then within seeds, then across seeds."""
    audit=[]; run_rows=[]; curve_chunks=[]
    raw_by_sim={str(d.simulation.iloc[0]):d for d in raw_frames if not d.empty}
    for run in manifest.itertuples(index=False):
        df,quality=load_json_diagnostics(run,root,raw_by_sim.get(run.simulation),expected_agents,session_policy,note)
        audit.append(quality)
        if df is None: continue
        tag={'configuration':run.configuration,'seed':run.seed,'simulation':run.simulation}
        # Only scalar numeric measures are aggregated; booleans are expressed as percent.
        # Missing actor measurements (delayed policy updates) or missing LN modules stay NaN.
        metric_cols=[]
        for col in df.columns:
            if col in JSON_ID_COLUMNS: continue
            values=pd.to_numeric(df[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
            if col.endswith('.clip_threshold_exceeded') or col=='nonfinite_detected':
                values=values.astype(float)*100.0
                name=col+'_percent'
            else: name=col
            if values.notna().any():
                df[name]=values
                metric_cols.append(name)
        if not metric_cols:
            quality.update(status='invalid',message='no numeric measures')
            continue
        # The logger samples every early update and sparsely thereafter. Expose both,
        # without treating the sampled mean as the mean of every training update.
        for window,block in [('all_sampled',df),('after_update_100',df[df['update']>100])]:
            if block.empty: continue
            agent_group=block.groupby('agent')[metric_cols]
            means=agent_group.mean(); sds=agent_group.std(); counts=agent_group.count()
            for col in metric_cols:
                if int(means[col].count())!=expected_agents: continue
                run_rows.append({**tag,'window':window,'metric':col,
                                 'mean':float(means[col].mean()),
                                 'mean_within_agent_sd':float(sds[col].mean()) if sds[col].notna().all() else np.nan,
                                 'n_sampled_observations':int(counts[col].sum()),
                                 'n_agents':expected_agents})
        # Seed-level update curves: the logger's global update index is stable across
        # runs; no interpolation and no mixing early dense and later sparse points.
        grouped=df.groupby('update')[metric_cols]
        means=grouped.mean(); counts=grouped.count()
        # Vectorized long-form conversion: avoid millions of Python dictionaries.
        aligned=means.where(counts==expected_agents).rename_axis(index='update',columns='metric')
        long=aligned.stack().rename('value').reset_index().dropna(subset=['value'])
        if not long.empty:
            long['configuration']=run.configuration
            long['seed']=run.seed
            for key in ['configuration','seed','metric']: long[key]=long[key].astype('category')
            curve_chunks.append(long)
    audit_df=pd.DataFrame(audit)
    audit_df.to_csv(output/'json_diagnostics_quality.csv',index=False)
    note('JSON diagnostics loaded: '+str(int(audit_df.status.eq('loaded').sum()))+'/'+str(len(audit_df))+
         ' runs. The JSON plots are available-data comparisons; see json_diagnostics_quality.csv.')
    if 'sampling' in audit_df:
        sampled=audit_df.loc[audit_df.status.eq('loaded'),'sampling'].dropna()
        if sampled.nunique()>1:
            note('WARNING: loaded diagnostics use different sampling descriptions. Sampled means are not directly comparable without checking sampling schedules.')
    if not run_rows:
        note('No completed compatible JSON diagnostics available. Existing database/CSV comparisons are unchanged.')
        return
    per_run=pd.DataFrame(run_rows)
    per_run.to_csv(output/'json_diagnostics_run_metrics.csv',index=False)
    stats=per_run.groupby(['configuration','window','metric'])['mean'].agg(
        mean='mean',sd='std',median='median',n='count').reset_index()
    stats.to_csv(output/'json_diagnostics_configuration_statistics.csv',index=False)
    if not curve_chunks:return
    points=pd.concat(curve_chunks,ignore_index=True)
    for key in ['configuration','seed','metric']: points[key]=points[key].astype('category')
    if points.empty:return
    # Guard against accidental duplicate records after flattening.
    if points.duplicated(['configuration','seed','update','metric']).any():
        raise ValueError('Duplicate JSON seed-level metric points')
    curve_stats=points.groupby(['configuration','update','metric'],observed=True).value.agg(
        mean='mean',sd='std',n='count').reset_index()
    curve_stats.to_csv(output/'json_diagnostics_update_statistics.csv',index=False)
    # Paired differences only where the same declared seed labels have measurements.
    paired=[]
    for (window,metric),g in per_run.groupby(['window','metric']):
        wide=g.pivot(index='seed',columns='configuration',values='mean')
        for i,ref in enumerate(CASES):
            for case in CASES[i+1:]:
                if ref in wide and case in wide:
                    paired.extend({'window':window,'metric':metric,'comparison':f'{case}-{ref}',
                                   'seed':seed,'difference':float(delta)}
                                  for seed,delta in (wide[case]-wide[ref]).dropna().items())
    pd.DataFrame(paired,columns=['window','metric','comparison','seed','difference']).to_csv(
        output/'json_diagnostics_paired_seed_differences.csv',index=False)
    note('JSON diagnostics: all_sampled means weight each logged record; after_update_100 excludes the densely sampled startup. '
         'They are sampled diagnostics, not full-update estimates. Missing metrics are not imputed. '
         'Gradient norm is not actual optimizer displacement; update_norm measures that directly. '
         'Q1-Q2 disagreement is not a validated overestimation measure. '
         'Activation zero fractions from Linear/LayerNorm hooks are not post-ReLU dormant-neuron rates.')
    if not make_plots:return

    def panels(name, title, specs):
        available=[(key,label) for key,label in specs if key in set(curve_stats.metric)]
        if not available:return
        cols=2; rows=(len(available)+cols-1)//cols
        fig,axes=plt.subplots(rows,cols,figsize=(11,max(4,3.8*rows)),squeeze=False)
        for ax,(key,label) in zip(axes.flat,available):
            d=curve_stats[curve_stats.metric.eq(key)]
            plot_seed_curve(ax,d,'update',label,'Global critic update (sampled)',
                            zero=key.endswith(('_norm','_l2','_rms','_percent','_std')) or key=='q1_q2_difference')
            ax.set_title(label)
        for ax in list(axes.flat)[len(available):]: ax.set_visible(False)
        fig.suptitle(title+' — available seeds only',fontsize=12)
        save(name)

    for net in ['actor','critic']:
        panels(f'json_{net}_gradient_clipping',f'{net.title()} gradients and clipping',[
            (f'{net}.pre_clip.total_grad_l2','Pre-clip L2 norm'),
            (f'{net}.post_clip.measured_total_grad_l2','Post-clip L2 norm'),
            (f'{net}.pre_clip.measured_total_grad_rms','Pre-clip gradient RMS'),
            (f'{net}.post_clip.measured_total_grad_rms','Post-clip gradient RMS'),
            (f'{net}.clip_threshold_exceeded_percent','Clipping threshold exceeded [%]'),
            (f'{net}_update_norm','Actual optimizer parameter-update L2 norm'),
        ])
    panels('json_q_values','Critic Q estimates (not true return)',[
        ('q1.mean','Q1 batch mean'),('q2.mean','Q2 batch mean'),('target_q.mean','Target-Q batch mean'),
        ('q1_q2_difference','Mean absolute Q1–Q2 difference')])
    panels('json_training_losses','Losses and numerical checks',[
        ('critic_loss','Critic loss'),('actor_loss','Actor loss'),
        ('nonfinite_detected_percent','Nonfinite record fraction [%]')])
    panels('json_actor_hidden_activations','Actor hidden layer feature SD',[
        (f'actor.{layer}.output.mean_feature_std',f'{layer}: output feature SD')
        for layer in ['FC1','FC2','LN1','LN2']])
    panels('json_critic_hidden_activations','Critic hidden layer feature SD',[
        (f'critic.{net}_layers.{layer}.output.mean_feature_std',f'{net.upper()} {layer}: output feature SD')
        for net in ['q1','q2'] for layer in ['linear_1','linear_2','layernorm_1','layernorm_2']])
    for net in ['actor','critic']:
        # Layer-specific LN parameter values are in the CSV; show the pure
        # LN metrics only for configurations that actually contain LN.
        keys=sorted(k for k in set(curve_stats.metric) if k.startswith(net+'.')
                    and (k.endswith('.gamma.mean') or k.endswith('.beta.mean')))
        panels(f'json_{net}_ln_parameters',f'{net.title()} LayerNorm parameters',
               [(k,k.removeprefix(net+'.')) for k in keys])


def main():
    global CASES, EXPECTED_SEEDS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default=None,
                   help='Optional manifest CSV. Without it, standard mode uses thesis/run_manifest.csv; other modes build IDs automatically.')
    p.add_argument('--comparison',choices=['standard','ln-placement','all'],default='standard',
                   help='standard: C1–C4; ln-placement: baseline, both, critic-only, actor-only; all: all six.')
    p.add_argument('--expected-seeds',type=int,default=5,
                   help='Seeds per case (default: 5 for every comparison mode).')
    p.add_argument('--scenario',choices=['02a','02b'],required=True)
    p.add_argument('--source',default='thesis/figures')
    p.add_argument('--output',default='thesis/comparisons')
    p.add_argument('--allow-partial',action='store_true',help='Pilot only: permit missing runs and nonmatching budgets; show n at each point in CSV.')
    p.add_argument('--diagnostics',action='store_true',help='Also plot secondary diagnostic metrics, including JSON diagnostics (JSON tables are exported automatically).')
    p.add_argument('--diagnostics-root',default='thesis/results',
                   help='Root of per-simulation results, with <simulation>/diagnostics/<run_id>/diagnostics.jsonl.')
    p.add_argument('--skip-json-diagnostics',action='store_true',help='Do not read per-run diagnostics JSONL/JSON files.')
    p.add_argument('--json-session',choices=['unique','latest'],default='unique',
                   help='Require one completed session per simulation, or explicitly select the latest completed session.')
    p.add_argument('--collect',action='store_true',help='Read missing run exports from TimescaleDB using plot_results.py. No simulation is launched.')
    p.add_argument('--refresh',action='store_true',help='Re-export all runs (requires --collect).')
    p.add_argument('--no-show',action='store_true',help='Save plots without opening the interactive gallery.')
    p.add_argument('--dpi',type=int,default=600,help='PNG export resolution (default 600).')
    p.add_argument('--clip-threshold',type=float,default=1.0,help='Descriptive norm exceedance threshold; not proof of clipping.')
    p.add_argument('--early-updates',type=int,default=80,help='Number of initial per-agent critic updates for diagnostics.')
    a=p.parse_args()
    CASES = {'standard': STANDARD_CASES, 'ln-placement': LN_PLACEMENT_CASES,
             'all': ALL_CASES}[a.comparison].copy()
    EXPECTED_SEEDS = a.expected_seeds
    if EXPECTED_SEEDS <= 0: p.error('Positive expected seed count required.')
    if a.dpi<=0 or a.clip_threshold<=0 or a.early_updates<=0: p.error('Positive dpi, clip threshold and early update count required.')
    if a.refresh and not a.collect: p.error('--refresh requires --collect')
    if a.manifest is not None or a.comparison == 'standard':
        manifest=pd.read_csv(a.manifest or 'thesis/run_manifest.csv',
                             dtype={'scenario':str,'configuration':str,'seed':str,'simulation':str})
    else:
        manifest=automatic_manifest(a.scenario,CASES,EXPECTED_SEEDS)
    required=['scenario','configuration','seed','simulation','initial_episodes','final_policy_verified']
    if not set(required)<=set(manifest): raise ValueError(f'Manifest requires {required}')
    manifest=manifest[manifest.scenario==a.scenario].copy()
    if manifest.empty: raise ValueError('No matching scenario in manifest.')
    if manifest[required].isna().any().any(): raise ValueError('Missing manifest field.')
    # Accept both the case codes and the exact simulation-ID case components.
    manifest['configuration']=manifest.configuration.str.strip().str.upper()
    if not manifest.configuration.isin(ALL_CASES).all(): raise ValueError('Unknown configuration.')
    manifest=manifest[manifest.configuration.isin(CASES)].copy()
    if manifest.empty: raise ValueError('No matching configurations in manifest.')
    # Normalize numeric seed labels (1 and 01 denote the same seed label).
    manifest['seed']=manifest.seed.map(lambda value: f'{int(value):02d}' if str(value).isdigit() else str(value))
    if manifest.duplicated(['configuration','seed']).any() or manifest.simulation.duplicated().any(): raise ValueError('Duplicate run or seed in manifest.')
    if not manifest.final_policy_verified.astype(str).str.lower().isin(['true','false']).all(): raise ValueError('Use true or false for final_policy_verified.')
    if not a.allow_partial:
        seedsets=[set(manifest.loc[manifest.configuration==c,'seed']) for c in CASES]
        if any(len(s)!=EXPECTED_SEEDS or s!=seedsets[0] for s in seedsets): raise ValueError(f'Complete comparisons require the same {EXPECTED_SEEDS} distinct seeds in each selected case.')
    source=Path(a.source)
    # Separate folders protect previous C1–C4 comparison outputs.
    output=Path(a.output)/a.scenario
    if a.comparison!='standard': output=output/a.comparison
    output=output/('pilot' if a.allow_partial else 'full')
    output.mkdir(parents=True,exist_ok=True)
    manifest.to_csv(output/'comparison_manifest.csv', index=False)
    notes=[]; plot_paths=[]
    def note(s): notes.append(s); print('NOTE:',s)
    note(f'Comparison: {a.comparison}; cases: {CASES}; expected seeds per case: {EXPECTED_SEEDS}.')
    if a.allow_partial: note('PILOT ONLY: missing runs and unequal budgets may affect comparisons.')
    def save(name):
        if a.allow_partial: plt.gcf().suptitle('PILOT – not an official comparison',fontsize=10)
        plt.tight_layout()
        for ext in ['png','svg']: plt.savefig(output/f'{name}.{ext}',dpi=a.dpi,bbox_inches='tight')
        plot_paths.append(output/f'{name}.png')
        plt.close()
    def read(run,name):
        path=source/run.simulation/f'{name}.csv'
        if not path.exists(): return pd.DataFrame()
        try: return pd.read_csv(path)
        except pd.errors.EmptyDataError: return pd.DataFrame()
    if a.collect:
        import plot_results as single
        from sqlalchemy import create_engine, text
        import json
        single.show_figures=False
        # Suppress per-run figure files in the supplied updated single-run script.
        if not hasattr(single,'save_figures'):
            note('Original plot_results.py detected: --collect also creates single-run figures. Use updated script to suppress them.')
        else: single.save_figures=False
        engine=create_engine('postgresql://assume:assume@localhost:5432/assume')
        try:
            for run in manifest.itertuples(index=False):
                if (source/run.simulation/'run_summary.csv').exists() and not a.refresh: continue
                params={'simulation':run.simulation}
                def query(t): return pd.read_sql_query(text(f'SELECT * FROM {t} WHERE simulation = :simulation'),engine,params=params)
                rl=query('rl_params')
                if rl.empty:
                    note(f'{run.simulation}: no database data.'); continue
                single.simulation=run.simulation; single.initial_episodes=int(run.initial_episodes)
                single.final_policy_verified=str(run.final_policy_verified).lower()=='true'
                tp=Path('thesis/results')/run.simulation/'timing.json'
                timing=json.loads(tp.read_text(encoding='utf-8')) if tp.exists() else None
                single.analyze(rl, *[query(t) for t in ['rl_grad_params','rl_meta','market_orders','market_meta']],source/run.simulation,timing=timing)
        finally: engine.dispose()
    summaries=[]; curves={k:[] for k in ['reward','coverage','acf','clearing','actor_gradient','critic_gradient']}; distributions={k:[] for k in ['bids','markup']}; raw_frames=[]; market_frames={k:[] for k in ['bid_price','clearing_price','bid_cost_proxy']}
    for run in manifest.itertuples(index=False):
        s=read(run,'run_summary')
        if s.empty:
            note(f'{run.simulation}: missing run summary.'); continue
        if len(s)!=1 or str(s.iloc[0].simulation)!=run.simulation: raise ValueError(f'Invalid run summary: {run.simulation}')
        r=s.iloc[0].to_dict(); tag={'configuration':run.configuration,'seed':run.seed,'simulation':run.simulation}
        if int(r['initial_episodes_excluded'])!=int(run.initial_episodes): raise ValueError(f'Initial episodes mismatch: {run.simulation}')
        expected_agents=1 if a.scenario=='02a' else 5
        if int(r['learning_agents'])!=expected_agents: raise ValueError(f'Agent count mismatch: {run.simulation}')
        verified=str(run.final_policy_verified).lower()=='true'
        # Do not silently equate last periodic evaluation and final policy.
        at_end=r.get('last_periodic_evaluation_training_episode')==r.get('training_episodes')
        r['final_evaluation_reward']=r.get('last_periodic_evaluation_reward',np.nan) if verified and at_end else np.nan
        r['final_profit_eur']=r.get('last_periodic_evaluation_profit_eur',np.nan) if verified and at_end else np.nan
        if not verified or not at_end: note(f'{run.simulation}: final policy reward/profit not verified; kept separate from periodic reward.')
        g=read(run,'gradient_statistics_by_agent')
        if not g.empty:
            for net, block in g.groupby('network'):
                for col in ['median','std','p95']:
                    if len(block)==expected_agents: r[f'{net}_gradient_{col}']=block[col].mean(skipna=False)
        noise=read(run,'noise_statistics_by_agent')
        if not noise.empty and len(noise)==expected_agents*2:
            for col in ['rms','action_boundary_fraction','missing_clean_fraction']:
                r[f'noise_{col}']=noise[col].mean(skipna=False)
        # New raw-gradient and loss measurements (equal agent weighting).
        raw=read(run,'gradient_update_data')
        if not raw.empty:
            raw_frames.append(raw.assign(**tag))
            r.update(raw_run_metrics(raw,expected_agents,a.clip_threshold))
        else: note(f'{run.simulation}: no raw gradient update data; extended loss diagnostics unavailable.')
        # Evaluation AUC is normalized by its actual observed interval.
        try:
            start,end=float(r.get('evaluation_auc_start_step',np.nan)),float(r.get('evaluation_auc_end_step',np.nan))
            r['normalized_evaluation_auc']=float(r.get('evaluation_auc',np.nan))/(end-start) if end>start else np.nan
        except (ValueError,TypeError): r['normalized_evaluation_auc']=np.nan
        ac=read(run,'autocorrelation_run')
        if not ac.empty:
            for d in [0,1]:
                v=ac[(ac.dimension==d)&(ac.lag==1)].acf
                if len(v)==1:r[f'acf_lag1_action_{d}']=v.iloc[0]
        # Check available evaluation noise evidence. Missing means unverified, not noisy.
        checks=[r.get(f'eval_clean_missing_fraction_{d}',np.nan) for d in [0,1]]+[r.get(f'eval_noise_max_abs_{d}',np.nan) for d in [0,1]]
        r['eval_noise_logging_verified_zero']=all(pd.notna(v) and v==0 for v in checks)
        # Pilot economic exports are explicitly NOT presented as final-policy data.
        if a.allow_partial:
            bid=read(run,'market_run_bids')
            clear=read(run,'market_run_clearing_prices')
            mc=read(run,'last_periodic_evaluation_marginal_cost')
            if not bid.empty and {'unit_id','price'}<=set(bid) and bid.unit_id.nunique()==expected_agents and bid.price.notna().all():
                market_frames['bid_price'].append(bid[['unit_id','price']].rename(columns={'price':'value'}).assign(**tag))
                r['pilot_median_bid_price']=bid.groupby('unit_id').price.median().mean()
                if not mc.empty and {'datetime','unit','marginal_cost'}<=set(mc) and 'start_time' in bid:
                    b=bid.copy();m=mc.rename(columns={'datetime':'start_time','unit':'unit_id'}).copy()
                    b['start_time']=pd.to_datetime(b.start_time);m['start_time']=pd.to_datetime(m.start_time)
                    keys=['unit_id','start_time']
                    if not m.duplicated(keys).any():
                        j=b.merge(m[keys+['marginal_cost']],on=keys,how='left',validate='many_to_one')
                        r['pilot_bid_cost_match_fraction']=j.marginal_cost.notna().mean()
                        if r['pilot_bid_cost_match_fraction']==1:
                            j['value']=j.price-j.marginal_cost
                            market_frames['bid_cost_proxy'].append(j[['unit_id','value']].assign(**tag))
                            r['pilot_median_bid_cost_proxy']=j.groupby('unit_id').value.median().mean()
            if not clear.empty and 'price' in clear and clear.price.notna().all():
                if 'market_id' in clear:clear=clear[clear.market_id=='EOM']
                if not clear.empty:
                    r['pilot_mean_clearing_price']=clear.price.mean()
                    market_frames['clearing_price'].append(clear[['price']].rename(columns={'price':'value'}).assign(**tag))
        summaries.append({**r,**tag})
        def add(kind,df):
            if not df.empty: curves[kind].append(df.assign(**tag))
        ge=read(run,'gradient_statistics_by_episode')
        if not ge.empty:
            for net in ['actor','critic']:
                block=ge[ge.network==net].groupby('episode')['median'].agg(['mean','count']).reset_index()
                add(f'{net}_gradient',block.loc[block['count']==expected_agents,['episode','mean']].rename(columns={'mean':'gradient_median'}))
        rew=read(run,'evaluation_reward')
        if not rew.empty: add('reward',rew[['logged_environment_steps','reward']].dropna())
        cov=read(run,'cumulative_coverage_by_agent')
        if not cov.empty:
            c=cov.groupby('episode').coverage_percent.agg(['mean','count']).reset_index()
            add('coverage',c.loc[c['count']==expected_agents,['episode','mean']].rename(columns={'mean':'coverage_percent'}))
        acf=read(run,'autocorrelation_run')
        if not acf.empty: add('acf',acf[['dimension','lag','acf']].dropna())
        clearing=read(run,'market_run_clearing_prices')
        if verified and not clearing.empty:
            clearing=clearing[clearing.market_id=='EOM'].copy(); clearing['product_start']=pd.to_datetime(clearing.product_start)
            if clearing.product_start.duplicated().any(): note(f'{run.simulation}: duplicate market timestamps, clearing prices skipped.')
            else:
                add('clearing',clearing[['product_start','price']]); summaries[-1]['mean_clearing_price_eur_mwh']=clearing.price.mean()
        for kind,name,col in [('bids','market_run_bids','price'),('markup','market_run_bid_markup','markup')]:
            if not verified: continue
            df=read(run,name)
            if not df.empty and col in df:
                if df[col].isna().any(): note(f'{run.simulation}: incomplete {kind}, omitted.'); continue
                distributions[kind].append(df[['unit_id',col]].assign(**tag).rename(columns={col:'value'}))
    if not summaries: raise ValueError('No run exports found. Check manifest IDs, use --collect, or run plot_results.py first.')
    runs=pd.DataFrame(summaries)
    runs.to_csv(output/'run_metrics.csv',index=False)
    counts=runs.groupby('configuration').seed.nunique().reindex(CASES,fill_value=0)
    counts.rename('n_runs').to_csv(output/'run_counts.csv')
    if not a.allow_partial:
        if not (counts==EXPECTED_SEEDS).all(): raise ValueError(f'Incomplete official run set: {counts.to_dict()}. Use --allow-partial for pilot.')
        for col in ['training_episodes','logged_environment_steps','initial_episodes_excluded','bins_per_dimension']:
            if runs[col].nunique(dropna=False)!=1: raise ValueError(f'Unequal {col}; check training budgets and settings.')
        if not (runs.training_episodes==100).all() or not (runs.initial_episodes_excluded==5).all(): raise ValueError('Complete comparison requires 100 episodes and 5 initial episodes.')
    def concat(items): return pd.concat(items,ignore_index=True) if items else pd.DataFrame()
    def curve(kind,x,y,xlabel,ylabel,title,dimension=None):
        df=concat(curves[kind])
        if dimension is not None and not df.empty: df=df[df.dimension==dimension]
        name=kind+(f'_action_{dimension}' if dimension is not None else '')
        if df.empty: note(f'{name}: no data.'); return
        if df.duplicated(['configuration','seed',x]).any(): raise ValueError(f'Duplicate curve points: {name}')
        stats=df.groupby(['configuration',x])[y].agg(mean='mean',sd='std',n='count').reset_index()
        stats.to_csv(output/f'{name}_curve_statistics.csv',index=False)
        if not a.allow_partial:
            full=stats[stats.n==EXPECTED_SEEDS]
            shared=set.intersection(*(set(full.loc[full.configuration==c,x]) for c in CASES))
            if len(shared)!=stats[x].nunique(): note(f'{name}: only shared complete points shown; missing points are not interpolated.')
            stats=full[full[x].isin(shared)]
        if stats.empty: note(f'{name}: no common complete curve points.'); return
        plt.figure(figsize=(9,5))
        for case in CASES:
            g=stats[stats.configuration==case].sort_values(x)
            if g.empty: continue
            xx=g[x].to_numpy(); yy=g['mean'].to_numpy(float); sd=g.sd.to_numpy(float)
            plt.plot(xx,yy,marker='o' if len(g)<30 else None,color=COLORS[case],label=f'{LABELS[case]} (n={g.n.min()})' if g.n.min()==g.n.max() else f'{LABELS[case]} (n={g.n.min()}–{g.n.max()})')
            if np.isfinite(sd).any(): plt.fill_between(xx,yy-sd,yy+sd,color=COLORS[case],alpha=.14)
        plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title); plt.legend()
        if kind=='acf': plt.ylim(-1,1); plt.axhline(0,color='gray',linestyle='--',linewidth=.8)
        if kind=='coverage': plt.ylim(0,100)
        if kind=='clearing': plt.gcf().autofmt_xdate()
        save(name)
    curve('reward','logged_environment_steps','reward','Logged environment steps [–]','Cumulative evaluation reward [–]','Evaluation reward (mean ± SD across runs)')
    curve('coverage','episode','coverage_percent','Training episode [–]','Cumulative action space coverage [%]','Exploration coverage (mean ± SD across runs)')
    for d in [0,1]: curve('acf','lag','acf','Lag [h]','Autocorrelation coefficient [–]',f'Effective noise: action {d} (mean ± SD across runs)',d)
    for net in ['actor','critic']:
        curve(f'{net}_gradient','episode','gradient_median','Training episode [–]',f'{net.title()} gradient L2 norm [–]',f'{net.title()} gradient: episode median (mean ± SD across runs)')
    curve('clearing','product_start','price','Simulation time','Clearing price [€/MWh]','Final market clearing price (mean ± SD across runs)')
    metrics=[('mean_final_coverage_percent','Final coverage [%]'),('actor_gradient_median','Actor gradient median [–]'),('critic_gradient_median','Critic gradient median [–]'),('actor_gradient_std','Actor gradient SD [–]'),('critic_gradient_std','Critic gradient SD [–]'),('actor_gradient_p95','Actor gradient 95th percentile [–]'),('critic_gradient_p95','Critic gradient 95th percentile [–]'),('mean_absolute_eval_reward_change','Mean absolute evaluation reward change [–]'),('late_evaluation_reward_std','Late evaluation reward SD [–]'),('final_evaluation_reward','Final evaluation reward [–]'),('evaluation_auc','Evaluation reward AUC [reward × steps]'),('training_duration_seconds','Training duration [s]'),('final_profit_eur','Total learning-agent profit [€]'),('mean_clearing_price_eur_mwh','Mean clearing price [€/MWh]'),('noise_rms','Effective noise RMS [–]')]
    if runs.final_evaluation_reward.isna().any(): metrics.append(('last_periodic_evaluation_reward','Last periodic evaluation reward [–]'))
    metrics += [
        ('actor_gradient_raw_mean','Mean actor gradient L2 norm'),
        ('critic_gradient_raw_mean','Mean critic gradient L2 norm'),
        ('critic_loss_raw_mean','Mean critic loss'),
        ('critic_loss_raw_std','Within-run critic loss SD'),
        ('critic_gradient_above_threshold_percent',f'Critic norm > {a.clip_threshold:g} [%] (not verified clipping)'),
        ('evaluation_reward_std_within_run','Within-run evaluation reward SD'),
        ('normalized_evaluation_auc','Normalized evaluation AUC [reward]'),
        ('acf_lag1_action_0','Lag-1 ACF, action dimension 1'),
        ('acf_lag1_action_1','Lag-1 ACF, action dimension 2'),
    ]
    if a.allow_partial:
        metrics += [('last_periodic_evaluation_profit_eur','Last periodic evaluation profit [€]'),
                    ('pilot_median_bid_price','Pilot median bid price [€/MWh]'),
                    ('pilot_mean_clearing_price','Pilot mean clearing price [€/MWh]'),
                    ('pilot_median_bid_cost_proxy','Pilot bid-minus-cost proxy [€/MWh]; policy unverified')]
    stat_rows=[]; paired=[]
    for col,label in metrics:
        if col not in runs: note(f'{col}: not available.'); continue
        data=runs[['configuration','seed',col]].dropna()
        if col in ['evaluation_auc','normalized_evaluation_auc'] and not data.empty:
            valid=runs.dropna(subset=[col]); bounds=valid[['evaluation_auc_start_step','evaluation_auc_end_step']].drop_duplicates()
            if len(bounds)!=1: note('AUC omitted: different evaluation intervals.'); continue
        groups=[(c,data.loc[data.configuration==c,col].to_numpy(float)) for c in CASES]
        for c,values in groups:
            stat_rows.append({'metric':col,'configuration':c,'n':len(values),'mean':np.mean(values) if len(values) else np.nan,'sd':np.std(values,ddof=1) if len(values)>1 else np.nan,'median':np.median(values) if len(values) else np.nan})
        if not a.allow_partial and any(len(v)!=EXPECTED_SEEDS for _,v in groups): note(f'{col}: incomplete official data; plot omitted.'); continue
        groups=[(c,v) for c,v in groups if len(v)]
        if not groups: continue
        optional={'actor_gradient_median','critic_gradient_median','actor_gradient_p95','critic_gradient_p95','late_evaluation_reward_std','mean_clearing_price_eur_mwh','noise_rms'}
        if a.diagnostics or col not in optional:
            fig,ax=plt.subplots(figsize=(8,5)); ax.boxplot([v for _,v in groups],showfliers=False,showmeans=True)
            for i,(c,v) in enumerate(groups,1): ax.scatter(np.linspace(i-.09,i+.09,len(v)),v,s=18,color=COLORS[c],alpha=.8,zorder=3)
            ax.set_xticks(range(1,len(groups)+1),[f'{LABELS[c]}\n(n={len(v)})' for c,v in groups]); ax.set_ylabel(label); ax.set_title(label); save(col)
        wide=data.pivot(index='seed',columns='configuration',values=col)
        for ref,c in [('C1','C2'),('C2','C3'),('C2','C4'),
                      ('C1','C2_ONLY_CRITIC'),('C1','C2_ONLY_ACTOR'),
                      ('C2','C2_ONLY_CRITIC'),('C2','C2_ONLY_ACTOR'),
                      ('C2_ONLY_CRITIC','C2_ONLY_ACTOR')]:
            if ref in wide and c in wide:
                for seed,delta in (wide[c]-wide[ref]).dropna().items(): paired.append({'metric':col,'comparison':f'{c}-{ref}','seed':seed,'difference':delta})
    pd.DataFrame(stat_rows,columns=['metric','configuration','n','mean','sd','median']).to_csv(output/'configuration_statistics.csv',index=False)
    pd.DataFrame(paired,columns=['metric','comparison','seed','difference']).to_csv(output/'paired_seed_differences.csv',index=False)
    for kind,items in distributions.items():
        df=concat(items)
        if df.empty: note(f'{kind}: no verified complete exports.'); continue
        edges=np.histogram_bin_edges(df.value.to_numpy(float),bins=30)
        rows=[]
        for (c,seed),run in df.groupby(['configuration','seed']):
            if run.unit_id.nunique()!=(1 if a.scenario=='02a' else 5): note(f'{kind}: missing agent for {c}/{seed}.'); continue
            # Equal agent and run weights, not pooled offer counts.
            hist=np.mean([np.histogram(g.value,bins=edges)[0]/len(g) for _,g in run.groupby('unit_id')],axis=0)*100
            rows.extend({'configuration':c,'seed':seed,'bin':i,'percent':v} for i,v in enumerate(hist))
        if not rows: continue
        st=pd.DataFrame(rows).groupby(['configuration','bin']).percent.agg(mean='mean',sd='std',n='count').reset_index(); st['left']=st.bin.map(lambda i:edges[i]); st['right']=st.bin.map(lambda i:edges[i+1]); st.to_csv(output/f'{kind}_distribution_statistics.csv',index=False)
        if not a.allow_partial and any((st.loc[st.configuration==c,'n']!=EXPECTED_SEEDS).any() or st.loc[st.configuration==c].empty for c in CASES): note(f'{kind}: incomplete official data; plot omitted.'); continue
        plt.figure(figsize=(9,5))
        for c,g in st.groupby('configuration'):
            plt.stairs(g.sort_values('bin')['mean'],edges,label=f'{LABELS[c]} (n={g.n.min()})',color=COLORS[c])
        plt.legend(); plt.xlabel('Submitted bid price [€/MWh]' if kind=='bids' else 'Bid markup [€/MWh]'); plt.ylabel('Offers per bin [%]'); plt.title('Final market offers: mean distribution across runs'); save(f'{kind}_distribution')
    additional_plots(raw_frames,concat(curves['reward']),market_frames,runs,counts,
                     1 if a.scenario=='02a' else 5,a.allow_partial,a.clip_threshold,a.early_updates,output,save,note)
    if not a.skip_json_diagnostics:
        json_diagnostics_analysis(manifest,raw_frames,Path(a.diagnostics_root),
                                  1 if a.scenario=='02a' else 5,a.json_session,
                                  output,save,note,a.diagnostics)
    pd.DataFrame(stat_rows,columns=['metric','configuration','n','mean','sd','median']).to_csv(output/'proposal_metric_summary.csv',index=False)
    quality_cols=['configuration','seed','simulation','eval_noise_logging_verified_zero',
                  'final_evaluation_reward','final_profit_eur','training_duration_seconds','pilot_bid_cost_match_fraction']
    runs.reindex(columns=quality_cols).to_csv(output/'evaluation_data_quality.csv',index=False)
    print('\nAggregate results (mean across available runs):')
    if stat_rows:
        print(pd.DataFrame(stat_rows).pivot(index='metric',columns='configuration',values='mean').round(5).to_string())
    note('Raw diagnostics aggregate updates within each learning agent, then agents within each seed, then seeds within each case. The similar-loss graph averages agent medians within each seed, then across seeds.')
    note('Pilot market diagnostics are not verified final-policy results. Timestamp matching alone does not verify policy identity or cost definition.')
    note('Logged environment steps may be reconstructed from exports; AUC uses only the common recorded evaluation interval.')
    note('SD bands describe variability between runs, not confidence intervals. Gradient summary averages agent-level statistics; not independent agent replicates.')
    note('Manifest seeds and policy verification are user declarations, not proof of actual RNG state or checkpoint identity. Check run metadata independently.')
    (output/'analysis_notes.txt').write_text('\n'.join(notes),encoding='utf-8')
    print('Saved comparison:',output.resolve())
    if not a.no_show:
        show_gallery(plot_paths,note)
        (output/'analysis_notes.txt').write_text('\n'.join(notes),encoding='utf-8')

if __name__=='__main__': main()