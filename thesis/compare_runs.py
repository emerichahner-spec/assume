"""Compare ASSUME thesis runs from thesis/figures/<simulation>/ CSV exports.
Run from the repository root. See --help. No simulation is launched.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CASES = ['C1', 'C2', 'C3', 'C4']
LABELS = {'C1':'Baseline', 'C2':'LN', 'C3':'LN + Pink', 'C4':'LN + Parameter'}
COLORS = dict(zip(CASES, ['#555555','#0072B2','#D55E00','#009E73']))
plt.rcParams.update({'figure.dpi':150,'savefig.dpi':600,'font.size':11,
                     'axes.grid':True,'grid.alpha':.2,'svg.fonttype':'path'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default='thesis/run_manifest.csv')
    p.add_argument('--scenario',choices=['02a','02b'],required=True)
    p.add_argument('--source',default='thesis/figures')
    p.add_argument('--output',default='thesis/comparisons')
    p.add_argument('--allow-partial',action='store_true',help='Pilot only: permit missing runs and nonmatching budgets; show n at each point in CSV.')
    p.add_argument('--diagnostics',action='store_true',help='Also plot secondary diagnostic metrics (all remain in CSV).')
    p.add_argument('--collect',action='store_true',help='Read missing run exports from TimescaleDB using plot_results.py. No simulation is launched.')
    p.add_argument('--refresh',action='store_true',help='Re-export all runs (requires --collect).')
    a=p.parse_args()
    if a.refresh and not a.collect: p.error('--refresh requires --collect')
    manifest=pd.read_csv(a.manifest,dtype={'scenario':str,'configuration':str,'seed':str,'simulation':str})
    required=['scenario','configuration','seed','simulation','initial_episodes','final_policy_verified']
    if not set(required)<=set(manifest): raise ValueError(f'Manifest requires {required}')
    manifest=manifest[manifest.scenario==a.scenario].copy()
    if manifest.empty: raise ValueError('No matching scenario in manifest.')
    if manifest[required].isna().any().any(): raise ValueError('Missing manifest field.')
    if not manifest.configuration.isin(CASES).all(): raise ValueError('Unknown configuration.')
    if manifest.duplicated(['configuration','seed']).any() or manifest.simulation.duplicated().any(): raise ValueError('Duplicate run or seed in manifest.')
    if not manifest.final_policy_verified.astype(str).str.lower().isin(['true','false']).all(): raise ValueError('Use true or false for final_policy_verified.')
    if not a.allow_partial:
        seedsets=[set(manifest.loc[manifest.configuration==c,'seed']) for c in CASES]
        if any(len(s)!=10 or s!=seedsets[0] for s in seedsets): raise ValueError('Official comparisons require the same ten distinct seeds in each case.')
    source=Path(a.source); output=Path(a.output)/a.scenario/('pilot' if a.allow_partial else 'full')
    output.mkdir(parents=True,exist_ok=True)
    notes=[]
    def note(s): notes.append(s); print('NOTE:',s)
    if a.allow_partial: note('PILOT ONLY: missing runs and unequal budgets may affect comparisons.')
    def save(name):
        if a.allow_partial: plt.gcf().suptitle('PILOT – not an official comparison',fontsize=10)
        plt.tight_layout()
        for ext in ['png','svg']: plt.savefig(output/f'{name}.{ext}',dpi=600,bbox_inches='tight')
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
    summaries=[]; curves={k:[] for k in ['reward','coverage','acf','clearing','actor_gradient','critic_gradient']}; distributions={k:[] for k in ['bids','markup']}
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
        if not (counts==10).all(): raise ValueError(f'Incomplete official run set: {counts.to_dict()}. Use --allow-partial for pilot.')
        for col in ['training_episodes','logged_environment_steps','initial_episodes_excluded','bins_per_dimension']:
            if runs[col].nunique(dropna=False)!=1: raise ValueError(f'Unequal {col}; check training budgets and settings.')
        if not (runs.training_episodes==100).all() or not (runs.initial_episodes_excluded==5).all(): raise ValueError('Official proposal requires 100 episodes and 5 initial episodes.')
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
            full=stats[stats.n==10]
            shared=set.intersection(*(set(full.loc[full.configuration==c,x]) for c in CASES))
            if len(shared)!=stats[x].nunique(): note(f'{name}: only shared complete points shown; missing points are not interpolated.')
            stats=full[full[x].isin(shared)]
        if stats.empty: note(f'{name}: no common complete curve points.'); return
        plt.figure(figsize=(9,5))
        for case in CASES:
            g=stats[stats.configuration==case].sort_values(x)
            if g.empty: continue
            xx=g[x].to_numpy(); yy=g['mean'].to_numpy(float); sd=g.sd.to_numpy(float)
            plt.plot(xx,yy,marker='o' if len(g)<30 else None,color=COLORS[case],label=f'{LABELS[case]} (n={g.n.min()}–{g.n.max()})')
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
    stat_rows=[]; paired=[]
    for col,label in metrics:
        if col not in runs: note(f'{col}: not available.'); continue
        data=runs[['configuration','seed',col]].dropna()
        if col=='evaluation_auc' and not data.empty:
            valid=runs.dropna(subset=[col]); bounds=valid[['evaluation_auc_start_step','evaluation_auc_end_step']].drop_duplicates()
            if len(bounds)!=1: note('AUC omitted: different evaluation intervals.'); continue
        groups=[(c,data.loc[data.configuration==c,col].to_numpy(float)) for c in CASES]
        for c,values in groups:
            if len(values): stat_rows.append({'metric':col,'configuration':c,'n':len(values),'mean':np.mean(values),'sd':np.std(values,ddof=1) if len(values)>1 else np.nan,'median':np.median(values)})
        if not a.allow_partial and any(len(v)!=10 for _,v in groups): note(f'{col}: incomplete official data; plot omitted.'); continue
        groups=[(c,v) for c,v in groups if len(v)]
        if not groups: continue
        optional={'actor_gradient_median','critic_gradient_median','actor_gradient_p95','critic_gradient_p95','late_evaluation_reward_std','mean_clearing_price_eur_mwh','noise_rms'}
        if a.diagnostics or col not in optional:
            fig,ax=plt.subplots(figsize=(8,5)); ax.boxplot([v for _,v in groups],showfliers=False)
            for i,(c,v) in enumerate(groups,1): ax.scatter(np.linspace(i-.09,i+.09,len(v)),v,s=18,color=COLORS[c],alpha=.8,zorder=3)
            ax.set_xticks(range(1,len(groups)+1),[f'{LABELS[c]}\n(n={len(v)})' for c,v in groups]); ax.set_ylabel(label); ax.set_title(label); save(col)
        wide=data.pivot(index='seed',columns='configuration',values=col)
        for ref,c in [('C1','C2'),('C2','C3'),('C2','C4')]:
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
        if not a.allow_partial and any((st.loc[st.configuration==c,'n']!=10).any() or st.loc[st.configuration==c].empty for c in CASES): note(f'{kind}: incomplete official data; plot omitted.'); continue
        plt.figure(figsize=(9,5))
        for c,g in st.groupby('configuration'):
            plt.stairs(g.sort_values('bin')['mean'],edges,label=f'{LABELS[c]} (n={g.n.min()})',color=COLORS[c])
        plt.legend(); plt.xlabel('Submitted bid price [€/MWh]' if kind=='bids' else 'Bid markup [€/MWh]'); plt.ylabel('Offers per bin [%]'); plt.title('Final market offers: mean distribution across runs'); save(f'{kind}_distribution')
    note('SD bands describe variability between runs, not confidence intervals. Gradient summary averages agent-level statistics; not independent agent replicates.')
    note('Manifest seeds and policy verification are user declarations, not proof of actual RNG state or checkpoint identity. Check run metadata independently.')
    (output/'analysis_notes.txt').write_text('\n'.join(notes),encoding='utf-8')
    print('Saved comparison:',output.resolve())

if __name__=='__main__': main()
