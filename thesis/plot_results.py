"""ASSUME thesis: five core plots and complete CSV exports per run.
Compatible with compare_runs.py --collect. Run from repository root.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text

# Change these for each run. Keep bin count and lag range fixed in comparisons.
simulation = "example_02a_c1_seed_02"
initial_episodes = 5
bins = 20
max_lag = 24
clipping_threshold = None  # Set only after verifying pre-clipping norms locally.
final_policy_verified = False  # True only after verifying market run uses same final policy as last evaluation.
show_figures = True
save_figures = True  # Batch collection can disable single-run figure files.

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 600,
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14,
    "axes.labelsize": 12, "legend.fontsize": 10, "lines.linewidth": 1.5,
    "axes.grid": True, "grid.alpha": 0.2, "svg.fonttype": "path",
    "figure.facecolor": "white", "savefig.facecolor": "white"})


def analyze(rl, grad, meta, orders, market, output, timing=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    notes = []
    plot_dir = output / "plots"
    if save_figures:
        plot_dir.mkdir(exist_ok=True)
    def note(message):
        notes.append(message)
        print("NOTE:", message)
    def save(name):
        if not save_figures:
            plt.close()
            return
        if not plt.gcf().get_constrained_layout():
            plt.tight_layout()
        for ext in ("png", "svg"):
            plt.savefig(plot_dir / f"{name}.{ext}", dpi=600, bbox_inches="tight")
        if not show_figures:
            plt.close()
    def csv(name, data):
        data.to_csv(output / f"{name}.csv", index=False)
    def line(data, x, y, title, xlabel, ylabel, name, group=None, markers=False):
        if not save_figures:
            return
        if data.empty or not data[y].notna().any():
            note(f"No usable values for {name}.")
            return
        plt.figure(figsize=(9, 5))
        groups = data.groupby(group) if group else [(None, data)]
        for label, g in groups:
            g = g.sort_values(x)
            plt.plot(g[x], g[y], marker="o" if markers else None, label=label)
        if group:
            plt.legend()
        plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
        save(name)
    def stats(s):
        s = pd.to_numeric(s, errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        return {"n": len(s), "mean": s.mean(), "median": s.median(),
                "std": s.std(), "p95": s.quantile(.95), "max": s.max(),
                "min": s.min(), "iqr": s.quantile(.75)-s.quantile(.25)}

    if rl.empty:
        raise ValueError(f"No rl_params rows for {simulation}")
    rl = rl.copy()
    rl["datetime"] = pd.to_datetime(rl["datetime"])
    key = ["evaluation_mode", "episode", "unit", "datetime"]
    if rl.duplicated(key).any():
        raise ValueError("Duplicate RL timestamps per episode and agent. Check database before analysis.")
    train = rl[rl.evaluation_mode == False].copy()
    ev = rl[rl.evaluation_mode == True].copy()
    explore = train[train.episode > initial_episodes].copy()
    print(f"Training rows: {len(train)}, evaluation rows: {len(ev)}")
    # Count shared logged decision timestamps only once across agents.
    steps = train.groupby("episode").datetime.nunique().sort_index().cumsum().rename("logged_environment_steps").reset_index()
    steps = steps.rename(columns={"episode": "training_episode"})
    csv("environment_steps", steps)
    note("Environment steps are reconstructed from unique logged training decision times; verify completeness against simulator.")
    summary = {"simulation": simulation, "initial_episodes_excluded": initial_episodes,
               "bins_per_dimension": bins, "training_episodes": train.episode.nunique(),
               "learning_agents": train.unit.nunique(), "logged_environment_steps": int(steps.logged_environment_steps.max()) if len(steps) else 0}

    # 1. Training and evaluation reward, summed over time, then averaged across agents.
    def episode_rewards(data):
        per_agent = data.groupby(["episode", "unit"])["reward"].sum(min_count=1).reset_index()
        return per_agent, per_agent.groupby("episode", as_index=False).reward.mean()
    tr_agent, tr = episode_rewards(train)
    csv("training_reward_by_agent", tr_agent)
    csv("training_reward", tr)
    ev_agent, rewards = episode_rewards(ev)
    csv("evaluation_reward_by_agent", ev_agent)
    mapping = meta.loc[meta.evaluation_mode == True,["episode","eval_episode"]].drop_duplicates().rename(columns={"episode":"training_episode"})
    if mapping.eval_episode.duplicated().any():
        raise ValueError("Evaluation mapping ambiguous in rl_meta.")
    rewards = rewards.merge(mapping, left_on="episode",right_on="eval_episode",how="left",validate="one_to_one")
    if rewards.training_episode.isna().any():
        note("Unmapped evaluation rows: excluded from learning curve; inspect rl_meta.")
    rewards = rewards.merge(steps,on="training_episode",how="left").sort_values("training_episode")
    csv("evaluation_reward",rewards)
    valid = rewards.dropna(subset=["logged_environment_steps","reward"])
    line(valid,"logged_environment_steps","reward","Evaluation learning curve","Logged environment steps","Cumulative evaluation reward [–]","evaluation_reward",markers=True)
    if len(valid):
        summary["last_periodic_evaluation_reward"] = float(valid.reward.iloc[-1])
        summary["last_periodic_evaluation_training_episode"] = int(valid.training_episode.iloc[-1])
    if len(valid) >= 2:
        summary["mean_absolute_eval_reward_change"] = float(valid.reward.diff().abs().mean())
        summary["evaluation_reward_std_within_run"] = float(valid.reward.std())
        late = valid[valid.training_episode >= .8 * train.episode.max()]
        summary["late_evaluation_reward_std"] = float(late.reward.std()) if len(late)>=2 else None
        x = valid.logged_environment_steps.to_numpy(float); y = valid.reward.to_numpy(float)
        # Trapezoidal AUC over observed interval only; no invented initial reward.
        summary["evaluation_auc"] = float(np.sum(np.diff(x)*(y[1:]+y[:-1])/2))
        summary["evaluation_auc_start_step"] = int(x[0]); summary["evaluation_auc_end_step"] = int(x[-1])
    else:
        note("Reward changes and AUC need at least two mapped evaluations.")

    # 2. Gradients and losses. Actor steps with missing values are not replaced with zero.
    grad = grad[grad.evaluation_mode == False].sort_values(["unit","episode","step"]).copy()
    grad["logged_update"] = grad.groupby("unit").cumcount()+1
    csv("gradient_update_data", grad[[c for c in ("unit", "episode", "step", "logged_update", "actor_total_grad_norm", "critic_total_grad_norm", "actor_loss", "critic_loss") if c in grad]])
    grad_stats = []
    grad_episode_stats = []
    for network in ("actor","critic"):
        col = f"{network}_total_grad_norm"
        g = grad.dropna(subset=[col])
        line(g,"logged_update",col,f"{network.title()} gradient norm","Logged update index",f"{network.title()} gradient L2 norm [–]",f"{network}_gradient_norm",group="unit")
        for (unit, ep), block in g.groupby(["unit", "episode"]):
            grad_episode_stats.append({"network": network, "unit": unit, "episode": ep, **stats(block[col])})
        for unit, vals in g.groupby("unit"):
            row = {"network":network,"unit":unit,**stats(vals[col])}
            if clipping_threshold is not None:
                row["fraction_above_clip_threshold"] = (vals[col]>clipping_threshold).mean()
            grad_stats.append(row)
    csv("gradient_statistics_by_agent",pd.DataFrame(grad_stats))
    csv("gradient_statistics_by_episode",pd.DataFrame(grad_episode_stats))

    # 3. Coverage with common [-1,1] bins, separately for every agent.
    coverage_rows = []
    coverage_summary = []
    heatmaps = []
    for unit, g in explore.groupby("unit"):
        cumulative = np.zeros((bins,bins))
        for ep, block in g.groupby("episode", sort=True):
            a = block[["actions_0","actions_1"]].to_numpy(float)
            if not np.isfinite(a).all() or (np.abs(a)>1+1e-6).any():
                raise ValueError(f"Invalid or out-of-range action: {unit}, episode {ep}")
            h,xe,ye = np.histogram2d(np.clip(a[:,0],-1,1),np.clip(a[:,1],-1,1),bins=bins,range=[[-1,1],[-1,1]])
            cumulative += h
            coverage_rows.append({"unit":unit,"episode":ep,"coverage_percent":100*np.count_nonzero(cumulative)/cumulative.size})
        coverage_summary.append({"unit":unit,"coverage_percent":100*np.count_nonzero(cumulative)/cumulative.size,"n_actions":int(cumulative.sum())})
        heatmaps.append((unit, xe, ye, cumulative.copy(), coverage_summary[-1]["coverage_percent"]))
    if save_figures and heatmaps:
        # One figure even for five learning agents; common color scale.
        n = len(heatmaps)
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4.4*cols+0.7, 4.1*rows),
                                 squeeze=False, layout="constrained")
        vmax = max(1, max(h.max() for _, _, _, h, _ in heatmaps))
        active_axes = []
        for ax, (unit, xe, ye, h, percent) in zip(axes.flat, heatmaps):
            mesh = ax.pcolormesh(xe, ye, h.T, cmap="Blues", shading="flat", vmin=0, vmax=vmax)
            ax.set(xlabel="Action 0 [–]", ylabel="Action 1 [–]", xlim=(-1,1), ylim=(-1,1),
                   title=f"{unit}: {percent:.1f}% coverage")
            ax.set_aspect("equal"); ax.grid(False)
            active_axes.append(ax)
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        fig.colorbar(mesh, ax=active_axes, label="Number of visits [–]")
        fig.suptitle("Action space coverage (after initial exploration)")
        save("action_space_coverage")
    cov = pd.DataFrame(coverage_rows,columns=["unit","episode","coverage_percent"])
    csv("cumulative_coverage_by_agent",cov); csv("final_coverage_by_agent",pd.DataFrame(coverage_summary))
    if coverage_summary:
        summary["mean_final_coverage_percent"] = float(np.mean([r["coverage_percent"] for r in coverage_summary]))

    # 4. Effective noise: executed minus clean. ACF within each episode, then each agent.
    cols = [f"actions_clean_{d}" for d in (0,1)]
    if all(c in rl for c in cols) and not explore.empty:
        acf_rows = []; noise_rows = []
        for dim in (0,1):
            a, c = f"actions_{dim}",f"actions_clean_{dim}"
            explore[f"delta_{dim}"] = explore[a]-explore[c]
            for unit,g in explore.groupby("unit"):
                s = g[f"delta_{dim}"].replace([np.inf,-np.inf],np.nan)
                valid_noise = s.dropna()
                noise_rows.append({"unit":unit,"dimension":dim,**stats(s),"missing_clean_fraction":float(s.isna().mean()),
                    "rms":float(np.sqrt(np.mean(valid_noise**2))) if len(valid_noise) else np.nan,
                    "action_boundary_fraction":float(np.isclose(np.abs(g[a]),1).mean())})
                for ep,block in g.groupby("episode"):
                    series = block.sort_values("datetime").set_index("datetime")[f"delta_{dim}"]
                    # Insert missing hours rather than treating gaps as adjacent samples.
                    series = series.asfreq("h")
                    for lag in range(1,max_lag+1):
                        pair = pd.concat([series,series.shift(lag)],axis=1).dropna()
                        corr = pair.iloc[:,0].corr(pair.iloc[:,1]) if len(pair)>=3 and pair.iloc[:,0].nunique()>1 and pair.iloc[:,1].nunique()>1 else np.nan
                        acf_rows.append({"unit":unit,"episode":ep,"dimension":dim,"lag":lag,"acf":corr,"n_pairs":len(pair)})
        acf = pd.DataFrame(acf_rows); csv("autocorrelation_by_agent_episode",acf)
        acf_agent = acf.groupby(["unit","dimension","lag"],as_index=False).acf.mean()
        acf_run = acf_agent.groupby(["dimension","lag"],as_index=False).acf.mean()
        csv("autocorrelation_run",acf_run); csv("noise_statistics_by_agent",pd.DataFrame(noise_rows))
        if save_figures and acf_run.acf.notna().any():
            plt.figure(figsize=(9,5))
            for dim,g in acf_run.groupby("dimension"):
                plt.plot(g.lag,g.acf,marker="o",markersize=3,label=f"Action {dim}")
            plt.axhline(0,linestyle="--",linewidth=1); plt.ylim(-1,1); plt.legend()
            plt.xlabel("Lag [h]"); plt.ylabel("Autocorrelation coefficient [–]"); plt.title("Effective exploration noise: autocorrelation")
            save("autocorrelation")
        elif not acf_run.acf.notna().any(): note("No valid autocorrelation: clean actions missing or noise constant.")
        if not ev.empty:
            for d in (0,1):
                delta=(ev[f"actions_{d}"]-ev[f"actions_clean_{d}"]).abs()
                summary[f"eval_noise_max_abs_{d}"]=float(delta.max()) if delta.notna().any() else None
                summary[f"eval_clean_missing_fraction_{d}"]=float(delta.isna().mean())
                noise = ev[f"exploration_noise_{d}"]

                summary[f"eval_logged_noise_max_abs_{d}"] = float(noise.abs().max())
                summary[f"eval_logged_noise_missing_fraction_{d}"] = float(noise.isna().mean())
    else: note("Clean action columns or post-initial exploration data missing.")

    # 5. Economics: keep the periodic evaluation separate from the market-only run.
    if not valid.empty:
        last_eval = valid.episode.iloc[-1]
        last = ev[ev.episode==last_eval].copy()
        if "profit" in last:
            profits=last.groupby("unit",as_index=False).profit.sum(min_count=1)
            csv("last_periodic_evaluation_profit",profits)
            summary["last_periodic_evaluation_profit_eur"]=float(profits.profit.sum(min_count=1))
        if "marginal_cost" in last:
            csv("last_periodic_evaluation_marginal_cost",last[["datetime","unit","marginal_cost"]])
            summary["last_eval_marginal_cost_missing_fraction"]=float(last.marginal_cost.isna().mean())
    if not orders.empty:
        # Submitted positive-volume offers, including rejected offers; not accepted_price.
        bids=orders[(orders.unit_id.isin(train.unit.unique())) & (orders.volume>0)].copy()
        csv("market_run_bids",bids)
        if final_policy_verified and not valid.empty and "marginal_cost" in last:
            bids["start_time"]=pd.to_datetime(bids.start_time)
            mc=last[["datetime","unit","marginal_cost"]].rename(columns={"datetime":"start_time","unit":"unit_id"})
            joined=bids.merge(mc,on=["start_time","unit_id"],how="left",validate="many_to_one")
            joined["markup"]=joined.price-joined.marginal_cost
            csv("market_run_bid_markup",joined)
            note(f"Markup matches: {joined.markup.notna().sum()} of {len(joined)}; verify datetime alignment and cost definition.")
        else: note("Bid markup not computed: verify final market policy, cost definition and timestamp alignment first.")
    if not market.empty:
        market=market.copy(); market["product_start"]=pd.to_datetime(market.product_start)
        csv("market_run_clearing_prices",market[["product_start","market_id","price"]])
    if timing:
        (output/"timing.json").write_text(json.dumps(timing,indent=2),encoding="utf-8")
        for k in ("training_duration_seconds","training_time_seconds","wall_clock_seconds","duration_seconds","elapsed_seconds"):
            if k in timing: summary["training_duration_seconds"]=timing[k]; break
        if "training_duration_seconds" not in summary: note("Timing JSON found; check duration field manually.")
    else: note("Timing JSON not found; training duration unavailable.")
    if not final_policy_verified: note("Last periodic evaluation is not labelled final policy until verified.")
    csv("run_summary",pd.DataFrame([summary]))
    (output/"analysis_notes.txt").write_text("\n".join(notes),encoding="utf-8")
    print("CSV output directory:",output.resolve())
    if save_figures: print("Plot directory:",plot_dir.resolve())


def main():
    engine=create_engine("postgresql://assume:assume@localhost:5432/assume")
    def read_table(table):
        return pd.read_sql_query(text(f"SELECT * FROM {table} WHERE simulation = :simulation"),engine,params={"simulation":simulation})
    try:
        data=[read_table(t) for t in ("rl_params","rl_grad_params","rl_meta","market_orders","market_meta")]
    finally:
        engine.dispose()
    timing_path=Path("thesis/results")/simulation/"timing.json"
    timing=json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else None
    analyze(*data,Path("thesis/figures")/simulation,timing=timing)
    if show_figures: plt.show()


if __name__ == "__main__":
    main()