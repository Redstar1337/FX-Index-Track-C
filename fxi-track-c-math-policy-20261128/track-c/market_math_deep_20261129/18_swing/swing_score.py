"""Paired forecaster losses and economic comparisons with complete scheduled axes."""
import swing_carry as b
import swing_models as m
import swing_sources as s
import numpy as np
import pandas as pd

PHASES = ("gate","forward")


def label_calls(calls, eq, refs):
    pieces = []
    for (market,clock,task), pane in calls.groupby(["market","clock","task"], sort=False):
        x, d = (eq[market],eq[market]) if clock == 0 else refs[market][:2]
        origin = x[x.clock.eq(clock)].set_index("sid").loc[pane.sid].reset_index(drop=False)
        assert np.array_equal(origin.date_id,pane.date_id)
        for phase in PHASES:
            use = pane.year.eq(2017) if phase == "gate" else pane.year.ge(2018)
            stop = s.c.cutoff(2017) if phase == "gate" else None
            y,reason,expected = m.label_values(origin.loc[use.to_numpy()],d,task,before=stop)
            take = pane.loc[use].copy()
            assert np.array_equal(take.maturity_date_id,expected)
            take["label_bps"], take["label_status"],take["phase"] = y,reason,phase
            pieces.append(take)
    return pd.concat(pieces,ignore_index=True)


def rows_by_year(pane):
    yield "all",pane
    yield from pane.groupby("year")


def forecast_counts(t, arm, task):
    mean, prob, y = t[f"mean_{arm}"], t[f"prob_{arm}"], t.label_bps
    valid = y.notna()&mean.notna()
    ev = y.loc[valid]
    delta = (mean-y).loc[valid]
    pv = prob.notna()&y.notna()
    has_sign = not task.startswith("adverse")
    return {"origins":len(t),"issued":int(mean.notna().sum()),"resolved_labels":int(y.notna().sum()),
            "scored":int(valid.sum()),"missing_label_given_issued":int((mean.notna()&y.isna()).sum()),
            "mean_mse_bps2":float((delta**2).mean()),"mean_mae_bps":float(delta.abs().mean()),
            "mean_bias_bps":float(delta.mean()),"actual_mean_bps":float(ev.mean()),"forecast_mean_bps":float(mean[valid].mean()),
            "observed_positive_rate":float(y[pv].gt(0).mean()) if has_sign else np.nan,
            "issued_positive_probability":float(prob[pv].mean()) if has_sign else np.nan,
            "up_brier":float(((prob[pv]-y[pv].gt(0))**2).mean()) if has_sign else np.nan,
            "direction_accuracy":float(prob[pv].gt(.5).eq(y[pv].gt(0)).mean()) if has_sign else np.nan}


def tabulate_forecasts(data):
    scores,calibration,coverage,meta,series = [],[],[],[],[]
    key = ["market","clock","phase","task"]
    for group,pane in data.groupby(key, sort=False):
        base_info=dict(zip(key,group,strict=True))
        _,clock,phase,task = group
        y = pane.label_bps
        arms = list(m.model_pairs(clock))
        for year,t in rows_by_year(pane):
            for status,num in t.label_status.value_counts().items():
                coverage.append({**base_info, "year":year,"label_status":status,"rows":int(num)})
        for arm in arms:
            for year,t in rows_by_year(pane):
                scores.append({**base_info,"year":year,"arm":arm,**forecast_counts(t,arm,task)})
            if task == "gap":
                prob = pane[f"prob_{arm}"]
                on = prob.notna()&y.notna()
                codes = pd.cut(prob[on],[0.,.2,.4,.6,.8,1.],include_lowest=True)
                for band,sg in pane.loc[on].groupby(codes,observed=True):
                    calibration.append({**base_info,"arm":arm,"probability_bin":str(band),"rows":len(sg),
                                        "mean_probability":sg[f"prob_{arm}"].mean(),"observed_positive":sg.label_bps.gt(0).mean(),
                                        "predicted_bps":sg[f"mean_{arm}"].mean(),"observed_bps":sg.label_bps.mean()})
        contrasts = [("rich","simple"),("other_names","rich") if clock == 0 else ("rich","price_tree")]
        for test,control in contrasts:
            for feature in (("mean","prob") if not task.startswith("adverse") else ("mean",)):
                target = y if feature == "mean" else y.gt(0).where(y.notna())
                loss = (pane[f"{feature}_{control}"]-target)**2-(pane[f"{feature}_{test}"]-target)**2
                measure = "mse_bps2" if feature == "mean" else "brier"
                v = pd.Series(loss.to_numpy(float),index=pane.date_id).dropna()
                meta.append({**base_info,"family":"swing_forecasts","metric":measure,"test":test,"base":control,
                             "joint_label_and_prediction_rows":len(v)})
                series.append(v)
    return (pd.DataFrame(scores),pd.DataFrame(calibration),pd.DataFrame(coverage),meta,series)


def book_counts(t, arm):
    priced = t.status.eq("priced")
    selected = t.attempted
    score = t[f"{arm}_known_bps"]
    for_ = t.loc[priced]
    return {
        "scheduled_origin_sessions":len(t), "quiet_sessions":int((~selected).sum()),
        "attempted_positions":int(selected.sum()),"known_positions":int(priced.sum()),
        "unknown_positions":int((selected&~priced).sum()),"confirmed_initial_crosses":int(t.initial_quote.notna().sum()),
        "long_attempts":int(t.side.eq(1).sum()),"short_attempts":int(t.side.eq(-1).sum()),
        "mean_per_known_position_bps":float(score.mean()),"known_bps_per_scheduled_origin":float(score.sum()/len(t)),
        "known_subtotal_bps":float(score.sum()),"known_elapsed_nights":int(for_.elapsed_calendar_nights.sum()),
        "unknown_attempt_elapsed_nights":int(t.loc[selected&~priced,"elapsed_calendar_nights"].sum()),
        "known_cross_boundary_hours":float(for_.hours_between_marks.sum()),
        "mean_known_carry_signed_mid_gap_bps":float(for_.signed_mid_gap_bps.mean()),
        "mean_known_carry_avoided_spread_fee_bps":float(for_.avoided_spread_and_fee_bps.mean())
    }


def tabulate_books(data, seams):
    summaries,statuses,regimes,meta,series = [],[],[],[],[]
    key = ["market","clock","phase","horizon"]
    for group,pane in data.groupby(key,sort=False):
        info = dict(zip(key,group,strict=True))
        for year,t in rows_by_year(pane):
            complete = t.status.eq("priced")
            covered = t.loc[complete]
            for arm in b.ARMS:
                q = book_counts(t,arm)
                if arm == "hold":
                    benefit = covered.hold_known_bps-covered.flat_known_bps
                    nights = covered.elapsed_calendar_nights.sum()
                elif arm == "flat":
                    benefit, nights = np.zeros(len(covered)),0
                else:
                    benefit = covered[f"{arm}_known_bps"]-covered.flat_known_bps
                    nights = covered[f"{arm}_nights"].sum()
                q["known_control_increment_bps"] = float(np.sum(benefit))
                q["held_nights_on_complete_paths"] = int(nights)
                q["break_even_omitted_net_cost_bps_per_night"] = float(np.sum(benefit)/nights) if nights > 0 else np.nan
                summaries.append({**info,"year":year,"arm":arm,**q})
            for status,n in t.status.value_counts().items():
                statuses.append({**info,"year":year,"status":status,"rows":int(n)})
        for test,base in (("hold","flat"),("ml","flat"),("ml","hold"),("ml","linear")):
            mask = pane.status.eq("priced")
            a,b0 = pane[f"{test}_known_bps"],pane[f"{base}_known_bps"]
            v=(a-b0).where(pane.attempted,0.)
            nights = pane.loc[mask,"elapsed_calendar_nights"]
            v.index = pane.date_id
            meta.append({**info,"family":"carry_economics","test":test,"base":base,"scheduled_origin_sessions":len(pane),
                         "priced_positions":int(mask.sum()),"unresolved_different_attempts":int((pane.attempted&~mask).sum()),
                         "known_paired_subtotal_bps":float(v.sum()),
                         "known_bps_per_all_scheduled_dates":float(v.sum()/len(pane)),
                         "elapsed_nights_on_known_positions":int(nights.sum())})
            series.append(v)
        segments = {"entry_volatility":pane.volatility_regime,
                    "has_regular_fomc_within_position":pane.at_least_one_fomc_session,
                    "scheduled_nights_beyond_session_steps":(pane.elapsed_calendar_nights-pane.horizon).gt(0)}
        for kind,codes in segments.items():
            for label,t in pane[pane.attempted].groupby(codes,dropna=False):
                x=t[t.status.eq("priced")]
                nights=x.elapsed_calendar_nights.sum()
                inc=x.hold_known_bps-x.flat_known_bps
                regimes.append({**info,"regime":kind,"bucket":str(label),"positions":len(t),"priced":len(x),
                                "unknown":len(t)-len(x),"mean_increment_bps":float(inc.mean()),
                                "break_even_bps_per_night":float(inc.sum()/nights) if nights>0 else np.nan})
    case = seams.assign(night_type=np.where(seams.next_calendar_nights.eq(1),"one_calendar_night","multi_night_or_holiday"))
    both = case.groupby(key+["night_type"],sort=False).agg(
        {"increment_bps":["size","count","mean"],"signed_mid_gap_bps":"mean","avoided_spread_and_fee_bps":"mean",
         "hours_between_marks":"mean","hold_ml":"sum","hold_linear":"sum","held_observable_at_review":"sum",
         "scheduled_fomc_seam":"sum"}).reset_index()
    both.columns=["_".join(y for y in col if y) for col in both.columns]
    return pd.DataFrame(summaries),pd.DataFrame(statuses),pd.DataFrame(regimes),both,meta,series


def intervals(meta,series):
    joined=[]
    for phase in PHASES:
        for family in ("swing_forecasts","carry_economics"):
            blocks=[(a,b) for a,b in zip(meta,series,strict=True) if a["phase"]==phase and a["family"]==family]
            info,paired=zip(*blocks,strict=True)
            joined.append(s.c.interval_table(info,paired,phase))
    return pd.concat(joined,ignore_index=True)


def run(calls,equity,refs,prior,prior_seams,state_models):
    data = label_calls(calls,equity,refs)
    scores,cal,cover,meta,series = tabulate_forecasts(data)
    x = b.forward_side_calls(calls)
    forward, states = b.reserve_market(x,refs,"forward")
    base = prior[prior.year.eq(2017)]
    subset = prior_seams[prior_seams.entry_year.eq(2017)]
    earlier, earlier_states = b.grade_book(base,subset,state_models,"gate")
    book,states = b.grade_book(forward,states,state_models,"forward")
    books = pd.concat([earlier,book],ignore_index=True)
    seams = pd.concat([earlier_states,states],ignore_index=True)
    cash,cash_coverage,regimes,sp,more_meta,more_series = tabulate_books(books,seams)
    contrasts=intervals(meta+more_meta,series+more_series)
    payload = {"FORECASTS.parquet":data,"CARRY_POSITIONS.parquet":books,"CARRY_SEAMS.parquet":seams,
               "FORECAST_SCORE.csv":scores,"GAP_CALIBRATION.csv":cal,"LABEL_COVERAGE.csv":cover,
               "CARRY_SCORE.csv":cash,"CARRY_COVERAGE.csv":cash_coverage,"CARRY_REGIMES.csv":regimes,
               "SEAM_SUPPORT.csv":sp,"PAIRED_CONTRASTS.csv":contrasts}
    for name,table in payload.items():
        s.write(name, table)
    s.seal("SCORE_SEAL.json", [*payload,"FORECAST_LOCK.json","EXIT_LOCK.json"],
           forecast_rows=len(data),book_origins=len(books),attempted_positions=int(books.attempted.sum()),
           seam_rows=len(seams),reserve_payoffs_read=0)
