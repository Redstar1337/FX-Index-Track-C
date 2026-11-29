"""Audit frozen Track B predictor buffers and their Track C #17 import without reading outcomes."""
from datetime import datetime,timezone
from pathlib import Path
from hashlib import file_digest,sha256
import json
import subprocess
from urllib.request import Request,urlopen
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT=Path(__file__).resolve().parent
E=Path("H:/FX-Index-Research-evidence")
B=E/"fxi-track-b-cross-timeframe-20261126/run"
C=E/"fxi-track-c-math-policy-20261128/track-c/market_math_deep_20261129"
REPO=Path("H:/FX-Index-Research")
MAIN_SHA="10e4cf1c032222a519db8f633043fbed235f8baf"
B_SHA="4178b9c2408a1f4bc276e5e28b00578a62640bac6b62e8cb8e598f80f51464de"


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def pin(p,h):
    assert sha(p)==h,p
    return p


def read(p):
    return json.loads(p.read_bytes())


def source_facts():
    author="https://www.elitetrader.com/et/attachments/zerolag-macd-mq4.117197/"
    body=[]
    for _ in range(2):
        with urlopen(Request(author,headers={"User-Agent":"Mozilla/5.0"}),timeout=12) as page:
            body.append(page.read(20000))
    assert body[0]==body[1] and sha256(body[0]).hexdigest()=="dabc6407c5fbd9a838875a509a856604f7b2d99807a41de260e1459cafa114f5"
    t=body[0].decode("latin-1")
    marker={name:line for name,line in [
        ("buffer_zero_columns",35),("buffer_one_line",36),("draw_begin_slow",37),
        ("fast_dema",74),("slow_dema",76),("main",77),("signal_first_smooth",80),("signal_dema",84)]}
    assert "DRAW_HISTOGRAM" in t.splitlines()[34] and "MACDBuffer[i]" in t.splitlines()[76]
    facts={"author_url":author,"source_bytes":len(body[0]),"two_identical_reads":True,"sha256":sha256(body[0]).hexdigest(),
           "source_line_numbers":marker,"fast_slow_signal":[12,24,9],"mt4_ema_seed":"Terminal iMA/iMAOnArray; exact broker-terminal prehistory and startup seed not reproduced."}
    pine=REPO/"data/references/shopster-thread/Shopster-ZeroLag-MACD.pine"
    h=sha(pine)
    p=pine.read_text(encoding="utf-8-sig")
    assert "plot(macdReady ? macd : na" in p and "style = plot.style_histogram" in p and "plot(macdReady ? signal : na" in p
    pin(pine,h)
    facts["pine"]={"path":str(pine),"sha256":h,"draw_mask":"bar_index >= slowLength","close_dema":True}
    git=[]
    for ref,file in [
        ("377ec12352f9701905e7091eeabe0fe1623685b3","fx_index/track_b_features.py"),
        ("482443ddc5774150d9b35dc48a8c557ed8c19cdc","fx_index/track_b_features.py"),
        (MAIN_SHA,"fx_index/zlag_sma9_study.py"),(MAIN_SHA,"fx_index/sleeve_replay.py"),(MAIN_SHA,"fx_index/hma_macd_exit_study.py")]:
        spec=f"{ref}:{file}"
        data=subprocess.check_output(["git","-C",str(REPO),"show",spec])
        git.append({"commit":ref,"source":file,"git_blob":subprocess.check_output(["git","-C",str(REPO),"rev-parse",spec]).decode().strip(),
                    "sha256":sha256(data).hexdigest()})
    facts["git_sources"]=git
    return facts


def check_native():
    manifest=read(pin(B/"DELIVERY.json",B_SHA))["partitions_sha256"]
    rows=[]
    thin=[]
    latest=int(pd.Timestamp("2022-01-01",tz="UTC").timestamp()//60)
    for market in ["EURUSD","GBPUSD","USA500","USTech"]:
        prefix=C/"17_combinations"/f"PREFIX_{market}.parquet"
        pre_sha=read(C/"17_combinations"/f"SOURCE_{market}.json")["files"][prefix.name]
        pin(prefix,pre_sha)
        for frame in (1,3,5,15,30):
            base=B/f"04_development_tapes/{market}-{frame}m"
            meta_path=base/"COMPLETE.json"
            mh=manifest[str(meta_path.relative_to(B)).replace("\\","/")]
            meta=read(pin(meta_path,mh))
            assert (meta["market"],meta["width"],meta["start"],meta["end"])==(market,frame,"2013-01-01","2022-01-01")
            fp=base/"FIELDS.json"
            d=read(pin(fp,meta["files"][fp.name]))
            names=d["names"]
            info={"market":market,"frame":frame,"completion_sha256":mh,"definition_sha256":meta["files"][fp.name],
                  "saved_raw_field_count":len(names),"observed_decisions":meta["observed_decisions"],
                  "main_present":"macd" in names,"change_present":"macd_change" in names,
                  "independently_named_gap_present":"macd_gap" in names,"separately_named_signal_present":"macd_signal" in names}
            if frame not in (5,15):
                assert len(names)==37 and "macd" in names and "macd_gap" not in names and "macd_signal" not in names
                thin.append(info)
                continue
            assert len(names)==48 and all(k in names for k in ["macd","macd_change","macd_signal","macd_gap"])
            npfile=pin(base/"FIELDS.npy",meta["files"]["FIELDS.npy"])
            clocks_file=pin(base/"BOOK.parquet",meta["files"]["BOOK.parquet"])
            clocks=pq.read_table(clocks_file,columns=["decision_minute"],use_threads=False).column(0).to_numpy()
            arr=np.load(npfile,mmap_mode="r",allow_pickle=False)
            assert clocks.max()<latest and (np.diff(clocks)>0).all() and arr.shape==(len(clocks),2,len(names))
            val={k:arr[:,0,names.index(k)].astype(float) for k in ["macd","macd_change","macd_signal","macd_gap"]}
            for k in val:
                np.testing.assert_equal(val[k],-arr[:,1,names.index(k)].astype(float))
            m,sg,g=[val[n] for n in ("macd","macd_signal","macd_gap")]
            known=np.isfinite(m)&np.isfinite(sg)&np.isfinite(g)
            assert np.array_equal(np.isfinite(m),np.isfinite(sg)) and np.array_equal(np.isfinite(sg),np.isfinite(g))
            err=np.abs(m[known]-sg[known]-g[known])
            tol=2*np.finfo(np.float32).eps*(np.abs(m[known])+np.abs(sg[known])+np.abs(g[known]))+1e-12
            assert (err<=tol).all()
            disagree=known & (m*g<0)
            pref=pd.read_parquet(prefix,columns=["t","frame","macd","macd_change","stage","feature_supported","archived_clock_seen"],
                                 filters=[("frame","==",frame)],use_threads=False)
            t=pref.t.to_numpy()
            idx=np.searchsorted(clocks,t)
            idx=np.clip(idx,0,len(clocks)-1)
            seen=clocks[idx]==t
            assert np.array_equal(seen,pref.archived_clock_seen.to_numpy())
            for k in ("macd","macd_change"):
                np.testing.assert_equal(np.where(seen,val[k][idx],np.nan),pref[k].to_numpy(dtype=float))
            primary=pref.stage.eq("forward").to_numpy() & pref.feature_supported.to_numpy()
            info.update(value_sha256=meta["files"]["FIELDS.npy"],clock_book_sha256=meta["files"]["BOOK.parquet"],
                prefix_sha256=pre_sha,known_components=int(known.sum()),nonzero_opposite=int(disagree.sum()),
                max_float32_rounding_residual=float(err.max()),# independently rounded stored values
                exact_imported_prefix_rows=len(t),exact_imported_main_missing=int(pref.macd.isna().sum()),
                exact_imported_change_missing=int(pref.macd_change.isna().sum()),
                forward_issued=int(primary.sum()),forward_jointly_known=int((primary&seen&known[idx]).sum()),
                forward_opposite_main_gap=int((primary&seen&disagree[idx]).sum()),max_import_error=0.)
            del arr
            pin(npfile,meta["files"]["FIELDS.npy"]);pin(clocks_file,meta["files"]["BOOK.parquet"])
            rows.append(info)
        pin(prefix,pre_sha)
    pin(B/"DELIVERY.json",B_SHA)
    return {"as_run_archive_sha256":B_SHA,"expanded_partitions":rows,"common_partitions_metadata":thin}


if __name__=="__main__":
    facts=source_facts()
    d=check_native()
    d.update(author_and_implementations=facts,utc=datetime.now(timezone.utc).isoformat(),verification_code_sha256=sha(Path(__file__)),
             fields_read="Only names, decision keys, pre-issued main/change and named native indicator columns; zero outcome/return/label tables read.")
    with (OUT/"DONOR_READBACK.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print("Checked",len(d["expanded_partitions"]),"expanded and",len(d["common_partitions_metadata"]),"other pre-2022 feature menus.")
