"""Pre-2022 paired minute inputs, calendar, feature and settlement clocks."""

from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from io import BytesIO
from zoneinfo import ZoneInfo
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bind_inputs import CALENDAR, FX, MAIN, ROOT, digest, load, put, source_paths

sys.path.insert(0, str(MAIN))
from fx_index import cfd_quotes
from fx_index.futures_costs import CONTRACTS, SCENARIOS, FuturesExecution
from ew_source.leg_fib import c_targets
from ew_source.pivot_inventory import inventory_pivots

MIN = 60_000
BEGIN = date(2013,1,1)
LAST = date(2021,12,20)
END_MS = int(pd.Timestamp("2021-12-21",tz="UTC").timestamp())*1000
RESERVE = int(pd.Timestamp("2022-01-01",tz="UTC").timestamp())*1000
PHI = float((1+np.sqrt(5))/2)
LEVELS = np.array([-1/PHI,1/PHI**2,1/PHI,PHI])
EW_GEOM = ["ew_sign","ew_range_bps","ew_b_retracement","ew_age","ew_position","ew_change"]
PRICE = ["return_1","return_3","return_12","rv_12","spread","hour_10","hour_11","hour_12"]
SWING = PRICE + ["swing_sign","range_bps","age_bars","retracement","retracement_change"]
COLUMNS = {"price":PRICE,"swing":SWING,"ordinary":SWING+[f"ordinary_{i}" for i in range(4)],
           "fibonacci":SWING+[f"fib_{i}" for i in range(4)],
           "ew_geometry":SWING+EW_GEOM, "ew_ordinary":SWING+EW_GEOM+[f"ew_alt_{i}" for i in range(3)],
           "ew_fibonacci":SWING+EW_GEOM+[f"ew_native_{i}" for i in range(3)]}


def save_frame(path, frame):
    buffer = BytesIO()
    frame.to_parquet(buffer,index=False,compression="zstd")
    put(path,buffer.getvalue())


def save_csv(path, frame):
    put(path,frame.to_csv(index=False,float_format="%.15g",lineterminator="\n").encode())


@lru_cache(maxsize=131072)
def stamp(ms):
    return datetime.fromtimestamp(int(ms)/1000,timezone.utc).isoformat()


def calendar(market):
    if market in FX:
        zone, slots = ZoneInfo("Europe/London"), [(9,0),(10,0),(11,0),(12,0)]
        days = [(d.date(),True,"fx_weekday") for d in pd.date_range(BEGIN,LAST,freq="B")]
    else:
        if digest(CALENDAR)!=load(ROOT/"SOURCES.json")["calendar_roster_sha256"]:
            raise ValueError("Calendar source changed")
        zone, slots = ZoneInfo("America/New_York"), [(12,45),(13,30),(14,15),(15,0)]
        source = pd.read_csv(CALENDAR,usecols=["date","market","calendar_eligible","traded_calendar_status"])
        selected = source[(source.market==market)&(source.date<=LAST.isoformat())]
        assert selected.date.is_unique and len(selected)==len(pd.date_range(BEGIN,LAST,freq="B"))
        assert pd.api.types.is_bool_dtype(selected.calendar_eligible)
        days=[(date.fromisoformat(r.date),r.calendar_eligible,r.traded_calendar_status) for r in selected.itertuples()]
    records=[]
    for day,eligible,reason in days:
        for slot,(hour,minute) in enumerate(slots):
            d=datetime.combine(day,time(hour,minute),zone)
            records.append((int(d.timestamp())*1000,day.year,slot,bool(eligible),reason))
    return pd.DataFrame(records,columns=["decision_ms","year","slot","eligible","calendar_reason"])


def usa_tail(original):
    meta=load(source_paths("USA500")[1])
    folder=MAIN/"data/raw/jforex-cache"/meta["source_symbol"]
    snapshot=folder/"SNAPSHOT.json"
    assert digest(snapshot)==meta["snapshot_sha256"]==load(ROOT/"SOURCES.json")["usa500_tail_snapshot_sha256"]
    files=cfd_quotes._days(load(snapshot))
    blocks, used = [], {}
    for t in pd.date_range("2021-11-01",LAST,tz="UTC"):
        items=files.get(t.date(),{})
        if items.keys()!={"bid","ask"}:
            continue
        bid,ask=(cfd_quotes._read_side(folder,items[s]) for s in ("bid","ask"))
        used[t.date().isoformat()]=[items[s]["sha256"] for s in ("bid","ask")]
        defined=(bid["volume"]>0)&(ask["volume"]>0)&(ask["open"]>=bid["open"])&(ask["close"]>=bid["close"])
        data={"minute_ms":int(t.timestamp())*1000+bid["seconds"][defined].astype("int64")*1000}
        for side,values in (("bid",bid),("ask",ask)):
            for key in ("open","high","low","close"):
                data[f"{side}_{key}"]=values[key][defined].astype(float)/meta["quote_scale"]
            data[f"{side}_volume"]=values["volume"][defined].astype("float32")
        blocks.append(pd.DataFrame(data))
    new=pd.concat(blocks,ignore_index=True).set_index("minute_ms").sort_index()
    last=original.index[-1]
    start=int(pd.Timestamp("2021-11-01",tz="UTC").timestamp())*1000
    overlap=original.loc[start:last]
    rebuilt=new.loc[start:last,overlap.columns]
    pd.testing.assert_frame_equal(overlap,rebuilt,check_exact=True)
    assert len(overlap)>700
    tail=new.loc[new.index>last,original.columns]
    assert len(tail)>0 and tail.index.max()<END_MS
    return pd.concat([original,tail]), {"raw_days":len(used),"raw_side_hashes":used,"overlap_minutes":len(overlap),
                                       "last_original":stamp(last),"added_paired_minutes":len(tail)}


class Tape:
    def __init__(self,market):
        path,manifest=source_paths(market)
        m=load(manifest)
        bound=load(ROOT/"SOURCES.json")["archives"][market]
        assert digest(manifest)==bound["manifest_sha256"] and digest(path)==bound["sha256"]==m["archive"]["sha256"]
        archive=pq.ParquetFile(path)
        k=archive.schema.names.index("minute_ms")
        ranges=[archive.metadata.row_group(i).column(k).statistics for i in range(archive.num_row_groups)]
        begin=int(pd.Timestamp("2013-01-01",tz="UTC").timestamp())*1000
        ids=[i for i,s in enumerate(ranges) if s.max>=begin and s.min<END_MS and s.max<RESERVE]
        table=archive.read_row_groups(ids,use_threads=False)
        assert not any(c.null_count for c in table.columns)
        observed=table.to_pandas().set_index("minute_ms",verify_integrity=True)
        del table
        max_decoded=int(observed.index[-1])
        data=observed.loc[begin:END_MS-1]
        tail=None
        if market=="USA500":
            data,tail=usa_tail(data)
        self.data=data
        self.market=market
        self.unit=100000 if market in FX else 1000
        self.index=data.index
        self.x={n:data[n].to_numpy() for n in data}
        assert self.index.is_monotonic_increasing and self.index.is_unique and max_decoded<RESERVE
        assert not (self.index.to_numpy()%MIN).any()
        x=self.x
        valid=(x["bid_open"]<=x["ask_open"]) & (x["bid_close"]<=x["ask_close"])
        for side in ("bid","ask"):
            o,h,l,c=(x[f"{side}_{role}"] for role in ("open","high","low","close"))
            valid &= (l>0)&(l<=np.minimum(c,o))&(h>=np.maximum(c,o))&np.isfinite(h)
        if market in FX:
            valid &= ~x["same_ms_price_conflict"]&(x["open_ms"]>=self.index.to_numpy())&(x["open_ms"]<self.index.to_numpy()+MIN)
        else:
            valid &= (x["bid_volume"]>0)&(x["ask_volume"]>0)
        self.valid=valid
        self.receipt={"market":market,"archive_sha256":bound["sha256"],"row_groups":ids,
                      "latest_decoded_normalized_minute":stamp(max_decoded),"last_analysis_minute":stamp(self.index[-1]),
                      "source_rows_in_period":len(data),"raw_tail":tail}

    def opens(self,slots):
        pos=self.index.get_indexer(slots)
        idx=np.maximum(pos,0)
        bid,ask=self.x["bid_open"][idx],self.x["ask_open"][idx]
        ok=(pos>=0)&self.valid[idx]
        if self.market not in FX:
            ok &= ask>bid
        for side in (bid[ok],ask[ok]):
            assert np.allclose(side*self.unit,np.rint(side*self.unit),rtol=0,atol=2e-7)
        nan=np.full(len(slots),np.nan)
        event=(np.where(ok,self.x["open_ms"][idx],nan) if self.market in FX else nan)
        return np.where(ok,bid,nan),np.where(ok,ask,nan),ok,event

    def labels(self,times,cutoff):
        times=np.asarray(times,dtype=np.int64)
        if np.any(times+32*MIN>=cutoff):
            raise ValueError("Requested labels outside the mature window")
        be,ae,ok_e,etime=self.opens(times+MIN)
        bx,ax,ok_x,xtime=self.opens(times+31*MIN)
        known=ok_e&ok_x
        e_sum=np.rint(be*self.unit)+np.rint(ae*self.unit)
        x_sum=np.rint(bx*self.unit)+np.rint(ax*self.unit)
        den=e_sum/self.unit/2
        mark=x_sum/self.unit/2
        out=pd.DataFrame({"decision_ms":times,"mature_ms":times+32*MIN,"entry_seen":ok_e,"exit_seen":ok_x,
                          "entry_event_ms":etime,"exit_event_ms":xtime,"entry_bid":be,"entry_ask":ae,
                          "exit_bid":bx,"exit_ask":ax,"up":np.where(known,x_sum>e_sum,np.nan),
                          "move":10000*(x_sum-e_sum)/e_sum})
        for side,name in ((1,"long"),(-1,"short")):
            if self.market in FX:
                e,x=(ae,bx) if side==1 else (be,ax)
                fee=.00005*(e+x)
                points=1
                spread=(ae-be+ax-bx)/2
                slip=0.
            else:
                symbol="MES" if self.market=="USA500" else "MNQ"
                cost=FuturesExecution(CONTRACTS[symbol],SCENARIOS["base"])
                points=cost.contract.point_value_usd
                e=cost.aggressive_price(den,buy=side==1)
                x=cost.aggressive_price(mark,buy=side==-1)
                spread=cost.spread_points*points
                slip=2*cost.scenario.slippage_ticks_per_side*.25*points
                fee=2*cost.fee_usd_per_side
            mult=10000/(points*e)
            gross=side*(mark-den)*points
            net=(side*(x-e)*points-fee)*mult
            np.testing.assert_allclose(net[known],((gross-spread-slip-fee)*mult)[known],rtol=0,atol=4e-11)
            out[f"{name}_net"]=net
            out[f"{name}_gross"]=gross*mult
            out[f"{name}_spread"]=np.where(known,spread*mult,np.nan)
            out[f"{name}_slip"]=np.where(known,slip*mult,np.nan)
            out[f"{name}_fee"]=np.where(known,fee*mult,np.nan)
            out[f"{name}_entry"]=e
            out[f"{name}_exit"]=x
        return out


def ew_basis(t,frame,ohlc,unit):
    o,h,l,c=ohlc
    places=5 if unit==100000 else 3
    ends=t-np.arange(12,-1,-1)*frame*MIN
    rows=[[stamp(end),*(f"{price:.{places}f}" for price in prices)]
          for end,prices in zip(ends,zip(o,h,l,c,strict=True),strict=True)]
    inv=inventory_pivots(rows,as_of=12,radii=(2,))
    by_bar={}
    for pivot in inv:
        by_bar.setdefault(pivot.index,[]).append(pivot)
    if len(by_bar)<3:
        return "fewer_than_three",{}
    selected=[by_bar[idx] for idx in sorted(by_bar)[-3:]]
    if any(len(group)!=1 or group[0].dual_polarity_bar or group[0].support[0].equal_extrema for group in selected):
        return "tied_or_dual",{}
    p0,a,b=[group[0] for group in selected]
    polarities=(p0.polarity,a.polarity,b.polarity)
    if polarities not in (("L","H","L"),("H","L","H")):
        return "nonalternating",{}
    if not (p0.price<b.price<a.price if polarities[0]=="L" else a.price<b.price<p0.price):
        return "b_outside_leg",{}
    points=[[int(ends[p.index]//(frame*MIN)),p.time,str(p.price),p.polarity] for p in (p0,a,b)]
    actual=c_targets(points)
    assert [v["ratio"] for v in actual["targets"]]==["0.618","1","1.236"]
    origin,first,last=[float(p.price) for p in (p0,a,b)]
    length=first-origin
    confirm=b.support[0].available_at
    assert confirm==b.index+2 and ends[confirm]<=t
    values={"ew_sign":int(np.sign(length)),"ew_range_bps":10000*abs(length)/c[-1],
            "ew_b_retracement":(first-last)/length,"ew_age":12-confirm,"ew_position":(c[-1]-last)/length,
            "ew_change":(c[-1]-c[-2])/length,"p0":origin,"a":first,"b":last,
            "p0_end_ms":int(ends[p0.index]),"a_end_ms":int(ends[a.index]),"b_end_ms":int(ends[b.index]),
            "b_confirm_ms":int(ends[confirm]),"basis_id":actual["physical_basis_id"]}
    for i,target in enumerate(actual["targets"]):
        price=float(target["price"])
        values[f"target_{i}"]=price
        values[f"ew_native_{i}"]=abs(c[-1]-price)/abs(length)
        values[f"ew_alt_{i}"]=abs(c[-1]-(price+length/16))/abs(length)
    return "active",values


def features(tape,frame):
    base=calendar(tape.market)
    t=base.decision_ms.to_numpy()
    idx=tape.index.get_indexer((t[:,None]-np.arange(13*frame,0,-1)*MIN).ravel()).reshape(-1,13*frame)
    missing=(idx<0).any(axis=1)
    idx=np.maximum(idx,0)
    valid=tape.valid[idx].all(axis=1)
    x=tape.x
    o=x["bid_open"][idx[:,::frame]]
    c=x["bid_close"][idx[:,frame-1::frame]]
    h=x["bid_high"][idx].reshape(-1,13,frame).max(axis=2)
    l=x["bid_low"][idx].reshape(-1,13,frame).min(axis=2)
    low=l[:,:12].min(axis=1)
    high=h[:,:12].max(axis=1)
    ilow=11-np.argmin(l[:,:12][:,::-1],axis=1)
    ihigh=11-np.argmax(h[:,:12][:,::-1],axis=1)
    base["state"]=np.select([~base.eligible,missing,~valid,(ilow==ihigh)|(high<=low)],
                           ["calendar_excluded","missing_minute","invalid_quote","ambiguous_swing"],default="supported")
    sign=np.where(ihigh>ilow,1,-1)
    a=np.where(sign==1,low,high)
    b=np.where(sign==1,high,low)
    denom=np.where(b!=a,b-a,1.)
    bid=c[:,-1]
    ask=x["ask_close"][idx[:,-1]]
    for n in (1,3,12):
        base[f"return_{n}"]=1e4*np.log(bid/c[:,-1-n])
    base["rv_12"]=np.linalg.norm(1e4*np.diff(np.log(c),axis=1),axis=1)
    base["spread"]=2e4*(ask-bid)/(ask+bid)
    for i in (1,2,3):
        base[f"hour_{9+i}"]=(base.slot==i).astype(int)
    base["swing_sign"]=sign
    base["range_bps"]=1e4*(high-low)/bid
    base["age_bars"]=12-np.maximum(ilow,ihigh)
    base["retracement"]=(b-bid)/denom
    base["retracement_change"]=base.retracement-(b-c[:,-2])/denom
    for i,level in enumerate(LEVELS):
        base[f"fib_{i}"]=(base.retracement-level).abs()
        base[f"ordinary_{i}"]=(base.retracement-(level+1/16)).abs()
    base["close_bid"]=bid
    ew=[]
    for i,state in enumerate(base.state):
        status,values=(ew_basis(t[i],frame,(o[i],h[i],l[i],c[i]),tape.unit)
                       if state=="supported" else ("generic_unavailable",{}))
        ew.append({"ew_state":status,**values})
    result=pd.concat([base,pd.DataFrame(ew)],axis=1)
    result.loc[result.state!="supported",list(dict.fromkeys(COLUMNS["ordinary"]+COLUMNS["fibonacci"]+["close_bid"]))]=np.nan
    result.insert(0,"frame",frame)
    result.insert(0,"market",tape.market)
    return result
