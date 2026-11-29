"""Named hypotheses and controls, fixed before the forward label join."""

def hypotheses(frame):
    # Cost, probability and chart-width claims have different score units.
    rows=[]
    def add(family,name,candidate,metric,controls,primary=False):
        rows.append((family,name,candidate,metric,controls,primary))
    vc=["L.v.base","S.v.base","L.v.slot"]
    wc=["L.w.flex","S.w.weibull","L.w.weibull","S.w.flex","L.w.emp"]
    sc=["L.p.markov","S.p.markov","S.p.free","S.p.random"]
    pc=["L.p.markov","S.p.markov","S.p.preset"]
    add("scale","scale_variance","S.v.scale","variance",vc,True)
    add("scale","scale_band","S.v.scale","band15",vc)
    add("scale","volatility_regime","S.v.regime","variance",["S.v.scale","L.v.base","S.v.base"])
    add("scale","local_har_baseline","L.v.base","variance",["L.v.slot"])
    add("scale","portable_har_baseline","S.v.base","variance",["L.v.slot"])
    add("scale","local_har_band_baseline","L.v.base","band15",["L.v.slot"])
    add("waiting","zeta_time","S.w.zeta","time",wc,True)
    add("waiting","zeta_boundary","S.w.zeta","joint15",wc)
    add("waiting","zeta_economics","S.w.zeta","net",["cash","L.w.flex","S.w.weibull"])
    add("waiting","flexible_hazard_baseline","L.w.flex","time",["L.w.emp"])
    add("sat","soft_path","S.p.soft","path5",sc,True)
    add("sat","parity_path","S.p.parity","path5",pc)
    add("sat","soft_economics","S.p.soft","net",["cash","L.p.markov","S.p.free"])
    add("sat","parity_economics","S.p.parity","net",["cash","L.p.markov","S.p.preset"])
    if frame==15:
        add("sat","native_45m_soft","S.p.soft","path15",["L.n.markov","S.p.markov","S.p.free","S.p.random"])
        add("sat","native_45m_parity","S.p.parity","path15",["L.n.markov","S.p.markov","S.p.preset"])
    for form in ("res","raw"):
        for prefix,metric,suffix in (("d","direction","direction"),("v","variance","size")):
            ctr=[f"S.{prefix}.{k}_{form}" for k in ("shift","fourier","decay")]+[f"L.{prefix}.base",f"S.{prefix}.base"]
            add("spectral",f"zero_{suffix}_{form}",f"S.{prefix}.zero_{form}",metric,ctr,
                form=="res" and prefix=="d")
    add("spectral","zero_economics","S.d.zero_res","net",["cash","L.d.base","S.d.shift_res","S.d.fourier_res"])
    return rows
