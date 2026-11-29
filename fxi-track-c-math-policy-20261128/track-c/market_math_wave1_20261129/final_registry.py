"""Append independent review and follow-up evidence while retaining the first scorecard."""
import common as c
import pandas as pd

def run():
    g=pd.read_csv(c.ROOT/"REGISTRY_20.csv").set_index("id")
    g["reviewed_status"]=g.wave_one_disposition
    g["reviewed_comment"]=""
    def row(i,status,note,files=()):
        g.loc[i,"reviewed_status"]=status;g.loc[i,"reviewed_comment"]=note
        for f in files:
            assert (c.ROOT/f).exists();g.loc[i,"wave_files"]+=";"+f
    row(1,"Overall forecast difference; side selection and cash failed",
        "USTech full versus its own side average was inconclusive on resolved and ambiguity-adverse comparisons. Full versus ordinary price also crossed zero under the worst-label sampling interval. No earned held exit.",
        ["ALL_LABEL_INTERVALS.csv","FRAME_TRANSFER_AUDIT.json"])
    row(2,"Replicate USTech terminal absolute-move magnitude",
        "USTech 15m absolute-error gain stayed positive under an adverse assignment for 24 unknown terminal values. Adjusted interval 0.0132 to 0.0762 bps. No directional lead.",["ALL_LABEL_INTERVALS.csv"])
    row(3,"Conditional local USTech daily range lead",
        "565-date improvement loses its positive lower limit on the 2018–20 calendar span and on 393 identical cross-domain forecast/target date pairs. Empirical coverage remains below 80%.",["DAILY_IDENTICAL_CONTRASTS.csv"])
    row(4,"Conditional USTech remaining-range lead; fourteen sessions not privileged",
        "ADR20 beat ADR14 on each USTech clock. The originally positive 14-versus-ordinary result includes zero in both worst-label sampling intervals.",["ALL_LABEL_INTERVALS.csv"])
    row(6,"Physical model is an ordinary reference only","Closed-form log-price diffusion lost to fitted geometry in all primary cells.")
    row(7,"First replication priority for USTech 15-minute barrier timing",
        "The 5m-origin, 15-minute deadline retained a positive adjusted lower limit under adverse label assignment (+0.000023 Brier). The 30-minute result is more sensitive to label ambiguity; the 60-minute result was inconclusive.",["ALL_LABEL_INTERVALS.csv"])
    row(10,"Shifted-level control prevents exact Fibonacci attribution",
        "Confirmed native 5m and 15m swing geometry differed on every one of 3,815 common USTech source instants. The 15m-only gain over continuous geometry did not survive the shifted-level comparison.",["FIB_FRAME_DIFFS.csv"])
    row(16,"Local market fits preferred on observed transfer evidence",
        "USTech native-bar inputs do change across frames. The primary passage classifier used none of the differing columns, giving identical probabilities on 46,286 common sided rows. The range head did use chart-specific information. Cross-domain pooling continued to hurt US and EURUSD on 393 identical T/U pairs.",["FRAME_INPUT_DIFFS.csv","DAILY_IDENTICAL_CONTRASTS.csv"])
    row(19,"Park the learned route selector",
        "Independent tick replay reproduced the economics with both fill-on-touch and strict-through. Under posting, common fills saved +0.834 bps per original watch and missed trades cost -1.021 bps per original watch. Their sum is -0.187.",["ROUTE_DECOMPOSITION.csv"])
    row(20,"Park Shopster's second-visit flag","The primary population is interior approaches. No gain survived price, latest oscillator and first-visit swap controls.")
    c.save_table("REVIEWED_20.csv",g.reset_index())
if __name__=="__main__":run()
