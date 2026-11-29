import common as c
import numpy as np
from paths import first_mask,settle_day,extra_day,oscillator,XCOL,YCOL
from rulers import build

def register():
    for m in c.MARKETS:build(m)
    a=np.ones((125,8))*100;a[:,1]=100.02;a[:,2]=99.98;a[:,4:]+=0.01;a[:,5]=100.03;a[:,6]=99.99
    ex=np.stack([a[:,[0,3,2,2,1,1,4]],-a[:,[4,7,5,5,6,6,0]]]);b=c.source.native(a,5)
    mac,_=oscillator(b,np.zeros(5));xf=extra_day(a,ex,b,5,.2,.21,.19,100.4,99.7,np.empty(0,int),False,mac)
    y=settle_day(a,ex,b,5,.2,.01,.00005,0.,.01)
    assert xf.shape==(len(y),len(XCOL)) and y.shape[1]==len(YCOL)
    assert first_mask(ex[0],1,30,105.,95.)==4
    x=ex[0].copy();x[2,4:6]=106.;x[2,2:4]=94.;assert first_mask(x,1,5,105.,95.)==3
    x=ex[0].copy();x[2,5]=106.;assert first_mask(x,1,5,105.,95.)==5
    x[3,4:6]=106.;assert first_mask(x,1,5,105.,95.)==1
    x=ex[0].copy();x[2]=np.nan;assert first_mask(x,1,5,105.,95.)==7
    x=ex[0].copy();x[5,4:6]=106.;assert first_mask(x,1,5,105.,95.)==4
    for sub,h in ((c.EARLY,c.EARLY_SHA),(c.OLD,c.BASE_SHA),(c.LANE/'market_math_research_agenda_shopster_20261129',c.AGENDA_SHA)):
        assert c.digest(sub/'DELIVERY.json')==h
    c.seal('INPUTS.json',['PROTOCOL.md','common.py','paths.py','rulers.py','market_io.py','register.py'],
           early_entry=c.EARLY_SHA,old_path=c.BASE_SHA,agenda=c.AGENDA_SHA,forward_labels_joined=0,mask_fixture_checks=6)

if __name__=="__main__":register()
