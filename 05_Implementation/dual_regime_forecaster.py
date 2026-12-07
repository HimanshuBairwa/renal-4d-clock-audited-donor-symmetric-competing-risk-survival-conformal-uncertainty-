"""Future-blind scalar creatinine forecasts, conditional on an observed target form."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from cohort_audit import group_splits
from landmark_builder import CLOCK,PHYS


def forecast_columns():return CLOCK+PHYS+['planned_h']


def run(frame,seed,fixed=True):
    # Split by person once; multiple horizons/episodes never straddle a split.
    tr,te=next(group_splits(frame.pt,5,seed));dev=frame.iloc[tr].copy();test=frame.iloc[te].copy();xs=forecast_columns()
    half=np.log(2.);grid=np.array([0.,.05,.2,half,2.]);tune=np.zeros(len(grid));den=0
    def base(z,h,mu,theta):return z+-np.expm1(-theta*h)*(mu-z)
    for a,b in group_splits(dev.pt,3,seed+1):
        d=dev.iloc[a];v=dev.iloc[b];mu=float(d.target.median());h=(v.planned_h+v.creat_age).to_numpy();z=v.creat.to_numpy();y=v.target.to_numpy()
        tune+=np.array([np.abs(base(z,h,mu,t)-y).sum() for t in grid]);den+=len(y)
    theta=float(grid[np.argmin(tune)]);mu=float(dev.target.median());steps=(dev.planned_h+dev.creat_age).to_numpy();assert np.all(steps>0)
    mdl=HistGradientBoostingRegressor(loss='absolute_error',max_iter=90,max_leaf_nodes=15,min_samples_leaf=65,learning_rate=.07,early_stopping=False,random_state=seed)
    mdl.fit(dev[xs],(dev.target-dev.creat)/steps,sample_weight=steps);z=test.creat.to_numpy();h=(test.planned_h+test.creat_age).to_numpy();pred={'locf':z,'naive_OU_half_life_one_year':base(z,h,mu,half),'inner_selected_OU':base(z,h,mu,theta),'continuous_time_residual_HGB':np.maximum(0,z+h*mdl.predict(test[xs]))};result={}
    for name in (['all',365,730] if fixed else ['all']):
        take=np.ones(len(test),bool) if name=='all' else np.isclose(test.planned_h,name/365);loss=pd.DataFrame({k:np.abs(f[take]-test.target.to_numpy()[take]) for k,f in pred.items()});loss['pt']=test.pt.to_numpy()[take];person=loss.groupby('pt',sort=True).mean();rng=np.random.default_rng(seed);stats={}
        for key in pred:
            d=(person[key]-person.locf).to_numpy();draw=[]
            for _ in range(20):draw.extend(d[rng.integers(0,len(d),size=(50,len(d)))].mean(axis=1))
            stats[key]={'person_macro_mae':float(person[key].mean()),'pct_improvement_over_locf':float(100*(1-person[key].mean()/person.locf.mean())),'paired_MAE_delta_CI_1000':np.quantile(draw,[.025,.975]).tolist()}
        result[str(name)]={'observations':int(take.sum()),'people':len(person),'methods':stats}
    return {'dataset':'thoracic only','task':('fixed 365/730-day query after landmark; nearest observed target within 90/120 days; not schedule forecasting' if fixed else 'last observed positive creatinine at supplied query date; all features strictly available before query; conditional on observation. At least 2 past lab dates and half-year prior history; not prediction of when a visit occurs'),'development_rows':len(dev),'development_people':dev.pt.nunique(),'test_rows':len(test),'test_people':test.pt.nunique(),'theta_grid_per_year':grid.tolist(),'inner_MAE':(tune/den).tolist(),'chosen_theta':theta,'results':result}
