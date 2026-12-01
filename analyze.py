"""Reproduce Heba Ikhlayel's CSE 532 final wine analysis.
Run from the project folder: python analyze.py
"""
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
DATA=ROOT/'winequality-red.csv'
if not DATA.exists(): DATA=ROOT.parent/'sources/winequality-red.csv'
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
raw=pd.read_csv(DATA,sep=';')
assert raw.shape==(1599,12)
assert raw.isna().sum().sum()==0
assert raw.duplicated().sum()==240
clean=raw.drop_duplicates().reset_index(drop=True)
features=raw.columns.drop('quality').tolist()
train,test=train_test_split(np.arange(len(clean)),test_size=.2,random_state=42,stratify=clean.quality)
Xtr=clean.loc[train,features];Xte=clean.loc[test,features]
ytr=clean.loc[train,'quality'];yte=clean.loc[test,'quality']
cv=KFold(n_splits=5,shuffle=True,random_state=42)
specs={
 'Mean baseline':(DummyRegressor(strategy='mean'),{}),
 'Linear regression':(LinearRegression(),{}),
 'Decision tree':(DecisionTreeRegressor(random_state=42),{'max_depth':[3,5,8,None],'min_samples_leaf':[3,10]}),
 'Random forest':(RandomForestRegressor(n_estimators=200,random_state=42,n_jobs=1),{'max_features':[.7,1.0],'min_samples_leaf':[1,3]})
}
models={};rows=[];preds=pd.DataFrame({'clean_row_id':test,'quality':yte.to_numpy()})
for name,(model,grid) in specs.items():
 if grid:
  search=GridSearchCV(model,grid,scoring='neg_mean_absolute_error',cv=cv,n_jobs=2).fit(Xtr,ytr)
  fitted=search.best_estimator_;score=-search.best_score_;params=search.best_params_
 else:
  score=-cross_val_score(model,Xtr,ytr,cv=cv,scoring='neg_mean_absolute_error').mean()
  fitted=model.fit(Xtr,ytr);params={}
 prediction=fitted.predict(Xte)
 models[name]=fitted;preds[name]=prediction
 rows.append({'model':name,'cv_mae':score,'test_mae':mean_absolute_error(yte,prediction),'test_rmse':float(np.sqrt(mean_squared_error(yte,prediction))),'test_r2':r2_score(yte,prediction),'parameters':params})
 print(name,rows[-1],flush=True)
selected=min(rows,key=lambda r:r['cv_mae'])['model']
quality_rows=[]
for q in sorted(clean.quality.unique()):
 sub=preds[preds.quality==q]
 quality_rows.append({'quality':int(q),'n_train':int((ytr==q).sum()),'n_test':len(sub),'mean_prediction':float(sub[selected].mean()),'mae':mean_absolute_error(sub.quality,sub[selected])})
# An exploratory feature comparison specified before this model run.
feature_rows=[]
for label,cols in [('All 11 measurements',features),('Alcohol + volatile acidity',['alcohol','volatile acidity'])]:
 m=LinearRegression();cv_mae=-cross_val_score(m,Xtr[cols],ytr,cv=cv,scoring='neg_mean_absolute_error').mean();m.fit(Xtr[cols],ytr)
 feature_rows.append({'features':label,'cv_mae':cv_mae,'test_mae':mean_absolute_error(yte,m.predict(Xte[cols]))})
# Retain repeats only in training; score on the SAME unique held-out records.
# This tests repeated-row weighting without leaking identical rows across sets.
raw_with_id=raw.merge(clean.assign(clean_row_id=np.arange(len(clean))),on=list(raw.columns),how='left',validate='many_to_one')
weighted=raw_with_id[raw_with_id.clean_row_id.isin(train)]
sensitivity=[]
for label,frame in [('Unique training rows',clean.loc[train]),('Training repeats retained',weighted)]:
 m=LinearRegression().fit(frame[features],frame.quality)
 sensitivity.append({'training':label,'n_train':len(frame),'test_mae':mean_absolute_error(yte,m.predict(Xte))})
correlations=raw.corr()['quality'].drop('quality').sort_values()
dedup_corr=clean.corr()['quality'].drop('quality')
meta={'raw_rows':len(raw),'columns':len(raw.columns),'duplicates':int(raw.duplicated().sum()),'unique_rows':len(clean),'train_n':len(train),'test_n':len(test),'seed':42,'selected_by_cv':selected,'quality_mean':float(raw.quality.mean()),'quality_median':float(raw.quality.median()),'raw_counts':{str(k):int(v) for k,v in raw.quality.value_counts().sort_index().items()},'clean_counts':{str(k):int(v) for k,v in clean.quality.value_counts().sort_index().items()},'correlations':correlations.to_dict(),'dedup_correlations':dedup_corr.to_dict(),'alcohol_means':raw.groupby('quality').alcohol.mean().to_dict(),'va_means':raw.groupby('quality')['volatile acidity'].mean().to_dict(),'models':rows,'by_quality':quality_rows,'feature_comparison':feature_rows,'duplicate_sensitivity':sensitivity,'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__}}
pd.DataFrame(rows).to_csv(OUT/'model_comparison.csv',index=False)
pd.DataFrame(quality_rows).to_csv(OUT/'errors_by_quality.csv',index=False)
preds.to_csv(OUT/'held_out_predictions.csv',index=False)
raw.describe().T.to_csv(OUT/'summary_statistics.csv')
json.dump(meta,open(OUT/'results.json','w'),indent=2)
# Paired bootstrap of the fixed test set: positive differences favor the forest.
# It describes test-sample uncertainty, not uncertainty from refitting models.
rng=np.random.default_rng(42)
diff=np.abs(preds['Linear regression']-preds.quality)-np.abs(preds['Random forest']-preds.quality)
boot=np.array([rng.choice(diff,len(diff),replace=True).mean() for _ in range(2000)])
meta['rf_minus_linear_mae_advantage']={'point':float(diff.mean()),'bootstrap_95_percent_interval':np.quantile(boot,[.025,.975]).tolist(),'resamples':2000}
json.dump(meta,open(OUT/'results.json','w'),indent=2)
print(json.dumps(meta,indent=2),flush=True)
