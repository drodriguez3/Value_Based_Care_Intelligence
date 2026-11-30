import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, mean_absolute_error, brier_score_loss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build(n=50000):
 r=np.random.default_rng(42); p=pd.DataFrame({'patient_id':[f'P{i:06}' for i in range(n)],'provider':r.integers(1,501,n),'age':r.integers(18,90,n),'chronic_conditions':r.poisson(2,n),'prior_admissions':r.poisson(.35,n),'prior_ed':r.poisson(.8,n),'care_gaps':r.integers(0,6,n)})
 p['aco']='ACO '+((p.provider-1)%9+1).astype(str); p['condition']=r.choice(['Diabetes','Heart failure','COPD','Other'],n)
 prob=1/(1+np.exp(-(-3.2+.025*(p.age-50)+.35*p.chronic_conditions+.7*p.prior_admissions+.22*p.prior_ed+.12*p.care_gaps)))
 p['hospitalized']=r.binomial(1,prob); p['future_cost']=r.gamma(3, (800+450*p.chronic_conditions+1000*p.prior_admissions+300*p.prior_ed)/3)+p.hospitalized*4000
 # Six historical claims per patient, 24-month lookback
 c=pd.DataFrame({'patient_id':np.repeat(p.patient_id.values,6),'month':r.integers(1,25,n*6),'service':r.choice(['Primary care','Specialist','Emergency','Inpatient','Pharmacy'],n*6),'paid':r.gamma(2,400,n*6).round(2)})
 p['historical_paid']=c.groupby('patient_id').paid.sum().reindex(p.patient_id).values
 for i in range(1,11): p[f'quality_{i}']=r.binomial(1,np.clip(.93-.07*p.care_gaps,.1,.99))
 features=['age','chronic_conditions','prior_admissions','prior_ed','care_gaps','historical_paid']; tr,te=train_test_split(p,test_size=.25,random_state=42,stratify=p.hospitalized)
 a=LogisticRegression(max_iter=1000); a.fit(tr[features],tr.hospitalized); b=HistGradientBoostingRegressor(random_state=42); b.fit(tr[features],tr.future_cost)
 q=te.copy(); q['risk']=a.predict_proba(q[features])[:,1]; q['forecast_cost']=b.predict(q[features]); q['benchmark']=q.aco.map({f'ACO {i}':3500+i*250 for i in range(1,10)})
 metrics={'AUC':roc_auc_score(q.hospitalized,q.risk),'Brier':brier_score_loss(q.hospitalized,q.risk),'MAE':mean_absolute_error(q.future_cost,q.forecast_cost),'Baseline MAE':mean_absolute_error(q.future_cost,np.full(len(q),tr.future_cost.median()))}
 return p,c,q,metrics

def summary(q):
 s=q.groupby('aco').agg(patients=('patient_id','size'),forecast=('forecast_cost','sum'),benchmark=('benchmark','sum'),risk=('risk','mean'),gaps=('care_gaps','sum')); s['illustrative_variance']=s.benchmark-s.forecast; return s
DOCS={
'Benchmark review':'Compare forecast expenditure against the illustrative benchmark for the same population and time horizon. Investigate attribution and cost mix before action.',
'Care gap review':'Validate open care gaps against current records and eligibility. Route confirmed gaps to care teams for review.',
'Hospitalization risk':'Review elevated predicted hospitalization risk alongside clinical context. Never use model scores to deny care.',
'ED utilization':'Review repeated emergency department visits for potential access barriers and care coordination needs.',
'Attribution':'Confirm active attribution and reconcile duplicate patient identities before reporting.',
'Quality reporting':'Use eligible denominators and validated measure definitions; demo quality indicators are not official measures.',
'Shared savings':'Benchmark minus forecast is an illustrative gross variance, not contractual shared savings. Apply actual contract rules separately.',
'Privacy':'Use role-based access, masking and minimum necessary data; validate controls prior to production.',
'Model monitoring':'Monitor calibration, drift, subgroup performance and outcome definitions before operational use.',
'Claims reconciliation':'Check paid claims completeness, reversals and runout before financial reporting.',
'Provider review':'Compare provider cohorts with appropriate risk adjustment and minimum sample sizes.',
'Outreach':'Confirm consent and preferred communication channel before contacting patients.',
'Cost forecasting':'Evaluate expenditure forecasts against held-out outcomes and simple baselines.',
'Clinical oversight':'All suggested actions require qualified human review; no autonomous clinical decisions.',
'Data sharing':'Use governed data sharing and validated permissions to reduce redundant copies.'}
def retrieve(query):
 v=TfidfVectorizer(); m=v.fit_transform(list(DOCS.values())); scores=cosine_similarity(v.transform([query]),m)[0]; return [(k,DOCS[k],float(scores[i])) for i,k in sorted(enumerate(DOCS),key=lambda x:scores[x[0]],reverse=True) if scores[i]>0][:3]
