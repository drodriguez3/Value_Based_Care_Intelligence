import streamlit as st
import pandas as pd
from engine import build,summary,retrieve
st.set_page_config(page_title='IronGate | Value-Based Care Intelligence',layout='wide')
st.title('Value-Based Care Intelligence')
st.markdown('**Understand performance. Predict risk. Maximize value.**')
st.caption('Prepared for Privia Health • Presented by IronGate Data Solutions LLC • Independent concept demonstration')
st.warning('Synthetic data only. Actual local ML; simulated Cortex capabilities. Not clinical guidance or contractual savings estimates.')
@st.cache_data
def load(): return build()
p,c,q,m=load()
page=st.sidebar.radio('Explore',['Executive Overview','Ask Your Data','Ask Your Knowledge','AI Value-Based Care Copilot','Technology & Value'])
aco=st.sidebar.selectbox('ACO',['All']+sorted(q.aco.unique())); condition=st.sidebar.selectbox('Condition',['All']+sorted(q.condition.unique())); x=q.copy()
if aco!='All': x=x[x.aco==aco]
if condition!='All': x=x[x.condition==condition]
st.caption('Analytics and forecasts use the held-out evaluation cohort; historical claims cover the full synthetic population.')
if page=='Executive Overview':
 cols=st.columns(4); cols[0].metric('Synthetic patients',f'{len(p):,}'); cols[1].metric('Historical claims',f'{len(c):,}'); cols[2].metric('Selected evaluation cohort',f'{len(x):,}'); cols[3].metric('Forecast expenditure',f'${x.forecast_cost.sum():,.0f}')
 st.subheader('ACO expenditure vs illustrative benchmark'); st.bar_chart(summary(x)[['forecast','benchmark']]); st.dataframe(summary(x)); st.subheader('Held-out model evaluation'); st.json({k:round(v,3) for k,v in m.items()}); st.write('Ten fictional quality indicator completion rates'); st.bar_chart(x.filter(regex='^quality_').mean())
elif page in ['Ask Your Data','AI Value-Based Care Copilot']:
 query=st.text_input('Ask a question','Which ACOs exceed benchmarks and have high hospitalization risk and care gaps?'); low=query.lower(); threshold=st.slider('High risk threshold',0.05,0.9,0.25); s=summary(x); high=x[x.risk>=threshold].sort_values('risk',ascending=False)
 if any(k in low for k in ['benchmark','cost','spend','aco','saving','expenditure']): st.dataframe(s); st.bar_chart(s[['forecast','benchmark']])
 if any(k in low for k in ['risk','hospital','gap','patient','utilization']): st.metric('High-risk patients in selected cohort',len(high)); st.dataframe(high[['patient_id','aco','condition','risk','care_gaps','forecast_cost']].head(100)); st.download_button('Download synthetic review cohort',high.to_csv(index=False),'review.csv')
 elif 'quality' in low: st.bar_chart(x.filter(regex='^quality_').mean())
 elif not any(k in low for k in ['benchmark','cost','spend','aco','saving','expenditure']): st.info('Supported topics: ACO benchmarks, cost, risk, care gaps and quality. Use sidebar filters for cohort selection.')
 if page.startswith('AI'):
  st.subheader('Operational briefing'); st.write(f'{len(s[s.illustrative_variance<0])} selected ACOs have forecast expenditure above illustrative benchmarks; {len(high)} patients meet the selected risk threshold. Review attribution, open gaps and cost drivers with authorized teams.'); st.write('Relevant fictional guidance');
  for title,body,score in retrieve(query): st.markdown(f'**{title}** — {body}')
elif page=='Ask Your Knowledge':
 query=st.text_input('Search fictional operational guidance','shared savings benchmark care gaps'); hits=retrieve(query)
 if not hits: st.info('No matching guidance found.')
 for title,body,score in hits: st.markdown(f'**{title}** (match {score:.2f})'); st.write(body)
else:
 st.header('Bring AI to your data. Not your data to AI.'); st.write('Save time through existing data infrastructure. Reduce costs by minimizing redundant pipelines and AI platforms. Minimize security risks by reducing sensitive data movement. Benefits depend on implementation.'); st.table(pd.DataFrame({'Demo':['Structured analytics','TF-IDF retrieval','Local predictive ML','Rule-based copilot','Web application'],'Proposed Snowflake':['Cortex Analyst','Cortex Search','Snowpark ML','Cortex Agents','Streamlit in Snowflake']})); st.write('Illustrative annual labor capacity (not guaranteed savings)'); a=st.number_input('Annual queries',0,1000000,1000); b=st.number_input('Hours saved per query',0.,24.,.5); d=st.number_input('Loaded hourly cost ($)',0.,1000.,80.); st.metric('Illustrative value',f'${a*b*d:,.0f}'); st.markdown('[Snowflake / Privia secure data sharing webinar](https://www.snowflake.com/webinars/thought-leadership/advancing-value-based-care-initiatives-with-secure-data-sharing-2025-09-17/chris-ford-athena/)')
