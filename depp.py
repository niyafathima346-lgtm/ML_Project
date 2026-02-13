import streamlit as st
import joblib
model=joblib.load("fake_news_detection_dataset_50000_model.pkl")
le=joblib.load("encoder.pkl")  
s=joblib.load("scaler.pkl") 

st.title("fake news detection analysis")
st.write("enter data description")
headline_length=st.number_input("enter your headline length")
sentiment_score=st.number_input("enter your sentiment score")
word_count=st.number_input("enter your word count")
source_credibility=st.number_input("enter your source credibility")
author_reputation=st.number_input("enter author reputation")
reading_time=st.number_input("enter reading time")
shares=st.number_input("enter shares")
likes=st.number_input("enter likes")
comments=st.number_input("enter comments")
if st.button("predict"):
    result=model.predict(s.transform([[headline_length,sentiment_score,word_count,source_credibility,author_reputation,reading_time,shares,likes,comments]]))[0]
    st.success('the output is{}'.format(result))
