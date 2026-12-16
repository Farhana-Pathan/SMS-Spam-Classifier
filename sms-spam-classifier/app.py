import streamlit as st
import pickle 
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import numpy as np

ps = PorterStemmer()

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))

model = pickle.load(open('model.pkl', 'rb'))


def transform_text(text):
    # contvert to lower case
    text = text.lower()

    # Tokenization
    text = nltk.word_tokenize(text)
    
    y = []
    for i in text: 
        if i.isalnum(): #alphanumeric => isalnum
            y.append(i)

    text = y[:]
    y.clear()
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    # Stemming => (love, loved, loving) => love
    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))
        
    return " ".join(y)

st.title("Email/SMS Spam Classifier")

input_sms = st.text_input("Enter the Message: ")


if st.button('Predict'):

    # 1. Preprocess
    transformed_sms = transform_text(input_sms)

    # 2. Vectorize
    vector_input = tfidf.transform([transformed_sms]).toarray()

    # 3. Append number of characters
    num_chars = len(input_sms)

    vector_input = np.hstack((
        vector_input,
        np.array([[num_chars]])
    ))

    # 3. Predict
    result = model.predict(vector_input)[0]

    # 4. Display result
    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")


