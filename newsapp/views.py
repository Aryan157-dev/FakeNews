from django.shortcuts import render
import joblib
import os
import re
import string
# Create your views here.
BASE_DIR= os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR= os.path.join(BASE_DIR,'model')

vectorizer_path=os.path.join(MODEL_DIR,'vectorizer.pkl')
classifier_path = os.path.join(MODEL_DIR,'classifier.pkl')

vectorizer = joblib.load(vectorizer_path)
clf = joblib.load(classifier_path)

def wordopt(text):
    
    if not isinstance(text, str): 
        return ""
    
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text) 
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
   
    return text


def home(request):
    return render(request,'newsapp/home.html')

def predict(request):
    prediction= None
    input_text=""
    if request.method=='POST':
        input_text = request.POST.get('news_text','')

        cleaned_text= wordopt(input_text)

        vectorized_text= vectorizer.transform([cleaned_text])
        pred = clf.predict(vectorized_text)[0]
        prediction='REAL' if pred==1 else 'FAKE'
    
    context={
        'prediction': prediction,
        'input_text':input_text
    }

    return render(request,'newsapp/home.html',context)