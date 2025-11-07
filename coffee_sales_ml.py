import pandas as pd
from feature_engine.datetime import DatetimeFeatures
import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder,RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

#creating files to save model and pipeline
MODEL="model.pkl"
PIPELINE="pipeline.pkl"

#EDA for date and time
def datetime(data):
    data['date']=pd.to_datetime(data['date'])

    data['year']= data['date'].dt.year
    data['month']=data["date"].dt.month
    data['day']=data['date'].dt.day_name()


    # Fix format and convert
    data['datetime'] = data['datetime'].astype(str).str.replace('.', ':')
    data['datetime'] = pd.to_timedelta(data['datetime'])
    data['total_sec']=data['datetime'].dt.total_seconds()
    data['days']=data['datetime'].dt.days
    data['hours']=(data['total_sec']// 3600)%24
    data['minutes']=(data['total_sec']%3600)//60
    data['seconds']=(data['total_sec']%60)
    t_data=data.drop(['date','datetime','card'],axis=1).copy()
    
    return t_data

#builiding pipeline
def build_pipeline(num_attribs,cat_attribs):


    num_pipeline=Pipeline([
        ('scaler',RobustScaler())]
    )
    cat_pipeline=Pipeline([
        ('onehot',OneHotEncoder(handle_unknown='ignore'))]
    )
    trans_data=ColumnTransformer([
        ('num',num_pipeline,num_attribs),
        ('cat',cat_pipeline,cat_attribs)]
    )
    return trans_data





if not os.path.exists(MODEL):
    data=pd.read_csv("coffee_sales.csv.csv")
    x=data.drop(['coffee_name'],axis=1)
    y=data['coffee_name']

#spliting data into train and test
    x_trains,x_test,y_train,y_test=train_test_split(x,y,
                                                  test_size=0.25,
                                                  random_state=42,
                                                  stratify=y)
    
    #saving test to csv
    x_test.to_csv('features.csv',index=False)
    y_test.to_csv('labels.csv',index=False)

    #calling function to adjust date and time
    x_train=datetime(x_trains)
    #extracting numbers  and object culumns name
    num_attribs = x_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_attribs = x_train.select_dtypes(include=["object"]).columns.tolist()

    #passing data from the pipeline
    pipeline=build_pipeline(num_attribs,cat_attribs)
    trans_data=pipeline.fit_transform(x_train)
    
    #reinitillazing features and labels to train models
    features=trans_data.copy()
    labels=y_train.copy()

    #tranning multiple model and checking accuracy
    classifiers = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42, class_weight='balanced'),
    "KNN": KNeighborsClassifier(),
    "SVC": SVC(probability=True, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42)}
    results = {}
    for name, model in classifiers.items():
        scores = cross_val_score(model, features, labels, cv=5, scoring="accuracy")
        results[name] = scores.mean()
        print(f"{name} Accuracy: {scores.mean():.4f}")
    
    #finding the best model and pickling it
    best_model_name = max(results, key=results.get)
    best_model = classifiers[best_model_name]
    best_model.fit(features, labels)
    print(f"\n✅ Best Model: {best_model_name} (Accuracy: {results[best_model_name]:.4f})")
        
    joblib.dump(best_model,MODEL)
    joblib.dump(pipeline,PIPELINE)
    print("Model trained and saved.")
else:

    #testing the model
    model=joblib.load(MODEL)
    y_test=pd.read_csv('labels.csv')
    pipeline=joblib.load(PIPELINE)
    test=pd.read_csv('features.csv')
    t_test=datetime(test)
    trans_test=pipeline.transform(t_test)
    predictions=model.predict(trans_test)
    acc=accuracy_score(y_test,predictions)
    print('accuracy:',acc)




    
