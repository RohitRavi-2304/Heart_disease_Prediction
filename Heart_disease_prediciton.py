import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score

heart_disease=pd.read_csv('/content/heart_disease_data.csv')

heart_disease.head(5)

heart_disease.describe()

heart_disease.info()

heart_disease.isnull().sum()

#Checking the distribution of target variable
heart_disease['target'].value_counts()

0 --> no Heart Disease

1 --> Affected by Heart Disease

X=heart_disease.drop(columns='target',axis=1)
Y=heart_disease['target']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,stratify=Y,random_state=2)

print(X.shape,X_train.shape,X_test.shape)

#Training the logistic regresssion model with training data
model=LogisticRegression()

model.fit(X_train,Y_train)

#Accuarcy on training data
X_train_prediction=model.predict(X_train)
training_data_accuracy=accuracy_score(X_train_prediction,Y_train)

print('Accuracy on training data: ',training_data_accuracy)

#Accuarcy on test data
X_test_prediction=model.predict(X_test)
test_data_accuracy=accuracy_score(X_test_prediction,Y_test)

print('Accuracy on test data: ',test_data_accuracy)

input_data=(63,1,0,140,187,0,0,144,1,4,2,2,3)
input_df = pd.DataFrame([input_data], columns=X.columns)
prediction=model.predict(input_df)
print(prediction)
if(prediction[0]==0):
  print('The Person does not have Heart Disease')
else:
  print('The Peson has Heart Disease')

