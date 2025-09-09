#!/usr/bin/env python
# coding: utf-8

# In[40]:


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[41]:


from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_auc_score, confusion_matrix, RocCurveDisplay


# In[ ]:





# In[42]:


# Load the dataset
parkinsons_data = pd.read_csv('C:/Users/USER/Downloads/archive (4)/parkinsons.data')


# In[43]:


# Displaying the first five rows of the data to see the format of the data
print(parkinsons_data.head())


# In[44]:


print(parkinsons_data.shape) #dataset (rows, columns) 


# In[45]:


print(parkinsons_data.info())
#summary info about data types and null values


# In[46]:


# Count missing values in each column to ensure there is no missing data before training the model
print(parkinsons_data.isnull().sum())


# In[47]:


print(parkinsons_data.describe())
# Getting statistical description for numeric columns to Understand distribution, min/max, mean, std of each feature


# In[48]:


#Count how many samples are Parkinson's positive (1) or healthy (0)
print(parkinsons_data['status'].value_counts())


# In[49]:


#Group numeric features by target (status) and take mean
print(parkinsons_data.select_dtypes(include='number').groupby('status').mean())
# Helps to see patterns in features based on disease presence


# In[50]:


# Data Preprocessing
X = parkinsons_data.drop(columns=['name','status'], axis=1)
y = parkinsons_data['status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# Split data into training and testing sets (80% train, 20% test)


# In[51]:


print("Shapes:", X.shape, X_train.shape, X_test.shape)
#to ensure split was done correctly


# In[52]:


# Create a StandardScaler object to normalize data as SVMs perform better with scaled features

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train) #Training features are standardized to mean=0 and std=1
X_test = scaler.transform(X_test)  #Ensures test data is scaled consistently with training data


# In[53]:


# Model Training with Hyperparameter Tuning
svc = SVC(probability=True)
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto'],
    'kernel': ['linear', 'rbf', 'poly']
}
grid_search = GridSearchCV(estimator=svc, param_grid=param_grid, cv=5, scoring='accuracy', verbose=1, n_jobs=-1)
# Initialize GridSearchCV to search over hyperparameter grid using 5-fold CV
# Use: Automatically find the best combination of hyperparameters


grid_search.fit(X_train, y_train)  #Train multiple models and evaluate using cross-validation
best_model = grid_search.best_estimator_  #This model will be used for predictions
print("Best parameters:", grid_search.best_params_)


# In[54]:


# Model Evaluation
train_pred = best_model.predict(X_train)
train_acc = accuracy_score(y_train, train_pred)
train_precision = precision_score(y_train, train_pred)
train_recall = recall_score(y_train, train_pred)
train_f1 = f1_score(y_train, train_pred)
print("\nTraining Data Metrics:")
print(f"Accuracy: {train_acc:.4f}")  #Shows % of correct predictions
print(f"Precision: {train_precision:.4f}")  # How many predicted positives are actually positive
print(f"Recall: {train_recall:.4f}")   # How many predicted positives were correctly predicted
print(f"F1 Score: {train_f1:.4f}")  #Balance between precision and recall


# In[55]:


test_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)
test_precision = precision_score(y_test, test_pred)
test_recall = recall_score(y_test, test_pred)
test_f1 = f1_score(y_test, test_pred)
test_auc = roc_auc_score(y_test, best_model.predict_proba(X_test)[:,1])
print("\nTest Data Metrics:")
print(f"Accuracy: {test_acc:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
print(f"F1 Score: {test_f1:.4f}")
print(f"ROC AUC: {test_auc:.4f}")


# In[56]:


print("\nClassification Report:")
print(classification_report(y_test, test_pred))


# In[57]:


cm = confusion_matrix(y_test, test_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# In[58]:


RocCurveDisplay.from_estimator(best_model, X_test, y_test)
plt.show()


# In[59]:


cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='accuracy')
print(f"\nCross-validation scores: {cv_scores}")
print(f"Mean cross-validation score: {cv_scores.mean():.4f}")


# In[60]:


def predict_parkinsons(input_data):
    input_array = np.asarray(input_data)  #sklearn functions work with arrays, not tuples
    
    input_reshaped = input_array.reshape(1, -1) #scaler and model expect data in this format i.e to have 1 row and the correct number of columns
    
    
    input_df = pd.DataFrame(input_reshaped, columns=X.columns)  
    input_scaled = scaler.transform(input_df)  #Apply the same scaling that was used on the training data
    
    
    prediction = best_model.predict(input_scaled) # Model outputs 0 (healthy) or 1 (Parkinson's)

    
    
    prediction_prob = best_model.predict_proba(input_scaled)[0][1]
    if prediction[0] == 0:
        result = "The person does NOT have Parkinson's Disease."
    else:
        result = "The person HAS Parkinson's Disease."
    return result, prediction_prob


# In[61]:


input_data = (197.07600,206.89600,192.05500,0.00289,0.00001,0.00166,
              0.00168,0.00498,0.01098,0.09700,0.00563,0.00680,
              0.00802,0.01689,0.00339,26.77500,0.422229,0.741367,
              -7.348300,0.177551,1.743867,0.085569)
result, prob = predict_parkinsons(input_data)
print("\nPrediction Result:", result)
print("Prediction Probability:", prob)


# In[ ]:





# In[ ]:




