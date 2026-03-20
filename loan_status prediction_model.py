#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# In[2]:


df = pd.read_csv("loan_train.csv")


# In[3]:


df.head()


# In[4]:


# checking for missing values
df.isnull().sum()


# In[5]:


# clearing missing values.
df.dropna(inplace = True)


# In[6]:


df.head()


# In[7]:


catcols =["Gender", "Married", "Dependents", "Education", "Self_Employed", "Area"]


# In[8]:


le = LabelEncoder()


# In[9]:


for column in catcols:
    df[column] = le.fit_transform(df[column])


# In[10]:


df.head()


# In[11]:


x = df.drop(columns = ["Status"])


# In[12]:


ss = StandardScaler()


# In[13]:


x_scaled =ss.fit_transform(x)


# In[ ]:





# In[14]:


y = df["Status"]


# In[15]:


# Splitting the data
X_train, X_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.2, random_state=42)


# In[16]:


model = LogisticRegression()


# In[17]:


model.fit(X_train, y_train)


# In[18]:


y_pred = model.predict(X_test)


# In[19]:


y_pred


# In[20]:


print(f"Accuracy of the Model is {(accuracy_score(y_test, y_pred)*100):.1f}%")


# In[ ]:




