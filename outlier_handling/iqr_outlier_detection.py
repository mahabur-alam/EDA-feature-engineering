# IQR formula:
#
#   IQR = Q3 - Q1
#
# Lower Bound = Q1 - 1.5 * IQR
# Upper Bound = Q3 + 1.5 * IQR
#
# Q1 = 25th percentile (lower quartile)
# Q3 = 75th percentile (upper quartile)
#
# Any value < Lower Bound or > Upper Bound is an outlier.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

df = pd.read_csv("../datasets/titanic_data_updated.csv")

# drop target column
X = df.drop(columns=['Survived'])
y = df['Survived']
# print(X, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

age_Q1 = X_train['Age'].quantile(0.25)
# print(age_Q1)

age_Q3 = X_train['Age'].quantile(0.75)
# print(age_Q3)

age_iqr = age_Q3 - age_Q1
age_minimum = age_Q1 - 1.5 * age_iqr
age_maximum = age_Q3 + 1.5 * age_iqr

# print(age_minimum, age_maximum)

# age outlier detection
age_outlier_iqr = X_train[(X_train['Age'] < age_minimum) | (X_train['Age'] > age_maximum)]
print(len(age_outlier_iqr))
print(age_outlier_iqr)


# fare IQR
fare_Q1 = X_train['Fare'].quantile(0.25)
fare_Q3 = X_train['Fare'].quantile(0.75)

fare_IQR = fare_Q3 - fare_Q1
fare_minimum = fare_Q1 - 1.5 * fare_IQR
fare_maximum = fare_Q3 + 1.5 * fare_IQR

fare_outlier_IQR = X_train[(X_train['Fare'] < fare_maximum) | (X_train['Fare'] > fare_maximum)]
print(len(fare_outlier_IQR))
print(fare_minimum, fare_maximum)

X_train['Fare'] = X_train['Fare'].clip(fare_minimum, fare_maximum)
print(X_train['Fare'])
