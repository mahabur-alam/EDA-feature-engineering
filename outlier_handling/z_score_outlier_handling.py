# Z-Score formula:
#
#         Xi - μ
#   Zi = --------
#           σ
#
# Zi = Z-score of i-th data point
# Xi = i-th data point (observed value)
# μ  = mean of the data      (population mean)
# σ  = standard deviation of the data

# Outlier always in numerical data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())

# print(f"\n{df.describe()}")

# drop target column
X = df.drop(columns=['Survived'])
y = df['Survived']
# print(X, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# detect outline only train column
mean_of_age = X_train['Age'].mean()
std_of_age = X_train['Age'].std()

# print(mean_of_age, std_of_age)

# Z Score
X_train['z_score_age'] = (X_train['Age'] - mean_of_age)/ std_of_age
# print(X_train)

# outlier using Z Score
outliers = X_train[abs(X_train['z_score_age']) >3]
# print(len(outliers))
# print(outliers)

# KDE plot of Age
sns.kdeplot(data=X_train, x='z_score_age', fill=None)
plt.title("KDE plot of Age")
# plt.show()

sns.kdeplot(data = X['Age'])
# plt.show()


mean_of_fare = X_train['Fare'].mean()
std_of_fare = X_train['Fare'].std()

X_train['z_score_fare'] = (X_train['Fare'] - mean_of_fare) / std_of_fare

outliers = X_train[abs(X_train['z_score_fare']) > 3]
print(len(outliers))
print(outliers)