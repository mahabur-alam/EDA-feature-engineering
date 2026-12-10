"""
Min-Max Scaling

    x_scaled = (x - x_min) / (x_max - x_min)

- smallest value -> 0, largest value -> 1
- x_min and x_max must come from TRAIN data only

Custom range [a, b]:

    x_scaled = a + (x - x_min) * (b - a) / (x_max - x_min)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())

X = df.drop(columns=['Survived'])
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

'''sns.kdeplot(data=X_train, x='Fare')
plt.show()'''

min_max_scaler = MinMaxScaler()

min_max_scaler.fit(X_train[['Fare']])

X_train['Fare'] = min_max_scaler.transform(X_train[['Fare']]).ravel()
X_test['Fare'] = min_max_scaler.transform(X_test[['Fare']]).ravel()


print(X_train['Fare'].describe())

sns.kdeplot(data=X_train, x='Fare')
plt.show()