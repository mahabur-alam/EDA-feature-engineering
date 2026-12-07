import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())

X = df.drop(columns=['Survived'])
# print(X)

y = df['Survived']
# print(y)


X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

cabin_column = X_train['Cabin'].value_counts()
print(cabin_column)