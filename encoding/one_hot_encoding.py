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

# Sex Encoding
sex_one_hot_encoding = OneHotEncoder(sparse_output=False).set_output(transform='pandas')

sex_one_hot_encoding.fit(X_train[['Sex']])

encoded_sex_train = sex_one_hot_encoding.transform(X_train[['Sex']])
encoded_sex_test = sex_one_hot_encoding.transform(X_test[['Sex']])

X_train = pd.concat([X_train, encoded_sex_train], axis = 1)
X_test = pd.concat([X_test, encoded_sex_test], axis = 1)
# print(X_train)

# Embarked Encoding
embarked_one_hot_encoding = OneHotEncoder(sparse_output=False).set_output(transform='pandas')
embarked_one_hot_encoding.fit(X_train[['Embarked']])
encoded_embarked_train = embarked_one_hot_encoding.transform(X_train[['Embarked']])
encoded_embarked_test = embarked_one_hot_encoding.transform(X_test[['Embarked']])
X_train = pd.concat([X_train, encoded_embarked_train], axis=1)
X_test = pd.concat([X_test, encoded_embarked_test], axis=1)
# print(X_train)

# encoded column drop
X_train.drop(['Sex', 'Embarked'], axis =1, inplace=True)
X_test.drop(['Sex', 'Embarked'], axis =1, inplace=True)

print(X_train)