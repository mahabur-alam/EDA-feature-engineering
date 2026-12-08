import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())

X = df.drop(columns=['Survived'])
# print(X)

y = df['Survived']
# print(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# print(y_train)

# label encoding
le = LabelEncoder()
le.fit(y_train)

y_train_encode = le.transform(y_train)
y_test_encode = le.transform(y_test)


# np array to convert
y_train_encode = pd.Series(y_train_encode, index=y_train.index, name = y_train.name)
y_test_encode = pd.Series(y_test_encode, index=y_test.index, name = y_test.name)
print(y_train_encode)