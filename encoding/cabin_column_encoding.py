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
#print(cabin_column)

# print(X_train['Cabin'].dtype)

# convert object to string and getting first index
X_train['Cabin_Deck'] = X_train['Cabin'].astype(str).str[0]
X_test['Cabin_Deck'] = X_test['Cabin'].astype(str).str[0]
#print(X_train)

# showing deck wise values count
deck_wise_count = X_train['Cabin_Deck'].value_counts()
# print(deck_wise_count)


# one hot encoding on cabin dech (train data)
cabin_onehot_encode = OneHotEncoder(sparse_output=False, drop='first').set_output(transform='pandas')
cabin_onehot_encode.fit(X_train[['Cabin_Deck']])
cabin_transform = cabin_onehot_encode.transform(X_train[['Cabin_Deck']])
X_train = pd.concat([X_train, cabin_transform], axis=1)

# one hot encoding on cabin dech (test data)
cabin_transform = cabin_onehot_encode.transform(X_test[['Cabin_Deck']])
X_test = pd.concat([X_test, cabin_transform], axis=1)


X_train.drop('Cabin_Deck', axis=1, inplace=True)
X_test.drop('Cabin_Deck', axis=1, inplace=True)

print(X_train)