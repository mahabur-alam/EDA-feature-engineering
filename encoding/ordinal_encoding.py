import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())

X = df.drop(columns=['Survived'])
# print(X)

y = df['Survived']
# print(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# find ordinal columns -> Pclass has a natural order: third < second < first

# define the order (lowest to highest)
pclass_order = ['third', 'second', 'first']

pclass_encoder = OrdinalEncoder(categories=[pclass_order])

# fit on train data
pclass_encoder.fit(X_train[['Pclass']])

# Transform
X_train['encoded_Plcass'] = pclass_encoder.transform(X_train[['Pclass']]).ravel()
X_test['encoded_Plcass'] = pclass_encoder.transform(X_test[['Pclass']]).ravel()

print(X_test)

X_train.drop(['encoded_Plcass'], axis=1, implace=True)
X_test.drop(['encoded_Plcass'], axis=1, implace=True)


# fit on train, transform both train and test (avoid data leakage)
'''X_train['Pclass'] = pclass_encoder.fit_transform(X_train[['Pclass']])
X_test['Pclass'] = pclass_encoder.transform(X_test[['Pclass']])

print(X_train['Pclass'])'''
