import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())

# pick numeric columns to scale
cols = ['Age', 'Fare']
X = df[cols]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# standard scaling
scaler = StandardScaler()
scaler.fit(X_train)                 # learn mean & std from TRAIN only

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)   # reuse train's mean/std (no leakage)

# np array to DataFrame (keep column names + original index)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=cols, index=X_test.index)

print("Learned mean:", scaler.mean_)
print("Learned std :", scaler.scale_)
print()
print(X_train_scaled.head())
print()
print("After scaling -> mean ~0, std ~1")
print(X_train_scaled.describe().loc[['mean', 'std']])
