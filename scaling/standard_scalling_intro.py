import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())

X = df.drop(columns=['Survived'])
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

'''sns.kdeplot(data=X_train, x="Age")
plt.show()'''

std_scaler = StandardScaler()
std_scaler.fit(X_train[['Age']])

X_train['Age'] = std_scaler.transform(X_train[['Age']]).ravel()
X_test['Age'] = std_scaler.transform(X_test[['Age']]).ravel()

# print(X_train.sample(10))

print(round(X_train['Age'].mean()), 2)
print(X_train['Age'].std())

sns.kdeplot(data=X_train, x="Age")
plt.show()