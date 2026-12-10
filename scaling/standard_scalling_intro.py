import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../datasets/titanic_data_updated.csv")
# print(df.head())
