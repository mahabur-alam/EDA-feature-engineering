import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('../datasets/marks_dataset.csv')
# print(df.head())

sns.kdeplot(data=df, x='maths_marks')
# plt.show()

sns.boxplot(data=df, x='maths_marks')
# plt.show()

print(df['maths_marks'].describe())

# winsorization/ percentile mathod
x = 12
x = x/100
min_range = df['maths_marks'].quantile(x)
max_range = df['maths_marks'].quantile(1-x)

# print(f'{min_range} & {max_range}')
# Clip in range
df['maths_marks'] = df['maths_marks'].clip(min_range, max_range)
print(df['maths_marks'].describe())
