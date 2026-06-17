import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---- STEP 1: Load Dataset ----
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print("Dataset Loaded Successfully")
print("Shape:", df.shape)

# ---- STEP 2: Clean Data ----
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)
print("Data Cleaned!")

# ---- STEP 3: Insights ----
print("\nKey Insights:")
print("Total Passengers:", len(df))
print("Survived:", df['Survived'].sum())
print("Not Survived:", len(df) - df['Survived'].sum())
print("Survival Rate:", round(df['Survived'].mean() * 100, 2), "%")
print("Average Age:", round(df['Age'].mean(), 2))
print("Average Fare:", round(df['Fare'].mean(), 2))
print("Male Count:", len(df[df['Sex'] == 'male']))
print("Female Count:", len(df[df['Sex'] == 'female']))

# ---- CHART 1: Survival Count ----
plt.figure(figsize=(8,5))
sns.countplot(x='Survived', data=df, palette='Set2')
plt.title('Survival Count')
plt.xticks([0,1], ['Not Survived', 'Survived'])
plt.savefig('images/survival_count.png')
plt.close()
print("Survival Count saved!")

# ---- CHART 2: Age Distribution ----
plt.figure(figsize=(8,5))
df['Age'].hist(bins=30, color='steelblue', edgecolor='black')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.savefig('images/age_distribution.png')
plt.close()
print("Age Distribution saved!")

# ---- CHART 3: Gender Count ----
plt.figure(figsize=(8,5))
sns.countplot(x='Sex', data=df, palette='Set1')
plt.title('Gender Count')
plt.savefig('images/gender_count.png')
plt.close()
print("Gender Count saved!")

# ---- CHART 4: Passenger Class Distribution ----
plt.figure(figsize=(8,5))
sns.countplot(x='Pclass', data=df, palette='Set3')
plt.title('Passenger Class Distribution')
plt.savefig('images/passenger_class_distribution.png')
plt.close()
print("Passenger Class Distribution saved!")

print("\nReporting Complete! All charts saved in images folder!")