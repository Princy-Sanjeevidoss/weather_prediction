# weather_predictor.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


url = "https://raw.githubusercontent.com/selva86/datasets/master/daily-min-temperatures.csv"
df = pd.read_csv(url)
print(df.head())


df['Date'] = pd.to_datetime(df['Date'])


df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
print(df.describe())


plt.figure(figsize=(12,5))
sns.lineplot(x='Date', y='Temp', data=df)
plt.title("Daily Min Temperatures Over Time")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.show()


X = df[['Year', 'Month', 'Day']]
y = df['Temp']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("📉 Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("📈 R² Score:", r2_score(y_test, y_pred))


future = pd.DataFrame({'Year': [1991], 'Month': [1], 'Day': [1]})
future_temp = model.predict(future)
print("🌤️ Predicted Temp for 1991-01-01:", round(future_temp[0], 2), "°C")
