import pandas
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

''' 
The following is the starting code for path2 for data reading to make your first step easier.
'dataset_2' is the clean data for path1.
'''
dataset_2 = pandas.read_csv('NYC_Bicycle_Counts_2016.csv')
dataset_2['Brooklyn Bridge']      = pandas.to_numeric(dataset_2['Brooklyn Bridge'].replace(',','', regex=True))
dataset_2['Manhattan Bridge']     = pandas.to_numeric(dataset_2['Manhattan Bridge'].replace(',','', regex=True))
dataset_2['Queensboro Bridge']    = pandas.to_numeric(dataset_2['Queensboro Bridge'].replace(',','', regex=True))
dataset_2['Williamsburg Bridge']  = pandas.to_numeric(dataset_2['Williamsburg Bridge'].replace(',','', regex=True))
#print(dataset_2.to_string())
# Weather Info
X = dataset_2[['High Temp','Low Temp','Precipitation']].copy()
# Bicycle Traffic
Y = pandas.to_numeric(dataset_2['Total'].replace(',', '', regex=True))
# Weather to numerical
for column in X.columns:
    X[column] = pandas.to_numeric(X[column].replace(',', '', regex=True))
# Removing empty rows
valid = X.notna().all(axis=1) & Y.notna()
X = X[valid]
Y = Y[valid]
# Splitting and dataset testing
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
# Model Training
model = LinearRegression()
model.fit(X_train, Y_train)
predict = model.predict(X_test)
# Calculation
mse = mean_squared_error(Y_test, predict)
r2 = r2_score(Y_test, predict)
print("MSE (Mean Squared Error): ", mse)
print("R2 ( R- Squared): ", r2)
# Graph of Actual vs Predicted Bicycle Traffic
plt.figure(figsize=(8, 6))
plt.scatter(Y_test, predict)
plt.plot([Y_test.min(), Y_test.max()],[Y_test.min(), Y_test.max()],'r--', label='Perfect Prediction')
plt.xlabel('Actual Bicycle Traffic')
plt.ylabel('Predicted Bicycle Traffic')
plt.title('Actual vs Predicted Bicycle Traffic')
plt.legend()
plt.grid(True)
plt.savefig('weather_prediction.png')
# plt.show()
plt.close()
# To solve Question 1
Y = pandas.to_numeric(dataset_2['Total'].replace(',', '', regex=True))
combinations = [['Brooklyn Bridge', 'Manhattan Bridge', 'Williamsburg Bridge'],['Brooklyn Bridge', 'Manhattan Bridge', 'Queensboro Bridge'],['Brooklyn Bridge', 'Williamsburg Bridge', 'Queensboro Bridge'],['Manhattan Bridge', 'Williamsburg Bridge', 'Queensboro Bridge']]
# Testing combinations.
for bridges in combinations:
    X = dataset_2[bridges]
    # Splitting again
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    # Model trainingg again
    model = LinearRegression()
    model.fit(X_train, Y_train)
    predict = model.predict(X_test)
    # calculating again
    mse = mean_squared_error(Y_test, predict)
    r2 = r2_score(Y_test, predict)
    print("\nBridges: ", bridges)
    print("MSE: ", mse)
    print("R2: ", r2)
# To Solve Question 3
dataset_2['Total'] = pandas.to_numeric(dataset_2['Total'].replace(',', '', regex=True))
#Average Traffic , Hint By Prof
average = dataset_2.groupby('Day')['Total'].mean()
# Using Days List
days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
average = average.reindex(days)
print('\nAverage Bicycle Traffic: ')
print(average)
# Graph for visualization
plt.figure(figsize=(8, 6))
plt.bar(days, average)
plt.xlabel('Day of the Week')
plt.ylabel('Average Bicycle Traffic')
plt.title('Average Bicycle Traffic by Day')
plt.savefig('weekly_traffic.png')
# plt.show()
plt.close()
# Predicting the Day of the Week
# Bicycle traffic on the four bridges
X = dataset_2[['Brooklyn Bridge', 'Manhattan Bridge', 'Queensboro Bridge', 'Williamsburg Bridge']]
Y = dataset_2['Day']
# Splitting the dataset
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
# Model Training
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, Y_train)
predict = model.predict(X_test)
# Calculating accuracy
accuracy = accuracy_score(Y_test, predict)
print("\nDay Prediction Accuracy: ", accuracy)
print("Accuracy Percentage: ", accuracy * 100)


