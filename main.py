"""
USA Housing Price Prediction Using Regression Models
Dataset expected at: data/USA_Housing.csv
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns


df=pd.read_csv("data/USA_Housing.csv")
df


df.head()


df.tail()


df.info()


df.describe()


pd.set_option('display.float_format', '{:.2f}'.format)


df.drop("Address",axis=1,inplace=True)


df


plt.figure(figsize=(10,6))
numeric_df=df.select_dtypes(include=['number'])
sns.heatmap(numeric_df.corr(),annot=True,cmap="viridis")
plt.show()


sns.boxplot(x=df["Price"])
plt.show()


Q1=df["Price"].quantile(0.25)
Q3=df["Price"].quantile(0.75)

IQR=Q3-Q1

lower=Q1-1.5*IQR
upper=Q3+1.5*IQR

df=df[(df["Price"]>=lower)&(df["Price"]<=upper)]


sns.boxplot(x=df["Price"])
plt.show()


Q1=df["Avg. Area Income"].quantile(0.25)
Q3=df["Avg. Area Income"].quantile(0.75)

IQR=Q3-Q1

lower=Q1-1.5*IQR
upper=Q3+1.5*IQR

df=df[(df["Avg. Area Income"]>=lower) & (df["Avg. Area Income"]<=upper)]


sns.boxplot(x=df["Avg. Area Income"])
plt.show()


plt.figure(figsize=(8,5))
plt.hist(df['Avg. Area Income'], bins=30, edgecolor='black')
plt.title('Distribution of Avg. Area Income')
plt.xlabel('Avg. Area Income')
plt.ylabel('Frequency')
plt.show()



# # Simple Linear Regression

X=df[["Avg. Area Income"]]
y=df["Price"]


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test =train_test_split(X,y,test_size=0.2,random_state=42)


from sklearn.linear_model import LinearRegression
slr_model=LinearRegression()
slr_model.fit(X_train,y_train)


y_pred=slr_model.predict(X_test)


from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

print("\nSimple Linear Regression Result")
print("................................")
print("MAE  :", mean_absolute_error(y_test, y_pred))
print("MSE  :", mean_squared_error(y_test, y_pred))
print("RMSE :", root_mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))


print("Intercept:",slr_model.intercept_)
print("Slope:",slr_model.coef_[0])


plt.figure(figsize=(8,6))


plt.scatter(X_test, y_test, color='pink', label='Actual Data')


plt.plot(X_test, y_pred, color='blue', linewidth=2, label='Regression Line')


plt.xlabel('Avg. Area Income')
plt.ylabel('Price')
plt.title('Simple Linear Regression')


plt.legend()


plt.show()


income = float(input("Enter Avg. Area Income: "))
new_data =np.array([[income]])

prediction = slr_model.predict(new_data)

print("Predicted House Price = ${:.2f}".format(prediction[0]))



# # Multiple Linear Regression

X = df[['Avg. Area Income', 'Avg. Area House Age', 'Avg. Area Number of Rooms', 'Avg. Area Number of Bedrooms', 'Area Population']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlr_model = LinearRegression()
mlr_model.fit(X_train, y_train)

y_pred_mlr = mlr_model.predict(X_test)

print("\nMultiple Linear Regression Result")
print("................................")
print("MAE  :", mean_absolute_error(y_test, y_pred_mlr))
print("MSE  :", mean_squared_error(y_test, y_pred_mlr))
print("RMSE :", root_mean_squared_error(y_test, y_pred_mlr))
print("R2 Score :", r2_score(y_test, y_pred_mlr))
print("Intercept:", mlr_model.intercept_)
print("Slope:",mlr_model.coef_[0])


coef=pd.DataFrame(mlr_model.coef_,
                  X.columns,
                  columns=["Coefficient"])
coef


plt.figure(figsize=(6,6))
plt.scatter(y_test,y_pred_mlr)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.show()


#Take input from the user
income = float(input("Enter Avg. Area Income: "))
house_age= float(input("Enter Avg. Area House Age: "))
rooms = float(input("Enter Avg. Area Number of Rooms: "))
bedrooms = float(input("Enter Avg. Area Number of Bedrooms: "))
population = float(input("Enter Area Population: "))
test_input=np.array([[income,house_age,rooms,bedrooms,population]])

predicted_price=mlr_model.predict(test_input)

print("\nPredicted House Price: $(:,.2f)",format(predicted_price[0]))



# # Ridge(L2) Regression

from sklearn.model_selection import GridSearchCV


from sklearn.linear_model import Ridge
ridge=Ridge()
ridge.fit(X_train,y_train)
ridge_pred=ridge.predict(X_test)
print("Default Ridge R^2:",r2_score(y_test,ridge_pred))


param_grid = {'alpha': [0.001, 0.01, 0.1, 1, 10, 100]}


grid_ridge= GridSearchCV(estimator=Ridge(),param_grid=param_grid,scoring='r2',cv=5)
grid_ridge.fit(X_train,y_train)


print("Best Alpha:",grid_ridge.best_params_)


print("Best Score:",grid_ridge.best_score_)


best_ridge=grid_ridge.best_estimator_
ridge_pred=best_ridge.predict(X_test)


print("MAE:",mean_absolute_error(y_test,ridge_pred))
print("MSE:",mean_squared_error(y_test,ridge_pred))
print("RMSE:",root_mean_squared_error(y_test,ridge_pred))
print("R2 Score:",r2_score(y_test,ridge_pred))



# # Lasso (L1) Regression

from sklearn.linear_model import Lasso
param_grid = {'alpha': [0.001, 0.01, 0.1, 1, 10, 100]}


grid_lasso=GridSearchCV(Lasso(max_iter=5000),param_grid,cv=5,scoring='r2')
grid_lasso.fit(X_train,y_train)


print(grid_lasso.best_params_)


lasso_pred=grid_lasso.predict(X_test)
print(r2_score(y_test,lasso_pred))


predictions=mlr_model.predict(X_test)


plt.figure(figsize=(8,6))
plt.scatter(y_test,y=predictions,color="purple",label="Predictions")
#Add a reference Line (perfect prediction line)
plt.plot([min(y_test),max(y_test)],[min(y_test),max(y_test)],color="blue",linewidth=2,label="Perfect fit")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.legend()
plt.show()


coeff_df=pd.DataFrame(mlr_model.coef_,X.columns,columns=["Coefficient"])
print("\n Model Coefficients")
print(".....................")
print(coeff_df)
