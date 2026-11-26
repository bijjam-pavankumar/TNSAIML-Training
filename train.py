import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,root_mean_squared_error
from sklearn.model_selection import train_test_split
from pathlib import Path
import joblib

#Step 2:Read the csv file
data=Path("House Price Prediction Dataset.csv")
df=pd.read_csv(data)


#Step 3: EDA process
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())
dub=df.duplicated().sum()
print(df.columns.tolist())

#Step 4: Split train and test
df.columns=df.columns.str.strip()



# Define target column as 'Price' and features excluding 'Price' and 'Home' ID column
x=df.drop(['Id','Price'],axis=1)
y=df["Price"]

x_train,x_test,y_train,y_test=train_test_split(
    x,y,
    test_size=0.2,
    random_state=43,
    )

#training
model=LinearRegression()
model.fit(x_train,y_train)
y_train_pred=model.predict(x_test)
print(y_train_pred)

# Using R-squared score for evaluating a regression model
R_squared=r2_score(y_test, y_train_pred)
print(f" R-squared score: {R_squared:.2f}")


joblib.dump(model, "model.joblib")
joblib.dump(x.columns.tolist(), "feature_names.joblib")




