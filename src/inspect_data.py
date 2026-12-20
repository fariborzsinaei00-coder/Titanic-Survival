import pandas as pd
df = pd.read_csv("data/train.csv")
print(df.head())
print(df.shape)
print (df.info())
print(df.isnull().sum())
print(df.isnull().sum() / len(df) * 100)
print(df.describe()) 
print(df["Sex"].value_counts())
print(df.groupby("Sex")["Survived"].mean()*100)
print(df.groupby("Pclass")["Survived"].mean()*100)
import matplotlib.pyplot as plt
survival_by_class = df.groupby("Pclass")["Survived"].mean()*100
survival_by_class.plot(kind="bar")
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate (%)")  
plt.show()
import matplotlib.pyplot as plt
survival_by_sex = df.groupby("Sex")["Survived"].mean()*100
survival_by_sex.plot(kind="bar")    
plt.title("Survival Rate by Sex")
plt.xlabel("Sex")       
plt.ylabel("Survival Rate (%)")
plt.show()
df["Age"].plot(kind="hist", bins=20, edgecolor="black")
plt.title("Age Distribution Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")      
plt.show()
df["AgeGroup"] = pd.cut(df["Age"], bins=[0, 12, 18, 30, 50, 80], labels=["Child", "Teenager", "Adult", "Middle-aged", "Senior"])
survival_by_age = df.groupby("AgeGroup" , observed=False)["Survived"].mean()*100
survival_by_age.plot(kind="bar" , color="orange")
plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group") 
plt.ylabel("Survival Rate (%)")
plt.show()
import seaborn as sns
correlation = df.corr(numeric_only=True)
sns.heatmap(correlation, annot=True, cmap="coolwarm" , fmt=".2f")
plt.title("Askar Correlation Heatmap")
plt.show()
print(df.isnull().sum())
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["HasCabin"] = df["Cabin"].notnull().astype(int)
df = df.drop(columns=["Cabin"])
print("Dublicated rows:", df.duplicated().sum())
print(df.select_dtypes(include=["str"]).columns)
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
print(df["Sex"].value_counts())
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
print(df[["SibSp", "Parch", "FamilySize"]].head())
df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")
print(df["Title"].value_counts())
df["Title"] = df["Title"].replace(["Dr", "Rev", "Major", "Mlle", "Col", "Don", "Mme", "Ms",
"Lady", "Sir", "Capt", "the Countess", "Jonkheer"],"Rare")
print(df["Title"].value_counts())
print(df.columns.tolist())
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
print(df[["FamilySize", "IsAlone", "Title", "HasCabin"]].head(10))
df["AgeGroup"] = pd.cut(df["Age"],bins=[0, 12, 18, 30, 50, 80],labels=["Child", "Teen", "Young Adult", "Adult", "Senior"])
print(df["AgeGroup"].value_counts())
df = pd.get_dummies(df, columns=["Title", "AgeGroup"], dtype=int)
print(df.head())
print(df.select_dtypes(include=["str"]).columns.tolist())
print(df.select_dtypes(include=["object"]).columns.tolist())
df = df.drop(columns=["Name", "Ticket", "PassengerId"])
print(df.shape)
X = df.drop(columns=["Survived"])
y = df["Survived"]
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Training:", X_train.shape)
print("Testing:", X_test.shape)
print("Survival distribution:", y_train.value_counts(normalize=True))
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(y_pred[:20])
from sklearn.metrics import accuracy_score
print("Accuracy:", accuracy_score(y_test, y_pred))
from sklearn.metrics import confusion_matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
from sklearn.metrics import classification_report
print("Classification Report:")
print(classification_report(y_test, y_pred , target_names=["Not Survived", "Survived"]))
error = X_test.copy()
error["Actual"] = y_test
error["Predicted"] = y_pred
error = error[error["Actual"] != error["Predicted"]]
print("Number of incorrect predictions:")
print(len(error))   
print("\nFirst 10 Incorrect Predictions:")
print(error.head(10))
print("Errors by Sex:")
print(error.groupby("Sex")[["Actual", "Predicted"]].count())
print("Error Rate by Sex:")
print(error.groupby("Sex").size()/ X_test.groupby("Sex").size() * 100)
print("Error Rate by Passenger Class:")
print(error.groupby("Pclass").size()/ X_test.groupby("Pclass").size() * 100)
print("Error Rate by Age Group:")
Age_Columns = [col for col in X_test.columns if col.startswith("AgeGroup_")]
for col in Age_Columns: 
    group = X_test[X_test[col] == 1].index
    group_errors = error.index.intersection(group)
    error_rate = len(group_errors) / len(group) * 100
    print(col, ":", round(error_rate, 2), "%")
print("\nPreparing Raw Dataset:")
df_raw = pd.read_csv("data/train.csv")
print("Dataset Shape:", df_raw.shape)
print("Missing Values:")
print(df_raw.isnull().sum())
print("\nSeparating Features and Target:")
X_raw = df_raw.drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"])
y_raw = df_raw["Survived"]
print("Features Shape:", X_raw.shape)
print("Target Shape:", y_raw.shape)
print("Feature Columns:", X_raw.columns.tolist())
print("\nSplitting Raw Data:")
from sklearn.model_selection import train_test_split
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X_raw,
    y_raw,
    test_size=0.2,
    random_state=42,
    stratify=y_raw)
print("Training Features:", X_train_raw.shape)
print("Testing Features:", X_test_raw.shape)
print("Training Target Distribution:")
print(y_train_raw.value_counts(normalize=True) * 100)
print("\nIdentifying Feature Types:")
numerical_features = ["Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Pclass", "Sex", "Embarked"]
print("Numerical Features:", numerical_features)
print("Categorical Features:", categorical_features)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
numerical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])
print("Numerical Pipeline Created Successfully.")
categorical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")),("encoder", OneHotEncoder(handle_unknown="ignore"))])
print("Categorical Pipeline Created Successfully.")
preprocessor = ColumnTransformer(transformers=[("num", numerical_pipeline, numerical_features),("cat", categorical_pipeline, categorical_features)])
print("Preprocessor Created Successfully.")
model_pipeline = Pipeline(steps=[("preprocessor", preprocessor),("classifier", LogisticRegression(max_iter=1000))])
print("Model Pipeline Created Successfully.")
print("\nTraining Model Pipeline:")
model_pipeline.fit(X_train_raw, y_train_raw)
print("Model Training Completed Successfully.")
print("\nPredicting Test Data:")
y_pred_pipeline = model_pipeline.predict(X_test_raw)
print("First 20 Predictions:")
print(y_pred_pipeline[:20])
from sklearn.metrics import accuracy_score
print("\nPipeline Model Evaluation:")
accuracy_pipeline = accuracy_score(y_test_raw, y_pred_pipeline)
print("Pipeline Accuracy:", round(accuracy_pipeline * 100, 2), "%")
from sklearn.metrics import confusion_matrix
print("\nPipeline Confusion Matrix:")
print(confusion_matrix(y_test_raw, y_pred_pipeline))
from sklearn.metrics import classification_report
print("\nPipeline Classification Report:")
print(classification_report(y_test_raw,y_pred_pipeline,target_names=["Not Survived", "Survived"]))
print("\nFeature Engineering:")
df_raw["FamilySize"] = df_raw["SibSp"] + df_raw["Parch"] + 1
df_raw["IsAlone"] = (df_raw["FamilySize"] == 1).astype(int)
df_raw["HasCabin"] = df_raw["Cabin"].notnull().astype(int)
df_raw["Title"] = df_raw["Name"].str.extract(r",\s*([^.]*)\.")
X_raw = df_raw.drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"])
y_raw = df_raw["Survived"]
print("New Features Created:")
print(X_raw[["FamilySize", "IsAlone", "HasCabin", "Title"]].head())
print("\nUpdating Feature Types:")
numerical_features = ["Age", "SibSp", "Parch", "Fare","FamilySize", "IsAlone", "HasCabin"]
categorical_features = ["Pclass", "Sex", "Embarked", "Title"]
print("Numerical Features:", numerical_features)
print("Categorical Features:", categorical_features)
print("\nSplitting Updated Dataset:")
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X_raw,y_raw,test_size=0.2,random_state=42,stratify=y_raw)
print("Training Features:", X_train_raw.shape)
print("Testing Features:", X_test_raw.shape)
print("\nRebuilding Preprocessor:")
numerical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])
categorical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")),("encoder", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer(transformers=[("num", numerical_pipeline, numerical_features),("cat", categorical_pipeline, categorical_features)])
print("Updated Preprocessor Created Successfully.")
print("\nBuilding Improved Model Pipeline:")
model_pipeline = Pipeline(steps=[("preprocessor", preprocessor),("classifier", LogisticRegression(max_iter=1000))])
print("Improved Model Pipeline Created Successfully.")
print("\nTraining Improved Model:")
model_pipeline.fit(X_train_raw, y_train_raw)
print("Improved Model Training Completed Successfully.")
print("\nPredicting Test Data with Improved Model:")
y_pred_improved = model_pipeline.predict(X_test_raw)
print("First 20 Predictions:")
print(y_pred_improved[:20])
from sklearn.metrics import accuracy_score
print("\nImproved Model Evaluation:")
accuracy_improved = accuracy_score(y_test_raw, y_pred_improved)
print("Improved Model Accuracy:", round(accuracy_improved * 100, 2), "%")
print("\nImproved Model Confusion Matrix:")
print(confusion_matrix(y_test_raw, y_pred_improved))
print("\nImproved Model Classification Report:")
print(classification_report(y_test_raw,y_pred_improved,target_names=["Not Survived", "Survived"]))
from sklearn.tree import DecisionTreeClassifier
print("\nBuilding Decision Tree Pipeline:")
tree_numerical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
tree_preprocessor = ColumnTransformer(transformers=[("num", tree_numerical_pipeline, numerical_features),("cat", categorical_pipeline, categorical_features)])
tree_pipeline = Pipeline(steps=[("preprocessor", tree_preprocessor),("classifier", DecisionTreeClassifier(max_depth=5,min_samples_leaf=2,random_state=42))])
print("Decision Tree Pipeline Created Successfully.")
print("\nTraining Decision Tree Model:")
tree_pipeline.fit(X_train_raw, y_train_raw)
print("Decision Tree Training Completed Successfully.")
print("\nPredicting Test Data with Decision Tree:")
y_pred_tree = tree_pipeline.predict(X_test_raw)
print("First 20 Predictions:")
print(y_pred_tree[:20])
print("\nDecision Tree Model Evaluation:")
accuracy_tree = accuracy_score(y_test_raw, y_pred_tree)
print("Decision Tree Accuracy:", round(accuracy_tree * 100, 2), "%")
print("\nDecision Tree Confusion Matrix:")
print(confusion_matrix(y_test_raw, y_pred_tree))
print("\nDecision Tree Classification Report:")
print(classification_report(y_test_raw,y_pred_tree,target_names=["Not Survived", "Survived"]))
from sklearn.ensemble import RandomForestClassifier
print("\nBuilding Random Forest Pipeline:")
forest_pipeline = Pipeline(steps=[("preprocessor", tree_preprocessor),("classifier", RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=2,random_state=42 ))])
print("Random Forest Pipeline Created Successfully.")
print("\nTraining Random Forest Model:")
forest_pipeline.fit(X_train_raw, y_train_raw)
print("Random Forest Training Completed Successfully.")
print("\nPredicting Test Data with Random Forest:")
y_pred_forest = forest_pipeline.predict(X_test_raw)
print("First 20 Predictions:")
print(y_pred_forest[:20])
print("\nRandom Forest Model Evaluation:")
accuracy_forest = accuracy_score(y_test_raw, y_pred_forest)
print("Random Forest Accuracy:", round(accuracy_forest * 100, 2), "%")
print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test_raw, y_pred_forest))
print("\nRandom Forest Classification Report:")
print(classification_report(y_test_raw,y_pred_forest,target_names=["Not Survived", "Survived"]))
from sklearn.model_selection import cross_val_score
print("\nCross-Validation Model Comparison:")
models = {
    "Logistic Regression": model_pipeline,
    "Decision Tree": tree_pipeline,
    "Random Forest": forest_pipeline}

for model_name, current_model in models.items():

    cv_scores = cross_val_score(
        current_model,
        X_train_raw,
        y_train_raw,
        cv=5,
        scoring="accuracy")

    print(f"\n{model_name}:")
    print("Fold Accuracies:", cv_scores)
    print("Mean Accuracy:", round(cv_scores.mean() * 100, 2), "%")
    from sklearn.model_selection import GridSearchCV
print("\nStarting Hyperparameter Tuning:")
param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"]}
grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1)
grid_search.fit(X_train_raw, y_train_raw)
print("\nBest Parameters:")
print(grid_search.best_params_)
print("\nBest Cross-Validation Accuracy:")
print(round(grid_search.best_score_ * 100, 2), "%")
print("\nEvaluating Tuned Model:")
best_model = grid_search.best_estimator_
y_pred_tuned = best_model.predict(X_test_raw)
accuracy_tuned = accuracy_score(y_test_raw, y_pred_tuned)
print("Tuned Model Accuracy:", round(accuracy_tuned * 100, 2), "%")
print("\nFinal Model Confusion Matrix:")
print(confusion_matrix(y_test_raw, y_pred_tuned))
print("\nFinal Model Classification Report:")
print(classification_report(
    y_test_raw,
    y_pred_tuned,
    target_names=["Not Survived", "Survived"]))
import joblib
print("\nSaving Final Model:")
joblib.dump(best_model, "models/titanic_model.pkl")
print("Model Saved Successfully!")
print("\nLoading Saved Model:")
loaded_model = joblib.load("models/titanic_model.pkl")
print("Model Loaded Successfully!")
print("\nTesting Loaded Model:")
loaded_predictions = loaded_model.predict(X_test_raw)
print("First 20 Predictions:")
print(loaded_predictions[:20])
loaded_accuracy = accuracy_score(y_test_raw, loaded_predictions)
print("\nLoaded Model Accuracy:")
print(round(loaded_accuracy * 100, 2), "%")
print("\nCreating New Passenger:")
new_passenger = pd.DataFrame([{
    "Age": 30,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 50,
    "FamilySize": 1,
    "IsAlone": 1,
    "HasCabin": 0,
    "Pclass": 2,
    "Sex": "male",
    "Embarked": "S",
    "Title": "Mr"}])
print("\nNew Passenger Data:")
print(new_passenger)
print("\nPredicting New Passenger:")
new_prediction = loaded_model.predict(new_passenger)
if new_prediction[0] == 1:
    print("Prediction: Survived")
else:
    print("Prediction: Not Survived")