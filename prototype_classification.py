import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss,confusion_matrix,accuracy_score
from sklearn.model_selection import GridSearchCV,train_test_split

df=pd.read_csv("dataset1_reserve_prospecting.csv")
feature_cols=df[["swir_ratio","ndvi","slope_deg","elevation_m","dist_to_fault_m"]]
target_col=df["has_manganese"]

x_train,x_test,y_train,y_test=train_test_split(
    feature_cols,
    target_col,
    test_size=0.2,
    random_state=42,
    stratify=target_col
)
model=xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    n_jobs=-1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="binary:logistic",
    learning_rate=0.05,
)
grid={
    "n_estimators":[100,150,200],
    "max_depth":[4,5,6],
    "learning_rate":[0.01,0.05,0.1,0.3],
    "subsample":[0.8,1.0]
}
grid_search=GridSearchCV(
    estimator=model,
    param_grid=grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
grid_search.fit(x_train,y_train)
model=grid_search.best_estimator_
print(f"The best params are {grid_search.best_params_}")

y_pred=model.predict(x_test)
y_prob_pred=model.predict_proba(x_test)

prediction_table = pd.DataFrame({
    "PointID": df.loc[x_test.index, "point_id"].values,
    "Latitude": df.loc[x_test.index, "latitude"].values,
    "Longitude": df.loc[x_test.index, "longitude"].values,
    "Actual": y_test.values.flatten(),
    "Prediction": y_pred.flatten(),
    "Prob":y_prob_pred[:,1]
})

model_acc=accuracy_score(y_test,y_pred)
model_ll=log_loss(y_test,y_prob_pred[:,1])
model_confusion_mat=confusion_matrix(y_test,y_pred)
print(prediction_table.head(30))
print(f"Accuracy of model:{model_acc*100:.4f}")
print(f"Model Log Loss:{model_ll}")
print(f"Confusion matrix: {model_confusion_mat}")
from sklearn.metrics import roc_auc_score

auc = roc_auc_score(y_test, y_prob_pred[:, 1])
print(f"ROC-AUC Score: {auc:.4f}")
model.save_model("model_1_classifier.json")