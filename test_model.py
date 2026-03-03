import joblib

model = joblib.load("model/model.joblib")
print(type(model))