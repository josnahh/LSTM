import pandas as pd
import numpy as np
df = pd.read_csv("train.csv")
df.drop("Loan_ID", axis=1, inplace=True)
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())
def cap_outliers(column):
    Q1 = column.quantile(0.25)
    Q3 = column.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return np.clip(column, lower, upper)
df["ApplicantIncome"] = cap_outliers(df["ApplicantIncome"])
df["LoanAmount"] = cap_outliers(df["LoanAmount"])
df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
df["Loan_Income_Ratio"] = df["LoanAmount"] / df["Total_Income"]
from sklearn.preprocessing import LabelEncoder
encoders = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
#FIX 1: Split BEFORE scaling 
from sklearn.model_selection import train_test_split
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#FIX 2: Scale after split 
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#FIX 3: Proper 3D reshape
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))
#Architecture 1 - LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
model_lstm = Sequential([
    LSTM(64, input_shape=(1, X_train.shape[2])),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])
model_lstm.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model_lstm.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)
#Architecture 2 - GRU 
model_gru = Sequential([
    GRU(64, input_shape=(1, X_train.shape[2])),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])
model_gru.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model_gru.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)
#Ablation Study (No Dropout)
model_no_dropout = Sequential([
    LSTM(64, input_shape=(1, X_train.shape[2])),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])
model_no_dropout.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model_no_dropout.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)
#Evaluation
from sklearn.metrics import classification_report, roc_auc_score
preds_no_dropout = model_no_dropout.predict(X_test)
pred_labels_no_dropout = (preds_no_dropout > 0.5).astype(int)
print("Ablation Model Results:")
print(classification_report(y_test, pred_labels_no_dropout))
preds = model_lstm.predict(X_test)
pred_labels = (preds > 0.5).astype(int)
print(classification_report(y_test, pred_labels))
print("ROC AUC:", roc_auc_score(y_test, preds))
#support is no of actual samples in that cls
#its the no of true instaces of that cls in the test set
#recall is no of correctly detected +ves
#recall = true positives / (true positives + false negatives)
#here of all actual rejected loans, only 47% detected as rejected, rest 53% are misclassified as approved
#precision is how often the predicted +ves r true
#precision = true positives / (true positives + false positives)
#eg for rejected class, precision = 0.91, then its correct 91% of the time
#f1 score is the harmonic mean of precision and recall
#if precision or recall is low, f1 drops
#F1 score is better than accuracy when dataset is imbalanced because it balances precision and recall.
#Accuracy = Total correct / Total samples
#ROC = Receiver Operating Characteristic, AUC = Area Under Curve
#It measures How well the model separates the two classes at different thresholds.
#0.5 → random guessing
#0.7 → decent
#0.8+ → strong
#0.9+ → excellent
#Your score = 0.725.
#evaluates model performance across all classification thresholds and is useful for imbalanced datasets.
