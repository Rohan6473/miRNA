import pandas as pd
import numpy as np
import pickle
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, f1_score, accuracy_score
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Conv1D, MaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load and Clean Dataset
# -----------------------------
df = pd.read_csv('mirna_arthritis.csv')
df.drop_duplicates(subset='sequence', inplace=True)

# Drop rows with missing or non-string sequences
df = df[df['sequence'].notna()]
df['sequence'] = df['sequence'].astype(str)

# (Optional) Remove invalid sequences (non-nucleotides)
df = df[df['sequence'].str.fullmatch(r'[ACGTUacgtu]+')]

print("✅ Label distribution after cleaning:")
print(df['label'].value_counts())

# -----------------------------
# Step 2: Apply 6-mer Encoding
# -----------------------------
def get_kmers(sequence, k=5):
    return ' '.join([sequence[i:i+k] for i in range(len(sequence) - k + 1)])

df['kmers'] = df['sequence'].apply(lambda x: get_kmers(x, k=5))

# -----------------------------
# Step 3: Tokenization & Padding
# -----------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts(df['kmers'])
with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
sequences = tokenizer.texts_to_sequences(df['kmers'])

MAX_LEN = 80
X = pad_sequences(sequences, maxlen=MAX_LEN, padding='post')
y = df['label'].values

# -----------------------------
# Step 4: Train/Val/Test Split
# -----------------------------
X_temp, X_test, y_temp, y_test, df_temp, df_test = train_test_split(
    X, y, df, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

# -----------------------------
# Step 5: Build CNN-LSTM Model
# -----------------------------
model = Sequential([
    Embedding(input_dim=len(tokenizer.word_index)+1, output_dim=64, input_length=MAX_LEN),
    Dropout(0.2),
    Conv1D(64, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Bidirectional(LSTM(32, return_sequences=True)),
    Bidirectional(LSTM(16)),
    Dropout(0.4),
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# -----------------------------
# Step 6: Train the Model
# -----------------------------
history = model.fit(
    X_train, y_train, epochs=20, batch_size=32,
    validation_data=(X_val, y_val), verbose=1
)

# -----------------------------
# Step 7: Evaluation on Test Set
# -----------------------------
y_pred_probs = model.predict(X_test)
y_pred_labels = np.argmax(y_pred_probs, axis=1)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred_labels))
model.summary()

# Confusion Matrix & Metrics
cm = confusion_matrix(y_test, y_pred_labels)
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn) if (tp + fn) else 0
specificity = tn / (tn + fp) if (tn + fp) else 0
accuracy = accuracy_score(y_test, y_pred_labels)
precision = precision_score(y_test, y_pred_labels)
f1 = f1_score(y_test, y_pred_labels)

print("\n📊 Confusion Matrix:")
print(cm)
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"F1 Score:    {f1:.4f}")

# -----------------------------
# Step 8: NEBNEXT vs NEXTFLEX Evaluation
# -----------------------------
if 'kit' in df.columns:
    kits_test = df_test['kit'].values

    indices_neb = np.where(kits_test == 'NEBNEXT')[0]
    indices_next = np.where(kits_test == 'NEXTFLEX')[0]

    y_true_neb = y_test[indices_neb]
    y_pred_neb = y_pred_labels[indices_neb]
    probs_neb = y_pred_probs[indices_neb, 1]

    y_true_next = y_test[indices_next]
    y_pred_next = y_pred_labels[indices_next]
    probs_next = y_pred_probs[indices_next, 1]

    print("\n🧪 NEBNEXT Classification Report:")
    print(classification_report(y_true_neb, y_pred_neb))

    print("\n🧪 NEXTFLEX Classification Report:")
    print(classification_report(y_true_next, y_pred_next))

    t_stat, p_val = ttest_ind(probs_neb, probs_next)
    print(f"\n📈 T-test on RA class probabilities:\nT-statistic = {t_stat:.4f}, p-value = {p_val:.4f}")
else:
    print("\n⚠️ 'kit' column not found. Skipping NEBNEXT vs NEXTFLEX analysis.")

# -----------------------------
# Step 9: Plotting Performance
# -----------------------------
# Sensitivity & Specificity Plot
plt.figure(figsize=(6, 5))
plt.bar(['Sensitivity', 'Specificity'], [sensitivity, specificity], color=['blue', 'green'])
plt.ylim(0, 1.1)
plt.title("Model Sensitivity and Specificity")
for i, val in enumerate([sensitivity, specificity]):
    plt.text(i, val + 0.02, f"{val:.2f}", ha='center', fontsize=12)
plt.tight_layout()
plt.savefig("sensitivity_specificity_histogram.png")
plt.show()

# Accuracy, Precision, F1 Score plot
plt.figure(figsize=(6, 5))
metrics = [accuracy, precision, f1]
labels = ['Accuracy', 'Precision', 'F1 Score']
colors = ['orange', 'purple', 'cyan']

bars = plt.bar(labels, metrics, color=colors)
plt.ylim(0, 1.1)
plt.title("Model Accuracy, Precision, and F1 Score")
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.02, f"{yval:.2f}", ha='center')

plt.tight_layout()
plt.savefig("accuracy_precision_f1.png")
print("✅ Saved: accuracy_precision_f1.png")
plt.show()


# -----------------------------
# Step 10: Save Trained Model
# -----------------------------
os.makedirs('models', exist_ok=True)
model.save('models/arthritis_mirna_model.h5')
print("\n✅ Model saved to 'models/arthritis_mirna_model.h5'")
