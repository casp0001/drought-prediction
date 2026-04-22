import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Conv1D, MaxPooling1D, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import PyDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. SETTINGS & CONFIG
WINDOW_SIZE = 90  # Days of history to look at
BATCH_SIZE = 32   # Adjust based on your Mac's RAM
EPOCHS = 20
FEATURES = [
    'PRECTOT', 'PS', 'QV2M', 'T2M', 'T2MDEW', 'T2MWET', 'T2M_MAX', 
    'T2M_MIN', 'T2M_RANGE', 'TS', 'WS10M', 'WS10M_MAX', 'WS10M_MIN', 
    'WS10M_RANGE', 'WS50M', 'WS50M_MAX', 'WS50M_MIN', 'WS50M_RANGE'
]

# 2. DATA GENERATOR (Optimized for Keras 3 / macOS)
# make use of multi-threading and efficient data loading to handle large datasets without crashing on a Mac

class DroughtGenerator(PyDataset):

    def __init__(self, df, window_size, batch_size, **kwargs):
        super().__init__(**kwargs)  # Required to enable multi-threading in Keras 3
        self.window_size = window_size
        self.batch_size = batch_size
        
        # Group data by fips to ensure area isolation
        self.fips_groups = [group for _, group in df.groupby('fips')]
        
        # Pre-calculate valid sequence indices
        self.indices = []
    def __len__(self):
        return int(np.floor(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size : (index + 1) * self.batch_size]
        X_batch, y_batch = [], []
        
        for fips_idx, start_bit in batch_indices:
            group = self.fips_groups[fips_idx]
            window = group.iloc[start_bit : start_bit + self.window_size][FEATURES].values
            target = group.iloc[start_bit + self.window_size]['score']
            X_batch.append(window)
            y_batch.append(target)
            
        return np.array(X_batch), np.array(y_batch)

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

# 3. LOAD, SCALE, AND SPLIT
print("--- Loading and Preprocessing Data ---")
df = pd.read_csv('merged.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['fips', 'date'])

# Scale features (StandardScaler is best for weather data)
scaler = StandardScaler()
df[FEATURES] = scaler.fit_transform(df[FEATURES])

# Split by unique FIPS (Area Isolation)
unique_fips = df['fips'].unique()
np.random.shuffle(unique_fips)
train_split = int(0.8 * len(unique_fips))

train_df = df[df['fips'].isin(unique_fips[:train_split])]
test_df = df[df['fips'].isin(unique_fips[train_split:])]

# Initialize Generators
cpu_cores = os.cpu_count() or 4
gen_kwargs = {
    "workers": cpu_cores,
    "use_multiprocessing": False, # Use True only if you have massive RAM
    "max_queue_size": 10
}

train_gen = DroughtGenerator(train_df, WINDOW_SIZE, BATCH_SIZE, **gen_kwargs)
test_gen = DroughtGenerator(test_df, WINDOW_SIZE, BATCH_SIZE, **gen_kwargs)

# 4. CNN-LSTM MODEL ARCHITECTURE
print("--- Building CNN-LSTM Model ---")
model = Sequential([
    # CNN part: Feature extraction from short windows
    Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(WINDOW_SIZE, len(FEATURES))),
    MaxPooling1D(pool_size=2),
    BatchNormalization(),
    
    # LSTM part: Long-term temporal dependency
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    
    # Output: Predicting the continuous score
    Dense(32, activation='relu'),
    Dense(1, activation='linear')
])

# Huber loss is ideal for 0-5 ordinal regression
model.compile(optimizer='adam', loss='huber', metrics=['mae'])

# 5. TRAINING
print(f"--- Starting Training on {len(unique_fips[:train_split])} areas ---")
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

model.fit(
    train_gen,
    validation_data=test_gen,
    epochs=EPOCHS,
    callbacks=[early_stop]
)

# 6. EVALUATION
print("--- Evaluating Results ---")
# To evaluate, we'll take one batch from the test generator
X_sample, y_sample = test_gen[0]
raw_preds = model.predict(X_sample).flatten()

# Round to nearest integer and clip to 0-5 range
rounded_preds = np.clip(np.round(raw_preds), 0, 5)

print("\nSample Results (Actual vs Predicted Category):")
for i in range(min(10, len(y_sample))):
    print(f"Actual: {y_sample[i]:.2f} | Predicted: {rounded_preds[i]}")

# Save the model
model.save('drought_forecaster.keras')
print("\nModel saved as 'drought_forecaster.keras'")