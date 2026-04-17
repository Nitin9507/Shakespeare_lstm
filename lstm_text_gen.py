import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
import re
import os

# 1. Load and preprocess data
def load_text(path):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read().lower()
    
    # Remove Gutenberg header (approx first 5000 chars with license)
    header_end = text.find('the complete works')
    if header_end != -1:
        text = text[header_end:]
    
    # Remove punctuation, keep letters and spaces
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Load dataset
text = load_text('shakespeare.txt')
print(f'Loaded {len(text)} chars, unique: {len(set(text))}')

# Create char mappings
chars = sorted(list(set(text)))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}
vocab_size = len(chars)

# 2. Prepare sequences
seq_len = 40
step = 3
sentences = []
next_chars = []
for i in range(0, len(text) - seq_len, step):
    sentences.append(text[i:i+seq_len])
    next_chars.append(text[i+seq_len])

X = np.array([char_to_idx[c] for sentence in sentences for c in sentence]).reshape((len(sentences), seq_len))
y = np.array([char_to_idx[c] for c in next_chars])

print(f'{len(sentences)} sequences')

X = X / float(vocab_size)  # Normalize
y = to_categorical(y, vocab_size)

# Split train/val
split = int(0.9 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

# 3. Build model
model = Sequential([
    Embedding(vocab_size, 128, input_length=seq_len),
    LSTM(256, return_sequences=True),
    Dropout(0.2),
    LSTM(256),
    Dropout(0.2),
    Dense(vocab_size, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 4. Train
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(X_train, y_train, 
                    epochs=20, 
                    batch_size=128,
                    validation_data=(X_val, y_val),
                    callbacks=[early_stop],
                    verbose=1)

# Plot training
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.legend()
plt.title('Loss')
plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.legend()
plt.title('Accuracy')
plt.savefig('training_history.png')
plt.show()

# 5. Generate text
def sample(preds, temperature=1.0):
    preds = np.log(preds) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

def generate_text(model, seed_text, length=1000, temperature=0.7):
    generated = seed_text.lower()
    for _ in range(length):
        sampled = np.zeros((1, seq_len))
        for t, char in enumerate(generated[-seq_len:]):
            if char in char_to_idx:
                sampled[0, t] = char_to_idx[char] / float(vocab_size)
        preds = model.predict(sampled, verbose=0)[0]
        next_idx = sample(preds, temperature)
        next_char = idx_to_char[next_idx]
        generated += next_char
    return generated

# Generate samples
seeds = ['shall i compare', 'to be or not', 'romeo', 'hamlet', 'what a']
samples = []
for seed in seeds:
    print(f'\n--- Seed: "{seed}" ---')
    sample_text = generate_text(model, seed, length=500, temperature=0.7)
    print(sample_text)
    samples.append(sample_text)

# Save generated text
with open('generated_text.txt', 'w') as f:
    for i, sample in enumerate(samples):
        f.write(f'Seed {seeds[i]}:\n{samples[i]}\n\n')

print('\nTraining complete! Check generated_text.txt and training_history.png')
print('Dataset: https://www.gutenberg.org/cache/epub/100/pg100.txt')
