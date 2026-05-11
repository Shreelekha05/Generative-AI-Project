from google.colab import files
uploaded = files.upload()

# =====================================================================================
# OPTIMIZED TEXT → STORY GENERATOR (FAST + BETTER FOR COLAB)
# FIXED VERSION:
# 1. Proper model building before summary
# 2. Fixes 0 (unbuilt) parameter issue
# 3. Shows correct parameter count
# 4. Keeps all your original optimizations unchanged
# =====================================================================================

import os
import pandas as pd
import numpy as np
import pickle
import re

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# =====================================================================================
# STEP 1: LOAD DATASET
# =====================================================================================

DATASET_PATH = "tiny_stories_20k.csv"

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"{DATASET_PATH} not found. Upload/download tiny_stories_20k.csv first."
    )

df = pd.read_csv(DATASET_PATH)

# Keep valid rows only
if "story" in df.columns:
    texts = df["story"].dropna().astype(str).tolist()
elif "text" in df.columns:
    texts = df["text"].dropna().astype(str).tolist()
else:
    first_col = df.columns[0]
    texts = df[first_col].dropna().astype(str).tolist()

# =====================================================================================
# SPEED FIX: ACTUAL 20K ONLY
# =====================================================================================

texts = texts[:20000]

print(f"Loaded {len(texts)} stories")

# =====================================================================================
# STEP 2: CLEAN TEXT
# =====================================================================================

def clean_text(text):
    text = str(text).lower()

    # Keep punctuation
    text = re.sub(r"[^a-zA-Z0-9\s.!?']", "", text)

    # Space punctuation
    text = re.sub(r"([.!?])", r" \1 ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


texts = [clean_text(t) for t in texts]

# =====================================================================================
# SPEED FIX: REDUCE TO FIRST 80 WORDS
# =====================================================================================

texts = [" ".join(t.split()[:80]) for t in texts]

# Remove tiny samples
texts = [t for t in texts if len(t.split()) > 10]

print(f"Usable stories after cleaning: {len(texts)}")

# =====================================================================================
# STEP 3: TOKENIZATION
# =====================================================================================

VOCAB_SIZE = 5000

tokenizer = Tokenizer(
    num_words=VOCAB_SIZE,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(texts)

total_words = min(VOCAB_SIZE, len(tokenizer.word_index) + 1)

print("Vocabulary Size:", total_words)

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# FAST word lookup
index_to_word = {
    index: word
    for word, index in tokenizer.word_index.items()
}

# =====================================================================================
# STEP 4: CREATE INPUT SEQUENCES
# =====================================================================================

input_sequences = []

for line in texts:

    token_list = tokenizer.texts_to_sequences([line])[0]

    if len(token_list) < 3:
        continue

    for i in range(2, len(token_list)):
        input_sequences.append(token_list[:i])

print("Total Sequences:", len(input_sequences))

# =====================================================================================
# STEP 5: PAD SEQUENCES
# =====================================================================================

max_sequence_len = max(len(seq) for seq in input_sequences)

input_sequences = np.array(
    pad_sequences(
        input_sequences,
        maxlen=max_sequence_len,
        padding="pre"
    )
)

# =====================================================================================
# STEP 6: SPLIT DATA
# =====================================================================================

X = input_sequences[:, :-1]
y = input_sequences[:, -1]

print("Input Shape:", X.shape)
print("Output Shape:", y.shape)

# =====================================================================================
# STEP 7: BUILD FASTER MODEL
# =====================================================================================

model = Sequential()

# Embedding Layer (FIXED)
model.add(
    Embedding(
        input_dim=total_words,
        output_dim=100,
        input_length=max_sequence_len - 1
    )
)

# First LSTM Layer
model.add(
    LSTM(
        128,
        return_sequences=True
    )
)

model.add(Dropout(0.2))

# Second LSTM Layer
model.add(
    LSTM(128)
)

model.add(Dropout(0.2))

# Output Layer
model.add(
    Dense(
        total_words,
        activation="softmax"
    )
)

# =====================================================================================
# STEP 8: COMPILE MODEL
# =====================================================================================

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# FIX: Force model build before summary
model.build(input_shape=(None, max_sequence_len - 1))

model.summary()

# =====================================================================================
# STEP 9: TRAIN MODEL
# =====================================================================================

early_stop = EarlyStopping(
    monitor="loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X,
    y,
    epochs=15,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1
)

# =====================================================================================
# STEP 10: SAVE MODEL
# =====================================================================================

model.save("story_model.keras")

print("Model saved as story_model.keras")
print("Tokenizer saved as tokenizer.pkl")

# =====================================================================================
# STEP 11: TEMPERATURE / RANDOM SAMPLING
# =====================================================================================

def sample_with_temperature(preds, temperature=0.4):
    preds = np.asarray(preds).astype("float64")

    preds = np.log(preds + 1e-8) / temperature

    exp_preds = np.exp(preds)

    preds = exp_preds / np.sum(exp_preds)

    probas = np.random.multinomial(1, preds, 1)

    return np.argmax(probas)

# =====================================================================================
# STEP 12: STORY GENERATION FUNCTION
# =====================================================================================

def generate_story(seed_text, next_words=80):

    # Better prompt formatting
    seed_text = "once upon a time " + seed_text.strip()

    seed_text = clean_text(seed_text)

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences([seed_text])[0]

        token_list = pad_sequences(
            [token_list],
            maxlen=max_sequence_len - 1,
            padding="pre"
        )

        predicted_probs = model.predict(
            token_list,
            verbose=0
        )[0]

        predicted_word_index = sample_with_temperature(
            predicted_probs,
            temperature=0.4
        )

        output_word = index_to_word.get(
            predicted_word_index,
            ""
        )

        if output_word == "" or output_word == "<OOV>":
            break

        # Stop repeated loops
        if seed_text.split()[-3:].count(output_word) >= 2:
            break

        # Sentence ending logic
        if output_word in [".", "!", "?"]:
            seed_text += output_word

            # Stop after proper sentence
            if len(seed_text.split()) > 25:
                break
        else:
            seed_text += " " + output_word

    return seed_text.capitalize()

# =====================================================================================
# STEP 13: TEST MODEL
# =====================================================================================

prompt = input("\nEnter story prompt: ")

generated_story = generate_story(
    prompt,
    next_words=120
)

print("\nGenerated Story:\n")
print(generated_story)
