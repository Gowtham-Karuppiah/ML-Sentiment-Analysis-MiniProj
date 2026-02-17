import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

# =========================
# 1️⃣ Load trained model
# =========================
model = tf.keras.models.load_model("RNN_model/notebooks/models/rnn_emotion_model.h5")

# =========================
# 2️⃣ Load tokenizer used during training
# =========================
# Make sure you saved it after training like:
# with open('tokenizer.pkl', 'wb') as f:
#     pickle.dump(tokenizer, f)
        
with open("RNN_model/notebooks/models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# =========================
# 3️⃣ Define preprocessing + prediction function
# =========================
def predict_emotion(user_text):
    # Step 1: Preprocess input (lowercase, strip, etc.)
    text = user_text.lower().strip()

    # Step 2: Convert to sequence
    seq = tokenizer.texts_to_sequences([text])

    # Step 3: Pad to same length as training data
    # (change maxlen to whatever you used while training)
    padded = pad_sequences(seq, maxlen=100, padding='post', truncating='post')

    # Step 4: Predict
    prediction = model.predict(padded)

    # Step 5: Interpret the result
    # (change class_names according to your training labels)
    class_names = ['anger', 'fear', 'joy', 'love', 'sadness', 'surprise']
    predicted_class = class_names[np.argmax(prediction)]

    print("\nInput Text:", user_text)
    print("Predicted Emotion:", predicted_class)
    print("Confidence Scores:", prediction)

# =========================
# 4️⃣ Get user input
# =========================
while True:
    text_input = input("\nEnter a sentence (or type 'exit' to quit): ")
    if text_input.lower() == 'exit':
        break
    predict_emotion(text_input)
