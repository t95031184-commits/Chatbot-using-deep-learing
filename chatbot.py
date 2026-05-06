import numpy as np
import re
import pickle
import os

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =========================
# STEP 1: FILE PATH (FIXED)
# =========================
base_path = r"C:\Users\DELL\Downloads\archive (3)\Deep learning\data"

lines_path = os.path.join(base_path, "movie_lines.txt")
convos_path = os.path.join(base_path, "movie_conversations.txt")

# =========================
# STEP 2: LOAD DATA
# =========================
lines = open(lines_path, encoding='utf-8', errors='ignore').read().split('\n')
convos = open(convos_path, encoding='utf-8', errors='ignore').read().split('\n')

print("Data Loaded ✅")

# =========================
# STEP 3: ID → TEXT MAP
# =========================
id2line = {}

for line in lines:
    parts = line.split(" +++$+++ ")
    if len(parts) == 5:
        id2line[parts[0]] = parts[4]

# =========================
# STEP 4: CONVERSATIONS
# =========================
conversations = []

for convo in convos:
    parts = convo.split(" +++$+++ ")
    if len(parts) == 4:
        ids = parts[3].replace("[", "").replace("]", "").replace("'", "").replace(" ", "")
        conversations.append(ids.split(","))

# =========================
# STEP 5: Q&A PAIRS
# =========================
questions = []
answers = []

for convo in conversations:
    for i in range(len(convo) - 1):
        q = id2line.get(convo[i], "")
        a = id2line.get(convo[i+1], "")
        if q and a:
            questions.append(q)
            answers.append(a)

# =========================
# STEP 6: CLEAN TEXT
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9 ]", "", text)
    return text

questions = [clean_text(q) for q in questions]
answers = [clean_text(a) for a in answers]

# =========================
# STEP 7: ADD TOKENS
# =========================
answers = ['start ' + ans + ' end' for ans in answers]

# =========================
# STEP 8: TOKENIZATION
# =========================
tokenizer = Tokenizer()
tokenizer.fit_on_texts(questions + answers)

vocab_size = len(tokenizer.word_index) + 1

q_seq = tokenizer.texts_to_sequences(questions)
a_seq = tokenizer.texts_to_sequences(answers)

# =========================
# STEP 9: PADDING
# =========================
max_len = 20

encoder_input = pad_sequences(q_seq, maxlen=max_len, padding='post')
decoder_input = pad_sequences(a_seq, maxlen=max_len, padding='post')

# =========================
# STEP 10: DECODER OUTPUT
# =========================
decoder_output = []

for seq in a_seq:
    decoder_output.append(seq[1:])

decoder_output = pad_sequences(decoder_output, maxlen=max_len, padding='post')
decoder_output = np.expand_dims(decoder_output, -1)

# =========================
# STEP 11: BUILD MODEL
# =========================
embedding_dim = 256
latent_dim = 256

encoder_inputs = Input(shape=(max_len,))
enc_emb = Embedding(vocab_size, embedding_dim)(encoder_inputs)

encoder_lstm = LSTM(latent_dim, return_state=True)
_, state_h, state_c = encoder_lstm(enc_emb)

encoder_states = [state_h, state_c]

decoder_inputs = Input(shape=(max_len,))
dec_emb = Embedding(vocab_size, embedding_dim)(decoder_inputs)

decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)

decoder_dense = Dense(vocab_size, activation='softmax')
output = decoder_dense(decoder_outputs)

model = Model([encoder_inputs, decoder_inputs], output)

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

model.summary()

# =========================
# STEP 12: TRAIN MODEL
# =========================
model.fit(
    [encoder_input, decoder_input],
    decoder_output,
    batch_size=64,
    epochs=5
)

# =========================
# STEP 13: SAVE
# =========================
model.save("chatbot_model.h5")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Model Saved ✅")

# =========================
# STEP 14: CHAT FUNCTION
# =========================
def reply(input_text):
    input_text = clean_text(input_text)

    seq = tokenizer.texts_to_sequences([input_text])
    seq = pad_sequences(seq, maxlen=max_len, padding='post')

    prediction = model.predict([seq, seq], verbose=0)
    predicted_ids = np.argmax(prediction[0], axis=1)

    response = ""

    for idx in predicted_ids:
        word = tokenizer.index_word.get(idx, "")
        if word == "end":
            break
        response += word + " "

    return response.strip()

# =========================
# STEP 15: CHAT LOOP
# =========================
print("\n🤖 Chatbot Ready! Type 'exit' to quit\n")

while True:
    user = input("You: ")

    if user.lower() == "exit":
        break

    print("Bot:", reply(user))