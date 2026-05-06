from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import random

app = Flask(__name__)

# ----------------------------
# Sample Training Data
# ----------------------------
training_data = [
    {"input": "hi", "output": "Hello! How can I help you?"},
    {"input": "hello", "output": "Hi there!"},
    {"input": "how are you", "output": "I am fine, thank you!"},
    {"input": "bye", "output": "Goodbye! Have a nice day!"},
]

# ----------------------------
# Prepare Data
# ----------------------------
vocab = list(set([d["input"] for d in training_data]))
labels = list(set([d["output"] for d in training_data]))

input_data = []
output_data = []

for d in training_data:
    input_vector = [1 if word == d["input"] else 0 for word in vocab]
    output_vector = [1 if label == d["output"] else 0 for label in labels]
    
    input_data.append(input_vector)
    output_data.append(output_vector)

input_data = np.array(input_data)
output_data = np.array(output_data)

# ----------------------------
# Build Model
# ----------------------------
model = Sequential()
model.add(Dense(8, input_shape=(len(vocab),), activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(len(labels), activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train model
model.fit(input_data, output_data, epochs=200, verbose=0)

# ----------------------------
# Chat Function
# ----------------------------
def chatbot_response(user_input):
    user_input = user_input.lower()
    
    input_vector = [1 if word == user_input else 0 for word in vocab]
    input_vector = np.array(input_vector).reshape(1, -1)
    
    prediction = model.predict(input_vector, verbose=0)
    index = np.argmax(prediction)
    
    return labels[index]

# ----------------------------
# Flask Routes
# ----------------------------
@app.route("/")
def home():
    return "Chatbot is running!"

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message")
    
    response = chatbot_response(user_message)
    
    return jsonify({"response": response})

# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)