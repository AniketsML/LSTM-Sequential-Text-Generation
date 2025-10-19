# 🧠 LSTM Sequential Text Generation on Sentiment140 Tweets

This project demonstrates **word-level text generation** using a **Long Short-Term Memory (LSTM)** network trained on the **Sentiment140** dataset — a collection of **1.6 million tweets** labeled for sentiment analysis.  

Instead of predicting sentiment, this project focuses on learning **language patterns** within tweets to generate new text sequences word-by-word, building a foundation for text-based generative models.

---

## 📚 Overview

The **Sentiment140** dataset provides a rich corpus of informal text with emojis, hashtags, and abbreviations — perfect for experimenting with **deep learning models for natural language generation**.

The model is trained to predict the **next word** given a sequence of words. It uses an **LSTM network** built with **TensorFlow/Keras** to learn sequential dependencies within tweets.

---

## 🧩 Key Features

- Trained on **1.6 million tweets** from the **Sentiment140** dataset  
- Complete **data cleaning and preprocessing pipeline** (stopword removal, lemmatization, punctuation stripping, etc.)  
- Custom **sequence formation and batch generation** for memory-efficient training  
- Configurable **vocabulary size**, **sequence length**, and **batch size**  
- Model trained to **predict the next word** given a word sequence  
- Saves both **trained model** and **tokenizer** for reuse  

---

## 🗂️ Dataset: Sentiment140

**Source:** [Kaggle – Sentiment140 Dataset with 1.6 million tweets](https://www.kaggle.com/datasets/kazanova/sentiment140)

**Description:**

| Column Name | Description |
|--------------|-------------|
| `sentiment` | 0 = negative, 4 = positive |
| `id` | Unique tweet ID |
| `date` | Date and time of tweet |
| `query` | Query keyword (if any) |
| `user` | Username of the tweet author |
| `text` | Actual tweet text |

Only the **`text`** column is used for this project to train the sequential text generator.

---

## ⚙️ Installation & Setup

Clone the repository and install required dependencies:

```bash
git clone https://github.com/<your-username>/lstm-sequential-text-generation.git
cd lstm-sequential-text-generation
pip install -r requirements.txt
Then, download the Sentiment140 dataset from Kaggle and rename it to train.csv, placing it in the project root directory.

🧼 Data Preprocessing
Tweets are cleaned using NLTK and regex operations.
Cleaning steps include:

Lowercasing text

Removing URLs and HTML tags

Stripping punctuation and numbers

Removing stopwords

Lemmatizing each word

Trimming extra spaces

Example preprocessing function:

python
Copy code
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = ' '.join([lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words])
    text = re.sub(r'\s+', ' ', text).strip()
    return text
🧱 Model Architecture
A simple Sequential LSTM model:

python
Copy code
model = Sequential()
model.add(Embedding(20000, 100, input_length=31))
model.add(LSTM(150))
model.add(Dense(20000, activation='softmax'))
Configuration:

Vocabulary Size: 20,000

Embedding Dimension: 100

LSTM Units: 150

Loss: sparse_categorical_crossentropy

Optimizer: adam

Metric: accuracy

🏋️ Training the Model
Run the training script:

bash
Copy code
python train_model.py
The model uses a custom batch generator for efficient training with a sequence length of 32 and batch size of 5000.

Training parameters:

Parameter	Value
Epochs	64
Batch Size	5000
Sequence Length	32
Vocabulary Size	20000

After training, the following files are saved:

word_prediction_model.h5 — trained model

tokenizer.pkl — tokenizer object

🔮 Text Generation Example
Once training is complete, you can generate text as follows:

python
Copy code
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
from tensorflow.keras.models import load_model
import pickle

# Load model and tokenizer
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

model = load_model('word_prediction_model.h5')

# Start with an initial seed
text = "some"

for i in range(5):
    token_text = tokenizer.texts_to_sequences([text])[0]
    pad_token = pad_sequences([token_text], maxlen=31, padding='pre')
    pos = np.argmax(model.predict(pad_token, verbose=0))
    word = tokenizer.index_word.get(pos)
    if word is None:
        break
    text = text + " " + word
    print(text)
Example output:

kotlin
Copy code
some people think this is good
📊 Results
Metric	Observation
Validation Accuracy	Low (due to naive architecture)
Loss	Reduces steadily over epochs
Model Type	Word-level next-word prediction
Data Source	1.6 million tweets (Sentiment140)

⚠️ The model is intentionally simple — the purpose is to demonstrate sequence modeling and text generation, not achieve SOTA accuracy.


🤝 Contributing
Contributions, improvements, and bug fixes are welcome!
Fork the repo, create a feature branch, and submit a pull request.

🧑‍💻 Author
Aniket Saini
📧 Email: sainianikket71@gmail.com
💻 GitHub: aniketsml

