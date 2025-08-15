# 📊 Comparative Sentiment Analysis of Tweets — SUNY Poly vs. MVCC

## 📌 Overview
This project performs **comparative sentiment analysis** on Twitter data to evaluate public perception of two educational institutions:  
- **SUNY Polytechnic Institute (SUNY Poly)**  
- **Mohawk Valley Community College (MVCC)**  

Using **Natural Language Processing (NLP)** and **Machine Learning (ML)** techniques, tweets are classified into **positive**, **negative**, or **neutral** sentiments. Models such as **Logistic Regression**, **Random Forest**, **LSTM**, **Bi-LSTM**, **Text-CNN**, and **BERT** were applied to derive sentiment trends and key differences between the two institutions.

---

## 🎯 Goals
- Automate classification of tweets into sentiment categories.
- Compare sentiment trends between SUNY Poly and MVCC.
- Provide actionable insights for institutional decision-making.

---

## 🛠 Tech Stack
**Languages & Frameworks**
- Python  
- PyQt5 (GUI)  
- TensorFlow/Keras  
- Hugging Face Transformers  

**Libraries**
- Scikit-learn  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Tweepy (Twitter API)  
- Regular Expressions (`re`)  

---

## 🔍 Workflow
1. **Data Collection**  
   - Tweets fetched using **Twitter REST API** via `tweepy`.  
   - Keywords: `"SUNY Poly"`, `#SUNYPoly`, `"Mohawk Valley Community College"`, `"MVCC"`.  

2. **Preprocessing**  
   - Remove duplicates, irrelevant tweets, URLs, special characters, and stop words.  
   - Standardize text formatting.

3. **Feature Engineering**  
   - **TF-IDF vectorization** for Logistic Regression & Random Forest.  
   - Sequence embeddings for LSTM/Bi-LSTM/Text-CNN.  
   - Tokenization for BERT.

4. **Model Training & Evaluation**  
   - Baseline: Logistic Regression, Naive Bayes.  
   - Advanced: LSTM, Bi-LSTM, Text-CNN, BERT.  
   - Metrics: Accuracy, Precision, Recall, F1-Score.

5. **Visualization & Reporting**  
   - Sentiment distribution plots, confusion matrices, accuracy/loss curves.

---

## 📊 Results
| Model       | Accuracy | Precision | Recall | F1-Score |
|-------------|----------|-----------|--------|----------|
| Logistic Regression | ~85% | 84% | 85% | 84.5% |
| LSTM        | ~93% | 94.8% | 95.7% | 95.2% |
| Bi-LSTM     | ~93.2% | 93.2% | 94.5% | 93.9% |
| Text-CNN    | **97.1%** | 97.0% | 97.2% | 97.1% |
| BERT        | ~96% | High contextual accuracy | | |

**Key Insights**
- SUNY Poly had a higher share of positive sentiments.
- MVCC experienced relatively more negative sentiment.
- **Best Performing Model:** Text-CNN.

---

## 🚧 Limitations
- Dataset limited to **Twitter** (platform bias).  
- Sarcasm and humor remain difficult to detect.  
- Real-time collection limited by Twitter API rate limits.

---

## 📈 Future Work
- Expand dataset to include **multiple social media platforms**.  
- Enhance sarcasm detection with improved contextual models.  
- Build a **real-time sentiment monitoring dashboard**.

---

## ▶️ How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/ComparativeSentimentAnalysis.git
   cd ComparativeSentimentAnalysis
