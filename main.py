import pandas as pd
import matplotlib.pyplot as plt
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import math

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))

# Читання даних ---
try:
    df = pd.read_csv('./combined_data.csv')
    print("Розмір початкового набору даних:", len(df))
    print("Розподіл класів у початковому наборі даних:")
    print(df['label'].value_counts())
except FileNotFoundError:
    print("Помилка: Файл combined_data.csv не знайдено.")
    exit()
except Exception as e:
    print(f"Помилка при читанні даних: {e}")
    exit()

if df.empty:
    print("Помилка: DataFrame порожній!")
    exit()

print(df.head())
print(df.info())
print(df.describe())

# Обробка тексту ---
corpus = []
lemmatizer = WordNetLemmatizer()
for document in df['text']:
    if pd.isna(document) or not document:
        document = "empty"
    document = re.sub("[^a-zA-Z]", " ", str(document)).lower()
    document = document.split()
    document = [lemmatizer.lemmatize(word) for word in document if word not in stop_words]
    if not document:
        document = ["empty"]
    document = list(set(document))
    document = " ".join(document)
    corpus.append(document)

df['text'] = corpus
print("Тексти повідомлень оброблено.")
print(f"Кількість оброблених текстів: {len(corpus)}")
print(f"Приклад першого обробленого тексту: {corpus[0] if corpus else 'Порожньо'}")
print("Приклади оброблених текстів для Not Spam ('0'):")
print(df[df['label'] == "0"]['text'].head(5))

# Поділ даних на тренувальний і тестовий набори ---
X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    df['text'],
    df['label'],
    test_size=0.1,
    random_state=42
)

print(f"Розмір тренувального набору (X_train_full, y_train_full): {X_train_full.shape}, {y_train_full.shape}")

# Відбираємо 10,000 записів для тренування
X_train, _, y_train, _ = train_test_split(
    X_train_full,
    y_train_full,
    train_size=min(10000, len(X_train_full)),
    random_state=42
)

X_test = X_test_full
y_test = y_test_full

print(f"\nТренувальний набір: {len(X_train)} повідомлень")
print(f"Тестовий набір: {len(X_test)} повідомлень")
print("Розподіл класів у тренувальному наборі:")
print(y_train.value_counts())

# Візуалізація розподілу класів ---
plt.figure(figsize=(6, 6))
y_train.value_counts().plot(kind='pie', autopct='%1.1f%%', startangle=90, colors=['skyblue', 'salmon'])
plt.title('Розподіл електронних листів у тренувальному наборі')
plt.ylabel('')
plt.show()

# Підготовка структур даних ---
train_spam_words = []
train_ham_words = []
for text, label in zip(X_train, y_train):
    words = text.split()
    if label == "1":  # Spam
        train_spam_words.extend(words)
    else:  # Not Spam ("0")
        train_ham_words.extend(words)

test_emails = [{'text': text.split(), 'label': label} for text, label in zip(X_test, y_test)]
print("Структури даних підготовлено.")
print(f"Кількість слів у spam: {len(train_spam_words)}")
print(f"Кількість слів у ham: {len(train_ham_words)}")
if len(train_ham_words) == 0:
    print("Помилка: train_ham_words порожній! Перевірте обробку текстів для 'Not Spam'.")
    exit()

# Реалізація та застосування Naive Bayes з використанням логарифмів для стабільності ---
# def Bayes(email):
    
#     log_spam = math.log(prob_spam)
#     log_ham = math.log(prob_ham)
    
#     for word in email:
#         pr_WS = dict_spamicity.get(word, 1 / (total_spam_word_count + len(dict_spamicity) + 1))
#         pr_WH = dict_hamicity.get(word, 1 / (total_ham_word_count + len(dict_hamicity) + 1))
#         log_spam += math.log(pr_WS)
#         log_ham += math.log(pr_WH)
    
#     max_log = max(log_spam, log_ham)
#     spam_score = math.exp(log_spam - max_log)
#     ham_score = math.exp(log_ham - max_log)
#     denominator = spam_score + ham_score
    
#     final_classification = spam_score / denominator
#     return final_classification

def mult(list_) : # function to multiply all word probs together
    total_prob = 1
    for i in list_:
        total_prob = total_prob * i
    return total_prob

def Bayes(email):
    if not email:  # Перевірка на порожній email
        print("Порожній email: повертаємо ймовірність на основі prior")
        return prob_spam / (prob_spam + prob_ham)
    
    probs_s = []
    probs_h = []
    for word in email:
        Pr_S = prob_spam
        try:
            pr_WS = dict_spamicity[word]
        except KeyError:
            pr_WS = 1 / (total_spam + 2)
        
        Pr_H = prob_ham
        try:
            pr_WH = dict_hamicity[word]
        except KeyError:
            pr_WH = 1 / (total_ham + 2)
        
        prob_word_is_spam_BAYES = pr_WS
        prob_word_is_ham_BAYES = pr_WH
        
        probs_s.append(prob_word_is_spam_BAYES)
        probs_h.append(prob_word_is_ham_BAYES)
    
    spam_score = Pr_S * mult(probs_s)
    ham_score = Pr_H * mult(probs_h)
    denominator = spam_score + ham_score + 1e-10  # Додаємо сглажування до знаменника
    
    final_classification = spam_score / denominator
    print('###########################')
    if final_classification >= 0.5:
        print(f'email is SPAM: with spammy confidence of {final_classification*100:.2f}%')
    else:
        print(f'email is HAM: with spammy confidence of {final_classification*100:.2f}%')
    return final_classification

# Підготовка даних для Байеса
total_spam_word_count = len(train_spam_words)
total_ham_word_count = len(train_ham_words)
prob_spam = (len([x for x in y_train if x == "1"]) + 1) / (len(y_train) + 2)
prob_ham = (len([x for x in y_train if x == "0"]) + 1) / (len(y_train) + 2)
print(f"Ймовірність спаму в тренувальному наборі: {prob_spam:.4f}")
print(f"Ймовірність не-спаму в тренувальному наборі: {prob_ham:.4f}")
input("Натисніть Enter, щоб продовжити...")

spam_word_counts = pd.Series(train_spam_words).value_counts().to_dict()
ham_word_counts = pd.Series(train_ham_words).value_counts().to_dict()

dict_spamicity = {
    word: (count + 1) / (total_spam_word_count + len(spam_word_counts) + 1)
    for word, count in spam_word_counts.items()
}
dict_hamicity = {
    word: (count + 1) / (total_ham_word_count + len(ham_word_counts) + 1)
    for word, count in ham_word_counts.items()
}

total_spam = len(spam_word_counts)
total_ham = len(ham_word_counts)

# Застосування Байеса
predictions = []
true_labels = []
for email_data in test_emails:
    prediction_prob = Bayes(email_data['text'])
    predictions.append("1" if prediction_prob >= 0.5 else "0")  # Текстові мітки
    true_labels.append(email_data['label'])

# Аналіз результатів ---
accuracy = accuracy_score(true_labels, predictions)
print(f"Точність класифікатора на тестовому наборі: {accuracy * 100:.2f}%")

print("\nАналіз слів з найбільшою ймовірністю зустрітися у спамі:")
word_scores = {}
for word in dict_spamicity.keys():
    prob_spam_word = dict_spamicity.get(word, 1 / (total_spam_word_count + len(dict_spamicity) + 1))
    prob_ham_word = dict_hamicity.get(word, 1 / (total_ham_word_count + len(dict_hamicity) + 1))
    score = prob_spam_word / prob_ham_word
    word_scores[word] = score

top_spammy_words = sorted(word_scores.items(), key=lambda item: item[1], reverse=True)[:10]
if not top_spammy_words:
    print("Список топ-слів порожній! Перевірте словники dict_spamicity і dict_hamicity.")
else:
    for word, score in top_spammy_words:
        print(f"'{word}': {score:.2f} (у стільки разів імовірніше у спамі, ніж у не-спамі). Ймовірність у спамі: {dict_spamicity.get(word, 0):.4f}, у не-спамі: {dict_hamicity.get(word, 0):.4f}")