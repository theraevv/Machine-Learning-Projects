from pathlib import Path

import joblib
import pandas as pd


message_text = input("Enter Email Content: \n").strip()


if not message_text:
    raise SystemExit("Please enter a non-empty email message.")

df = pd.DataFrame([[message_text]], columns=['Words'])

# pre-process input data

# Step 1: List of common spam words
spam_words = [
    'free', 'win', 'winner', 'prize', 'buy now', 'click', 'cash', 
    'offer', 'rich', 'money', 'urgent', 'claim', 'limited', 'act now',
    'guarantee', 'credit', 'cheap', 'discount', 'deal', '!'
]


# Step 2: Function to count spam words in each text
def count_spam_words(text):
    text = text.lower()
    return sum(1 for word in spam_words if word in text)


# Step 3: Apply both features to DataFrame
df['spam_word_count'] = df['Words'].apply(count_spam_words)
df['message_length'] = df['Words'].apply(len)  # Total character count

# Optional: word count too
df['word_count'] = df['Words'].apply(lambda x: len(x.split()))

# Show the updated DataFrame
df_FE = pd.DataFrame(df)

project_dir = Path(__file__).resolve().parent
vectorizer = joblib.load(project_dir / 'tfidf_vectorizer.pkl')

# Step 1: Vectorize the 'Words' column
vectorize_words = vectorizer.transform(df_FE['Words'])

# Step 2: Convert to DataFrame with TF-IDF features
vectorize_words = pd.DataFrame(
    vectorize_words.toarray(),
    columns=vectorizer.get_feature_names_out()
)

# Step 3: Select other features from original DataFrame
new_df = df_FE[['spam_word_count', 'message_length', 'word_count']].reset_index(drop=True)

# Step 4: Concatenate TF-IDF features with the selected columns
new_df = pd.concat([vectorize_words, new_df], axis=1)

model = joblib.load(project_dir / 'spam_classifier_model.pkl')

pred = model.predict(new_df)

print(f"The email you input is {pred[0]}")