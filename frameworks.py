import pandas as pd

# Load dataset
df = pd.read_csv('metadata.csv')

# Basic overview
print(df.shape)
print(df.info())
print(df.head())

# Missing values
print(df.isnull().sum())

# Summary statistics for numeric columns
print(df.describe())

# Drop rows with missing publish_time (or fill as appropriate)
df_clean = df.dropna(subset=['publish_time']).copy()

# Convert publish_time to datetime and extract year
df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
df_clean['year'] = df_clean['publish_time'].dt.year

# Abstract word count (handle missing abstract)
df_clean['abstract_word_count'] = df_clean['abstract'].fillna('').apply(lambda x: len(x.split()))

import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Publications per year
year_counts = df_clean['year'].value_counts().sort_index()
plt.figure(figsize=(10, 5))
plt.bar(year_counts.index, year_counts.values)
plt.title('Publications by Year')
plt.xlabel('Year')
plt.ylabel('Number of Papers')
plt.show()

# Top 10 journals
top_journals = df_clean['journal'].value_counts().head(10)
plt.figure(figsize=(10, 5))
sns.barplot(x=top_journals.values, y=top_journals.index)
plt.title('Top 10 Journals Publishing COVID-19 Research')
plt.xlabel('Paper Count')
plt.ylabel('Journal')
plt.show()

# Frequent words in titles (simple approach)
titles = df_clean['title'].dropna().str.lower().str.cat(sep=' ')
words = re.findall(r'\b\w+\b', titles)
common_words = Counter(words).most_common(20)
words_df = pd.DataFrame(common_words, columns=['word', 'count'])

plt.figure(figsize=(10, 5))
sns.barplot(x='count', y='word', data=words_df)
plt.title('20 Most Frequent Words in Titles')
plt.xlabel('Frequency')
plt.ylabel('Word')
plt.show()

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers")

# Load and preprocess data
@st.cache_data
def load_data():
    df = pd.read_csv('metadata.csv')
    df = df.dropna(subset=['publish_time'])
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['year'] = df['publish_time'].dt.year
    return df

df = load_data()

# Interactive year filter
year_min, year_max = int(df['year'].min()), int(df['year'].max())
year_range = st.slider("Select year range", year_min, year_max, (year_min, year_max))

filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

# Plot publications by year in selected range
year_counts = filtered_df['year'].value_counts().sort_index()
fig, ax = plt.subplots()
ax.bar(year_counts.index, year_counts.values)
ax.set_title('Publications by Year')
ax.set_xlabel('Year')
ax.set_ylabel('Number of Papers')
st.pyplot(fig)

# Show some sample data
st.write("Sample data from selection:")
st.dataframe(filtered_df[['title', 'year', 'journal']].head())

