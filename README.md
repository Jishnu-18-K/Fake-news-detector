# Fake News Detector for Students

## Problem Statement

Misinformation and fake news spread very quickly through online news and social media.
Students often find it difficult to judge whether an article is reliable or not.
This project builds a simple AI-based fake news detector that analyses news articles,
predicts whether they are likely **FAKE** or **REAL**, and generates a short summary
with a basic explanation.

## Objectives

- Analyze the text of a news article.
- Classify the article as **FAKE** or **REAL** based on similarity to examples in a dataset.
- Show a confidence score for the decision.
- Provide a short extractive summary of the article.
- Offer a simple explanation that students can understand.

## Technologies Used

- **Language**: Python
- **Libraries**:
  - scikit-learn
  - pandas
  - numpy

## Dataset

The detector uses a CSV dataset of news articles named `news_dataset.csv`
in the same folder as the code.

The CSV should contain at least:

- A **text column**: e.g. `text`, `content`, `article`, or `body`
- A **label column**: e.g. `label`, `category`, `target`, or `class`
  - The label should indicate whether the article is **FAKE** or **REAL**

In this project, the dataset contains clearly true news (REAL) and clearly
false or impossible news (FAKE) so that the detector can learn the difference.

## How the Detector Works

1. **Preprocessing**
   - Convert text to lowercase
   - Remove URLs, numbers, and punctuation
   - Remove extra spaces

2. **Feature Extraction (TF-IDF)**
   - Convert text into numerical features using TF-IDF
   - Use both unigrams and bigrams (single words and word pairs)

3. **Similarity-Based Classification**
   - Build TF-IDF vectors for all REAL and FAKE articles in the dataset.
   - For a new article, compute its similarity to REAL examples and to FAKE examples.
   - If it is sufficiently similar to REAL examples (above a chosen threshold)
     and at least as similar as to FAKE examples, it is classified as **REAL**.
   - Otherwise, it is classified as **FAKE**.

4. **Summarization and Explanation**
   - Generate a simple frequency-based extractive summary of the article.
   - Show similarity scores to REAL and FAKE examples and explain the rule used.

## How to Run

### 1. Install Dependencies

From the project folder:

```bash
pip install scikit-learn pandas numpy
```

### 2. Make Sure Files Are Present

In the folder `C:\kjiss\fakenewsdetector.py` you should have:

- `fakenewsdetector.py` – the main Python script
- `news_dataset.csv` – the dataset of labeled news articles
- `README.md` – this documentation file

### 3. Run the Detector

Open a terminal in the folder:

```bash
cd C:\kjiss\fakenewsdetector.py
python fakenewsdetector.py
```

Then:

1. Paste any news article or multiple paragraphs into the terminal.
2. Press **Enter** to go to a new empty line.
3. Press **Ctrl + Z** (on Windows) and press **Enter** again to finish input.

The program will then print:

- Predicted label: **FAKE** or **REAL**
- Similarity-based confidence score
- A short summary of the article
- An explanation of why it was classified as FAKE or REAL

## Results and Discussion

- The detector relies on similarity to examples in the dataset.
- If an article is very similar to known REAL news, it is likely to be classified as REAL.
- If it is very different, or more similar to FAKE examples, it is classified as FAKE.
- Because the dataset is small and simplified, this is mainly a **student project** and
  not a production-level system.

## Limitations

- Depends strongly on the size and quality of the dataset.
- May not handle very new or unusual styles of news.
- Only analyses text; does not consider images, videos, or the reputation of the source.

## Future Improvements

- Use larger and more diverse datasets.
- Try more advanced models (e.g. transformer-based models).
- Add a graphical or web-based interface for easier use.
- Integrate external fact-checking APIs and trusted news sources.

## Conclusion

This project demonstrates how basic natural language processing and similarity
methods can help students automatically check whether a news article is closer
to examples of **REAL** news or **FAKE** news. It encourages students to think
critically about information they see online and to verify it using multiple
trusted sources.

