# Sentiment Analysis of Customer Reviews

![Python](https://img.shields.io/badge/Python-3-5B3BD6?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-EC6AA8)
![NLTK](https://img.shields.io/badge/NLTK-VADER%20%2B%20preprocessing-3B5BD6)
![Streamlit](https://img.shields.io/badge/Streamlit-live%20app-2FB58C)

An end-to-end NLP project that classifies Amazon food reviews as **Positive**, **Neutral** or **Negative**, compares a rule-based baseline against a machine-learning model, and turns the results into business insights. A Streamlit app lets anyone test a review and see which words drove the prediction.

**Live app:** https://sentiment-analysis-amazon-reviews-m6ghsq5ckwtgrdxzwqbvns.streamlit.app/

---

## Table of contents
- [About the project](#about-the-project)
- [Results at a glance](#results-at-a-glance)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Exploratory analysis](#exploratory-analysis)
- [Model results](#model-results)
- [Business insights](#business-insights)
- [The Streamlit app](#the-streamlit-app)
- [Limitations](#limitations)
- [How to run](#how-to-run)
- [Repository structure](#repository-structure)
- [Future work](#future-work)

---

## About the project

### Problem statement
Star ratings tell a business *how many* customers are unhappy, but not *why*. Thousands of written reviews contain the answer, yet nobody can read them all. This project builds a system that reads review text, classifies the sentiment automatically, and surfaces the main reasons behind customer complaints.

### Objectives
1. Clean and prepare a large, messy review dataset for analysis.
2. Classify each review as **Positive**, **Neutral** or **Negative**.
3. Compare a simple rule-based baseline (VADER) with a trained machine-learning model.
4. Judge the models with metrics that stay honest under heavy class imbalance (about 78% of reviews are positive).
5. Turn the results into business insights: complaint themes, warning words and problem products.
6. Deliver the work as an interactive web app that anyone can try.

### What I built
- A full **data pipeline**: cleaning, text preprocessing, feature extraction, modelling and evaluation.
- Two sentiment models and a fair comparison between them.
- An **analysis layer** that finds why customers complain, not only whether they do.
- A **Streamlit app** that predicts sentiment for any review and shows which words drove the prediction.

### Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | pandas, NumPy |
| Text processing | NLTK (stopwords, lemmatizer, VADER) |
| Modelling | scikit-learn (TF-IDF, Logistic Regression) |
| Visualisation | matplotlib, seaborn |
| App and deployment | Streamlit, Streamlit Community Cloud |
| Version control | Git and GitHub |

### Skills demonstrated
Data cleaning at scale, NLP preprocessing, handling imbalanced classes, model evaluation beyond accuracy, interpreting model coefficients, business insight writing, and deploying a model as a web app.

---

## Results at a glance

| Metric | VADER (baseline) | TF-IDF + Logistic Regression |
|---|---|---|
| Accuracy | 0.796 | **0.812** |
| Macro F1 | 0.471 | **0.651** |
| Negative reviews found (recall) | 40.8% | **75.1%** |

The headline finding: **accuracy hides the real difference.** About 78% of reviews are positive, so a model that always answers "Positive" would already score about 78%. On macro F1, which weighs all three classes equally, the machine-learning model clearly wins, and it finds nearly twice as many unhappy customers.

---

## Dataset

[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Stanford SNAP, via Kaggle): 568,454 reviews up to October 2012.

| Step | Rows |
|---|---|
| Raw reviews | 568,454 |
| After removing nulls and duplicate reviews | 393,889 |
| Random sample used for modelling (`random_state=42`) | 100,000 |
| Test set (20%, stratified) | 20,000 |

**Labels** come from the star rating: 4 to 5 stars = Positive, 3 stars = Neutral, 1 to 2 stars = Negative.

| Class | Share of test set |
|---|---|
| Positive | 77.9% (15,574) |
| Negative | 14.5% (2,896) |
| Neutral | 7.7% (1,530) |

The classes are heavily imbalanced, which shaped how the models were trained and judged.

---

## Methodology

1. **Cleaning:** dropped nulls and duplicate reviews (same user, time and text), converted the Unix timestamp to a date.
2. **Text preprocessing:** lowercased, removed HTML tags and URLs, expanded contractions ("didn't" becomes "did not"), removed stopwords, and lemmatized. The negations **"not", "no", "nor" and "never" were deliberately kept**, because "not good" must not turn into "good".
3. **Models**, trained and tested on the same 80/20 stratified split:
   - **VADER**, a rule-based sentiment scorer used as a baseline (run on the raw text).
   - **TF-IDF + Logistic Regression:** unigrams and bigrams, 30,000 features, `min_df=3`, `class_weight="balanced"` so the small Negative and Neutral classes are not ignored.
4. **Evaluation:** accuracy, per-class precision, recall and F1, macro F1, and confusion matrices. Macro F1 is the main metric because of the class imbalance.
5. **Insight analysis:** model coefficients, keyword-based complaint themes, product-level negative share and the trend over time.

---

## Exploratory analysis

### Rating distribution

![Rating distribution](images/01_rating_distribution.png)

- 5-star reviews dominate (roughly 63,500 of 100,000), which is the source of the class imbalance.
- 1-star reviews (about 9,000) outnumber 2-star reviews (about 5,000). Unhappy customers tend to pick the lowest rating, not a middle one.

### Negative share over time

![Negative share by year](images/05_negative_share_by_year.png)

- Among years with at least 200 reviews (2005 to 2012), the negative share rose from **9.9% in 2007 to 16.1% in 2012**.
- Earlier years are excluded because a handful of reviews gives meaningless percentages. 2012 is a partial year, since the data ends in October 2012.

---

## Model results

### Overall comparison (20,000 test reviews)

| Model | Accuracy | Macro F1 |
|---|---|---|
| VADER | 0.796 | 0.471 |
| TF-IDF + Logistic Regression | 0.812 | **0.651** |

### Per-class performance

| Class | VADER precision | VADER recall | VADER F1 | LogReg precision | LogReg recall | LogReg F1 |
|---|---|---|---|---|---|---|
| Negative | 0.558 | 0.408 | 0.471 | 0.646 | 0.751 | **0.695** |
| Neutral | 0.127 | 0.034 | 0.054 | 0.276 | 0.497 | **0.354** |
| Positive | 0.840 | 0.943 | 0.888 | 0.959 | 0.855 | 0.904 |

### Confusion matrices

![Confusion matrices](images/03_confusion_matrices.png)

**What the matrices show:**
- **VADER misses most complaints.** It labelled 1,582 of 2,896 negative reviews as Positive (55%). Polite complaints such as "not worth the money" contain no strongly negative words for its rules to catch.
- **Logistic Regression recovers them.** It correctly identified 2,176 negative reviews (75.1%), against 1,181 for VADER.
- **The trade-off:** it flags more false alarms, with 749 positive reviews predicted as Negative. That is a reasonable price when the goal is to find unhappy customers.
- **Neutral is the hardest class for both models** (best F1 of 0.354). Three-star reviews mix praise and complaints, so even human readers disagree on them.

---

## Business insights

### 1. Taste is the biggest complaint

![Complaint themes](images/02_complaint_themes.png)

Share of negative reviews mentioning each theme (keyword-based, so approximate; a review can mention several themes):

| Theme | Share of negative reviews |
|---|---|
| Taste / flavor | about 47% |
| Packaging / damage | about 23.5% |
| Price / value | about 22.5% |
| Quality / freshness | about 19% |
| Delivery / shipping | about 15.5% |

Taste and flavor appear in nearly half of all complaints, roughly twice as often as any other theme.

### 2. What the model learned

![Predictive words](images/04_predictive_words.png)

- **Strong emotion and disappointment** push a review toward Negative the most: *terrible, worst, awful, disappointed, disgusting, horrible*.
- **Value and loyalty phrases** are strong signals too: *not worth, not recommend, never buy*.
- **Product failure words** matter: *stale, weak, not work, threw*.
- **The model understands negation.** "not good" and "not worth" push toward Negative, while "not bad" and "not disappointed" push away from it. This is why negations were kept during preprocessing.

### 3. The worst products

Two products drew complaints in most of their reviews, against a 14.5% baseline (minimum 30 reviews in the sample):

| Product (ASIN) | Reviews in sample | Average score | Negative share |
|---|---|---|---|
| B006N3I69A | 35 | 1.4 | 94.3% |
| B000X1Q1G8 | 43 | 1.7 | 74.4% |

Reading their review headlines, both products were rejected almost entirely on **taste** ("worst coffee ever", "not like peanut butter at all"), with no mention of packaging or delivery.

### Recommendations
- **Audit the worst-rated products for taste first.** Taste drives the largest share of complaints, so fixing formulation is likely to pay off before packaging or logistics changes.
- **Monitor the rising negative share** (9.9% in 2007 to 16.1% in 2012) and investigate whether it reflects product mix or customer expectations.
- **Use the model to triage reviews**, flagging likely complaints for follow-up. It recovers three in four of them.

---

## The Streamlit app

An interactive app for trying the model and exploring the findings.

**Analyze a review:** type a review or click an example, and get the predicted sentiment, a confidence score, probabilities for all three classes, and the words that drove the prediction.

<img src="images/06_app_screenshot.png" alt="Streamlit app analyzing a negative review" width="850">

**Insights tab:** key metrics, sentiment distribution, negative share by year, complaint themes and the model comparison.

<img src="images/07_app_insights.png" alt="Streamlit app insights tab" width="850">

---

## Limitations

- **Labels come from star ratings, not human annotation.** A 3-star review is not always neutral in tone.
- **Label leakage:** phrases such as "two star" and "three star" appear in the model's top words, because reviewers sometimes write their rating in the text. This does not hurt the business insights but can slightly inflate scores.
- **Complaint themes are keyword-based estimates.** Generic words such as "box" or "ordered" can inflate the packaging and delivery numbers.
- **The sample is 100,000 reviews**, so product-level counts (such as 35 or 43 reviews) are smaller than the real totals.
- **The data ends in October 2012** and covers food products only, so results may not transfer to other categories or to current language.

---

## How to run

**Run the app** (the trained model files are included):
```bash
git clone https://github.com/YOUR-USERNAME/sentiment-analysis-amazon-reviews.git
cd sentiment-analysis-amazon-reviews
pip install -r requirements.txt
streamlit run app.py
```

**Reproduce the analysis:**
1. Download `Reviews.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and place it in a `data/` folder.
2. Open `notebook.ipynb` and run all cells. This cleans the data, trains both models and saves `model.pkl`, `tfidf.pkl` and `data/insights.csv`.

---

## Repository structure

```
.
├── app.py               Streamlit app
├── model.pkl            trained Logistic Regression model
├── tfidf.pkl            fitted TF-IDF vectorizer
├── notebook.ipynb       full analysis: cleaning, EDA, models, insights
├── requirements.txt     Python dependencies
├── data/
│   └── insights.csv     small file used by the app's Insights tab
├── images/              charts and app screenshots used in this README
└── .streamlit/
    └── config.toml      app theme
```

The raw `Reviews.csv` is not included because of its size. Download it from Kaggle as described above.

---

## Future work
- Try a transformer model (for example DistilBERT) to improve the Neutral class.
- Treat the task as ordinal (1 to 5 stars) instead of three separate classes.
- Replace keyword themes with topic modelling (for example LDA or BERTopic).
- Add a batch mode so users can upload a CSV of reviews.

---

## Data source
McAuley, J. and Leskovec, J. *From amateurs to connoisseurs: modeling the evolution of user expertise through online reviews.* WWW 2013. Data from the Stanford Network Analysis Project (SNAP).

## Author
**Bharath B K** | [LinkedIn](https://www.linkedin.com/in/bharath-b-k-664759297) | [GitHub](https://github.com/Bharath-bk-spec)
