# ShopSense-Pro-AI-Based-Personalized-Product-Recommendation-System
AI-powered personalized product recommendations using Python, TF-IDF, and Streamlit.
# ShopSense Pro – AI-Based Personalized Product Recommendation System

**M.Sc. Data Science | Capstone Project**

## 1. Project Overview

ShopSense Pro is an AI-based personalized product recommendation system developed using Python and Streamlit. It recommends products based on individual user preferences and requirements rather than relying only on general product searches.

The system considers factors such as age group, gender, product category, budget, and customer ratings to provide relevant product recommendations.

## 2. Objectives

- To provide personalized product recommendations.
- To understand customer preferences and requirements.
- To use machine learning techniques for product similarity analysis.
- To improve the product discovery and shopping experience.
- To provide an interactive shopping interface.

## 3. Key Features

- Personalized product recommendations.
- Product categories: Beauty, Clothing, Books, Electronics, and Home & Kitchen.
- Filters based on age group, gender, category, budget, and rating.
- AI-based product similarity matching.
- Shopping cart and checkout functionality.
- Order history management.
- PDF invoice generation.
- SQLite database integration.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application development |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and TF-IDF |
| Joblib | Model serialization |
| SQLite | Database management |
| ReportLab | PDF invoice generation |

## 5. Recommendation Methodology

The system uses a content-based recommendation approach with TF-IDF vectorization and cosine similarity.

The recommendation ranking uses a hybrid scoring mechanism:

- 40% – Preference similarity
- 30% – Product rating
- 20% – Product popularity
- 10% – Discount percentage

This helps rank products according to their relevance to the user's preferences.

## 6. Project Structure

```text
ShopSense-Pro/
│
├── app.py
├── combine_clean_data.py
├── train_recommendation_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── datasets/
    ├── Air Conditioners.csv
    ├── All Electronics.csv
    ├── Amazon Fashion.csv
    ├── Baby Fashion.csv
    ├── Beauty and Grooming.csv
    ├── Clothing.csv
    └── Ethnic Wear.csv
```

## 7. Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project folder

```bash
cd ShopSense-Pro
```

### Step 3: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will automatically generate the cleaned dataset and train the recommendation model if the required generated files are missing.

## 8. Generated Files

The following files are generated automatically when the application is executed:

- `cleaned_products.csv` – Cleaned and combined product dataset.
- `recommendation_model.pkl` – Trained recommendation model.
- `shopsense.db` – SQLite database for cart and order information.

These generated files do not need to be uploaded to GitHub.

## 9. Expected Outcome

ShopSense Pro provides an interactive shopping platform that recommends products based on user needs and preferences. It combines machine learning techniques with shopping functionalities to create a personalized product discovery experience.

## 10. Conclusion

ShopSense Pro demonstrates the practical application of machine learning, natural language processing techniques, data preprocessing, and web application development in personalized product recommendation systems.

**Developed as an M.Sc. Data Science Capstone Project.**
