#  Book Recommendation System

An interactive **Streamlit**-based book recommendation application leveraging the [Book-Crossing “Book Recommendation Dataset” by arashnic on Kaggle](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset) — a rich dataset containing `users.csv`, `books.csv`, and `ratings.csv`.

---

##  Dataset Overview

- **Users**: Contains anonymized `User-ID`s mapped to integers.  
- **Books**: Metadata for books (title, author, publisher, image URLs, etc.).  
- **Ratings**: Contains user–book ratings that form the basis for building recommendation models.  
  :contentReference[oaicite:0]{index=0}

---

##  Repository Contents

| File/Folders   | Description |
|----------------|-------------|
| `notebooks/`   | Jupyter notebook for **data preprocessing**, **recommendation algorithm development** (popularity + collaborative filtering), and **model persistence** (pickling). |
| `app.py`       | Streamlit application code with UI for browsing Top-10 books and requesting book recommendations. |
| `*.pkl` files  | Serialized objects for efficient deployment (e.g., `books.pkl`, `pivot.pkl`, `similar.pkl`, `popular.pkl`). |
| `README.md`    | This file — project description, setup instructions, and usage guide. |

---

##  Key Features

- **Popularity-based Recommendations**: Displays top-rated books, ideal for new users or cold-start scenarios.
- **Collaborative Filtering**: Utilizes cosine similarity on user–item pivot tables to recommend books similar to a selected book.
- **Fast UI Delivery**: Streamlit-based interface with a responsive sidebar and real-time recommendation generation.
- **Model Persistence**: Preprocessed data and similarity matrices are saved as `.pkl`, enabling fast loading without re-processing on each app launch.

---

##  Setup Instructions

1. Clone the repository:
   ```bash
   git clone <your-repository-url>
   cd <repo-directory>
