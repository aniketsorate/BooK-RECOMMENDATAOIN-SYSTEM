# app.py
import streamlit as st
import pandas as pd
import pickle
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Book Recommendation", layout="wide")

# ----------------- Utilities: load data (robust) -----------------
@st.cache_data
def load_books():
    # Try common pickle / csv names used in your notebook
    if os.path.exists("books.pkl"):
        books = pickle.load(open("books.pkl", "rb"))
        # If pickled object is not a DataFrame, try converting
        if not isinstance(books, pd.DataFrame):
            books = pd.DataFrame(books)
        return books
    if os.path.exists("Books.csv"):
        return pd.read_csv("Books.csv")
    st.error("Could not find 'books.pkl' or 'Books.csv' in app folder.")
    st.stop()

@st.cache_data
def load_similarity_and_pivot():
    similarity = None
    pivot = None

    # similarity file name used in your notebook: similar.pkl
    if os.path.exists("similar.pkl"):
        similarity = pickle.load(open("similar.pkl", "rb"))

    # pivot table might have been saved with a comma typo 'pivot,pkl' or 'pivot.pkl'
    if os.path.exists("pivot.pkl"):
        pivot = pickle.load(open("pivot.pkl", "rb"))
    elif os.path.exists("pivot,pkl"):
        pivot = pickle.load(open("pivot,pkl", "rb"))

    # If similarity missing but pivot exists, compute similarity
    if similarity is None and pivot is not None:
        similarity = cosine_similarity(pivot)

    return similarity, pivot

@st.cache_data
def load_popular():
    if os.path.exists("popular.pkl"):
        pop = pickle.load(open("popular.pkl", "rb"))
        # try convert to DataFrame if needed
        if not isinstance(pop, pd.DataFrame):
            try:
                pop = pd.DataFrame(pop)
            except:
                return None
        return pop
    return None

# ----------------- Recommend logic -----------------
def detect_title_column(df):
    # try common column names from your notebook
    candidates = ["Book-Title", "Book_Title", "title", "Title", "book title"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: first string-like column
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]):
            return c
    return None

def detect_author_column(df):
    for c in ["Book-Author", "Book_Author", "author", "Author"]:
        if c in df.columns:
            return c
    return None

def detect_image_column(df):
    for c in ["Image-URL-M", "Image-URL-S", "image", "image_url", "Image"]:
        if c in df.columns:
            return c
    return None

def recommend(book_name, books_df, similarity, pivot, top_n=5):
    """
    Returns list of dicts: [{'title':..., 'author':..., 'image':...}, ...]
    """
    title_col = detect_title_column(books_df)
    author_col = detect_author_column(books_df)
    image_col = detect_image_column(books_df)

    # Need a mapping from similarity index -> book title
    if pivot is not None:
        # pivot.index likely contains the titles used to build similarity
        titles_list = list(pivot.index)
    else:
        # fallback: if sizes match, assume order of unique titles in books_df corresponds
        if similarity is None:
            st.error("No similarity matrix available to generate recommendations.")
            return []
        unique_titles = books_df.drop_duplicates(subset=[title_col])[title_col].tolist()
        if len(unique_titles) == similarity.shape[0]:
            titles_list = unique_titles
        else:
            st.error("Cannot map similarity indices to book titles (missing pivot table).")
            return []

    if book_name not in titles_list:
        st.warning("Book not found in the index used for recommendations. Make sure you enter the full exact book title.")
        return []

    idx = titles_list.index(book_name)
    distances = similarity[idx]
    # enumerate & sort
    similar_items = sorted(list(enumerate(distances)), key=lambda x: x[1], reverse=True)
    # ignore the first one if it's the same book (highest similarity)
    filtered = [i for i in similar_items if i[0] != idx][:top_n]

    results = []
    for i, score in filtered:
        rec_title = titles_list[i]
        # find corresponding metadata in books_df
        row = books_df[books_df[title_col] == rec_title].drop_duplicates(subset=[title_col])
        author = row[author_col].values[0] if (author_col and author_col in row.columns and len(row) > 0) else ""
        image = row[image_col].values[0] if (image_col and image_col in row.columns and len(row) > 0) else None
        results.append({"title": rec_title, "author": author, "image": image, "score": float(score)})
    return results

# ----------------- App init -----------------
books = load_books()
similarity, pivot = load_similarity_and_pivot()
popular = load_popular()

title_col = detect_title_column(books)
author_col = detect_author_column(books)
image_col = detect_image_column(books)

# ----------------- Navigation -----------------
menu = ["Home", "Recommend"]
choice = st.sidebar.selectbox("Navigation", menu)

# Support redirect when user clicked Recommend button on home page
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "selected_book" not in st.session_state:
    st.session_state.selected_book = ""

# If user used sidebar to pick page, update session state
if choice != st.session_state.page:
    st.session_state.page = choice

# ----------------- HOME -----------------
if st.session_state.page == "Home":
    st.title("📚 Top 10 Books")
    st.write("Top books from your dataset (click Recommend for any book).")

    if popular is not None:
        top_display = popular.head(10)
        # try to contain title/author/image columns
        display_title_col = title_col if title_col in top_display.columns else top_display.columns[0]
    else:
        # fallback: unique books
        top_display = books.drop_duplicates(subset=[title_col]).head(10)
        display_title_col = title_col

    for idx, row in top_display.reset_index(drop=True).iterrows():
        cols = st.columns([1, 4, 1])
        with cols[0]:
            # show image if available
            img = None
            if image_col and image_col in row.index and pd.notna(row[image_col]):
                img = row[image_col]
            if img:
                st.image(img, width=80)
            else:
                st.write("")  # blank
        with cols[1]:
            st.subheader(row[display_title_col])
            if author_col and author_col in row.index:
                st.caption(str(row.get(author_col, "")))
        with cols[2]:
            if st.button(f"Recommend", key=f"home_rec_{idx}"):
                st.session_state.selected_book = row[display_title_col]
                st.session_state.page = "Recommend"
                st.experimental_rerun()




# ----------------- RECOMMEND PAGE -----------------
elif st.session_state.page == "Recommend":
    st.title("🔎 Book Recommendation")
    st.write("Enter full exact book title (or click a Recommend button from Home to prefill).")

    default = st.session_state.selected_book
    book_input = st.text_input("Enter book name (full):", value=default)

    num = st.slider("Number of recommendations:", 1, 10, 5)
    if st.button("Get Recommendations") or (default and book_input == default):
        if similarity is None:
            st.error("Similarity matrix not found. Please ensure 'similar.pkl' or 'pivot.pkl' (then similarity will be computed) is present.")
        else:
            recs = recommend(book_input, books, similarity, pivot, top_n=num)
            if not recs:
                st.info("No recommendations found. Check the book title spelling or ensure the book is in pivot/index used to compute similarity.")
            else:
                st.subheader("Recommended Books:")
                for r in recs:
                    c1, c2 = st.columns([1, 5])
                    with c1:
                        if r["image"]:
                            st.image(r["image"], width=80)
                        else:
                            st.write("")
                    with c2:
                        st.write(f"**{r['title']}**")
                        if r["author"]:
                            st.caption(r["author"])
                        st.write(f"Similarity score: {r['score']:.3f}")

    # small helper to clear selection
    if st.button("Back to Home"):
        st.session_state.selected_book = ""
        st.session_state.page = "Home"
        st.experimental_rerun()
