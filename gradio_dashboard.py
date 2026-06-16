import pandas as pd
import numpy as np

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import gradio as gr

books = pd.read_csv("books_with_emo.csv")

books['authors'] = books['authors'].fillna('').astype(str)

books['large_thumbnail'] = books.thumbnail + "&fife=w800"
books.large_thumbnail = np.where(books.large_thumbnail.isna(), "no_cover.jpg", books.large_thumbnail)


row_documents = TextLoader("tagged_desc.txt", encoding="utf-8").load()
text_splitter = CharacterTextSplitter(chunk_overlap=0, separator='\n', chunk_size=1)
documents = text_splitter.split_documents(row_documents)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2" )
db_books = Chroma.from_documents(documents, embeddings)

def retrieve_semantic_recs(query:str, category:str =None, tone: str = None, initial_top_k: int = 50, final_top_k=16) -> pd.DataFrame:
    recs = db_books.similarity_search(query, initial_top_k)
    books_list = [int(rec.page_content.split(" ")[0].strip()) for rec in recs]
    books_recs = books[books.isbn13.isin(books_list)].head(initial_top_k)

    if category != "All":
        books_recs = books_recs[books_recs.simple_categories == category][:final_top_k]
    else:
        books_recs = books_recs.head(final_top_k)

    match tone:
        case 'Happy':
            books_recs.sort_values('joy', ascending=False, inplace=True)
        case 'Surprising':
            books_recs.sort_values('surprise', ascending=False, inplace=True)
        case 'Suspense':
            books_recs.sort_values('fear', ascending=False, inplace=True)
        case 'Sad':
            books_recs.sort_values('sadness', ascending=False, inplace=True)
        case 'Angry':
            books_recs.sort_values('anger', ascending=False, inplace=True) 
        case _:
            books_recs

    return books_recs

def recommend_books(query:str, category:str, tone:str):
    recomendations = retrieve_semantic_recs(query, category, tone)
    results =[]
    for _, row in recomendations.iterrows():
        description = row['description']
        truncated_desc_split = description.split()
        truncated_description = " ".join(truncated_desc_split[:30]) + "..."

        if row.authors == '':
            authors = "Unknown Author"
        else:
            author_split = row.authors.split(";")
            if len(author_split) == 2:
                authors = f"{author_split[0]} and {author_split[1]}"
            elif len(author_split) > 2:
                authors = f"{', '.join(author_split[:-1])} and {author_split[-1]}"
            else:
                authors = row.authors
        
        caption = f"{row.title} by {authors}: {truncated_description}"
        results.append((row.large_thumbnail ,caption))
    return results

categories = ["All"] + sorted(books.simple_categories.unique())
tones = ["All", "Happy", "Sad", "Angry", "Surprising", "Suspensing"]

with gr.Blocks() as dashboard:
    gr.Markdown("# Books for everyone!!!")

    with gr.Row():
        user_query = gr.Textbox(label="Describe a book you want to read: ", placeholder="e.g., A story about space travel")
        category_dropdown = gr.Dropdown(choices=categories, label="Specify a category of the book", value="All")
        tone_dropdown = gr.Dropdown(choices=tones, label="Specify an emotional tone of the book", value="All")
        submit_button = gr.Button("Find the perfect books")
    
    gr.Markdown("## Consider this books:")
    output = gr.Gallery(label="Recomendations", columns=8, rows=2)
    submit_button.click(recommend_books, [user_query, category_dropdown, tone_dropdown], output)

if __name__ == "__main__":
    dashboard.launch(theme=gr.themes.Ocean())
         



