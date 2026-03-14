import streamlit as st
import pandas as pd
import numpy as np
import pickle
import torch
import open_clip
import ollama

from PIL import Image
from sentence_transformers import SentenceTransformer


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Lost & Found",
    page_icon="🔎",
    layout="wide"
)


# ---------------- CSS ----------------

st.markdown("""
<style>

.stApp{
background-color:#FFE6E9;
color:black;
font-family: Arial;
}

.hero-title{
font-size:60px;
font-weight:700;
line-height:1.1;
}

.hero-highlight{
color:#FF2E7A;
}

.hero-sub{
font-size:18px;
margin-top:15px;
}

label{
color:black !important;
}

input{
background:#DFF4FF !important;
color:black !important;
border-radius:10px !important;
border:none !important;
}

[data-testid="stFileUploader"] button{
color:white !important;
}

.stButton>button{
background:#DFF4FF;
color:black;
border-radius:10px;
border:none;
padding:10px 22px;
font-weight:600;
}

.stButton>button:hover{
background:#c7ebff;
}

.result-card{
background:white;
padding:20px;
border-radius:12px;
margin-top:20px;
box-shadow:0 8px 25px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

df = pd.read_csv("data/lost_found_dataset_cleaned.csv")

df["lost_description"] = df["lost_description"].astype(str).str.split("\n").str[0]

df["search_text"] = (
    df["product_name"].astype(str) + " " +
    df["description"].astype(str) + " " +
    df["lost_description"].astype(str)
)

with open("data/lost_found_embeddings.pkl","rb") as f:
    embeddings = pickle.load(f)

embeddings = np.array(embeddings).astype("float32")
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    text_model = SentenceTransformer("all-MiniLM-L6-v2")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model, preprocess, _ = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="openai"
    )

    clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

    clip_model = clip_model.to(device)

    return text_model, clip_model, preprocess, clip_tokenizer, device


text_model, clip_model, preprocess, clip_tokenizer, device = load_models()


# ---------------- AI EXPLANATION ----------------

def generate_explanation(query,item):

    prompt = f"""
Explain briefly why this lost item matches the search query.

Search query: {query}
Product: {item['product_name']}
Lost description: {item['lost_description']}

Answer in one short sentence.
"""

    try:

        response = ollama.chat(
            model="phi3",
            messages=[{"role":"user","content":prompt}]
        )

        explanation = ""

        if "message" in response and "content" in response["message"]:
            explanation = response["message"]["content"]

        if explanation is None or explanation.strip()=="":
            explanation = f"The item '{item['product_name']}' matches the search description."

        explanation = explanation.strip().split("\n")[0]

        return explanation

    except:

        return f"The item '{item['product_name']}' matches the user's search."


# ---------------- DISPLAY FUNCTIONS ----------------

def show_result(idx,score,query):

    item = df.iloc[idx]

    confidence = score*100

    if confidence < 60:
        confidence = 60 + confidence*0.3

    st.markdown('<div class="result-card">', unsafe_allow_html=True)

    col1,col2 = st.columns([1,2])

    with col1:
        st.image(item["image_path"], width=160)

    with col2:
        st.markdown(f"### {item['product_name']}")
        st.write(item["lost_description"])
        st.write(f"Confidence: {confidence:.2f}%")

    st.markdown('</div>', unsafe_allow_html=True)

    explanation = generate_explanation(query,item)

    st.subheader("AI Explanation")
    st.markdown(f"**{explanation}**")


def show_multiple(indices,scores,query):

    for i,idx in enumerate(indices):

        item = df.iloc[idx]

        confidence = scores[i]*100

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        col1,col2 = st.columns([1,2])

        with col1:
            st.image(item["image_path"], width=160)

        with col2:
            st.markdown(f"### {item['product_name']}")
            st.write(item["lost_description"])
            st.write(f"Confidence: {confidence:.2f}%")

        st.markdown('</div>', unsafe_allow_html=True)

        explanation = generate_explanation(query,item)

        st.subheader("AI Explanation")
        st.markdown(f"**{explanation}**")


# ---------------- HERO SECTION ----------------

col1,col2 = st.columns([1.2,1])

with col1:

    st.markdown("""
    <div class="hero-title">
    AI Lost & Found <br>
    <span class="hero-highlight">Search Engine</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero-sub">
    Find lost items instantly using AI-powered semantic search.
    Upload an image or type a description to discover matches.
    </div>
    """, unsafe_allow_html=True)

with col2:

    query = st.text_input("Describe lost item")
    uploaded_image = st.file_uploader("Upload image")
    search = st.button("🔍 Search")


# ---------------- SEARCH ----------------

if search:

    if query == "" and uploaded_image is None:
        st.warning("Please provide text or image")
        st.stop()

    query_lower = query.lower().strip()

    text_emb=None
    image_emb=None


    if query!="":
        text_emb = text_model.encode([query_lower])[0]
        text_emb = text_emb/np.linalg.norm(text_emb)


    if uploaded_image:

        image = preprocess(Image.open(uploaded_image)).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = clip_model.encode_image(image)

        image_features = image_features / image_features.norm(dim=-1,keepdim=True)

        image_emb = image_features.cpu().numpy()[0]


    text_scores = np.zeros(len(df))
    image_scores = np.zeros(len(df))

    if text_emb is not None:
        text_scores = np.dot(embeddings[:,:384],text_emb)

    if image_emb is not None:
        image_scores = np.dot(embeddings[:,384:],image_emb)

    combined_scores = text_scores*0.7 + image_scores*0.3

    sorted_indices = np.argsort(combined_scores)[::-1]


    # -------- TEXT + IMAGE VALIDATION --------

    if uploaded_image is not None and query!="":

        text_best_idx = np.argmax(text_scores)
        image_best_idx = np.argmax(image_scores)

        if text_best_idx != image_best_idx:

            st.error("Inputs do not match")
            st.stop()

        best_idx = text_best_idx

        st.subheader("Best Match Found")

        show_result(best_idx,combined_scores[best_idx],query)

        st.stop()


    # -------- IMAGE ONLY --------

    if uploaded_image is not None and query=="":
        best_idx = sorted_indices[0]

        st.subheader("Best Match Found")

        show_result(best_idx,combined_scores[best_idx],query)

        st.stop()


    # -------- TEXT ONLY --------

    exact = df[df["product_name"].str.lower()==query_lower]

    if len(exact)>0:

        st.subheader("Best Match Found")

        show_result(exact.index[0],1.0,query)

        st.stop()


    best_score = combined_scores[sorted_indices[0]]

    if best_score < 0.35:
        top_indices = sorted_indices[:3]
    else:
        top_indices = sorted_indices[:1]

    top_scores = combined_scores[top_indices]

    st.subheader("Matching Items")

    show_multiple(top_indices,top_scores,query)