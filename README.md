# Lost & Found Reunion AI

## Project Overview

Lost & Found Reunion AI is an intelligent system designed to help reconnect people with their lost belongings. The application allows users to search for lost items by either uploading an image or describing the item using text. The system uses artificial intelligence techniques to compare the input with stored items and return the most relevant matches.

The goal of this project is to demonstrate how AI techniques like text embeddings, image embeddings, and vector databases can be used to build an intelligent search system.

---

## Problem Statement

In environments such as colleges, offices, airports, and public transport systems, people frequently lose personal belongings like bags, headphones, bottles, or chargers. Traditional lost-and-found systems rely on manual searching, which can be inefficient and time-consuming.

This project aims to simplify the process by using AI to automatically match lost items with similar items stored in the system based on descriptions or images.

---

## Features

* Search lost items using **text descriptions**
* Upload an **image of a lost item**
* AI-based **semantic similarity matching**
* Fast search using **vector database**
* Interactive **Streamlit web interface**

---

## Technologies Used

* Python
* Streamlit (User Interface)
* Sentence Transformers (Text Embeddings)
* CLIP Model (Image Embeddings)
* ChromaDB (Vector Database)
* BeautifulSoup (Web Scraping)
* Pandas & NumPy (Data Processing)

---

## Project Workflow

1. Product data is collected through web scraping or datasets.
2. The dataset stores item names, descriptions, and images.
3. Text descriptions are converted into vector embeddings using a language model.
4. Images are converted into visual embeddings using a vision model.
5. All embeddings are stored in a vector database.
6. When a user searches using text or image, the system compares embeddings and returns the most similar items.

---

## How to Run the Project

Clone the repository

git clone https://github.com/yourusername/lost-found-reunion-ai.git

Navigate to the project folder

cd lost-found-reunion-ai

Install dependencies

pip install -r requirements.txt

Run the Streamlit application

streamlit run app.py

---

## Future Improvements

### 1. Real-Time Lost & Found Reporting System

The system currently works with a predefined dataset. In the future, users could directly report lost or found items through the platform by uploading images and descriptions. The system would automatically compare new reports with existing entries and notify users if a potential match is found.

### 2. Mobile Application with Camera-Based Search

A mobile application could allow users to capture a photo of a lost item using their phone camera. The application would instantly search the database for visually similar items, making the system faster and easier to use in real-world situations.

---

## Conclusion

The Lost & Found Reunion AI system demonstrates how artificial intelligence can improve traditional lost-and-found systems. By combining text and image similarity search, the system provides a smarter and more efficient way to match lost items with potential owners.
