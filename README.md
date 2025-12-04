# DA-RAG-Rank — Retrieval-Augmented Text Classification
Author: Anirudh Gupta | Project: MegaMind IT Services — Developer Assignment | Date: Dec 2025

This project implements a Retrieval-Augmented system for document understanding and classification. It includes text chunking (200-word chunks), embedding generation using all-MiniLM-L6-v2, FAISS IndexFlatIP for similarity search, and cross-encoder reranking using ms-marco-MiniLM-L-6-v2. A baseline TF-IDF + Logistic Regression classifier is also provided for comparison. The repository contains complete code, dataset preparation steps, retrieval outputs, classifier performance reports, and the final project PDF.

To run the project, first create and activate a virtual environment, then install dependencies using:  
python -m venv venv  
source venv/bin/activate  
pip install -r code/requirements.txt  

Next, download the dataset using:  
python code/download_dataset.py  

Generate text chunks by running:  
python code/chunker.py  

Build the FAISS index for retrieval (MiniLM is used for fast CPU-friendly embeddings):  
export OMP_NUM_THREADS=1  
export MKL_NUM_THREADS=1  
export TOKENIZERS_PARALLELISM=false  
python code/build_index_batch.py  

To test the retrieval pipeline, run:  
python code/retrieve.py > results/retrieve_output.txt  

To evaluate the baseline classifier, run:  
python code/classifier.py | tee results/classifier_output.txt  

The submission includes the final PDF report (docs/Anirudh_RAG_Submission_Final.pdf), the complete codebase (download_dataset.py, chunker.py, build_index_batch.py, retrieve.py, classifier.py), FAISS index files and metadata (chunks.csv, faiss.index, chunk_texts.pkl), and all evaluation outputs inside the results directory. This README summarises the system and provides all commands required to reproduce the pipeline.

For any queries, contact:  
Anirudh Gupta  
Email: mranirudh05@gmail.com  
Phone: +91 8373930890
