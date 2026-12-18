# GharAdhikar

**Model Tenancy Act, 2021 — Housing & Rental Rights Advisor**

GharAdhikar is a Streamlit application that helps tenants, landlords and students explore the Model Tenancy Act, 2021. It retrieves passages from the project’s Act PDF and uses Google Gemini to explain them in plain language with section references when supported.

The Model Tenancy Act is a model framework. Applicable state or union territory laws may differ. This project provides general information and is not a substitute for legal advice.

## Features

- Chat with the advisor and browse selected sections.
- Search with dense embeddings and BM25, then rerank and select diverse passages.
- Inspect retrieved passages and source information.
- Adjust retrieval settings in the sidebar.
- Request a refusal when the supplied passages do not answer a question.

## Architecture

### Knowledge preparation

```text
Model Tenancy Act PDF
  → Docling extraction
  → Overlapping text chunks and source labels
  → Dense embeddings + sparse BM25 vectors
  → Local Qdrant collection
```

### Question answering

```text
Streamlit question
  → Gemini query rewriting (optional)
  → Hybrid retrieval with Qdrant
  → Cross-Encoder reranking
  → MMR passage selection
  → Gemini answer from selected passages
  → Answer and source viewer
```

The default settings retrieve up to 20 candidates, retain 10 after reranking and select 5 for the answer. Retrieval can miss relevant passages, and citations should be checked against the source.

## Technology

Python, Streamlit, LangChain, Docling, Hugging Face Sentence Transformers, Qdrant, BM25, Cross-Encoder, MMR and Google Gemini.

The application uses `BAAI/bge-small-en-v1.5` for dense embeddings, `Qdrant/bm25` for sparse search and `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking.

## Project files

```text
Tenancy_RAG_Project/
├── app.py
├── requirements.txt
├── requirements_tenancy.txt
├── tenancy_qdrant.db/          # Extracted local database directory
├── .streamlit/
│   └── secrets.toml            # Local only; never commit
├── Data/raw/Tenancy.pdf        # Source document, if included
└── notebooks/tenancy_rag_project.ipynb
```

The app also checks `Data/tenancy_qdrant.db/`. The database must contain the `tenancy_act_final_v2` collection. If you have only `tenancy_qdrant.db.zip`, extract it in the project root so the database directory is beside `app.py`.

## Run locally

1. Create and activate a Python virtual environment.

   Windows PowerShell

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the pinned dependencies. If your checkout uses `requirements_tenancy.txt`, install that file instead. Ensure Streamlit is included in the requirements used for deployment.

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Create `.streamlit/secrets.toml` in the project root and add your own Gemini API key.

   ```toml
   GOOGLE_API_KEY = "your-gemini-api-key"
   ```

4. Start the app.

   ```powershell
   python -m streamlit run app.py
   ```

   Open the local URL shown in the terminal. The first run may download the embedding and reranking models.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt` and the extracted database directory to your GitHub repository. Ensure the repository contains the actual database files, including the final collection. Do not commit the virtual environment or secrets.
2. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
3. In the app’s secrets settings, add `GOOGLE_API_KEY = "your-gemini-api-key"` using your own key.
4. Deploy and check the logs if model loading or database access fails. Local Qdrant uses a directory lock. Stop other clients using the same directory before opening it. For concurrent production use, consider a Qdrant server.

If the database is too large for GitHub or the hosting environment, use a suitable private storage or Qdrant server setup and update the app configuration before deploying.

## Secrets and Git

Add these entries to `.gitignore` before committing:

```gitignore
.streamlit/secrets.toml
.env/
.venv/
__pycache__/
```

Never publish an API key. If a key has been exposed, revoke it and create a new one.

## Example questions

- For a shop, can the landlord ask for an eight-month security deposit?
- After signing a tenancy agreement, how long do the landlord and tenant have to inform the Rent Authority?
- Who is responsible for changing plumbing pipes and tap washers?
- What is the fine for driving without a helmet? The advisor should decline because the supplied Act does not cover it.

## Evaluation and limitations

Review the project’s 20-question test log for actual outcomes, including out-of-scope questions. PDF table extraction, chunk boundaries and retrieval can affect answer quality. Verify important passages against the original Act, especially the Second Schedule.

## Source

[Model Tenancy Act, 2021 — Ministry of Housing and Urban Affairs](https://www.mohua.gov.in/upload/uploadfiles/files/Model-Tenancy-Act-English-02_06_2021.pdf)

## Acknowledgements

Built during the Generative AI training program by Innomatics Research Labs at Malla Reddy University, Hyderabad.

Team members include Aishwarya Kulkarni, Shravya Reddy and Krunali Bachhav. Thanks to the mentors and faculty who supported the project.
