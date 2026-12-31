# MOH Health RAG

Ask health awareness questions in Arabic or English and get answers with sources from public Saudi Ministry of Health documents.

> Student project, not affiliated with the Ministry of Health. For awareness only, not medical advice. Emergencies: 997. MOH advice line: 937.

## How it works

1. **Ingest:** downloads the official PDFs and pages listed in `sources.json`, extracts the text and splits it into overlapping chunks.
2. **Retrieve:** combines multilingual embeddings with BM25 keyword search, using reciprocal rank fusion and Arabic text normalization.
3. **Refuse:** if nothing is similar enough, it says so and does not call the language model.
4. **Answer:** a local model in LM Studio answers only from the retrieved passages. An answer without valid citations is replaced by the passages themselves.

## Run it

1. In [LM Studio](https://lmstudio.ai), download and load a chat model that handles Arabic, such as Qwen2.5 7B Instruct. Then start the local server from the Developer tab.
2. Run:

```bash
pip install -r requirements.txt
python -m rag.ingest
streamlit run app.py
```

The app uses the first chat model that LM Studio lists. To choose another one, set `LMSTUDIO_MODEL` to its identifier.

Without LM Studio, the app still works and shows the closest passages.

## Tests

```bash
python -m pytest
```

The tests use short sample texts and a stand-in embedder, so they check the pipeline logic, not answer quality on the real documents.

## Limitations

- Some Arabic PDFs extract with broken letters or spaces, which lowers search quality for those files.
- The similarity threshold (`MIN_SIMILARITY`) is a starting value and has not been tuned on a labelled question set.
- A citation shows which passage was used. It does not prove that the sentence is correct.

The Ministry's documents are not included in this repository. They are downloaded from moh.gov.sa.
