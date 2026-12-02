# LLM for Predictive Maintenance

A hybrid system that predicts how long a turbofan engine has left before it fails, then uses a local open-source LLM, grounded in maintenance documents, to explain the prediction and suggest what to do.

This is my BSc (Hons) Computer Science final-year project at the University of West London (submission January 2027).

## What it does

1. **Predicts Remaining Useful Life (RUL).** An LSTM trained in PyTorch reads an engine's recent sensor history from NASA's C-MAPSS FD001 dataset and estimates how many flight cycles remain.
2. **Retrieves relevant guidance.** A retrieval pipeline (FAISS and sentence-transformers) searches maintenance documents for passages about the sensors that are changing.
3. **Explains and recommends.** A local LLM (Llama 3.1 8B via Ollama) writes a plain-language explanation and suggested maintenance actions, with a guardrail that checks the answer before it is shown.
4. **Shows it in an interface.** A Streamlit app lets you pick an engine and see the prediction and explanation.

## Results

**RUL prediction (Phase 1).** On the FD001 test set the LSTM reaches **RMSE 13.26** and a **PHM08 score of 308**. My first model collapsed to predicting the mean because the target was not scaled; scaling it fixed this.

**LLM evaluation (Phase 2).** I compared Llama 3.1 8B and Mistral 7B on 10 engines, each with and without retrieval (40 runs in total, see `results/eval_results_v3.csv`).

- In the first evaluation run (`results/eval_results.csv`), retrieval on its own introduced unwanted instrument-check advice in 10 of 20 runs (0 of 20 without retrieval). The cause was a troubleshooting table in the handbook that dominated the search results.
- A keyword guardrail removed most of this: in the final run, 8 retrieval answers contained it before the guardrail and 1 after. Health bands stopped the model from over-alarming on healthy engines.
- Best setup (**Llama 3.1 + retrieval + guardrail**): the correct direction in 30 of 30 checks, no instrument actions left, all 5 healthy engines handled correctly and no contradictory answers.
- Mistral 7B produced contradictory or leaked-format answers in 13 of 20 runs; Llama produced none.

Manual scoring of the v3 answers is still to be done, so these figures come from automated checks.

![LSTM results](figures/lstm_fd001_results.png)

## Tech stack

- Python 3.11, PyTorch (LSTM, Apple Silicon `mps` where available)
- FAISS and sentence-transformers (`all-MiniLM-L6-v2`) for retrieval, written in plain Python (I dropped LangChain for transparency and stability)
- Ollama with Llama 3.1 8B (best results) and Mistral 7B (comparison)
- Streamlit for the interface

## Project structure

```
src/
  explore_fd001.py, preprocess_fd001.py, train_lstm.py   Phase 1: data and LSTM
  explain_basic.py                                       LLM-only baseline
  build_index.py                                         PDFs -> chunks -> embeddings -> FAISS
  explain_rag.py                                         retrieval, prompt, guardrail, direction check
  evaluate.py                                            10 engines x 2 models x 2 conditions
  app.py                                                 Streamlit interface
results/                                                 evaluation CSV and JSON files
figures/                                                 plots
```

## Running it

The dataset, knowledge documents, model weights and FAISS index are not in this repository (they are large). To reproduce:

1. Create a virtual environment and install PyTorch, FAISS, sentence-transformers, pandas, numpy and Streamlit.
2. Download C-MAPSS FD001 from NASA and place `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/raw/`.
3. Put the knowledge documents in `data/knowledge/`: the FAA AMT Handbook (Powerplant), FAA AC 33.90-1A and Saxena et al. (2008).
4. From the project root, run `python src/preprocess_fd001.py`, `python src/train_lstm.py` and `python src/build_index.py`.
5. Install [Ollama](https://ollama.com) and pull the models: `ollama pull llama3.1` and `ollama pull mistral`.
6. Start the app with `streamlit run src/app.py`.

## Status

Phases 1 and 2 are done and the Streamlit interface is built. Still to do: manual scoring of the evaluation answers and the dissertation write-up.

## Reference

Saxena, A., Goebel, K., Simon, D. and Eklund, N. (2008) 'Damage propagation modeling for aircraft engine run-to-failure simulation', *2008 International Conference on Prognostics and Health Management*, IEEE.

## Licence

MIT
