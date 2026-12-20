# AI Model Evaluation

A collection of notebooks and examples for exploring machine learning and AI
workflows. The projects cover predictive modeling, embeddings, language-model
agents, retrieval-augmented generation (RAG), tracing, and evaluation.

## Repository contents

| Notebook or file | Description |
| --- | --- |
| [`Agent/text_to_sql_agent_evaluation.ipynb`](Agent/text_to_sql_agent_evaluation.ipynb) | Evaluate a text-to-SQL agent with LangSmith tracing and experiment metrics. |
| [`Agent/agent.py`](Agent/agent.py) and [`Agent/text_to_sql_eval_cases.json`](Agent/text_to_sql_eval_cases.json) | Agent implementation and examples used by the text-to-SQL workflow. |
| [`Fewshots/few_shot_ticket_classification.ipynb`](Fewshots/few_shot_ticket_classification.ipynb) | Classify support tickets and compare direct prompting with retrieval-assisted examples. |
| [`ML/employee_attrition_classification.ipynb`](ML/employee_attrition_classification.ipynb) | Prepare employee data, train classification models, and review their performance. |
| [`ML/used_car_price_regression.ipynb`](ML/used_car_price_regression.ipynb) | Build and assess regression models for used-car prices. |
| [`RAG/rag_response_evaluation.ipynb`](RAG/rag_response_evaluation.ipynb) | Compare generated responses with reference responses using evaluation metrics. |
| [`RAG/rag_chain_evaluation.ipynb`](RAG/rag_chain_evaluation.ipynb) | Build a RAG workflow and evaluate answer quality and retrieved context. |
| [`Similarity/book_recommendations_with_embeddings.ipynb`](Similarity/book_recommendations_with_embeddings.ipynb) | Use text embeddings to find similar books and measure recommendation recall. |
| [`Tracing/agent_tracing_with_langsmith.ipynb`](Tracing/agent_tracing_with_langsmith.ipynb) | Trace an agent's model and tool calls with LangSmith. |

## Evaluation metrics and techniques

The notebooks use metrics suited to each task:

- **Classification:** Confusion matrices and per-class precision, recall, and
  F1 scores are used to inspect ticket and attrition predictions. The attrition
  workflow also compares accuracy and emphasizes recall when evaluating models,
  since missed potential departures can be costly.
- **Regression:** Used-car price predictions are assessed with mean squared
  error (MSE), root mean squared error (RMSE), and R-squared (R²).
- **Embedding recommendations:** Cosine similarity ranks candidate books;
  Recall@5 measures how many relevant recommendations appear in the top five.
- **Text-to-SQL agents:** The evaluation checks whether SQL executes, whether
  its result set matches the expected result, task completion with an LLM
  evaluator, and tool-call counts. A composite pipeline success rate combines
  the end-to-end checks.
- **RAG response evaluation:** BERTScore compares generated and reference
  responses. RAGAS adds faithfulness, answer relevancy, context precision,
  context recall, and answer correctness.
- **RAG chain evaluation:** LLM-as-judge evaluators assess answer correctness,
  response relevance, groundedness in retrieved content, and retrieval
  relevance to the question.
- **Agent tracing:** The tracing example focuses on observability rather than
  a single score, exposing model and tool inputs/outputs, call sequences,
  latency, and token usage.

Metrics are specific to their datasets and evaluation setups; use them to
compare approaches within a notebook rather than as directly comparable scores
across different tasks.

## Getting started

1. Open a notebook in JupyterLab, VS Code, or Google Colab.
2. Select a Python kernel and follow that notebook's setup instructions from
   top to bottom.
3. Install only the packages needed by the notebook you plan to run. Setup
   commands are included in the relevant notebooks; there is no shared
   dependency file.
4. Provide any required data files and service credentials as described below
   and in the notebook.

The notebooks are independent examples, so you can start with any topic.
Several notebooks call hosted model or evaluation services; these may require
API keys, network access, and may be subject to provider rate limits or costs.
Use environment variables or secure notebook prompts for credentials rather
than saving keys in notebook cells.

## Data and credentials

Dataset files are maintained separately in a private repository and are not
stored in this public notebook repository. Access to that repository is
required for workflows that depend on local data. After obtaining access,
place the needed files at the paths expected by each notebook; paths may need
adjustment for your local setup. The private collection includes data for
ticket classification, employee attrition, used-car regression, book
recommendations, and RAG evaluation.

The text-to-SQL notebook uses `Agent/text_to_sql_eval_cases.json` and downloads its sample
database during setup. Hosted model and tracing workflows may also require
provider credentials. Follow each notebook's setup instructions and use
environment variables or secure prompts rather than saving keys in notebook
cells.
