"""
evaluate.py
Evaluates the local PDF RAG pipeline using RAGAS (Retrieval-Augmented
Generation Assessment) metrics.

Metrics included
-----------------
  - Faithfulness        Does the answer only contain claims actually
                         supported by the retrieved PDF chunks? (catches
                         hallucination). This IS RAGAS's "groundedness"
                         metric - same concept, that's just its name here.
  - Answer Relevancy     Does the answer actually address the question
                         asked?
  - Context Precision    Of the chunks retrieved, how many were actually
                         relevant/useful for answering? (no ground-truth
                         answer required - uses the generated answer itself
                         as the relevance signal)
  - Context Recall       Did retrieval pull in everything needed to fully
                         answer? REQUIRES a ground-truth reference answer
                         you provide - only runs for questions where you've
                         filled in "reference" below.

All metrics are scored using your local `mistral` model as the judge (via
Ollama) - no external API calls, no cost.

HOW TO USE
----------
1. Make sure you've already run the app at least once (app.py or ingest.py)
   so that chroma_db/ exists and contains your embedded PDFs.
2. Edit TEST_QUESTIONS below. Each entry is a dict with:
     "question":  the question to ask (required)
     "reference": a ground-truth correct answer, in your own words
                  (optional - leave as None to skip reference-based metrics
                  for that question)
   Context Recall only runs for questions where you've supplied a
   "reference". Without any references, you'll get Faithfulness,
   Answer Relevancy, and Context Precision (no-reference variant) for
   every question.
3. Run:
       python3 evaluate.py
4. Read the printed per-question scores and the summary table at the end.

DEPENDENCIES
------------
RAGAS's dependency pinning can conflict with a newer LangChain/Ollama stack
already installed for app.py. Use a SEPARATE virtual environment with these
specific compatible versions:

    pip install "ragas==0.3.9" "langchain==0.3.30" "langchain-community==0.3.27" \\
                "langchain-core==0.3.86" "langchain-ollama==0.3.10" \\
                "langchain-openai==0.3.35" "langchain-text-splitters==0.3.11" \\
                chromadb pypdf

See README.md for full setup instructions.
"""

import os
import sys

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma

from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    LLMContextPrecisionWithoutReference,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# ---------------------------------------------------------------------------
# Config - keep in sync with app.py / ingest.py
# ---------------------------------------------------------------------------
DB_DIR = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "mistral"          # answers the questions (same as your app)
JUDGE_MODEL = "mistral"        # scores the answers (RAGAS judge)
TOP_K = 4

# Edit these to test questions relevant to your own PDFs.
# "reference" is OPTIONAL - a ground-truth correct answer in your own words.
# Leave it as None to skip reference-based metrics (Context Recall, and the
# reference variant of Context Precision) for that question.
TEST_QUESTIONS = [
    {
        "question": "What is this document about?",
        "reference": None,
    },
    {
        "question": "What is the diffusion equation given in the document?",
        "reference": None,
        # Example of how to add a reference if you want Context Recall too:
        # "reference": "The document gives the spherically symmetric "
        #              "diffusion equation: dc/dt = D * (1/r^2) * d/dr(r^2 dc/dr).",
    },
    {
        "question": "What assumptions are made in the model described in the document?",
        "reference": None,
    },
]

SYSTEM_INSTRUCTIONS = """You are a helpful assistant answering questions using ONLY the
context provided below, which comes from the user's own PDF documents.

If the answer is not contained in the context, say you don't know based on
the provided documents - do not make things up.

Context:
{context}

Question: {question}

Answer:"""


def load_retriever():
    if not os.path.isdir(DB_DIR) or not os.listdir(DB_DIR):
        print(f"No vector store found at '{DB_DIR}/'. Run app.py or ingest.py first.")
        sys.exit(1)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectordb.as_retriever(search_kwargs={"k": TOP_K})


def answer_question(retriever, llm, question: str):
    """Run the same retrieve -> generate flow as the main app."""
    docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in docs]
    context_text = "\n\n".join(contexts)
    prompt = SYSTEM_INSTRUCTIONS.format(context=context_text, question=question)
    response = llm.invoke(prompt)
    return response.content, contexts


def build_eval_dataset(retriever, llm):
    """Run each test question through the pipeline and collect RAGAS samples."""
    samples = []
    any_reference = False
    print(f"Running {len(TEST_QUESTIONS)} test question(s) through the RAG pipeline...\n")

    for i, item in enumerate(TEST_QUESTIONS, start=1):
        question = item["question"]
        reference = item.get("reference")
        if reference:
            any_reference = True

        print(f"[{i}/{len(TEST_QUESTIONS)}] {question}")
        answer, contexts = answer_question(retriever, llm, question)
        print(f"    -> answer generated ({len(answer)} chars, {len(contexts)} context chunk(s))")

        samples.append(
            SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
                reference=reference,  # None is fine; reference-based metrics skip these rows
            )
        )

    return EvaluationDataset(samples=samples), any_reference


def main():
    print("Loading retriever and local models...")
    retriever = load_retriever()
    answer_llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    dataset, any_reference = build_eval_dataset(retriever, answer_llm)

    print("\nScoring with RAGAS (judge model: "
          f"{JUDGE_MODEL}, via Ollama)... this can take a while on CPU.\n")

    judge_llm = LangchainLLMWrapper(ChatOllama(model=JUDGE_MODEL, temperature=0.0))
    judge_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=EMBED_MODEL))

    # Metrics that work without any ground-truth reference answer
    metrics = [
        Faithfulness(),                          # = "groundedness"
        AnswerRelevancy(),
        LLMContextPrecisionWithoutReference(),
    ]

    if any_reference:
        # Only meaningful for questions where a "reference" was supplied;
        # RAGAS will produce NaN for rows missing a reference.
        metrics.append(LLMContextPrecisionWithReference())
        metrics.append(LLMContextRecall())
        print("Reference answer(s) detected -> also computing Context Recall "
              "and reference-based Context Precision.\n")
    else:
        print("No reference answers supplied -> skipping Context Recall "
              "(it requires a ground-truth answer per question; see the "
              "'reference' field in TEST_QUESTIONS).\n")

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)

    df = result.to_pandas()

    metric_cols = [c for c in [
        "faithfulness",
        "answer_relevancy",
        "llm_context_precision_without_reference",
        "llm_context_precision_with_reference",
        "context_recall",
    ] if c in df.columns]

    for i, row in df.iterrows():
        print(f"\nQ{i + 1}: {row['user_input']}")
        for col in metric_cols:
            label = col.replace("_", " ").title()
            print(f"  {label}: {row.get(col, 'n/a')}")

    print("\n" + "-" * 60)
    print("AVERAGE SCORES")
    print("-" * 60)
    for col in metric_cols:
        label = col.replace("_", " ").title()
        mean_val = df[col].mean()
        print(f"{label}: {mean_val:.3f}" if mean_val == mean_val else f"{label}: n/a (no reference answers provided)")

    print("\n(Scores range 0-1, higher is better.)")
    print("  Faithfulness            = groundedness: does the answer stick to the PDFs?")
    print("  Answer Relevancy        = does the answer address the question asked?")
    print("  Context Precision       = were the retrieved chunks actually relevant?")
    print("  Context Recall          = did retrieval find everything needed?")
    print("                            (only computed for questions with a 'reference' set)")

    # Also save full results to CSV for later inspection
    out_path = "ragas_results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nFull results saved to ./{out_path}")


if __name__ == "__main__":
    main()
