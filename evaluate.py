"""
evaluate.py
Evaluates the local PDF RAG pipeline using RAGAS (Retrieval-Augmented
Generation Assessment) metrics:

  - Faithfulness:     Does the answer only contain claims actually
                       supported by the retrieved PDF chunks? (catches
                       hallucination)
  - Answer Relevancy:  Does the answer actually address the question asked?

Both metrics are computed using your local `mistral` model as the judge
(via Ollama) - no external API calls, no cost.

These two metrics were chosen because they do NOT require a prepared
"ground truth" reference answer - only the question, the retrieved
context, and the generated answer (all of which the app already produces).

HOW TO USE
----------
1. Make sure you've already run the app at least once (app.py or ingest.py)
   so that chroma_db/ exists and contains your embedded PDFs.
2. Edit the TEST_QUESTIONS list below to add/remove questions you want to
   evaluate against your own PDFs.
3. Run:
       python3 evaluate.py
4. Read the printed per-question scores and the summary table at the end.

NOTE ON DEPENDENCIES
---------------------
RAGAS's dependency pinning can conflict with a newer LangChain/Ollama stack
already installed for app.py. If `pip install ragas` fails or import errors
occur, install these specific compatible versions in your virtual
environment:

    pip install "ragas==0.3.9" "langchain==0.3.30" "langchain-community==0.3.27" \\
                "langchain-core==0.3.86" "langchain-ollama==0.3.10" \\
                "langchain-openai==0.3.35" "langchain-text-splitters==0.3.11"

This pins ragas to a version that still works with LangChain's pre-1.0 API,
which is what its internal imports currently expect.
"""

import os
import sys

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma

from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import Faithfulness, AnswerRelevancy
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
# Simplest possible setup: no ground-truth answers required for the
# Faithfulness / Answer Relevancy metrics used here.
TEST_QUESTIONS = [
    "What is this document about?",
    "What is the diffusion equation given in the document?",
    "What assumptions are made in the model described in the document?",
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
    print(f"Running {len(TEST_QUESTIONS)} test question(s) through the RAG pipeline...\n")

    for i, question in enumerate(TEST_QUESTIONS, start=1):
        print(f"[{i}/{len(TEST_QUESTIONS)}] {question}")
        answer, contexts = answer_question(retriever, llm, question)
        print(f"    -> answer generated ({len(answer)} chars, {len(contexts)} context chunk(s))")

        samples.append(
            SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            )
        )

    return EvaluationDataset(samples=samples)


def main():
    print("Loading retriever and local models...")
    retriever = load_retriever()
    answer_llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    dataset = build_eval_dataset(retriever, answer_llm)

    print("\nScoring with RAGAS (judge model: "
          f"{JUDGE_MODEL}, via Ollama)... this can take a while on CPU.\n")

    judge_llm = LangchainLLMWrapper(ChatOllama(model=JUDGE_MODEL, temperature=0.0))
    judge_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=EMBED_MODEL))

    metrics = [Faithfulness(), AnswerRelevancy()]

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
    for i, row in df.iterrows():
        print(f"\nQ{i + 1}: {row['user_input']}")
        print(f"  Faithfulness:     {row.get('faithfulness', 'n/a')}")
        print(f"  Answer Relevancy: {row.get('answer_relevancy', 'n/a')}")

    print("\n" + "-" * 60)
    print("AVERAGE SCORES")
    print("-" * 60)
    print(f"Faithfulness:     {df['faithfulness'].mean():.3f}")
    print(f"Answer Relevancy: {df['answer_relevancy'].mean():.3f}")
    print("\n(Scores range 0-1. Higher is better. Faithfulness measures whether")
    print("answers stick to your PDFs; Answer Relevancy measures whether answers")
    print("actually address the question asked.)")

    # Also save full results to CSV for later inspection
    out_path = "ragas_results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nFull results saved to ./{out_path}")


if __name__ == "__main__":
    main()
