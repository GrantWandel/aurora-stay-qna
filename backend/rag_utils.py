
from langchain_openai import ChatOpenAI
import os

# Rules for the generator. This is the same text that was evaluated in the notebook.
RULES = """
1. Use only information that is explicitly stated in the retrieved policy information. Do not use outside knowledge, general hotel practice, or assumptions.
2. Combine information from every relevant chunk, even when the chunks come from different documents (for example a rate plan rule, a property fee and a refund rule).
3. Quote exact amounts, times, deadlines and limits. Name the property code (for example ASH-MIA Brickell) and the rate plan they apply to, and never apply one property's or rate plan's values to another.
4. Include the conditions, exceptions, approvals and follow-up steps that affect the answer, such as subject to availability, manager approval, required documentation, or confirming the live property profile.
5. Do not promise a refund, fee waiver, date change or exception. Where the policy says an exception needs approval or escalation, say who must approve it or where to escalate.
6. Answer the question that was asked in the first sentence, then add only the supporting details that are needed. Keep the answer concise and leave out unrelated policy content.
7. If the question names a property, room feature or service that the retrieved information does not cover, say that the provided policies do not include it, do not guess, and advise checking the live property profile or contacting the property team.
8. If the retrieved information answers only part of the question, answer that part and state clearly what is missing.
9. If the retrieved information is contradictory, point out the conflict.
10. If nothing in the retrieved information is relevant, say exactly: "The available policy documents do not contain enough information to answer this question."
"""


# Hybrid retrieval (keyword BM25 + embedding search, merged with Reciprocal Rank Fusion).
# This is the same code that was evaluated in the notebook.
import math
import re

# Words that carry no meaning for keyword matching
STOPWORDS = set("a an the i is are of to in at for on and or what can my how me do does be it if with that this when who will".split())


def keyword_tokens(text: str) -> list[str]:
    """Lower-case words; hyphenated codes such as ASH-SEA are split so 'SEA' alone still matches."""
    return [w for w in re.findall(r"[a-z0-9$]+", text.lower()) if w not in STOPWORDS]


class BM25:
    """Small BM25 keyword ranker (no extra dependency)."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [{} for _ in texts]
        for counts, text in zip(self.tf, texts):
            for token in keyword_tokens(text):
                counts[token] = counts.get(token, 0) + 1
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        doc_freq = {}
        for counts in self.tf:
            for token in counts:
                doc_freq[token] = doc_freq.get(token, 0) + 1
        n = len(texts)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def scores(self, query: str) -> list[float]:
        query_tokens = keyword_tokens(query)
        out = []
        for counts, length in zip(self.tf, self.lengths):
            score = 0.0
            for token in query_tokens:
                if token in counts:
                    f = counts[token]
                    score += self.idf[token] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(score)
        return out


_keyword_index_cache = {}


def _keyword_index(vectorstore):
    """Build the BM25 index once per vector store, from the chunks already stored in it."""
    key = id(vectorstore)
    if key not in _keyword_index_cache:
        ids = [vectorstore.index_to_docstore_id[i] for i in range(vectorstore.index.ntotal)]
        docs = [vectorstore.docstore.search(doc_id) for doc_id in ids]
        _keyword_index_cache[key] = (docs, BM25([d.page_content for d in docs]))
    return _keyword_index_cache[key]


def retrieve(query: str, k: int = 2, vectorstore=None, candidates: int = 20, rrf_k: int = 60) -> list[str]:
    """Hybrid retrieval: the embedding search and the keyword search each rank the chunks, and
    Reciprocal Rank Fusion merges the two rankings. The embedding model understands meaning but
    cannot tell ASH-SEA from ASH-MIA; keyword search matches property names and rate plans exactly."""
    docs, bm25 = _keyword_index(vectorstore)
    position = {d.page_content: i for i, d in enumerate(docs)}

    fused = {}
    for rank, d in enumerate(vectorstore.similarity_search(query, k=candidates)):
        i = position[d.page_content]
        fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)

    scores = bm25.scores(query)
    for rank, i in enumerate(sorted(range(len(docs)), key=lambda j: -scores[j])[:candidates]):
        if scores[i] > 0:
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)

    best = sorted(fused, key=lambda i: -fused[i])[:k]

    # Return each chunk with its content and metadata
    return [f"Content:\n{docs[i].page_content}\n\nMetadata:\n{docs[i].metadata}" for i in best]


# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    rules = RULES

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
