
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


# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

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
