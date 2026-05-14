from langchain_core.prompts import PromptTemplate
from src.model import get_llm_service

# Explicit prompt that instructs grounded answering
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful assistant. Answer the question using ONLY the 
information provided in the context below.

If the answer is not present in the context, respond with:
"I don't have enough information in the provided documents to answer this."

Do NOT make up information. Do NOT use prior knowledge outside the context.
Always mention which source/page your answer comes from.

Context:
{context}

Question: {question}

Answer:"""
)

def format_context(results: list) -> str:
    """
    Format retrieved chunks into a single context string for the prompt.
    Includes source metadata so the LLM can cite sources.
    """
    context_parts = []

    for i, (doc, score) in enumerate(results):
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", "?")
        context_parts.append(
            f"[Source {i+1}: {source}, Page {page}]\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(context_parts)


def generate_answer(results: list, question: str) -> str:
    """
    Format context from retrieved chunks, build prompt,
    and generate an answer using local Llama via Ollama.
    """
    
    # temperature=0 → deterministic, factual answers
    # increase for more creative/varied responses

    context = format_context(results)
    prompt  = RAG_PROMPT.format(context=context, question=question)

    llm = get_llm_service().llm
    print("\nGenerating answer...")
    answer = llm.invoke(prompt)

    return answer