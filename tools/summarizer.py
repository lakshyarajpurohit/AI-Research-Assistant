"""
tools/summarizer.py — FIXED
Switched from Gemini to Groq GPT-OSS 120B — no Google API calls.
"""
from langchain_core.messages import HumanMessage, SystemMessage
from core.model_factory import get_llm

SUMMARIZER_MODEL = "GPT-OSS 120B (Groq)"


def summarize_document(text: str, doc_name: str = "Document") -> str:
    llm = get_llm(SUMMARIZER_MODEL, temperature=0.1)
    word_count = len(text.split())

    if word_count < 150:
        system = """You are a concise research summarizer.
The input text is short. Summarize it strictly in 3-4 crisp bullet points (under 80 words total).
- Do NOT invent Methodology, Statistics, or Research Relevance sections if they are not in the text.
- Keep the summary noticeably shorter than the original text."""
    else:
        system = """You are an expert research summarizer.
Create a concise structured summary (strictly shorter than the source text) using ONLY the sections supported by the text:
1. **Overview** (1-2 sentences)
2. **Key Findings / Arguments** (3-5 concise bullets)
3. **Methodology & Data** (only if explicitly mentioned in the text; otherwise omit)
4. **Conclusions** (1-2 sentences)
Do not pad or extrapolate beyond what is written."""

    prompt = f"Summarize this document titled '{doc_name}':\n\n{text[:12000]}"
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
    return response.content


def generate_cross_document_synthesis(summaries: list) -> str:
    llm = get_llm(SUMMARIZER_MODEL, temperature=0.2)
    combined = "\n\n---\n\n".join(
        [f"## {s['name']}\n{s['summary']}" for s in summaries]
    )
    prompt = f"""Given these {len(summaries)} research document summaries, identify:
1. **Common Themes** across documents
2. **Contradictions or Disagreements** between sources
3. **Research Gaps** not addressed by any document
4. **Overall Synthesis**

DOCUMENTS:
{combined[:10000]}"""
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content