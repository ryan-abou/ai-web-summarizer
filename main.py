import os
import sys

os.environ.setdefault("USER_AGENT", "ai-web-summarizer/0.1")

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

# Initialize model and chain
model = ChatOllama(model="llama3.2:3b", temperature=0, num_ctx=8192)
prompt = ChatPromptTemplate.from_template(
    "Summarize the webpage:\n"
    "1) 4–6 sentence summary\n"
    "2) 5 bullet points\n"
    "3) One takeaway.\n\n"
    "Content:\n{content}"
)
parser = StrOutputParser()
chain = prompt | model | parser

notes_prompt = ChatPromptTemplate.from_template(
    "List the key points of this part of a webpage in under 80 words.\n\n{content}"
)
notes_chain = notes_prompt | model | parser

# Largest amount of text sent to the model in one request
MAX_CHARS = 12000

def summarize_url(url: str):
    try:
        docs = WebBaseLoader(url).load()
        if not docs:
            return "No content found."
    except Exception as e:
        return f"Failed to load URL: {e}"

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    if not chunks:
        return "No content found."

    # A short page fits in one request. A long one is summarized chunk by
    # chunk first, so the model never silently drops the end of it.
    parts = [chunk.page_content for chunk in chunks]
    while sum(len(p) for p in parts) > MAX_CHARS:
        notes = [notes_chain.invoke({"content": p}) for p in parts]
        parts = ["\n".join(notes[i:i + 4]) for i in range(0, len(notes), 4)]

    # Run the chain
    return chain.invoke({"content": "\n".join(parts)})

# Call the function: python main.py <url>
DEFAULT_URL = "https://ryan-abou.github.io/racism-in-other-wes-moore/"
url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
print(summarize_url(url))

# AI Wrote a decent amount of this code (debug statistics, model, prompt, parser), but I had to make some fixes to get it working. I fully understand my code.
# Claude Code later added the URL argument and the handling of long pages.
