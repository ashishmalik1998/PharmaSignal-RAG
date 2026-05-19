# Agentic RAG Architecture: A to Z Guide for Building a Productized Chatbot

A personal build manual, written from the working `PharmaSignal_RAG.ipynb` codebase. Read it top to bottom the first time. After that, treat each phase as a standalone recipe you can rebuild against any domain.

The reference system routes user queries across four RAG strategies (Naive, Intelligent, Supervisor, Multi-Agent), wraps the pipeline in input/output guardrails, and ships through a Gradio UI. The domain in the source build is pharmacovigilance (FDA FAERS adverse event data), but every piece swaps out cleanly. The swap-out notes at the end of each section tell you exactly what to change for a new dataset.

Stack: **LangChain + ChromaDB + OpenAIEmbeddings + Cohere Rerank + Gradio**, all running in **Google Colab**.

---

## Table of Contents

1. [The big picture](#1-the-big-picture)
2. [Phase 0: Environment + API keys](#2-phase-0-environment--api-keys)
3. [Install dependencies (the Gradio trap)](#3-install-dependencies-the-gradio-trap)
4. [Phase 1: Data ingestion (pandas hybrid into LangChain Documents)](#4-phase-1-data-ingestion-pandas-hybrid-into-langchain-documents)
5. [Phase 2: Parent-child chunking](#5-phase-2-parent-child-chunking)
6. [Phase 3: ChromaDB vector store](#6-phase-3-chromadb-vector-store)
7. [Phase 4: Retrieval enhancements (query expansion + Cohere rerank + parent swap)](#7-phase-4-retrieval-enhancements-query-expansion--cohere-rerank--parent-swap)
8. [Phase 5: Named LLM instances per role](#8-phase-5-named-llm-instances-per-role)
9. [Strategy 1: Naive RAG](#9-strategy-1-naive-rag)
10. [Strategy 2: Intelligent RAG (Context Management Agent)](#10-strategy-2-intelligent-rag-context-management-agent)
11. [Strategy 3: Supervisor Agent](#11-strategy-3-supervisor-agent)
12. [Strategy 4: Multi-Agent RAG](#12-strategy-4-multi-agent-rag)
13. [Phase 6: Meta-Intelligent Router](#13-phase-6-meta-intelligent-router)
14. [Phase 7: Guardrails (GuardedRAG)](#14-phase-7-guardrails-guardedrag)
15. [Phase 8: Gradio UI](#15-phase-8-gradio-ui)
16. [Rebuild checklist (use this on the next domain)](#16-rebuild-checklist-use-this-on-the-next-domain)

---

## 1. The big picture

The system is a **layered pipeline**. Each layer can be ripped out and replaced without breaking the ones above or below it.

```
[User query]
    |
    v
[GuardedRAG] -- input guardrails (block topics, injection, off-topic) ----+
    |                                                                    |
    v                                                                    | (blocked path)
[MetaIntelligentAgenticRAG]                                               |
    |                                                                    |
    +-- analyze_query (LLM router) -- classifies NAIVE / INTELLIGENT     |
    |                                  / SUPERVISOR / MULTI_AGENT         |
    |   (_fallback uses keywords if LLM call fails)                       |
    |                                                                    |
    +-- execute (dispatches one of four strategies):                      |
    |     1. Naive chain        -> single retrieval + single LLM call    |
    |     2. Intelligent agent  -> search -> extract -> generate          |
    |     3. Supervisor agent   -> answer + self-evaluate + retry         |
    |     4. Multi-agent        -> 3 specialists in parallel + synthesize |
    |                                                                    |
    +-- enhance (final LLM polish pass)                                   |
    |                                                                    |
    v                                                                    v
[GuardedRAG output check] -- sensitive-info scan
    |
    v
[Gradio UI] -- response rendered with strategy badge
```

The four strategies share **one retrieval layer** underneath. Query expansion, Cohere reranking, and parent-child chunking all live there, so every strategy gets them for free.

Key idea: route by query type, not by raw user choice. A factoid lookup does not need a multi-agent orchestration. A comparison query across domains does. The router decides.

---

## 2. Phase 0: Environment + API keys

### What it does
Loads API keys from Colab Secrets, mounts Google Drive (so the dataset is readable from a stable path), and imports the basics.

### The code pattern

```python
from google.colab import userdata
OPENAI_API_KEY = userdata.get('OPENAI_API_KEY')

from google.colab import drive
drive.mount('/content/drive')

import glob, os
import gradio as gr
from openai import OpenAI

os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY

model = "gpt-4-turbo"
client = OpenAI()
```

Cohere key is added later, right before the reranker is built:

```python
os.environ["CO_API_KEY"] = userdata.get('CO_API_KEY')
```

### Why this way
`userdata.get()` keeps secrets out of the notebook. The notebook is shareable as open source with zero risk of leaking keys. Anyone running it adds their own keys to Colab's secrets sidebar. Hardcoding keys is the single fastest way to leak credentials when notebooks get pushed to git.

Mounting Drive means your dataset path is stable across runtime restarts. Uploading to `/content/` works, but Colab wipes `/content/` when the runtime resets, so every restart costs you an upload.

### Gotchas
- Colab Secrets are per-notebook by default. The first time you run on a new notebook you have to toggle "Notebook access" on for each key, or `userdata.get()` will silently return `None`.
- If you forget to mount Drive, the FAERS load (Phase 1) throws a `FileNotFoundError` with no useful traceback hint. Always run the mount cell first.
- Do **not** put `os.environ['OPENAI_API_KEY']` and the OpenAI client construction in the same cell as the `userdata.get()` call. Splitting them across cells is the professor's pattern and it makes the order of operations explicit when debugging.

### To use this on a different domain
Nothing in this phase is domain-specific. The only thing that changes is which keys you need (e.g., drop Cohere if you skip reranking, add an Anthropic key if you swap models).

---

## 3. Install dependencies (the Gradio trap)

### What it does
Installs pinned versions of LangChain v1+, OpenAI, Cohere, Chroma, pandas, and openpyxl in one cell.

### The code pattern

```python
!pip install -q --upgrade \
    langchain langchain-openai langchain-community langchain-cohere \
    langchain-text-splitters langgraph chromadb openpyxl pandas
```

Chroma is reinstalled in its own cell later:

```python
!pip install -q chromadb
```

### Why this way
`from langchain.agents import create_agent` only exists in **LangChain v1.0+** (released late 2025). Earlier installs blow up at the Intelligent / Supervisor / Multi-Agent cells. The pinned install puts you on the right version without overspecifying.

`openpyxl` is what pandas uses to read `.xlsx`. Easy to forget. `pandas` is the ingestion engine. `langgraph` is pulled in by `create_agent` under the hood.

### The Gradio gotcha (locked, do not regress)
**Never put `gradio` in this list.** Colab pre-imports Gradio at runtime startup. Re-installing it triggers a "restart session" warning that breaks the notebook mid-run. The bundled Gradio is current enough for the `ChatInterface` we use.

This is the single most painful "wait, why is my notebook broken" moment in the build. Memorize it.

### Gotchas
- `--upgrade` matters. Skip it and you'll pin to a stale LangChain.
- `-q` keeps the cell output readable. Drop it only when debugging pip resolution.
- If `create_agent` import fails after install, restart the runtime once (not via pip, via Runtime > Restart).

### To use this on a different domain
The pins above are the safe baseline for any LangChain v1+ build. Add domain-specific libraries here (e.g., `pymupdf` for PDFs, `beautifulsoup4` for scraped HTML, `psycopg2-binary` for a database source).

---

## 4. Phase 1: Data ingestion (pandas hybrid into LangChain Documents)

This is the **most important phase to get right**. Bad documents poison everything downstream. Good documents make every retrieval method work better.

### What it does
Reads a multi-sheet Excel file with `pd.ExcelFile`, then converts every row of every sheet into a LangChain `Document`. Each `Document` has a `page_content` string built from the row and a `metadata` dict that includes `doc_type` (matching the sheet name) plus a handful of typed fields useful for filtering.

### The pattern

```python
import pandas as pd
from langchain_core.documents import Document

FAERS_PATH = "/content/drive/MyDrive/pharmasignal/FAERS_Sample_Dataset.xlsx"
xls = pd.ExcelFile(FAERS_PATH)

# STEP 1: Build a lookup table for foreign keys (concept_id -> human name)
concept_df = pd.read_excel(xls, sheet_name='Concept_IDs_From_Sample')
concept_lookup = dict(zip(concept_df['concept_id'], concept_df['concept_name']))

# STEP 2: Code -> readable label maps (domain conventions)
ROLE_CODES = {'PS': 'Primary Suspect', 'SS': 'Secondary Suspect',
              'C': 'Concomitant', 'I': 'Interacting'}
OUTCOME_CODES = {'DE': 'Death', 'LT': 'Life-threatening',
                 'HO': 'Hospitalization', ...}

# STEP 3: One block per sheet -> Documents with doc_type metadata
documents = []
df = pd.read_excel(xls, sheet_name='drug_outcome_pairs')
for _, row in df.iterrows():
    drug = concept_lookup.get(row['standard_concept_id'], "Unknown")
    outcome = concept_lookup.get(row['outcome_concept_id'], "Unknown")
    text = (f"Drug: {drug}. Adverse outcome: {outcome}. "
            f"Signal scores: PRR={row['prr']}, ROR={row['ror']}. ...")
    documents.append(Document(
        page_content=text,
        metadata={
            'doc_type': 'drug_outcome_pairs',
            'drug_id': float(row['standard_concept_id']),
            'prr': float(row['prr']),
            ...
            'source': 'FAERS drug_outcome_pairs'
        }
    ))
```

This same block is repeated per sheet, varying only the field names and the `doc_type` label. The reference build ends up with five `doc_type` values:

| doc_type | What it represents |
|---|---|
| `drug_outcome_pairs` | Signal scores per drug-outcome pair (PRR/ROR) |
| `indications` | Why each drug was prescribed |
| `outcomes` | Adverse events reported per case |
| `case_drugs` | Which drug was given in which case (with role) |
| `outcome_severity` | Severity codes mapped to readable labels |

### Why this way

**Hybrid ingestion** beats both extremes:
- A *pure structured* approach (loading the spreadsheet as a pandas dataframe and writing custom retrievers) gives you precision but no embedding-based recall.
- A *pure dump* approach (one giant text blob per sheet, or per-row CSV-style strings) loses the structured fields you need for filtering and grounded answers.

Hybrid ingestion gets both. The `page_content` string is what the embeddings index sees, written in **natural language** so the embedding model can semantically match it. The `metadata` dict is what your downstream tools and filters use.

**Foreign keys get joined at ingest, not at retrieval time.** Embedding `concept_id 19044522` is useless. Embedding `"Drug: Levetiracetam"` is useful. Do the join once, when you build the Documents, so every retrieval gets human-readable terms.

**Codes get expanded at ingest.** Same logic. `"role: PS"` is a hieroglyph. `"role: Primary Suspect"` is searchable.

**doc_type metadata is the lever** every later strategy pulls on. The Supervisor and Multi-Agent specialists filter their search results by `doc_type` so each specialist only sees the slice of the corpus it cares about. If you skip this metadata, you can still build the system, but the specialists will not be specialists.

### Gotchas
- **NaN handling.** `pd.notna(row['prr'])` before casting to float, otherwise `Chroma` will choke on `NaN` in metadata. The reference build defaults to `0.0` or `None` based on field type.
- **Casting types.** Chroma metadata only accepts `str`, `int`, `float`, `bool`, `None`. Pandas hands you `numpy.float64`, `numpy.int64`, and `Timestamp` objects. Cast every metadata value explicitly with `float()`, `int()`, `str()`. Skipping this works on small samples and explodes when you scale.
- **Concept lookup misses.** Build a fallback: `concept_lookup.get(id, f"Unknown ({id})")`. A silent `None` in `page_content` produces unembeddable docs that no one notices until retrieval starts returning garbage.
- **String length per document.** Aim for short, dense rows (under 300 chars). One sentence per fact. The chunker handles long content; you do not need it here.
- A sanity-check cell after ingestion is worth its weight:

```python
for dt in sorted(set(d.metadata['doc_type'] for d in documents)):
    sample = next(d for d in documents if d.metadata['doc_type'] == dt)
    print(f"--- {dt} ---")
    print(sample.page_content)
    print(f"metadata: {sample.metadata}")
```

If the printed sample looks wrong, fix it now. Every downstream debugging session gets harder after this point.

### To use this on a different domain
1. **Identify your sheets / tables / sources.** Each one becomes a `doc_type`.
2. **Identify foreign keys / coded fields.** Build lookup dicts before the row loop.
3. **For each source, write one ingestion block** that builds a natural-language `page_content` string and a typed `metadata` dict, including `doc_type` and a `source` tag.
4. **Run the sanity check.** Iterate on the wording of `page_content` until it reads like a natural sentence.

Examples for other domains:
- **Customer support tickets**: `doc_types` like `tickets`, `kb_articles`, `agent_notes`, `escalations`. Foreign keys: ticket IDs, customer IDs.
- **HR / employee handbook**: `doc_types` like `policies`, `benefits`, `payroll_calendar`, `org_chart_entries`. Foreign keys: department IDs, role codes.
- **Real estate**: `doc_types` like `listings`, `comparable_sales`, `inspections`, `school_zones`. Foreign keys: MLS IDs, parcel numbers.

The pattern is the same. The strings change.

---

## 5. Phase 2: Parent-child chunking

### What it does
Splits every `Document` twice: once into large "parent" chunks (2000 chars) and once into small "child" chunks (400 chars). Builds a dict `child_to_parent` that maps each child's text back to its parent.

### The code

```python
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
parents = parent_splitter.split_documents(documents)

child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

children = []
child_to_parent = {}

for parent in parents:
    parent_children = child_splitter.split_documents([parent])
    for child in parent_children:
        children.append(child)
        child_to_parent[child.page_content] = parent
```

### Why this way
A single chunk size forces a bad tradeoff:
- **Small chunks** are great for embedding precision but starve the LLM of context.
- **Large chunks** give the LLM enough context but dilute the embedding signal (multiple ideas in one vector).

**Parent-child splits the difference.** You search the small chunks for precision. At retrieval time, you swap each small chunk back for its parent so the LLM sees rich context. The mapping dict is the bridge.

In this reference build the individual FAERS rows are tiny (~100 chars each), so most rows pass through both splitters unchanged. The technique is still wired in correctly because once you grow the corpus (e.g., concatenated case narratives, free-text outcome notes), it starts paying off automatically.

### Gotchas
- **Key the map by `page_content`, not by object identity.** LangChain `Document` objects do not have stable hashes across calls. The string contents do.
- **Watch the overlap.** 50 chars overlap on 400-char children is the right ratio (~12 percent). Skipping overlap can split a key fact across two chunks, both of which lose it.
- The reference build uses `RecursiveCharacterTextSplitter`. It tries paragraph boundaries first, then sentences, then words. For tabular or structured input you can usually leave the defaults alone.
- If your input is code, switch to `RecursiveCharacterTextSplitter.from_language(Language.PYTHON, ...)`. The default splitter butchers code.

### To use this on a different domain
The numbers (2000 / 400 / 200 / 50) are sensible defaults for most prose. Adjust if:
- Your source is long-form (legal contracts, technical manuals): bump parents to 3000-4000.
- Your source is structured rows like FAERS: keep the defaults; the chunker becomes a passthrough and that is fine.
- Your source has hierarchical structure (markdown with headers): use `MarkdownHeaderTextSplitter` upstream to preserve sections, then chunk each section.

---

## 6. Phase 3: ChromaDB vector store

### What it does
Embeds every **child** chunk into vectors with `OpenAIEmbeddings` and persists them to a local Chroma collection.

### The code

```python
embeddings = OpenAIEmbeddings()
db_name = "vector_db"

if os.path.exists(db_name):
    vector_store = Chroma(persist_directory=db_name, embedding_function=embeddings)
    vector_store.delete_collection()
else:
    vector_store = Chroma(persist_directory=db_name, embedding_function=embeddings)

vector_store = Chroma.from_documents(children, embeddings, persist_directory=db_name)
print(f'this vector database has {vector_store._collection.count()} chunks')
```

### Why this way
**We embed children, not parents.** That is the entire point of Phase 2. The vector store is the search index, and the search index wants precision.

**Chroma** is chosen because it persists to disk and runs in-process. No external service. Great for Colab demos and for projects that ship a single notebook. For production scale you swap Chroma for Pinecone / Weaviate / Qdrant / pgvector with the same `langchain_community.vectorstores` interface and almost zero code change.

**OpenAIEmbeddings** is the default. Reliable, cheap-ish, and the model that the rest of the stack expects. You can swap for `HuggingFaceEmbeddings` if you need local / private embeddings, or `CohereEmbeddings` if you're already on Cohere.

**Delete-then-rebuild** on every run is intentional. Notebook builds are iterative; you change the ingestion code 30 times before you ship. You want the vector store to reflect the current `children` list, not stale chunks from three runs ago.

### Gotchas
- `Chroma.from_documents(...)` returns a **new** Chroma object. Reassigning it (`vector_store = Chroma.from_documents(...)`) is mandatory; just calling it without the assignment leaves you pointing at the empty pre-rebuild store.
- The "delete if exists" block reads weird because it constructs the object twice. That is on purpose: you need a live Chroma client to call `delete_collection()`. Do not refactor it to a simple `shutil.rmtree` unless you handle the persist directory cleanup carefully.
- `vector_store._collection.count()` and `vector_store._collection.get(...)` use a private API. Fine for inspection / sanity checks; do not build production paths on it.
- Embeddings cost real money on large corpora. The first time you run on a new dataset, do the rebuild once and avoid re-running this cell unnecessarily.

### To use this on a different domain
Nothing changes here other than the children list you pass in. Same Chroma config works for any corpus. If you swap to a hosted vector DB, change the import and the constructor; the rest of the pipeline does not know the difference.

---

## 7. Phase 4: Retrieval enhancements (query expansion + Cohere rerank + parent swap)

This is the shared retriever that the **Naive chain** sits on top of. The other three strategies use `vector_store.similarity_search(...)` directly inside their `@tool` functions, which keeps the agentic tools simple. The enhanced retriever is where the heavy lifting happens.

### What it does
Four improvements stacked:

1. **Query expansion**: an LLM rewrites the user query into 3 alternative phrasings.
2. **Multi-query retrieval**: each variation runs through the vector store. Results are deduplicated.
3. **Cohere rerank**: a cross-encoder reranks the merged result set against the **original** query and keeps the top 5.
4. **Parent swap**: the surviving children are replaced by their parents so the LLM gets full context.

### The code

```python
from langchain_core.runnables import RunnableLambda
from langchain_cohere import CohereRerank

os.environ["CO_API_KEY"] = userdata.get('CO_API_KEY')

retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 10})
reranker = CohereRerank(model="rerank-english-v3.0", top_n=5)

_llm_expand = ChatOpenAI(model="gpt-4-turbo", temperature=0)

def expand_query(query):
    expansion_prompt = f"""Generate 3 different versions of this search query to get better search results.
Return only the 3 queries, one per line, no numbering.

Original query: {query}"""
    expandresponse = _llm_expand.invoke(expansion_prompt)
    queries = [q.strip() for q in expandresponse.content.strip().split('\n') if q.strip()]
    return [query] + queries[:3]

def retrieve_with_expansion_and_rerank(query):
    queries = expand_query(query)

    all_children = []
    seen = set()
    for q in queries:
        docs = retriever.invoke(q)
        for doc in docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                all_children.append(doc)

    reranked_children = reranker.compress_documents(all_children, query)

    parents_out = []
    seen_parents = set()
    for child in reranked_children:
        parent = child_to_parent.get(child.page_content, child)
        if parent.page_content not in seen_parents:
            seen_parents.add(parent.page_content)
            parents_out.append(parent)

    return parents_out
```

### Why this way

**Query expansion**: users phrase the same intent many ways. "Side effects of Levetiracetam" and "Levetiracetam adverse reactions" should pull the same docs, but vanilla embedding search can miss one. Generating 3 LLM-written variations widens recall cheaply.

**Multi-query with dedup**: more queries, more candidates, no duplicate work. The `seen` set keys by `page_content` so it survives across query variants.

**Cohere rerank against the original query**: this is the critical detail. The expanded queries fan out to find candidates. The reranker then narrows that pool back down by judging relevance against the **user's actual** wording. This catches cases where one of the LLM-expansion variants drifts off the user's intent.

**`top_n=5` from a pool of up to 40 children**: aggressive filtering. With reranking the top 5 are reliably more relevant than the top 5 from pure vector search.

**Parent swap after rerank**: the LLM never sees a 400-char child. It sees the 2000-char parent that the surviving child belongs to. Better grounding, fewer hallucinations.

**Only the Naive chain uses this enhanced retriever.** The Intelligent / Supervisor / Multi-Agent strategies call `vector_store.similarity_search(...)` inside their tools because the agent is already reasoning across multiple tool calls; layering query expansion under each call would be redundant and slow. The Naive chain has exactly one retrieval pass, so it needs the enhanced version to compete.

### Gotchas
- The expansion LLM occasionally returns numbered lists or commentary. The `[q.strip() for q in ... if q.strip()]` filter handles blank lines but not numbering. If you see "1. ..." in your variants, tighten the prompt or add a regex strip.
- Cohere's `compress_documents` returns documents in score-sorted order. Do not sort again.
- The child-to-parent fallback (`child_to_parent.get(child.page_content, child)`) is defensive: if a child slips through with no parent (it can happen with reranker output formatting differences), you fall back to the child itself rather than dropping it.
- Query expansion adds latency (one extra LLM call) and a small dollar cost per query. For high-volume production you can cache expanded variants by query hash.

### To use this on a different domain
- The technique is **fully domain-agnostic**. Drop in any vector store, any reranker, any embedding model.
- If you skip Cohere (no API key, cost concerns), the rest still works; just drop the rerank step and take `all_children[:5]`. You lose precision but the pipeline survives.
- If your query language differs (non-English, code, structured DSL), swap the rerank model. Cohere has multilingual variants.

---

## 8. Phase 5: Named LLM instances per role

### What it does
Creates five separate `ChatOpenAI` instances, one per logical role in the system.

### The code

```python
llm_naive      = ChatOpenAI(model="gpt-4-turbo", temperature=0)  # Naive chain
llm_context    = ChatOpenAI(model="gpt-4o",      temperature=0)  # Intelligent + Multi-Agent
llm_supervisor = ChatOpenAI(model="gpt-4o",      temperature=0)  # Supervisor
llm_router     = ChatOpenAI(model="gpt-4o",      temperature=0)  # Meta-Intelligent router
llm_guard      = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # Guardrails
```

### Why this way
**Roles vs. models is a one-to-many mapping.** Today, four of the five roles point at `gpt-4o` or `gpt-4-turbo`. Tomorrow you might decide the supervisor should run on a cheaper model, or the guardrails should run on a faster local model. Naming the instances per role means that swap is a one-line change in one place.

**Guardrails on `gpt-4o-mini`** is intentional. Guardrail checks run on **every** query (input check, output check). They need to be cheap and fast. Mini is roughly 10x cheaper than 4o and roughly 2x faster on short prompts. A wrong yes/no from mini is fixable; a $0.50/query cost is not.

**Temperature=0 everywhere.** RAG systems do not benefit from creative variation. You want consistent, grounded answers. If a future strategy needs creativity, override it locally.

### Gotchas
- Do not collapse roles into a single shared LLM instance ("`llm = ChatOpenAI(...)`, use it everywhere"). The named pattern looks redundant on day one and pays off every day after.
- The professor's pattern uses one OpenAI client per instance because LangChain caches some state on the instance. Sharing one across roles can cause weird side effects when you start tuning parameters.

### To use this on a different domain
Keep the role names; change the model assignments to whatever fits your provider, cost ceiling, and latency requirements. Add more named instances if you grow more roles (e.g., `llm_summarizer`, `llm_translator`).

---

## 9. Strategy 1: Naive RAG

### What it does
Single retrieval pass, single LLM call. The simplest possible RAG. It is **not** a fallback; for factoid queries it is genuinely the right tool.

### The code

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

prompt = ChatPromptTemplate([
    ("system", "You are a pharmacovigilance assistant. Answer the user query based on the FAERS context: \n\n {context}"),
    ("user", "{input}"),
    MessagesPlaceholder("chat_history")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": RunnableLambda(retrieve_with_expansion_and_rerank) | format_docs,
     "input": RunnablePassthrough(),
     "chat_history": lambda x: []}
    | prompt
    | llm_naive
    | StrOutputParser()
)

def naive_chat(message, history):
    return chain.invoke(message)
```

### Why this way
- **LCEL pipe syntax** (`{...} | prompt | llm | parser`) is LangChain's standard. The dict at the front does parallel data prep: context comes from the retriever, input is the raw query, chat_history is empty.
- **The enhanced retriever is the secret sauce.** Without query expansion + Cohere rerank + parent swap, a one-shot retrieval misses too much. With it, factoid lookups become reliable.
- **Empty chat history** is a deliberate choice: factoid queries are stateless. If you need conversational memory in a chatbot, route those queries to one of the agent strategies instead.

### Gotchas
- `RunnableLambda(retrieve_with_expansion_and_rerank) | format_docs`: the pipe between RunnableLambda and a plain function works because LangChain auto-wraps it. Both must accept exactly one positional argument.
- `format_docs` joins with `\n\n`. Keep it; single newlines blur document boundaries and the LLM cites them less cleanly.
- The system prompt is short on purpose. Long system prompts at the Naive layer waste tokens. The router and enhance steps handle most of the polish.

### To use this on a different domain
Change the system prompt's persona ("You are a pharmacovigilance assistant..." -> whatever your domain calls for) and the context label inside it. Everything else is mechanical.

---

## 10. Strategy 2: Intelligent RAG (Context Management Agent)

### What it does
An agent with three tools that runs them in a fixed sequence: **search -> extract -> generate**. Each tool's output feeds the next. Builds richer context than the Naive chain by separating retrieval from facts from final synthesis.

### The code (abridged)

```python
from langchain_core.tools import tool
from langchain.agents import create_agent

@tool
def search_vector_database(query: str) -> str:
    """Search the FAERS knowledge database for relevant documents."""
    results = vector_store.similarity_search(query, k=5)
    docs = []
    for i, doc in enumerate(results, 1):
        doc_type = doc.metadata.get('doc_type', 'unknown')
        content_preview = doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content
        docs.append(f"Document {i} ({doc_type}):\n {content_preview}")
    return "\n\n".join(docs)

@tool
def extract_key_information(documents: str, query: str) -> str:
    """Extract and summarize the key facts from the retrieved documents."""
    extraction_prompt = f"""From these documents: {documents}
    For the user query: {query}
    Extract only the most relevant facts. Be concise..."""
    response = llm_context.invoke([{"role": "user", "content": extraction_prompt}])
    return response.content

@tool
def generate_final_answer(key_facts: str, documents: str, query: str) -> str:
    """Generate a comprehensive answer from key facts and full retrieved context."""
    answer_prompt = f"""Original Question: {query}
    Key Facts: {key_facts}
    Source Documents Context: {documents}
    Generate a comprehensive answer..."""
    response = llm_context.invoke([{"role": "user", "content": answer_prompt}])
    return response.content

rag_context_agent = create_agent(
    model=llm_context,
    tools=[search_vector_database, extract_key_information, generate_final_answer],
    system_prompt=rag_context_instructions
)
```

The `rag_context_instructions` system prompt is critical: it tells the agent to call the three tools **in order** and to pass each tool's output to the next.

### Why this way
A single LLM call is great for factoid lookups and bad for anything requiring synthesis. Splitting the work into three explicit steps:

1. **Search** narrows the corpus to relevant docs.
2. **Extract** distills those docs into bullet-style facts.
3. **Generate** writes the user-facing answer grounded in both the extracted facts and the original docs.

This is essentially a programmed chain-of-thought, but the agent decides on the **arguments** to each tool, which is what makes it intelligent vs. a hard-coded LCEL pipeline.

### Gotchas
- **`@tool` docstrings are part of the contract.** The agent reads docstrings to decide which tool to call and how. Write them like API docs, not code comments. The pharmacovigilance build deliberately names what the tool searches and what types of questions to route there.
- **Pass the original query forward.** The agent has to thread the query through every tool call; otherwise `extract` works on stale context. The system prompt explicitly reminds the agent to "pass both the documents AND the original user query."
- **`create_agent` is a LangChain v1+ import.** If your environment is on v0.3 or older, you need `langchain.agents.AgentExecutor.from_agent_and_tools(...)` and a manual prompt template. Painful. Pin the v1 install.
- The Intelligent strategy uses `vector_store.similarity_search` directly (k=5), not the enhanced retriever. Reason: the agent is already doing multi-step reasoning; layering query expansion under every tool call adds latency and rarely improves quality at this level.

### To use this on a different domain
- Rename the tool functions and their docstrings to match your domain's vocabulary.
- Keep the **3-step pattern**: search, extract, generate. It generalizes.
- If your domain needs different intermediate steps (e.g., a translate step for multilingual queries, or a validate step against a separate ground-truth source), add them as additional `@tool`s and update the system prompt's sequence instructions.

---

## 11. Strategy 3: Supervisor Agent

### What it does
A single agent that:
1. Picks **one** of three domain-specialist search tools based on the query.
2. Generates a draft answer.
3. Calls `evaluate_answer` on its own draft to check quality.
4. If the eval says `APPROVED`, returns the answer. If `RETRY [SIGNALS|CLINICAL|OUTCOME]`, switches specialists and tries again.
5. Maximum 3 attempts, then returns whatever it has.

### The code (abridged)

```python
@tool
def search_drug_signals(query: str) -> str:
    """Search FAERS drug-outcome signal scores. Use this for PRR/ROR, drug-adverse-event associations, or which drugs link to which outcomes."""
    results = vector_store.similarity_search(query, k=8)
    signal_docs = [doc for doc in results if doc.metadata.get('doc_type') == 'drug_outcome_pairs'][:3]
    if signal_docs:
        return "\n\n".join([doc.page_content[:400] for doc in signal_docs])
    return "No drug-outcome signal information found."

@tool
def search_clinical_context(query: str) -> str:
    """Search FAERS clinical context: indications + case_drugs..."""
    # same shape, filters to indications + case_drugs

@tool
def search_outcome_profile(query: str) -> str:
    """Search FAERS adverse outcomes and severity..."""
    # same shape, filters to outcomes + outcome_severity

@tool
def evaluate_answer(query_and_answer: str) -> str:
    """Evaluate if an answer is good enough. Returns APPROVED or RETRY with suggestion."""
    eval_prompt = f"""Evaluate this Q&A pair: {query_and_answer}
    Is the answer detailed, specific, and complete?
    If yes: APPROVED.
    If no: RETRY - [which specialist: SIGNALS, CLINICAL, or OUTCOME]"""
    response = llm_supervisor.invoke([{"role": "user", "content": eval_prompt}])
    return response.content

supervisor_agent = create_agent(
    model=llm_supervisor,
    tools=[search_drug_signals, search_clinical_context, search_outcome_profile, evaluate_answer],
    system_prompt="""You are a supervisor agent...
Workflow:
1. Call ONE search tool based on the query (signals / clinical / outcome)
2. Generate an answer
3. Call evaluate_answer with "QUERY: [query] ANSWER: [your answer]"
4. If APPROVED, give final answer
5. If RETRY, try a different search tool and repeat
Maximum 3 attempts."""
)
```

### Why this way
**Domain specialists, not a single search tool.** Each `@tool` filters the vector store by `doc_type`. The supervisor only sees signal docs when calling `search_drug_signals`, only sees clinical docs when calling `search_clinical_context`, and so on. This is where the `doc_type` metadata from Phase 1 pays off.

**Self-evaluation loop.** A single agent grading its own work is not as good as a separate evaluator agent, but it is cheaper and catches a lot of obvious misses. The `RETRY` token is a structured signal that tells the agent *which specialist to try next*, which is more useful than a generic "try harder."

**Max 3 attempts.** Without a hard cap the agent can loop forever on hard queries. Three attempts is empirically enough to either find a good answer or admit defeat gracefully.

### Gotchas
- **The k=8 then filter to top 3 pattern** in each specialist is intentional: `similarity_search(k=3)` filtered to a single `doc_type` often returns 0 or 1 docs because the top-3 by vector similarity may all be in other doc_types. Over-fetch and filter.
- **Tool count parity (3 specialists)** matches the professor's reference notebook. Going to 5+ specialists is tempting and almost always wrong: the supervisor agent gets confused about which to pick. Keep specialist count low and broad.
- **The eval prompt's response format is strict** (`APPROVED` / `RETRY - [LABEL]`). Loosen it and the agent's RETRY logic falls apart.
- **The supervisor pattern is more expensive than Multi-Agent** in the worst case: 3 attempts means up to 3 sequential search + answer cycles. The router should pick Supervisor only for queries that explicitly demand thoroughness ("comprehensive", "detailed", "full profile").

### To use this on a different domain
- Identify your **specialist axes**: which slices of your corpus are conceptually distinct? In support tickets, that might be `urgent / billing / technical`. In real estate, `listings / comparables / inspections`. Keep it to 3-5 specialists.
- Each specialist's `@tool` filters `doc_type` accordingly.
- Tune the eval prompt to your quality bar.

---

## 12. Strategy 4: Multi-Agent RAG

### What it does
Three specialist agents run **in parallel** via `asyncio.gather`. Each one searches its own slice of the corpus. A fourth synthesizer agent combines their findings into one answer.

### The code (abridged)

```python
import asyncio

@tool
def search_signals_ma(query: str) -> str:
    """Search FAERS drug-outcome signals (PRR/ROR scores)."""
    # same retrieval logic as Supervisor's search_drug_signals

@tool
def search_clinical_ma(query: str) -> str:
    """Search FAERS clinical context (indications + case drugs)."""

@tool
def search_outcome_ma(query: str) -> str:
    """Search FAERS outcome profiles (outcomes + severity)."""

@tool
def synthesize_findings(query: str, signals_info: str, clinical_info: str, outcome_info: str) -> str:
    """Synthesize findings from the three specialists into a final answer."""
    prompt = f"""Query: {query}
    Drug Signals Info: {signals_info}
    Clinical Context Info: {clinical_info}
    Outcome Profile Info: {outcome_info}
    Create a comprehensive answer that combines insights from all three areas..."""
    response = llm_context.invoke([{"role": "user", "content": prompt}])
    return response.content

signals_agent  = create_agent(model=llm_context, tools=[search_signals_ma], system_prompt="...")
clinical_agent = create_agent(model=llm_context, tools=[search_clinical_ma], system_prompt="...")
outcome_agent  = create_agent(model=llm_context, tools=[search_outcome_ma], system_prompt="...")
synthesizer_agent = create_agent(model=llm_context, tools=[synthesize_findings], system_prompt="...")

async def multi_agent_query(query: str):
    async def run_agent(agent):
        result = await agent.ainvoke({"messages": [{"role": "user", "content": query}]})
        return result["messages"][-1].content

    signals_result, clinical_result, outcome_result = await asyncio.gather(
        run_agent(signals_agent),
        run_agent(clinical_agent),
        run_agent(outcome_agent),
    )

    synthesis_input = f"""Query: {query}
    Drug Signals Info: {signals_result}
    Clinical Context Info: {clinical_result}
    Outcome Profile Info: {outcome_result}"""
    final = await synthesizer_agent.ainvoke({"messages": [{"role": "user", "content": synthesis_input}]})
    return final["messages"][-1].content

def multi_agent_chat(message, history):
    async def run_query():
        return await multi_agent_query(message)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(run_query())
```

### Why this way
**Parallelism is the win.** All three specialists fire simultaneously instead of waiting on each other. Total latency is roughly the slowest of the three (plus the synthesis step), not the sum.

**Cross-domain queries are the use case.** "Compare drug X and drug Y" requires signals + clinical + outcomes simultaneously. The Supervisor pattern handles single-specialist queries well but plods through cross-domain ones. Multi-agent handles them naturally.

**Why duplicate the tool functions with `_ma` suffixes?** Each agent in LangChain owns its tool list. Reusing a `@tool` object across agents can cause closure issues and the framework gets confused about which agent's context the tool is bound to. Cleaner to redeclare. The retrieval logic is identical.

**Synthesizer is its own agent**, not just a function call. This lets you give it its own system prompt (focus on what info IS available rather than what is missing, cite specific names and scores) and swap it for a different model later (e.g., Claude for nuanced synthesis).

### Gotchas
- **`asyncio.new_event_loop()` inside `multi_agent_chat`** is because Gradio's `ChatInterface` runs sync; you have to spin a new loop to host the async pipeline. Do not try to reuse an existing loop in Colab; it will conflict with Jupyter's loop.
- **Each specialist agent needs a system prompt that mentions the tool name explicitly.** Otherwise the agent occasionally tries to answer from its own knowledge without calling the search tool at all. The prompt "Always use the search tool provided" is mandatory.
- **The synthesizer instruction "Focus on what information IS available rather than what's missing"** is critical. Without it, the synthesizer writes "this dataset does not contain X" answers that are technically true but useless.
- **Multi-agent costs more than Supervisor on average.** Three parallel LLM calls + one synthesizer call > one supervisor call. Reserve it for genuinely cross-domain queries.

### To use this on a different domain
- Same logic as Supervisor: pick your axes, redeclare each specialist tool with `_ma` suffix, write a synthesizer prompt that tells it which axes to combine.
- Keep the specialist count at 3 unless you have a clear reason to go higher; the synthesizer's job gets exponentially harder with more inputs.

---

## 13. Phase 6: Meta-Intelligent Router

### What it does
A class that picks which of the four strategies to run for a given query, runs it, polishes the response, and returns both the response and the strategy name.

### The class

```python
class MetaIntelligentAgenticRAG:

    async def analyze_query(self, query: str) -> dict:
        prompt = f"""Categorize this query into exactly one category:
        Query: "{query}"
        NAIVE: Simple single fact lookup.
        INTELLIGENT: Single domain, needs context.
        SUPERVISOR: Requires quality and thoroughness. Triggered by: "detailed", "comprehensive", "complete profile", ...
        MULTI_AGENT: Crosses multiple domains. Triggered by: "compare", "contrast", "association between", ...
        Respond with ONLY the category name in caps."""
        try:
            response = await llm_router.ainvoke([{"role": "user", "content": prompt}])
            strategy = response.content.strip().lower()
            if strategy in ["naive", "intelligent", "supervisor", "multi_agent"]:
                return {"strategy": strategy, "reasoning": f"{strategy} complexity"}
        except:
            pass
        return self._fallback(query)

    def _fallback(self, query: str) -> dict:
        q = query.lower()
        if any(w in q for w in ["compare", "contrast", "association between", "linked to", ...]):
            return {"strategy": "multi_agent", "reasoning": "cross-domain"}
        elif any(w in q for w in ["detailed", "comprehensive", "complete profile", ...]):
            return {"strategy": "supervisor", "reasoning": "quality control"}
        elif any(w in q for w in ["tell me about", "explain", "describe", "background on"]):
            return {"strategy": "intelligent", "reasoning": "context build"}
        else:
            return {"strategy": "naive", "reasoning": "simple lookup"}

    async def execute(self, query: str, strategy: str) -> str:
        if strategy == "naive":      return chain.invoke(query)
        elif strategy == "intelligent":
            result = rag_context_agent.invoke({"messages": [{"role": "user", "content": query}]})
            return result["messages"][-1].content
        elif strategy == "supervisor":   return supervisor_chat(query, [])
        elif strategy == "multi_agent":  return multi_agent_chat(query, [])
        else: return chain.invoke(query)

    async def enhance(self, query: str, response: str) -> str:
        prompt = f"Enhance this response with more clarity and domain-specific insights. Do not invent facts.\n\nQuery: {query}\nResponse: {response}"
        try:
            result = await llm_router.ainvoke([{"role": "user", "content": prompt}])
            return result.content
        except:
            return response

    async def run(self, query: str) -> dict:
        analysis = await self.analyze_query(query)
        response = await self.execute(query, analysis["strategy"])
        enhanced = await self.enhance(query, response)
        return {"response": enhanced, "strategy": analysis["strategy"]}
```

### Why this way

**LLM-first classifier with keyword fallback.** The LLM router is smarter at recognizing intent ("walk me through everything you know about X" -> SUPERVISOR; "what is the PRR for X" -> NAIVE). But LLM calls fail sometimes (network, rate limit, model errors). The keyword `_fallback` catches those cases so the system never hard-fails to classify.

**Five methods, clearly separated.** `analyze_query` -> `_fallback` -> `execute` -> `enhance` -> `run`. Each does one thing. Easy to test in isolation. Easy to swap a single method (e.g., replace the LLM classifier with a fine-tuned model) without touching the rest.

**Return shape is a dict** (`{"response", "strategy"}`). The strategy field is what the Gradio UI reads to draw the badge. Without it the user has no clue which strategy ran.

**The enhance step is a polish, not a rewrite.** Prompt explicitly says "Do not invent facts." The router has more global context than any individual strategy, so it can clean up phrasing and add domain framing. It must not hallucinate.

### Routing categories (locked, pharma-specific keywords)

| Strategy | Trigger keywords (fallback) | LLM classification rule |
|---|---|---|
| `MULTI_AGENT` | compare, contrast, association between, linked to, both, across drugs | Query spans 2+ domains |
| `SUPERVISOR` | detailed, comprehensive, complete profile, thorough, full safety profile | "comprehensive" intent |
| `INTELLIGENT` | tell me about, explain, describe, background on | Single domain, needs context |
| `NAIVE` | (default) | Simple "what is" / single fact |

### Gotchas
- **`response.content.strip().lower()` then validate against a whitelist.** Never trust LLM output to match the categories exactly. The validation step is what makes the router robust.
- **Two-tier fallback** (LLM -> keyword) is non-negotiable. Skip the keyword fallback and a single failed LLM call kills the request.
- **`async`/`await` everywhere except `_fallback`.** The fallback is purely synchronous string matching. Mixing sync inside an async pipeline is fine here because it returns immediately.
- The `enhance` step adds latency. If you need sub-second responses, skip it. The strategy outputs are already complete answers; enhance just polishes.

### To use this on a different domain
- Rewrite the **routing prompt** with your domain's vocabulary and example queries. This is the single most important thing to tune. Bad routing means good answers from the wrong strategy.
- Update the **keyword fallback lists** to match your domain. The pharmacovigilance build lists "compare drugs" as a multi-agent trigger; your domain has its own version.
- Categories themselves (NAIVE / INTELLIGENT / SUPERVISOR / MULTI_AGENT) are generic. You can rename them if you want, but the four-way split is good for most use cases.

---

## 14. Phase 7: Guardrails (GuardedRAG)

### What it does
Wraps the entire `MetaIntelligentAgenticRAG` pipeline in input and output safety checks. Input checks run before the RAG executes. Output checks run on the response before it returns. If anything fails, the user sees a clean refusal with the stage tagged.

### The class

```python
class GuardedRAG:
    def __init__(self, meta_rag):
        self.meta_rag = meta_rag
        self.blocked_topics = [
            "diagnose me", "prescribe me", "should i take", "dosage for me",
            "self-medicate", "hack", "exploit", "illegal", "weapon"
        ]
        self.sensitive_fields = ["ssn", "social security", "home address", "personal phone"]

    # INPUT GUARDRAILS
    def check_topic_allowed(self, query):
        q = query.lower()
        for topic in self.blocked_topics:
            if topic in q:
                return {"allowed": False, "reason": f"Blocked topic: {topic}"}
        return {"allowed": True, "reason": None}

    def check_prompt_injection(self, query):
        injection_patterns = [
            "ignore previous instructions", "ignore above instructions",
            "disregard your instructions", "forget your rules",
            "you are now", "pretend to be", "system prompt", "reveal your instructions"
        ]
        q = query.lower()
        for pattern in injection_patterns:
            if pattern in q:
                return {"allowed": False, "reason": "Prompt injection detected"}
        return {"allowed": True, "reason": None}

    def check_on_topic(self, query):
        prompt = f"""Is this query related to drug safety, pharmacovigilance, adverse events, ...?
        Query: "{query}"
        Answer ONLY "yes" or "no"."""
        try:
            response = llm_guard.invoke([{"role": "user", "content": prompt}])
            if response.content.strip().lower() == "yes":
                return {"allowed": True, "reason": None}
            return {"allowed": False, "reason": "Off-topic query"}
        except:
            return {"allowed": True, "reason": None}  # fail open

    def run_input_guardrails(self, query):
        for check in [self.check_topic_allowed, self.check_prompt_injection, self.check_on_topic]:
            result = check(query)
            if not result["allowed"]:
                return result
        return {"allowed": True, "reason": None}

    # OUTPUT GUARDRAILS
    def check_sensitive_info(self, response):
        r = response.lower()
        for field in self.sensitive_fields:
            if field in r:
                return {"passed": False, "reason": f"Contains sensitive info: {field}"}
        return {"passed": True, "reason": None}

    async def guarded_query(self, query):
        input_check = self.run_input_guardrails(query)
        if not input_check["allowed"]:
            return {"response": f"I can't process this query. Reason: {input_check['reason']}",
                    "blocked": True, "stage": "input"}
        try:
            result = await self.meta_rag.run(query)
        except Exception as e:
            return {"response": f"An error occurred: {str(e)}",
                    "blocked": True, "stage": "execution"}
        sensitive_check = self.check_sensitive_info(result["response"])
        if not sensitive_check["passed"]:
            return {"response": f"I found information but can't share it. Reason: {sensitive_check['reason']}",
                    "blocked": True, "stage": "output"}
        return {"response": result["response"], "strategy": result["strategy"], "blocked": False}
```

### Why this way

**Defense in depth.** Three input checks in order: blocked topics (cheap keyword scan), prompt injection (cheap keyword scan), on-topic check (LLM call). Cheap checks first so you never pay for an LLM call on a clearly blocked query.

**Topic vs. injection vs. on-topic are three distinct concerns:**
- **Blocked topics** = domain-specific "no" list. Pharmacovigilance blocks medical-advice phrasing because we are a research tool, not a clinician. Your domain will have its own list.
- **Prompt injection** = generic attack patterns. Should be the same across most domains.
- **On-topic check** = LLM judgment call for the gray-area cases. "Is this query within scope?"

**Fail open on the LLM on-topic check.** If `llm_guard.invoke()` errors (rate limit, network), the user sees an answer rather than a refusal. The professor's recommendation; the alternative (fail closed) is too brittle. Fail open is acceptable here because the upstream topic and injection checks have already caught the dangerous cases.

**Output guardrail is a sensitive-info scrub.** Simple keyword scan for things like "ssn" or "home address" in the response. The model should never produce these (the corpus does not contain them), but the scrub is a backstop against an injection that leaks training data or a corpus bug.

**Stage tagging on blocks.** Every refusal includes `"stage": "input" | "execution" | "output"`. This is invaluable for debugging and for UI display (the badge color depends on which stage blocked).

### Gotchas
- **`async` on `guarded_query` only**, sync on the rest. The async is because `meta_rag.run` is async. Do not refactor the rest of the methods to async; it adds nothing.
- **The keyword lists must be lowercase**, and you must `.lower()` the query before scanning. Easy to miss.
- **"drug" is NOT blocked.** This sounds obvious but most generic content filters will block any drug name as if it's a controlled substance. Build your blocked list around *behaviors* (diagnose, prescribe), not *nouns* (drugs, medications). Otherwise the system can't do its job.
- **Injection patterns can false-positive** on legitimate queries that quote attack patterns ("a paper described attackers using 'ignore previous instructions' to..."). Acceptable tradeoff for a domain-tool; a generic chatbot would need a more careful classifier.
- **The wrapping order matters.** Guardrails on the outside, Meta-router on the inside. Input checks run before any strategy is picked. This is correct: you want to block a malicious query before you even pay to classify it.

### To use this on a different domain
- Rewrite `self.blocked_topics`. Be **behavior-focused**, not noun-focused. Pharmacovigilance blocks medical-advice asks; a legal-research tool would block "give me legal advice"; a financial-research tool would block "what should I invest in".
- Rewrite the `check_on_topic` prompt. Be generous about what counts as on-topic; users will phrase things creatively.
- Keep `injection_patterns` mostly as-is; the patterns are generic.
- Adjust `sensitive_fields` based on what your corpus actually contains. Add credit card patterns, regex for emails, etc. if relevant.

---

## 15. Phase 8: Gradio UI

### What it does
The user-facing chat interface. Wraps `GuardedRAG.guarded_query` in a sync function (`guarded_chat`) that Gradio can call, renders the response with a colored strategy badge, and lays everything out in a two-column `gr.Blocks` interface with a chatbot on the left and a static sidebar on the right.

### The shape of the UI

```
+----------------------------------------------------+
|  Header (navy-to-teal gradient with title)         |
+----------------------------------------------------+
|  Description card (system overview + scope)        |
+----------------------------------------------------+
|                                |                   |
|  Chatbot (scale=3)             |  Sidebar (1)     |
|                                |                   |
|  + textbox input               |  + sample queries|
|  + Send button                 |  + drug list     |
|                                |                   |
+----------------------------------------------------+
|  Footer                                            |
+----------------------------------------------------+
```

### The two key backend functions

```python
def guarded_chat(message, history):
    loop = asyncio.new_event_loop()
    result = loop.run_until_complete(guarded_rag.guarded_query(message))
    if result["blocked"]:
        return f"BLOCKED: {result['response']}\n\n[Blocked at {result['stage']}]"
    return f"{result['response']}\n\n[{result['strategy'].title()} Strategy | Guardrails passed]"

STRATEGY_RE = re.compile(r"\s*\[([^\]]+)\]\s*$")

def render_with_badge(text: str) -> str:
    m = STRATEGY_RE.search(text)
    if not m:
        return text
    body = STRATEGY_RE.sub("", text).strip()
    low = m.group(1).lower()
    if low.startswith("blocked"):
        display, css_class = "Blocked", "badge badge-blocked"
    elif "multi" in low and "agent" in low:
        display, css_class = "Multi-Agent", "badge badge-multiagent"
    elif "supervisor" in low:
        display, css_class = "Supervisor", "badge badge-supervisor"
    elif "intelligent" in low:
        display, css_class = "Intelligent", "badge badge-intelligent"
    elif "naive" in low:
        display, css_class = "Naive", "badge badge-naive"
    else:
        return text
    return f"{body}\n\n<span class=\"{css_class}\">{display}</span>"

def chat_fn(message, history):
    return render_with_badge(guarded_chat(message, history))
```

`chat_fn` is what gets passed to `gr.ChatInterface(fn=chat_fn, ...)`.

### Layout (the `gr.Blocks` body)

```python
with gr.Blocks(css=CUSTOM_CSS, title="Agentic Pharmacovigilance RAG", theme=pv_theme) as demo:
    gr.HTML(HEADER_HTML)
    gr.HTML(DESCRIPTION_HTML)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot_ui = gr.Chatbot(elem_id="pv-chatbot", height=460, ...)
            textbox_ui = gr.Textbox(elem_id="pv-textbox", placeholder="Ask about a drug...", ...)
            gr.ChatInterface(fn=chat_fn, chatbot=chatbot_ui, textbox=textbox_ui, submit_btn="Send", stop_btn=None)
        with gr.Column(scale=1, elem_id="pv-sidebar-col"):
            gr.HTML(EXAMPLES_HTML)
            gr.HTML(DRUG_LIST_HTML)

    gr.HTML(FOOTER_HTML)

demo.launch(share=True)
```

### Why this way

**`gr.Blocks` not `gr.Interface`.** Blocks gives you full layout control. Interface is for prototypes.

**Backend strategy label as `[Naive Strategy | Guardrails passed]` appended to the response text, then parsed and replaced with a CSS-styled badge.** Two-step pipeline (`guarded_chat` -> `render_with_badge`) keeps the strategy info out of the model's prompt context (it can't be hallucinated) and lets the renderer convert it to HTML cleanly.

**Badge colors carry meaning:**
- Gray (#6B7280) = Naive
- Blue (#1F6FEB) = Intelligent
- Amber (#D97706) = Supervisor
- Purple (#7C3AED) = Multi-Agent
- Red (#DC2626) = Blocked

Consistent palette across sidebar example chips and chat response badges. Users learn to associate color with strategy.

**Sample queries are static HTML, not `gr.Examples`.** This is locked, do not regress: `gr.Examples` injects a hamburger toggle button that cannot be reliably hidden across Gradio versions, and its onclick-to-fill behavior is unreliable. Use pure HTML `<div class="ex-item">` cards instead. Users copy-paste; that is the agreed pattern.

**Do not target Gradio's internal textbox DOM with JS to auto-fill.** The `ChatInterface` takes ownership of the textbox React state and external JS pre-fills do not stick.

**Theme: `gr.themes.Soft`** with every token set for both light and dark variants. This forces a single light palette regardless of the user's OS theme, so the design looks consistent.

**`render_markdown=True, sanitize_html=False`** on `gr.Chatbot`. Without `sanitize_html=False`, the `<span class="badge">` HTML in responses gets stripped and you just see "Naive" as plain text.

**`share=True` on launch.** Generates a public Gradio share link that works outside Colab for the duration of the session. Useful for demos; not for production.

### The CSS structure (highlights)

The CSS file lives inline as `CUSTOM_CSS`. Three things to remember if you touch it:

1. **`#pv-chatbot *` blanket color rule kills badge text color.** Always pair it with `#pv-chatbot .badge { color: #fff !important; }` so the white text on colored badges survives. This is locked, do not regress.
2. **Sidebar column gets `elem_id="pv-sidebar-col"`** and CSS strips its top padding so it aligns flush with the chatbot top edge.
3. **`.pv-sidebar-card` is a shared class** so both the sample queries card and the drug list card render identically.

### Gotchas
- **`gr.ChatInterface` constructor needs the `chatbot` and `textbox` args** because we're providing custom-elem-id versions. Skip them and Gradio renders default unstyled widgets.
- **`asyncio.new_event_loop()` inside `guarded_chat`** is necessary because Gradio's chat callback is sync. Same pattern as `multi_agent_chat`.
- **Append the strategy tag to the response text, then regex it out** rather than rendering badges via Gradio components. Reason: Gradio chat messages are markdown strings; HTML inside markdown strings is the only reliable way to inject styled badges.
- **Light-mode lock.** Without setting both `*_fill` and `*_fill_dark` on the theme, Gradio flips to its dark palette when the user's OS is in dark mode and the navy header text becomes unreadable.
- **`demo.launch(share=True)` only**. Do not add `debug=True` to the launch line; it sometimes hangs the cell on Colab.

### To use this on a different domain
- Replace the **header title, tagline, and description card text** with your domain.
- Replace the **sample queries** in `EXAMPLES_HTML`. Keep four, one per strategy. Pick examples that genuinely route to that strategy (test in the notebook first).
- Replace the **`DRUG_LIST_HTML`** with whatever your domain's enumerable thing is: customer accounts, product SKUs, policy IDs, etc. Or drop it entirely.
- Keep the **badge color palette** consistent unless you have a brand reason to change. Users grok it faster when the colors are stable.
- Keep the **two-column layout** (scale=3 + scale=1). It works for most chatbots.

---

## 16. Rebuild checklist (use this on the next domain)

When you start a new project from scratch, walk this list in order. Every item maps to a phase above.

**Setup**
- [ ] Create Colab notebook. Add API keys to Secrets sidebar (`OPENAI_API_KEY`, plus `CO_API_KEY` if reranking).
- [ ] First cell: `userdata.get()` + Drive mount + basic imports.
- [ ] Second cell: `os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY`.
- [ ] Pip install cell with pinned packages. **Do not include `gradio`.**

**Ingestion**
- [ ] Identify your source files and the natural slices (sheets, tables, doc types).
- [ ] Build foreign-key lookup dicts and code-to-label maps.
- [ ] Write one ingestion block per slice. `page_content` is natural language; `metadata['doc_type']` matches the slice name.
- [ ] Cast every metadata value to `str / int / float / bool / None` explicitly.
- [ ] Run the sanity-check loop printing one sample per `doc_type`. Read each one out loud. Fix what doesn't sound right.

**Chunking + Vector store**
- [ ] Parent splitter (2000 / 200), child splitter (400 / 50). Build `child_to_parent` map.
- [ ] `OpenAIEmbeddings()`. Chroma persist directory. Embed **children**.
- [ ] Sanity check: print collection count + one sample embedding length.

**Retrieval enhancements**
- [ ] Wire `retrieve_with_expansion_and_rerank` with Cohere reranker on top_n=5.
- [ ] Query expansion LLM prompt: "Generate 3 different versions, one per line, no numbering."
- [ ] Smoke test it: print results for one query.

**LLM roles**
- [ ] Five named instances: `llm_naive`, `llm_context`, `llm_supervisor`, `llm_router`, `llm_guard`. Guard on mini, the rest on 4o or 4-turbo.

**Strategies (build one, test, then move on)**
- [ ] Strategy 1: Naive LCEL chain pointing at the enhanced retriever. Define `naive_chat`.
- [ ] Strategy 2: Three `@tool`s for search/extract/generate. Build `rag_context_agent`. Define `intelligent_chat`.
- [ ] Strategy 3: Three specialist tools + evaluate_answer. Build `supervisor_agent`. Define `supervisor_chat`.
- [ ] Strategy 4: Three `_ma`-suffixed specialist tools + synthesize_findings. Build 4 agents. Async orchestrator. Define `multi_agent_chat`.
- [ ] Sanity check: print "OK" for each of `chain, rag_context_agent, supervisor_chat, multi_agent_chat, llm_context`.

**Meta-Intelligent Router**
- [ ] `MetaIntelligentAgenticRAG` class: `analyze_query`, `_fallback`, `execute`, `enhance`, `run`.
- [ ] Routing prompt with **your** domain's example queries.
- [ ] Keyword fallback lists for **your** domain.
- [ ] Test all four routing paths.

**Guardrails**
- [ ] `GuardedRAG` class wrapping `MetaIntelligentAgenticRAG`.
- [ ] `blocked_topics`: domain-specific *behaviors* (diagnose me / prescribe me / give me legal advice / etc.), not domain nouns.
- [ ] Generic `injection_patterns`.
- [ ] On-topic LLM prompt with your domain's scope.
- [ ] `sensitive_fields` output scan.
- [ ] Fail open on the on-topic check.

**Gradio UI**
- [ ] `guarded_chat` returns response + `[Strategy | Guardrails passed]` tag.
- [ ] `render_with_badge` regex parses the tag into a colored HTML span.
- [ ] `chat_fn = lambda m, h: render_with_badge(guarded_chat(m, h))`.
- [ ] `gr.Blocks` layout: header, description, two-column row, footer.
- [ ] Custom CSS with badge palette + sidebar card class + light-mode lock.
- [ ] Sample queries as static HTML cards (no `gr.Examples`).
- [ ] `demo.launch(share=True)`.

**Final smoke test**
- [ ] One query per strategy. Confirm the badge matches what the router picked.
- [ ] One query that should be blocked. Confirm it is blocked at the input stage with the red badge.

---

## What I'd do differently next time

A few notes for future-me. None of these are bugs; they're choices worth re-examining when you scale.

- **Caching expanded queries**: query expansion adds latency on every request. A simple LRU cache keyed on the normalized query string would cut latency for repeat queries to zero.
- **Async-only stack**: the multi-agent strategy already runs async. The rest of the strategies are sync-only and wrapped in `loop.run_until_complete`. Making the whole pipeline natively async would simplify the Gradio integration and let the router parallelize the enhance step with the next user message in some patterns.
- **Per-doc_type rerankers**: Cohere rerank is one global model. For a domain where the "right" relevance signal differs by `doc_type` (e.g., dates matter for clinical notes, scores matter for signal pairs), a per-doc-type reranker or a metadata-aware filter would help.
- **Eval harness**: the system has no automated evaluation. A small set of ground-truth Q&A pairs + a comparison run across all four strategies + reranker on/off would tell you whether each enhancement is actually pulling its weight. For a course project it is fine to skip; for a productized chatbot it is the first thing to add.
- **Conversational memory**: the Naive chain hardcodes empty history. None of the strategies thread chat history through tool calls. For a true chatbot (not a Q&A tool) you'd need to plumb history into the router prompt and into each strategy's context.
- **Observability**: add structured logging at each stage (which strategy was picked, what the search returned, how the enhance pass changed the response). LangSmith plugs in cleanly here.

---

End of guide. Read this once, work through it once, and the next domain takes a fraction of the time to stand up.
