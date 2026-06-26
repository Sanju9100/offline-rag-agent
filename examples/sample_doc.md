# Retrieval-Augmented Generation, Fine-Tuning, and Agents: A Short Primer

## What RAG is

Retrieval-Augmented Generation (RAG) connects a language model to an external
knowledge source at query time. Instead of relying only on what the model
memorised during training, the system retrieves relevant passages from a
document store and places them in the prompt. The model then answers using that
retrieved context. This keeps answers grounded in specific, up-to-date sources
and makes it possible to cite where information came from.

## RAG versus fine-tuning

Fine-tuning changes the model's weights by training it further on new examples.
It is good at teaching a model a style, format, or skill, but it is a poor way
to inject frequently-changing facts: every update requires retraining, and the
model can still hallucinate details.

RAG, by contrast, changes what the model *sees* at inference time rather than
what it *knows*. It is cheaper to update (you just re-index documents), it lets
you cite sources, and it reduces hallucination on factual questions. Its main
weaknesses are retrieval quality (if the retriever fetches irrelevant passages,
the answer suffers) and latency (retrieval adds a step). In practice the two
techniques are complementary: fine-tune for behaviour and format, use RAG for
knowledge.

## Why chunking and overlap matter

Documents are split into smaller chunks before embedding because models and
retrievers work better with focused passages, and because returning a whole
document wastes the limited context window. Overlapping chunks slightly so that
ideas spanning a boundary are not cut in half improves retrieval recall at the
cost of storing a little redundant text.

## What an agent is

An agent is a language model placed in a loop where it can take actions, observe
results, and decide what to do next, rather than producing a single response.
A multi-agent system divides a task across several specialised agents — for
example a planner, a researcher, a writer, and a critic — that pass information
between each other. The benefit is separation of concerns and the ability to add
feedback loops, such as a critic reviewing a writer's draft. The cost is added
complexity, more model calls, and the risk of errors compounding across agents
if no agent checks the others' work.

## Running models locally

Tools such as Ollama let you run open-weight models on your own machine, which
keeps data private and removes per-token API costs. Local embedding models, such
as small sentence-transformer models from HuggingFace, can run on a CPU and are
sufficient for many retrieval tasks. The tradeoff is that local models are
usually smaller and less capable than the largest hosted models, so prompt
design and good retrieval matter even more.
