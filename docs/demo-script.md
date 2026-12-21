# Two-minute KnowledgeOps demo

Before recording, start Ollama and KnowledgeOps. Sign in to a disposable account and keep `demo/data/tickets.csv` and `demo/data/sla-policy.txt` ready. Warm indexing once to populate the embedding cache.

| Time | Action and narration |
|---|---|
| 0:00–0:20 | Open **Chat**. “Finding a specific fact across private files takes time. KnowledgeOps keeps those files in a private workspace and shows the evidence behind an answer.” |
| 0:20–0:45 | Open **Documents**, upload both files, and show completed indexing. Open **tickets.csv** and point out the preview. “Uploads are parsed and indexed in the background. Here I can check what the app extracted.” |
| 0:45–1:10 | Select **Documents** in Chat and ask “What is elapsed_minutes for T-101 in the table?” Open the citation for **tickets.csv** and show the row with **51**. “For this exact table lookup, the answer points to the underlying row.” |
| 1:10–1:35 | Expand **Route and evidence** and refresh to show the saved conversation. “LangGraph routes requests to the workspace, general knowledge, or opt-in web search. Text retrieval combines FAISS and BM25, with reranking as needed. When evidence is weak, the workflow can retry within a budget or abstain.” |
| 1:35–2:00 | Show the README benchmark. “On fifteen fixed document tasks, Adaptive RAG passed eleven versus six for dense RAG. It routed all thirty cases correctly and abstained on all five unsupported document questions. This is a small controlled benchmark, and the local model can still time out.” |
