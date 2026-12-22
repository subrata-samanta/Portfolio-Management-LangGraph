# AI portfolio management with LangGraph

A LangGraph workflow that builds a stock, bond and gold portfolio from a plain-English request such as "medium risk, at most 25% tech, at least 20% safe-haven assets, 5-year horizon".

## How it works

1. An LLM turns the request into constraints.
2. The workflow pulls prices from Yahoo Finance and economic indicators from FRED.
3. The LLM assesses risk from volatility and the economic data, and sets minimum bond and gold allocations.
4. PyPortfolioOpt computes the weights under those constraints.
5. The LLM writes a report covering the allocation, stress scenarios and rebalancing.

The portfolio covers 13 symbols: ten US stocks (AAPL, MSFT, GOOG, AMZN, TSLA, JNJ, PG, V, MA, NVDA), gold (GLD) and two bond ETFs (TLT, BND). Assets and their risk factors are stored in a Neo4j knowledge graph.

## Run it

```bash
git clone https://github.com/subrata-samanta/Portfolio-Management-LangGraph.git
cd Portfolio-Management-LangGraph
pip install -r requirements.txt langgraph langchain-groq langchain-openai python-dotenv
```

Create a `.env` file:

```bash
GROQ_API_KEY=
FRED_API_KEY=
NEO4J_URI=
NEO4J_USERNAME=
NEO4J_PASSWORD=
```

```bash
python app_1.py
```

`exp.ipynb` and `exp_v1.ipynb` hold the experiments behind it. `app.py` is an earlier Azure OpenAI version.

This is a learning project, not investment advice.

## Related projects

- [Langgraph_AML_Detection](https://github.com/subrata-samanta/Langgraph_AML_Detection): anti-money-laundering workflow in LangGraph
- [Hybrid-Graph-RAG-Financial-Analyser](https://github.com/subrata-samanta/Hybrid-Graph-RAG-Financial-Analyser): Neo4j knowledge graph plus vector search over an annual report
- [Adaptive-RAG](https://github.com/subrata-samanta/Adaptive-RAG): LangGraph agent that routes each question to a vector store or web search
