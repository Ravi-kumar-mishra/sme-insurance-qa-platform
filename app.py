
from __future__ import annotations

import sys
from .graph import graph

def main() -> None:
    query = sys.argv[1] if len(sys.argv) > 1 else "台風の被害は補償されますか?"
    
    # Invoke the compiled LangGraph state graph
    result = graph.invoke({"query": query, "iterations": 0})
    
    print(f"\nUSER: {query}\n")
    print("BOT:", result.get("final_answer", ""))

if __name__ == "__main__":
    main()