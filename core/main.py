from langgraph.graph import StateGraph, START, END
from state import AgentState
from agents import related_works_agent, research_statement_expander_agent, rag_agent, novelty_analyzer_agent, doc_creator_agent
from langchain_core.messages import HumanMessage


graph = StateGraph(AgentState)
graph.add_node("research_statement_expander_agent", research_statement_expander_agent)
graph.add_node("related_works_agent", related_works_agent)
graph.add_node("rag_agent", rag_agent)
graph.add_node("novelty_analyzer_agent", novelty_analyzer_agent)
graph.add_node("doc_creator_agent", doc_creator_agent)

graph.add_edge(START, "research_statement_expander_agent")
graph.add_edge("research_statement_expander_agent", "rag_agent")
graph.add_edge("rag_agent", "related_works_agent")
graph.add_edge("related_works_agent", "novelty_analyzer_agent")
graph.add_edge("novelty_analyzer_agent", "doc_creator_agent")
graph.add_edge("doc_creator_agent", END)

app = graph.compile()

with open("graph.png", "wb") as f:
    f.write(app.get_graph().draw_mermaid_png())

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()


user_input = HumanMessage(content="I wanna build a robot agnostic generalizable framework that can generalize across a range of embodiments and tasks")

inputs = {
    "messages": [user_input],
    "research_gap_analyzer_message": [],
    "related_works_agent_message": [],
    "router": "brainstormer_agent",
}

print_stream(app.stream(inputs, stream_mode="values"))


