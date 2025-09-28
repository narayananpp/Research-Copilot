import json
import operator
from state import AgentState, research_expander_schema, related_works_agent_schema, novelty_analyzer_schema
from load_llm import load_llm
from langchain_core.messages import SystemMessage, AIMessage, get_buffer_string
from prompts import research_statement_expander_agent_prompt, related_works_agent_prompt, novelty_analyzer_prompt, doc_creator_prompt
from rag.rag import do_rag
from utils.tools.markdown_to_pdf import markdown_to_pdf

tools = [markdown_to_pdf]
tool_dict = {t.name: t for t in tools}

llm = load_llm()
llm = llm.bind_tools(tools)


def research_statement_expander_agent(state: AgentState) -> AgentState:
    """
    Takes the user's raw research ideas (as a Human or AI message) and expands them into a concise, well-formed research
    statement. The generated statement is phrased as a short paragraph suitable for use as a query in a RAG pipeline,
    enabling retrieval of relevant literature for related work exploration.

    :param state: Current state
    :return: Updated state with a structured research statement for downstream retrieval.
    """
    # state["related_works_agent_message"] = []  # clear existing messages to prevent history accumulation in case of loops in the workflow
    system_prompt = SystemMessage(content=research_statement_expander_agent_prompt)
    message = state["messages"][-1]  # The initial human input or the last appended AI message
    structured_output_llm = llm.with_structured_output(research_expander_schema)
    response = structured_output_llm.invoke(get_buffer_string(operator.add([system_prompt], [message])))
    return {
        "messages": [AIMessage(content=response.research_statement)],
        "research_gap_analyzer_message": [AIMessage(content=response.research_statement)],
        "related_works_agent_message": [],
        # "router": state.get("router", "brainstormer_agent"),
        "data": {
            "research_proposal": response.research_statement,
            "related_works": None,
            "novelty": None,
                 },
    }


def rag_agent(state: AgentState) -> AgentState:
    """
    Takes the research statement output from research_statement_expander_agent and retrieves top k searches from VDB

    :param state:
    :return:
    """
    rag_input = state["messages"][-1].content
    context, metadata = do_rag(rag_input)

    return {
        "messages": [AIMessage(content=context)],
        "research_gap_analyzer_message": [],
        "related_works_agent_message": [AIMessage(content=context)],
        # "router": state.get("router", "brainstormer_agent"),
        "data": {
            "research_proposal": state["data"]["research_proposal"],
            "related_works": None,
            "novelty": None,
        },
    }


def related_works_agent(state: AgentState) -> AgentState:
    """
    Accepts the research statement and the RAG chunks as input and creates a "related works" section
    :param state:
    :return:
    """
    structured_output_llm = llm.with_structured_output(related_works_agent_schema)
    context = state["related_works_agent_message"]
    system_prompt = SystemMessage(content=related_works_agent_prompt)
    response = structured_output_llm.invoke(get_buffer_string(operator.add([system_prompt], context)))

    return {
        "messages": [AIMessage(content=response.literature_review)],
        "research_gap_analyzer_message": [AIMessage(content=response.literature_review)],
        "related_works_agent_message": [],
        # "router": state.get("router", "brainstormer_agent"),
        "data": {
            "research_proposal": state["data"]["research_proposal"],
            "related_works": response.literature_review,
            "novelty": None,
        }
    }


def novelty_analyzer_agent(state: AgentState) -> AgentState:
    """
    Accepts the literature review and the research statement as input and creates a "novelty analysis" section
    :param state:
    :return:
    """
    system_prompt = SystemMessage(content=novelty_analyzer_prompt)
    context = state["research_gap_analyzer_message"]
    # print(type(get_buffer_string(operator.add([system_prompt], context))))
    print("\n\n-----LLM input buffer string-------\n\n ", get_buffer_string(operator.add([system_prompt], context)), "\n-----buffer string------\n")
    response = llm.invoke(get_buffer_string(operator.add([system_prompt], context)))
    print(response)
    json_output = json.loads(response.content)

    return {
        "messages": [AIMessage(content=json_output.get("think")), AIMessage(content=json_output.get("novelty"))],
        "research_gap_analyzer_message": [AIMessage(content=json_output.get("think")), AIMessage(content=json_output.get("novelty"))],
        "related_works_agent_message": [],
        # "router": state.get("router", "brainstormer_agent"),
        "data": {
            "research_proposal": state["data"]["research_proposal"],
            "related_works": state["data"]["related_works"],
            "novelty": json_output.get("novelty"),
        }
    }


def doc_creator_agent(state: AgentState) -> AgentState:
    """
    Accepts the related work and enchanced research statement as input and creates a markdown file
    :param state:
    :return:
    """
    related_works = AIMessage(content=state["data"]["related_works"])
    novelty = AIMessage(content=state["data"]["novelty"])
    research_proposal = AIMessage(content=state["data"]["research_proposal"])
    system_prompt = SystemMessage(content=doc_creator_prompt)

    response = llm.invoke(get_buffer_string([system_prompt, research_proposal, related_works, novelty]))
    print(response)
    if response.tool_calls:
        tool = response.tool_calls[0]["name"]
        args = response.tool_calls[0]["args"]
        print("---tool---", tool)
        print("---args---", args)
        output = tool_dict[tool].invoke(args)
        print(output)

    return {
        "messages": [AIMessage(content=response)],
        "research_gap_analyzer_message": [AIMessage(content=response)],
        "related_works_agent_message": [],
        # "router": state.get("router", "brainstormer_agent"),
        "data": {
            "research_proposal": state["data"]["research_proposal"],
            "related_works": state["data"]["related_works"],
            "novelty": state["data"]["novelty"],
        }
    }


