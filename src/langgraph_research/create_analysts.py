from utils.nodes import create_analyst, human_feedback
from langgraph.graph import START, END, StateGraph
from utils.states import GenerateAnalysytsState
from dotenv import load_dotenv
from utils.edges import should_continue

load_dotenv()

# Creating our graph 
# GenerateAnalystsState state
# nodes create_analysts
# edges no need simple

builder = StateGraph(GenerateAnalysytsState)

builder.add_node("create_analysts", create_analyst)
builder.add_node("human_feedback", human_feedback)

builder.add_edge(START, "create_analysts")
builder.add_edge("create_analysts", "human_feedback")
builder.add_conditional_edges("human_feedback", should_continue)

graph = builder.compile()