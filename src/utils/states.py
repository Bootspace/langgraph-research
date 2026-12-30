from typing import TypedDict, NotRequired, Optional, List, Annotated
from utils.objects import Analyst
from langgraph.graph import MessagesState
import operator

class GenerateAnalysytsState(TypedDict):
    topic: str
    max_analysts: int # Number of analysts
    human_analyst_feedback: NotRequired[Optional[str]] # Whether to include human analyst feedback in the analysis
    analysts: NotRequired[List[Analyst]] # List of analysts to be generated

class InterviewState(MessagesState):
    max_num_turns: int # number of turns of conversation
    context: Annotated[list, operator.add] # Source of docs
    analyst: Analyst # my analyst
    interview: str # interview transcript
    sections: list # final key we duplicate in outer state for send()

class ResearchGraphState(MessagesState):
    topic: str # Research topic
    max_analysts: int # number of analysts
    human_analyst_feedback: NotRequired[Optional[str]] # Human feedback
    analysts: List[Analyst] # Analyst asking questions
    sections: Annotated[list, operator.add] # send() API Key
    introduction: str # Introduction for the final report
    content: str # content for the final report
    conclusion: str # conclusion for the final report
    final_report: str 