from dotenv import load_dotenv
from .states import GenerateAnalysytsState, InterviewState, ResearchGraphState
from .models import llm
from .objects import Analyst, Perspectives, SearchQuery
from .prompts import analyst_instructions, question_instructions, search_instructions,  answer_instructions, section_writer_instructions, report_writer_instructions, intro_conclusion_instructions
from langchain.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from langchain_tavily import TavilySearch
from langchain_core.messages import get_buffer_string
import re

load_dotenv()  # Load environment variables from .env file  



# nodes
def create_analyst(state: GenerateAnalysytsState):
    """ Create analysts"""

    topic = state["topic"]
    max_analysts = state["max_analysts"]
    human_analyst_feedback = state.get("human_analyst_feedback", "")

    # Enforce Structured output
    structured_llm = llm.with_structured_output(Perspectives)

    # System Message
    system_message = analyst_instructions.format(topic=topic, human_analyst_feedback=human_analyst_feedback, max_analysts=max_analysts)

    #Generate questions
    analysts = structured_llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content = "Please generate the set of analysts")])

    return { "analysts": analysts.analysts }

def human_feedback(state: GenerateAnalysytsState):
    """This is where the human gives feedback about the analysts given"""

    feedback = interrupt({
        "question": "Are these analysts okay for you?",
        "analysts":[
            analyst.model_dump() if hasattr(analyst, "model_dump") else analyst for analyst in state.get("analysts", [])
        ],
        "instruction":"Return feedback to regenerate analysts" "or return empty/perfect/continue/okay to approve and continue the graph"
    })

    if feedback is None:
        return { "human_analyst_feedback": None }

    if isinstance(feedback, str):
        feedback = feedback.strip()

        if feedback == "":
            return { "human_analyst_feedback": None }

        if feedback.lower() in {"perfect", "okay", "continue", "yes"}:
            return { "human_analyst_feedback": None }

        return {"human_analyst_feedback": feedback} 
    
    return {"human_analyst_feedback": None} 

def generate_question(state: InterviewState):
    """Node to generate question"""

    # get state Analyst
    analyst = state["analyst"]
    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    messages = state["messages"]
    system_message = question_instructions.format(goals=analyst.persona )
    question = llm.invoke([SystemMessage(content=system_message)] + messages)

    return { "messages": [question]}

def search_web(state: InterviewState):
    """Retrieve docs from the web"""

    # search query
    structured_llm = llm.with_structured_output(SearchQuery)

    # search Instruction
    search_instruction_system_message = SystemMessage(content=search_instructions)

    search_query = structured_llm.invoke([search_instruction_system_message] + state["messages"])
    tavily_search = TavilySearch(max_results=3)

    # search
    data = tavily_search.invoke({"query":search_query.search_query})
    search_docs = data.get("results", data)

    # format
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document href="{doc["url"]}"/>\n{doc["content"]}\n</Document>' for doc in search_docs
        ]
    )

    return { "context": [formatted_search_docs]}

def search_web2(state: InterviewState):
    """Retrieve docs from the web"""

    # search query
    structured_llm = llm.with_structured_output(SearchQuery)

    # search Instruction
    search_instruction_system_message = SystemMessage(content=search_instructions)

    search_query = structured_llm.invoke([search_instruction_system_message] + state["messages"])
    tavily_search = TavilySearch(max_results=3)

    # search
    data = tavily_search.invoke({"query":search_query.search_query})
    search_docs = data.get("results", data)

    # format
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document href="{doc["url"]}"/>\n{doc["content"]}\n</Document>' for doc in search_docs
        ]
    )

    return { "context": [formatted_search_docs]}

def generate_answer(state: InterviewState):
    """Node to answer question"""

    # get state
    analyst = state["analyst"]
    messages = state["messages"]
    context = state["context"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # answer question
    system_message = answer_instructions.format(goals = analyst.persona, context=context)
    answer = llm.invoke([ SystemMessage(content = system_message)] + messages)

    # name the message as coming from the expert
    answer.name = "expert"

    # append to the state
    return { "messages": [answer]}

def save_interview(state: InterviewState):
    """save interview"""
    messages = state["messages"]
    interview = get_buffer_string(messages)

    return { "interview": interview }

def write_section(state: InterviewState):
    """Node to answer a question"""
    interview = state.get("interview", "")
    context = state.get("context", [])
    analyst = state["analyst"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    system_message = section_writer_instructions.format(focus=analyst.description)
    prompt = (
        f"Interview transcript:\n{interview}\n\n"
        f"Sources/context (cite only exact URLs present here; do not invent 'Source 1'):\n{context}"
    )
    section = llm.invoke(
        [SystemMessage(content=system_message), HumanMessage(content=prompt)]
    )

    return {"section": [section.content]}

def write_report(state: ResearchGraphState):
    # full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])


    # Summarize the sections into a final report
    system_message = report_writer_instructions.format(topic=topic, context=formatted_str_sections)

    report= llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content=f'write a report based upon these memos.')])

    return {"content": report.content}

def write_introduction(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])
    
    # Summarize the sections into a final report
    
    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)    
    intro = llm.invoke([instructions]+[HumanMessage(content=f"Write the report introduction")]) 
    return {"introduction": intro.content}

def write_conclusion(state: ResearchGraphState):

    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])
    
    # Summarize the sections into a final report
    
    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)    
    conclusion = llm.invoke([instructions]+[HumanMessage(content=f"Write the report conclusion")]) 
    return {"conclusion": conclusion.content}


def finalize_report(state: ResearchGraphState):
    """Combine introduction, content, conclusion, and sources into final_report."""
    content = state.get("content", "")
    introduction = state.get("introduction", "")
    conclusion = state.get("conclusion", "")

    content = re.sub(r"^##\s+Insights\s*", "", content)

    match = re.search(r"(?:^|\n)##\s+Sources\s*\n+(.*)$", content, flags=re.DOTALL)
    if match:
        sources = match.group(1).strip()
        content = content[: match.start()].strip()
    else:
        sources = None

    parts = [p for p in (introduction, content, conclusion) if p]
    final_report = "\n\n---\n\n".join(parts)

    if sources:
        final_report += f"\n\n## Sources\n{sources}"

    return {"final_report": final_report}
