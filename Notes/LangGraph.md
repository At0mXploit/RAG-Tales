---
tags:
---
# LangGraph Complete Guide

## Table of Contents

1. [Introduction to LangGraph](#1-introduction-to-langgraph)
2. [Core Concepts](#2-core-concepts)
3. [State Management](#3-state-management)
4. [Nodes](#4-nodes)
5. [Edges](#5-edges)
6. [Conditional Edges](#6-conditional-edges)
7. [Checkpointing & Persistence](#7-checkpointing--persistence)
8. [Human-in-the-Loop](#8-human-in-the-loop)
9. [Subgraphs](#9-subgraphs)
10. [Error Handling](#10-error-handling)
11. [Streaming](#11-streaming)
12. [Multi-Agent Systems](#12-multi-agent-systems)
13. [Agent Architectures](#13-agent-architectures)
14. [Real-World Examples](#14-real-world-examples)
15. [Best Practices](#15-best-practices)
16. [Advanced Patterns](#16-advanced-patterns)
# 1. Introduction to LangGraph
### What is LangGraph?

**LangGraph** is a library built on top of LangChain for building **stateful, multi-actor applications** with LLMs. It extends LangChain Expression Language with the ability to coordinate multiple chains (or actors) across multiple steps of computation in a **cyclic manner**.
### Why LangGraph?

**Traditional LangChain Limitations:**

- Linear chain execution (A → B → C)
- No cycles or loops
- Limited state management
- Difficult to implement complex agent behaviors
**LangGraph Advantages:**

- **Cyclic workflows**: Agents can loop and iterate
- **Stateful execution**: Maintain state across steps
- **Multi-agent coordination**: Multiple agents working together
- **Human-in-the-loop**: Pause for human input
- **Persistence**: Save and resume workflows
- **Debugging**: Better visibility into agent decisions
### Key Use Cases

1. **Complex Agent Workflows**: Multi-step reasoning with tools
2. **Multi-Agent Systems**: Multiple specialized agents collaborating
3. **Human-in-the-Loop Applications**: Requiring human approval/input
4. **Iterative Refinement**: Generating, reviewing, and improving outputs
5. **Conversational AI**: Maintaining context across turns
6. **Workflow Automation**: Complex business processes
### Installation

```bash
pip install langgraph
pip install langchain langchain-openai
```
### Basic Imports

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
from langchain_openai import ChatOpenAI
import operator
```

## 2. Core Concepts

### Graph-Based Execution

LangGraph models workflows as **directed graphs**:

- **Nodes**: Units of computation (functions, LLM calls)
- **Edges**: Connections between nodes (control flow)
- **State**: Data passed between nodes
### Basic Graph Structure

```
    START
      ↓
   [Node A]
      ↓
   [Node B]
      ↓
   [Node C]
      ↓
     END
```
### First LangGraph Example

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

# 1. Define State
class GraphState(TypedDict):
    messages: list[str]
    count: int

# 2. Define Nodes
def node_1(state: GraphState) -> GraphState:
    print("---Node 1---")
    return {
        "messages": state["messages"] + ["Node 1 processed"],
        "count": state["count"] + 1
    }

def node_2(state: GraphState) -> GraphState:
    print("---Node 2---")
    return {
        "messages": state["messages"] + ["Node 2 processed"],
        "count": state["count"] + 1
    }

# 3. Build Graph
workflow = StateGraph(GraphState)

# Add nodes
workflow.add_node("node_1", node_1)
workflow.add_node("node_2", node_2)

# Add edges
workflow.set_entry_point("node_1")
workflow.add_edge("node_1", "node_2")
workflow.add_edge("node_2", END)

# 4. Compile
app = workflow.compile()

# 5. Run
initial_state = {
    "messages": ["Start"],
    "count": 0
}

result = app.invoke(initial_state)
print(result)
# Output: {'messages': ['Start', 'Node 1 processed', 'Node 2 processed'], 'count': 2}
```
## 3. State Management
### What is State?

**State** is the data structure that flows through the graph. Each node receives the current state, processes it, and returns updated state.
### State Types

#### 1. TypedDict State (Simple)

```python
from typing import TypedDict

class SimpleState(TypedDict):
    input: str
    output: str
    counter: int

def process_node(state: SimpleState) -> SimpleState:
    return {
        "input": state["input"],
        "output": f"Processed: {state['input']}",
        "counter": state["counter"] + 1
    }
```
#### 2. Annotated State (Advanced)

```python
from typing import TypedDict, Annotated
import operator

class AnnotatedState(TypedDict):
    messages: Annotated[list[str], operator.add]  # Accumulate messages
    count: Annotated[int, operator.add]  # Sum counts
    status: str  # Replace status

def node_a(state: AnnotatedState) -> AnnotatedState:
    return {
        "messages": ["Message from Node A"],  # Appends to existing
        "count": 1,  # Adds to existing
        "status": "processed_by_a"  # Replaces
    }

def node_b(state: AnnotatedState) -> AnnotatedState:
    return {
        "messages": ["Message from Node B"],  # Appends
        "count": 1,  # Adds
        "status": "processed_by_b"  # Replaces
    }

# If initial state has messages=["Start"], count=0
# After node_a: messages=["Start", "Message from Node A"], count=1
# After node_b: messages=["Start", "Message from Node A", "Message from Node B"], count=2
```
#### 3. Custom Reducers

```python
from typing import TypedDict, Annotated

def merge_dicts(left: dict, right: dict) -> dict:
    """Custom reducer to merge dictionaries"""
    return {**left, **right}

class CustomState(TypedDict):
    data: Annotated[dict, merge_dicts]
    items: Annotated[list, operator.add]

def node_with_custom_reducer(state: CustomState):
    return {
        "data": {"new_key": "new_value"},
        "items": ["new_item"]
    }
```
### State Best Practices

```python
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    # Use Annotated with operator.add for lists that should accumulate
    messages: Annotated[Sequence[BaseMessage], operator.add]
    
    # Use Annotated with operator.add for counters
    iteration_count: Annotated[int, operator.add]
    
    # Plain types for values that should be replaced
    current_step: str
    
    # Optional fields
    intermediate_results: list[str]
    
    # Metadata
    user_id: str
    session_id: str
```
## 4. Nodes

### What are Nodes?

**Nodes** are functions that:

1. Receive the current state
2. Perform computation (call LLM, use tool, process data)
3. Return updated state
### Node Types

#### 1. Simple Function Nodes

```python
def simple_node(state: GraphState) -> GraphState:
    """Process and return state"""
    result = some_processing(state["input"])
    return {"output": result}
```
#### 2. LLM Nodes

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

def llm_node(state: GraphState) -> GraphState:
    llm = ChatOpenAI(model="gpt-4")
    response = llm.invoke([HumanMessage(content=state["input"])])
    return {"output": response.content}
```
#### 3. Tool-Using Nodes

```python
from langchain.tools import DuckDuckGoSearchRun

def search_node(state: GraphState) -> GraphState:
    search = DuckDuckGoSearchRun()
    query = state["query"]
    results = search.run(query)
    return {
        "search_results": results,
        "status": "search_complete"
    }
```
#### 4. Async Nodes

```python
async def async_node(state: GraphState) -> GraphState:
    result = await some_async_operation(state["input"])
    return {"output": result}

# Use with async graph
result = await app.ainvoke(initial_state)
```
### Node Patterns

#### Pattern 1: Agent Node

```python
from langchain.agents import create_openai_functions_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

def agent_node(state: GraphState) -> GraphState:
    """Node that runs an agent with tools"""
    
    # Create agent
    llm = ChatOpenAI(model="gpt-4")
    tools = [search_tool, calculator_tool]
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant"),
        ("human", "{input}"),
    ])
    
    agent = create_openai_functions_agent(llm, tools, prompt)
    
    # Execute agent
    result = agent.invoke({"input": state["input"]})
    
    return {
        "messages": state["messages"] + [result["output"]],
        "agent_outcome": result
    }
```
#### Pattern 2: Validation Node

```python
def validation_node(state: GraphState) -> GraphState:
    """Validate output quality"""
    
    output = state["output"]
    
    # Validation logic
    is_valid = len(output) > 10 and "error" not in output.lower()
    
    return {
        "output": output,
        "is_valid": is_valid,
        "validation_message": "Valid" if is_valid else "Invalid output"
    }
```
#### Pattern 3: Data Processing Node

```python
def data_processing_node(state: GraphState) -> GraphState:
    """Process and transform data"""
    
    raw_data = state["raw_data"]
    
    # Process data
    processed = [item.strip().lower() for item in raw_data]
    
    # Aggregate
    summary = {
        "total_items": len(processed),
        "unique_items": len(set(processed))
    }
    
    return {
        "processed_data": processed,
        "summary": summary
    }
```
## 5. Edges

### What are Edges?

**Edges** define the flow between nodes. They determine which node runs after the current node completes.
### Edge Types

#### 1. Simple Edges

Fixed connections between nodes.

```python
workflow = StateGraph(GraphState)

workflow.add_node("node_a", node_a)
workflow.add_node("node_b", node_b)
workflow.add_node("node_c", node_c)

# Simple edges: A → B → C
workflow.add_edge("node_a", "node_b")
workflow.add_edge("node_b", "node_c")
workflow.add_edge("node_c", END)
```
#### 2. Entry Point

Where the graph starts.

```python
workflow.set_entry_point("node_a")

# Alternative: use START
from langgraph.graph import START
workflow.add_edge(START, "node_a")
```
#### 3. Multiple Edges from One Node

```python
# This is NOT allowed with simple edges:
# workflow.add_edge("node_a", "node_b")
# workflow.add_edge("node_a", "node_c")  # ERROR!

# Use conditional edges instead (see next section)
```
## 6. Conditional Edges

### What are Conditional Edges?

**Conditional edges** allow dynamic routing based on the state. The graph can make decisions about which node to execute next.
### Basic Conditional Edge

```python
def should_continue(state: GraphState) -> str:
    """Routing function - returns next node name"""
    if state["count"] < 3:
        return "process_more"
    else:
        return "finish"

workflow = StateGraph(GraphState)

workflow.add_node("process_more", process_node)
workflow.add_node("finish", finish_node)

# Add conditional edge
workflow.add_conditional_edges(
    "process_more",  # From this node
    should_continue,  # Routing function
    {
        "process_more": "process_more",  # Loop back
        "finish": "finish"  # Go to finish
    }
)
```
### Conditional Edge Patterns

#### Pattern 1: Agent Decision Loop

```python
from typing import Literal

def should_continue_agent(state: AgentState) -> Literal["continue", "end"]:
    """Decide if agent should continue or end"""
    
    messages = state["messages"]
    last_message = messages[-1]
    
    # If agent used a tool, continue
    if last_message.tool_calls:
        return "continue"
    
    # If agent provided final answer, end
    return "end"

workflow.add_conditional_edges(
    "agent",
    should_continue_agent,
    {
        "continue": "tools",
        "end": END
    }
)
```
#### Pattern 2: Quality Check Routing

```python
def route_based_on_quality(state: GraphState) -> str:
    """Route based on output quality"""
    
    quality_score = state["quality_score"]
    
    if quality_score > 0.8:
        return "accept"
    elif quality_score > 0.5:
        return "improve"
    else:
        return "regenerate"

workflow.add_conditional_edges(
    "generate",
    route_based_on_quality,
    {
        "accept": "finalize",
        "improve": "improve_output",
        "regenerate": "generate"  # Loop back
    }
)
```
#### Pattern 3: Multi-Agent Routing

```python
def route_to_specialist(state: GraphState) -> str:
    """Route to appropriate specialist agent"""
    
    query_type = classify_query(state["query"])
    
    routing = {
        "technical": "tech_agent",
        "sales": "sales_agent",
        "support": "support_agent",
        "general": "general_agent"
    }
    
    return routing.get(query_type, "general_agent")

workflow.add_conditional_edges(
    "classifier",
    route_to_specialist,
    {
        "tech_agent": "tech_agent",
        "sales_agent": "sales_agent",
        "support_agent": "support_agent",
        "general_agent": "general_agent"
    }
)
```
### Complete Conditional Edge Example

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

class State(TypedDict):
    input: str
    output: str
    attempts: int
    success: bool

def generate(state: State) -> State:
    """Generate output"""
    print(f"Attempt {state['attempts'] + 1}")
    output = f"Generated output for: {state['input']}"
    return {
        "output": output,
        "attempts": state["attempts"] + 1,
        "success": len(output) > 20
    }

def improve(state: State) -> State:
    """Improve output"""
    print("Improving output...")
    improved = state["output"] + " (improved)"
    return {
        "output": improved,
        "success": True
    }

def route(state: State) -> Literal["improve", "end"]:
    """Decide next step"""
    if state["success"]:
        return "end"
    elif state["attempts"] < 3:
        return "improve"
    else:
        return "end"

# Build graph
workflow = StateGraph(State)
workflow.add_node("generate", generate)
workflow.add_node("improve", improve)

workflow.set_entry_point("generate")

workflow.add_conditional_edges(
    "generate",
    route,
    {
        "improve": "improve",
        "end": END
    }
)

workflow.add_edge("improve", "generate")

app = workflow.compile()

# Test
result = app.invoke({
    "input": "Test",
    "output": "",
    "attempts": 0,
    "success": False
})

print(result)
```
## 7. Checkpointing & Persistence

### What is Checkpointing?

**Checkpointing** allows you to:

1. Save the state at each step
2. Resume execution from any point
3. Time-travel through execution
4. Implement human-in-the-loop
### Memory Saver (In-Memory Checkpointing)

```python
from langgraph.checkpoint.memory import MemorySaver

# Create checkpointer
memory = MemorySaver()

# Compile with checkpointing
app = workflow.compile(checkpointer=memory)

# Use with thread ID
config = {"configurable": {"thread_id": "conversation_1"}}

# First call
result1 = app.invoke({"input": "Hello"}, config)

# Continue conversation (uses saved state)
result2 = app.invoke({"input": "What did I just say?"}, config)

# Different thread (separate state)
config2 = {"configurable": {"thread_id": "conversation_2"}}
result3 = app.invoke({"input": "Hi"}, config2)
```
### SQLite Checkpointing (Persistent)

```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Persistent storage
checkpointer = SqliteSaver.from_conn_string("checkpoints.db")

app = workflow.compile(checkpointer=checkpointer)

# Use same as MemorySaver
config = {"configurable": {"thread_id": "user_123"}}
result = app.invoke({"input": "Hello"}, config)
```
### Getting Checkpoint History

```python
# Get all checkpoints for a thread
config = {"configurable": {"thread_id": "conversation_1"}}

for checkpoint in app.get_state_history(config):
    print(f"Step: {checkpoint.metadata.get('step')}")
    print(f"State: {checkpoint.values}")
    print("---")
```
### Resume from Checkpoint

```python
# Get current state
current_state = app.get_state(config)
print("Current state:", current_state.values)

# Get specific checkpoint
checkpoints = list(app.get_state_history(config))
old_checkpoint = checkpoints[2]  # 3rd checkpoint

# Resume from that checkpoint
result = app.invoke(None, {
    "configurable": {
        "thread_id": "conversation_1",
        "checkpoint_id": old_checkpoint.id
    }
})
```
### Update State

```python
# Get current state
current_state = app.get_state(config)

# Update state manually
app.update_state(
    config,
    {"messages": current_state.values["messages"] + ["Manual message"]}
)

# Continue from updated state
result = app.invoke({"input": "Continue"}, config)
```
## 8. Human-in-the-Loop

### What is Human-in-the-Loop?

**Human-in-the-loop** (HITL) allows humans to:

1. Approve/reject agent actions
2. Provide input mid-execution
3. Override agent decisions
4. Guide the workflow
### Interrupt Before Node

```python
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(State)
workflow.add_node("analyze", analyze_node)
workflow.add_node("execute", execute_node)

# Compile with interrupt before execute
app = workflow.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["execute"]  # Pause before this node
)

config = {"configurable": {"thread_id": "hitl_1"}}

# First call - runs until interrupt
result = app.invoke({"input": "Delete all data"}, config)

# Check what's about to execute
state = app.get_state(config)
print("Next node:", state.next)
print("Current state:", state.values)

# Human reviews and approves
if human_approves():
    # Continue execution
    result = app.invoke(None, config)
else:
    # Cancel or modify
    print("Operation cancelled")
```
### Interrupt After Node

```python
app = workflow.compile(
    checkpointer=MemorySaver(),
    interrupt_after=["generate"]  # Pause after this node
)

# Run until interrupt
result = app.invoke({"input": "Generate report"}, config)

# Human reviews output
state = app.get_state(config)
generated_output = state.values["output"]

# Human can modify
if needs_improvement:
    # Update state
    app.update_state(config, {"output": improved_output})

# Continue
result = app.invoke(None, config)
```
### Human Input Node

```python
def human_input_node(state: State) -> State:
    """Pause and wait for human input"""
    print(f"Agent suggests: {state['suggestion']}")
    
    # In production, this would come from UI/API
    human_response = input("Your decision (approve/reject/modify): ")
    
    if human_response == "approve":
        return {"approved": True}
    elif human_response == "modify":
        modified = input("Enter modified version: ")
        return {"suggestion": modified, "approved": True}
    else:
        return {"approved": False}

workflow.add_node("human_review", human_input_node)
```
### Complete HITL Example

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

class HITLState(TypedDict):
    query: str
    plan: str
    approved: bool
    result: str

def plan_node(state: HITLState) -> HITLState:
    """Agent creates a plan"""
    plan = f"Plan to handle: {state['query']}"
    return {"plan": plan}

def execute_node(state: HITLState) -> HITLState:
    """Execute the approved plan"""
    result = f"Executed: {state['plan']}"
    return {"result": result}

# Build graph
workflow = StateGraph(HITLState)
workflow.add_node("plan", plan_node)
workflow.add_node("execute", execute_node)

workflow.set_entry_point("plan")
workflow.add_edge("plan", "execute")
workflow.add_edge("execute", END)

# Compile with interrupt
app = workflow.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["execute"]
)

config = {"configurable": {"thread_id": "hitl_demo"}}

# Step 1: Run until interrupt
result = app.invoke({"query": "Process customer data", "approved": False}, config)

# Step 2: Human reviews
state = app.get_state(config)
print("Proposed plan:", state.values["plan"])
print("Next node:", state.next)

# Step 3: Human approves
approval = input("Approve? (y/n): ")
if approval.lower() == 'y':
    app.update_state(config, {"approved": True})
    result = app.invoke(None, config)
    print("Final result:", result["result"])
else:
    print("Plan rejected")
```
## 9. Subgraphs

### What are Subgraphs?

**Subgraphs** allow you to:

1. Encapsulate complex logic
2. Create reusable components
3. Build hierarchical workflows
4. Improve modularity
### Basic Subgraph

```python
from langgraph.graph import StateGraph, END

# Define subgraph state
class SubgraphState(TypedDict):
    input: str
    output: str

# Create subgraph
def create_subgraph():
    subgraph = StateGraph(SubgraphState)
    
    def sub_node_1(state):
        return {"output": f"Sub1: {state['input']}"}
    
    def sub_node_2(state):
        return {"output": f"Sub2: {state['output']}"}
    
    subgraph.add_node("sub1", sub_node_1)
    subgraph.add_node("sub2", sub_node_2)
    subgraph.set_entry_point("sub1")
    subgraph.add_edge("sub1", "sub2")
    subgraph.add_edge("sub2", END)
    
    return subgraph.compile()

# Main graph
class MainState(TypedDict):
    data: str
    result: str

workflow = StateGraph(MainState)

# Add subgraph as a node
sub_app = create_subgraph()

def run_subgraph(state: MainState) -> MainState:
    """Run subgraph and return results"""
    sub_result = sub_app.invoke({"input": state["data"]})
    return {"result": sub_result["output"]}

workflow.add_node("subgraph", run_subgraph)
workflow.set_entry_point("subgraph")
workflow.add_edge("subgraph", END)

app = workflow.compile()
```
### Nested Subgraphs

```python
# Level 2 subgraph (deepest)
def create_leaf_subgraph():
    graph = StateGraph(State)
    graph.add_node("leaf", lambda s: {"output": "leaf result"})
    graph.set_entry_point("leaf")
    graph.add_edge("leaf", END)
    return graph.compile()

# Level 1 subgraph (contains leaf)
def create_branch_subgraph():
    leaf_app = create_leaf_subgraph()
    
    graph = StateGraph(State)
    
    def call_leaf(state):
        result = leaf_app.invoke(state)
        return {"output": f"branch + {result['output']}"}
    
    graph.add_node("branch", call_leaf)
    graph.set_entry_point("branch")
    graph.add_edge("branch", END)
    return graph.compile()

# Level 0 (main graph)
def create_main_graph():
    branch_app = create_branch_subgraph()
    
    graph = StateGraph(State)
    
    def call_branch(state):
        result = branch_app.invoke(state)
        return {"output": f"main + {result['output']}"}
    
    graph.add_node("main", call_branch)
    graph.set_entry_point("main")
    graph.add_edge("main", END)
    return graph.compile()

app = create_main_graph()
result = app.invoke({"input": "test"})
# Result: "main + branch + leaf result"
```
### Subgraph Communication Pattern

```python
class SharedState(TypedDict):
    query: str
    research_results: list[str]
    analysis_results: dict
    final_answer: str

# Research subgraph
def create_research_subgraph():
    class ResearchState(TypedDict):
        query: str
        sources: list[str]
        findings: list[str]
    
    graph = StateGraph(ResearchState)
    
    def gather_sources(state):
        return {"sources": ["source1", "source2"]}
    
    def extract_findings(state):
        findings = [f"Finding from {s}" for s in state["sources"]]
        return {"findings": findings}
    
    graph.add_node("gather", gather_sources)
    graph.add_node("extract", extract_findings)
    graph.set_entry_point("gather")
    graph.add_edge("gather", "extract")
    graph.add_edge("extract", END)
    
    return graph.compile()

# Analysis subgraph
def create_analysis_subgraph():
    class AnalysisState(TypedDict):
        findings: list[str]
        analysis: dict
    
    graph = StateGraph(AnalysisState)
    
    def analyze(state):
        analysis = {
            "count": len(state["findings"]),
            "summary": "Analyzed findings"
        }
        return {"analysis": analysis}
    
    graph.add_node("analyze", analyze)
    graph.set_entry_point("analyze")
    graph.add_edge("analyze", END)
    
    return graph.compile()

# Main graph that coordinates subgraphs
research_app = create_research_subgraph()
analysis_app = create_analysis_subgraph()

main_graph = StateGraph(SharedState)

def run_research(state: SharedState):
    result = research_app.invoke({"query": state["query"]})
    return {"research_results": result["findings"]}

def run_analysis(state: SharedState):
    result = analysis_app.invoke({"findings": state["research_results"]})
    return {"analysis_results": result["analysis"]}

def synthesize(state: SharedState):
    answer = f"Based on {state['analysis_results']['count']} findings: Final answer"
    return {"final_answer": answer}

main_graph.add_node("research", run_research)
main_graph.add_node("analysis", run_analysis)
main_graph.add_node("synthesize", synthesize)

main_graph.set_entry_point("research")
main_graph.add_edge("research", "analysis")
main_graph.add_edge("analysis", "synthesize")
main_graph.add_edge("synthesize", END)

app = main_graph.compile()
```
## 10. Error Handling

### Try-Catch in Nodes

```python
def robust_node(state: State) -> State:
    """Node with error handling"""
    try:
        result = risky_operation(state["input"])
        return {
            "output": result,
            "success": True,
            "error": None
        }
    except Exception as e:
        return {
            "output": None,
            "success": False,
            "error": str(e)
        }

# Route based on success
def check_success(state: State) -> str:
    return "continue" if state["success"] else "handle_error"

workflow.add_conditional_edges(
    "process",
    check_success,
    {
        "continue": "next_step",
        "handle_error": "error_handler"
    }
)
```
### Retry Logic

```python
class RetryState(TypedDict):
    input: str
    attempts: int
    max_attempts: int
    success: bool
    result: str

def operation_with_retry(state: RetryState) -> RetryState:
    """Attempt operation"""
    try:
        result = flaky_operation(state["input"])
        return {
            "result": result,
            "success": True,
            "attempts": state["attempts"] + 1
        }
    except Exception as e:
        return {
            "result": str(e),
            "success": False,
            "attempts": state["attempts"] + 1
        }

def should_retry(state: RetryState) -> str:
    """Decide whether to retry"""
    if state["success"]:
        return "end"
    elif state["attempts"] < state["max_attempts"]:
        return "retry"
    else:
        return "failed"

workflow = StateGraph(RetryState)
workflow.add_node("attempt", operation_with_retry)
workflow.add_node("failed", lambda s: {"result": "Max retries exceeded"})

workflow.set_entry_point("attempt")
workflow.add_conditional_edges(
    "attempt",
    should_retry,
    {
        "retry": "attempt",  # Loop back
        "end": END,
        "failed": "failed"
    }
)
workflow.add_edge("failed", END)

app = workflow.compile()
```
### Fallback Nodes

```python
def primary_method(state: State) -> State:
    """Try primary approach"""
    try:
        result = expensive_api_call(state["input"])
        return {"output": result, "method": "primary"}
    except:
        return {"output": None, "method": None}

def fallback_method(state: State) -> State:
    """Fallback if primary fails"""
    result = local_processing(state["input"])
    return {"output": result, "method": "fallback"}

def route_on_failure(state: State) -> str:
    return "end" if state["output"] else "fallback"

workflow.add_conditional_edges(
    "primary",
    route_on_failure,
    {
        "end": END,
        "fallback": "fallback"
    }
)
```
### Global Error Handler

```python
class SafeStateGraph(StateGraph):
    """Custom StateGraph with error handling"""
    
    def add_node(self, name: str, func):
        def wrapped_func(state):
            try:
                return func(state)
            except Exception as e:
                print(f"Error in {name}: {e}")
                return {
                    "error": str(e),
                    "error_node": name,
                    "has_error": True
                }
        
        super().add_node(name, wrapped_func)

# Use safe graph
workflow = SafeStateGraph(State)
```
## 11. Streaming

### Stream Modes

LangGraph supports multiple streaming modes:

1. **values**: Stream state after each node
2. **updates**: Stream only the updates from each node
3. **messages**: Stream individual messages (for chat)
### Stream Values

```python
# Stream complete state after each step
for state in app.stream({"input": "Hello"}):
    print(state)
    # Output: {'node_name': {'input': 'Hello', 'output': '...', ...}}
```
### Stream Updates

```python
# Stream only the updates from each node
for update in app.stream({"input": "Hello"}, stream_mode="updates"):
    print(update)
    # Output: {'node_name': {'output': 'new_value'}}
```
### Stream Messages (Chat)

```python
from langchain_core.messages import HumanMessage

config = {"configurable": {"thread_id": "chat_1"}}

# Stream messages for chat applications
for event in app.stream(
    {"messages": [HumanMessage(content="Hello")]},
    config,
    stream_mode="messages"
):
    message = event[0]
    print(message.content, end="", flush=True)
```
### Complete Streaming Example

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict
import time

class StreamState(TypedDict):
    input: str
    step1: str
    step2: str
    step3: str

def slow_node_1(state: StreamState) -> StreamState:
    time.sleep(1)
    return {"step1": f"Processed step 1: {state['input']}"}

def slow_node_2(state: StreamState) -> StreamState:
    time.sleep(1)
    return {"step2": f"Processed step 2"}

def slow_node_3(state: StreamState) -> StreamState:
    time.sleep(1)
    return {"step3": "Final result"}

workflow = StateGraph(StreamState)
workflow.add_node("node1", slow_node_1)
workflow.add_node("node2", slow_node_2)
workflow.add_node("node3", slow_node_3)

workflow.set_entry_point("node1")
workflow.add_edge("node1", "node2")
workflow.add_edge("node2", "node3")
workflow.add_edge("node3", END)

app = workflow.compile()

# Stream execution
print("Streaming execution:")
for state in app.stream({"input": "test"}):
    node_name = list(state.keys())[0]
    node_output = state[node_name]
    print(f"\n{node_name} completed:")
    print(node_output)
```
### Async Streaming

```python
async def main():
    async for state in app.astream({"input": "Hello"}):
        print(state)

import asyncio
asyncio.run(main())
```
## 12. Multi-Agent Systems
### What are Multi-Agent Systems?

Multiple specialized agents working together, each with:

- Specific expertise
- Own tools
- Defined responsibilities
### Simple Multi-Agent System

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

class MultiAgentState(TypedDict):
    query: str
    query_type: str
    result: str

# Classifier agent
def classifier_agent(state: MultiAgentState) -> MultiAgentState:
    """Classify the query type"""
    query = state["query"].lower()
    
    if "code" in query or "programming" in query:
        query_type = "technical"
    elif "buy" in query or "price" in query:
        query_type = "sales"
    else:
        query_type = "general"
    
    return {"query_type": query_type}

# Technical agent
def technical_agent(state: MultiAgentState) -> MultiAgentState:
    """Handle technical queries"""
    result = f"Technical response to: {state['query']}"
    return {"result": result}

# Sales agent
def sales_agent(state: MultiAgentState) -> MultiAgentState:
    """Handle sales queries"""
    result = f"Sales response to: {state['query']}"
    return {"result": result}

# General agent
def general_agent(state: MultiAgentState) -> MultiAgentState:
    """Handle general queries"""
    result = f"General response to: {state['query']}"
    return {"result": result}

# Router function
def route_to_agent(state: MultiAgentState) -> Literal["technical", "sales", "general"]:
    """Route to appropriate agent"""
    return state["query_type"]

# Build graph
workflow = StateGraph(MultiAgentState)

workflow.add_node("classifier", classifier_agent)
workflow.add_node("technical", technical_agent)
workflow.add_node("sales", sales_agent)
workflow.add_node("general", general_agent)

workflow.set_entry_point("classifier")

workflow.add_conditional_edges(
    "classifier",
    route_to_agent,
    {
        "technical": "technical",
        "sales": "sales",
        "general": "general"
    }
)

workflow.add_edge("technical", END)
workflow.add_edge("sales", END)
workflow.add_edge("general", END)

app = workflow.compile()

# Test
result = app.invoke({"query": "How do I write a Python function?"})
print(result["result"])
```
### Hierarchical Multi-Agent System

```python
class HierarchicalState(TypedDict):
    task: str
    subtasks: list[str]
    results: list[str]
    final_result: str

# Supervisor agent
def supervisor_agent(state: HierarchicalState) -> HierarchicalState:
    """Break task into subtasks"""
    subtasks = [
        f"Subtask 1 for: {state['task']}",
        f"Subtask 2 for: {state['task']}",
        f"Subtask 3 for: {state['task']}"
    ]
    return {"subtasks": subtasks}

# Worker agents
def worker_1(state: HierarchicalState) -> HierarchicalState:
    """Handle first subtask"""
    result = f"Worker 1 completed: {state['subtasks'][0]}"
    return {"results": [result]}

def worker_2(state: HierarchicalState) -> HierarchicalState:
    """Handle second subtask"""
    result = f"Worker 2 completed: {state['subtasks'][1]}"
    return {"results": [result]}

def worker_3(state: HierarchicalState) -> HierarchicalState:
    """Handle third subtask"""
    result = f"Worker 3 completed: {state['subtasks'][2]}"
    return {"results": [result]}

# Aggregator
def aggregator(state: HierarchicalState) -> HierarchicalState:
    """Combine results"""
    final = " | ".join(state["results"])
    return {"final_result": final}

# Build hierarchical graph
workflow = StateGraph(HierarchicalState)

workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("worker1", worker_1)
workflow.add_node("worker2", worker_2)
workflow.add_node("worker3", worker_3)
workflow.add_node("aggregator", aggregator)

workflow.set_entry_point("supervisor")
workflow.add_edge("supervisor", "worker1")
workflow.add_edge("worker1", "worker2")
workflow.add_edge("worker2", "worker3")
workflow.add_edge("worker3", "aggregator")
workflow.add_edge("aggregator", END)

app = workflow.compile()
```
### Collaborative Multi-Agent System

```python
from typing import Annotated
import operator

class CollaborativeState(TypedDict):
    messages: Annotated[list[str], operator.add]
    task: str
    iteration: int
    consensus: bool

def researcher_agent(state: CollaborativeState) -> CollaborativeState:
    """Research information"""
    message = f"Researcher found: [Research findings for {state['task']}]"
    return {"messages": [message]}

def analyst_agent(state: CollaborativeState) -> CollaborativeState:
    """Analyze findings"""
    message = f"Analyst analyzed: [Analysis of findings]"
    return {"messages": [message]}

def critic_agent(state: CollaborativeState) -> CollaborativeState:
    """Critique the analysis"""
    message = f"Critic reviewed: [Critique of analysis]"
    
    # Decide if more iteration needed
    consensus = state["iteration"] >= 2
    
    return {
        "messages": [message],
        "iteration": state["iteration"] + 1,
        "consensus": consensus
    }

def should_continue(state: CollaborativeState) -> Literal["continue", "end"]:
    """Check if consensus reached"""
    return "end" if state["consensus"] else "continue"

# Build collaborative graph
workflow = StateGraph(CollaborativeState)

workflow.add_node("researcher", researcher_agent)
workflow.add_node("analyst", analyst_agent)
workflow.add_node("critic", critic_agent)

workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "analyst")
workflow.add_edge("analyst", "critic")

workflow.add_conditional_edges(
    "critic",
    should_continue,
    {
        "continue": "researcher",  # Loop back
        "end": END
    }
)

app = workflow.compile()

result = app.invoke({
    "task": "Analyze market trends",
    "messages": [],
    "iteration": 0,
    "consensus": False
})

print("Conversation:")
for msg in result["messages"]:
    print(f"- {msg}")
```
## 13. Agent Architectures

### 1. ReAct Agent

Reasoning and Acting in cycles.

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools import tool

class ReactState(TypedDict):
    input: str
    chat_history: list
    agent_outcome: dict
    intermediate_steps: list

@tool
def search_tool(query: str) -> str:
    """Search for information"""
    return f"Search results for: {query}"

@tool
def calculator_tool(expression: str) -> str:
    """Calculate mathematical expressions"""
    return str(eval(expression))

def create_react_agent():
    llm = ChatOpenAI(model="gpt-4")
    tools = [search_tool, calculator_tool]
    
    workflow = StateGraph(ReactState)
    
    def agent_node(state: ReactState):
        """Run agent"""
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools)
        result = executor.invoke({"input": state["input"]})
        return {"agent_outcome": result}
    
    workflow.add_node("agent", agent_node)
    workflow.set_entry_point("agent")
    workflow.add_edge("agent", END)
    
    return workflow.compile()
```
### 2. Plan-and-Execute Agent

Plans steps, then executes them.

```python
class PlanExecuteState(TypedDict):
    input: str
    plan: list[str]
    current_step: int
    results: list[str]
    final_answer: str

def planner_node(state: PlanExecuteState) -> PlanExecuteState:
    """Create execution plan"""
    llm = ChatOpenAI()
    
    plan_prompt = f"""
    Create a step-by-step plan to solve: {state['input']}
    
    Return as numbered list.
    """
    
    response = llm.invoke(plan_prompt)
    plan = response.content.split('\n')
    
    return {"plan": plan, "current_step": 0}

def executor_node(state: PlanExecuteState) -> PlanExecuteState:
    """Execute current step"""
    current_step = state["current_step"]
    step = state["plan"][current_step]
    
    # Execute step
    result = f"Executed: {step}"
    
    return {
        "results": [result],
        "current_step": current_step + 1
    }

def should_continue(state: PlanExecuteState) -> Literal["execute", "finish"]:
    """Check if more steps to execute"""
    if state["current_step"] < len(state["plan"]):
        return "execute"
    return "finish"

def finisher_node(state: PlanExecuteState) -> PlanExecuteState:
    """Synthesize final answer"""
    final = "\n".join(state["results"])
    return {"final_answer": final}

# Build graph
workflow = StateGraph(PlanExecuteState)
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("finisher", finisher_node)

workflow.set_entry_point("planner")
workflow.add_edge("planner", "executor")

workflow.add_conditional_edges(
    "executor",
    should_continue,
    {
        "execute": "executor",
        "finish": "finisher"
    }
)

workflow.add_edge("finisher", END)

app = workflow.compile()
```
### 3. Reflection Agent

Self-critiques and improves output.

```python
class ReflectionState(TypedDict):
    task: str
    draft: str
    critique: str
    revision: str
    iterations: int
    is_good: bool

def generator_node(state: ReflectionState) -> ReflectionState:
    """Generate initial draft"""
    llm = ChatOpenAI()
    
    if state["iterations"] == 0:
        # First generation
        draft = llm.invoke(f"Write: {state['task']}").content
    else:
        # Revision based on critique
        draft = llm.invoke(
            f"Improve this based on critique:\n\n"
            f"Original: {state['draft']}\n"
            f"Critique: {state['critique']}"
        ).content
    
    return {"draft": draft}

def reflection_node(state: ReflectionState) -> ReflectionState:
    """Critique the draft"""
    llm = ChatOpenAI()
    
    critique_prompt = f"""
    Critique this draft:
    {state['draft']}
    
    Is it good enough? If not, what should be improved?
    """
    
    critique = llm.invoke(critique_prompt).content
    is_good = "good enough" in critique.lower()
    
    return {
        "critique": critique,
        "is_good": is_good,
        "iterations": state["iterations"] + 1
    }

def should_continue(state: ReflectionState) -> Literal["revise", "end"]:
    """Decide if revision needed"""
    if state["is_good"] or state["iterations"] >= 3:
        return "end"
    return "revise"

# Build graph
workflow = StateGraph(ReflectionState)
workflow.add_node("generate", generator_node)
workflow.add_node("reflect", reflection_node)

workflow.set_entry_point("generate")
workflow.add_edge("generate", "reflect")

workflow.add_conditional_edges(
    "reflect",
    should_continue,
    {
        "revise": "generate",
        "end": END
    }
)

app = workflow.compile()

result = app.invoke({
    "task": "Write a blog post about AI",
    "iterations": 0,
    "is_good": False
})
```
### 4. Multi-Agent Debate

Agents debate to reach consensus.

```python
class DebateState(TypedDict):
    question: str
    positions: dict[str, str]
    rebuttals: dict[str, str]
    round: int
    consensus: str

def agent_position(agent_name: str, state: DebateState) -> dict:
    """Agent states their position"""
    llm = ChatOpenAI()
    
    prompt = f"""
    Question: {state['question']}
    
    Other positions: {state['positions']}
    
    What is your position as {agent_name}?
    """
    
    position = llm.invoke(prompt).content
    
    return {
        "positions": {agent_name: position}
    }

def create_debate_graph():
    workflow = StateGraph(DebateState)
    
    # Add agents
    agents = ["Agent1", "Agent2", "Agent3"]
    
    for agent in agents:
        workflow.add_node(
            f"position_{agent}",
            lambda s, a=agent: agent_position(a, s)
        )
    
    def moderator(state: DebateState) -> DebateState:
        """Synthesize consensus"""
        llm = ChatOpenAI()
        
        consensus_prompt = f"""
        Given these positions:
        {state['positions']}
        
        What is the consensus?
        """
        
        consensus = llm.invoke(consensus_prompt).content
        
        return {
            "consensus": consensus,
            "round": state["round"] + 1
        }
    
    workflow.add_node("moderator", moderator)
    
    # Connect nodes
    workflow.set_entry_point("position_Agent1")
    workflow.add_edge("position_Agent1", "position_Agent2")
    workflow.add_edge("position_Agent2", "position_Agent3")
    workflow.add_edge("position_Agent3", "moderator")
    workflow.add_edge("moderator", END)
    
    return workflow.compile()
```
## 14. Real-World Examples

### Example 1: Customer Support Agent

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Literal

class SupportState(TypedDict):
    customer_message: str
    category: str
    sentiment: str
    response: str
    escalate: bool
    ticket_id: str

def categorize_node(state: SupportState) -> SupportState:
    """Categorize customer inquiry"""
    message = state["customer_message"].lower()
    
    if "refund" in message or "cancel" in message:
        category = "billing"
    elif "bug" in message or "error" in message:
        category = "technical"
    elif "how to" in message:
        category = "product_help"
    else:
        category = "general"
    
    return {"category": category}

def sentiment_analysis_node(state: SupportState) -> SupportState:
    """Analyze sentiment"""
    message = state["customer_message"].lower()
    
    negative_words = ["angry", "frustrated", "terrible", "worst"]
    if any(word in message for word in negative_words):
        sentiment = "negative"
        escalate = True
    else:
        sentiment = "neutral"
        escalate = False
    
    return {"sentiment": sentiment, "escalate": escalate}

def billing_agent(state: SupportState) -> SupportState:
    """Handle billing inquiries"""
    response = f"Billing team response to: {state['customer_message']}"
    return {"response": response}

def technical_agent(state: SupportState) -> SupportState:
    """Handle technical inquiries"""
    response = f"Technical support response to: {state['customer_message']}"
    return {"response": response}

def product_agent(state: SupportState) -> SupportState:
    """Handle product questions"""
    response = f"Product help response to: {state['customer_message']}"
    return {"response": response}

def general_agent(state: SupportState) -> SupportState:
    """Handle general inquiries"""
    response = f"General support response to: {state['customer_message']}"
    return {"response": response}

def escalation_node(state: SupportState) -> SupportState:
    """Escalate to human agent"""
    import uuid
    ticket_id = str(uuid.uuid4())
    response = f"Your issue has been escalated. Ticket ID: {ticket_id}"
    return {"response": response, "ticket_id": ticket_id}

def route_to_agent(state: SupportState) -> str:
    """Route to appropriate agent"""
    if state["escalate"]:
        return "escalate"
    return state["category"]

# Build support graph
workflow = StateGraph(SupportState)

workflow.add_node("categorize", categorize_node)
workflow.add_node("sentiment", sentiment_analysis_node)
workflow.add_node("billing", billing_agent)
workflow.add_node("technical", technical_agent)
workflow.add_node("product_help", product_agent)
workflow.add_node("general", general_agent)
workflow.add_node("escalate", escalation_node)

workflow.set_entry_point("categorize")
workflow.add_edge("categorize", "sentiment")

workflow.add_conditional_edges(
    "sentiment",
    route_to_agent,
    {
        "billing": "billing",
        "technical": "technical",
        "product_help": "product_help",
        "general": "general",
        "escalate": "escalate"
    }
)

for node in ["billing", "technical", "product_help", "general", "escalate"]:
    workflow.add_edge(node, END)

# Compile with checkpointing
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# Test
config = {"configurable": {"thread_id": "customer_123"}}

result = app.invoke({
    "customer_message": "I'm very frustrated! I want a refund!",
}, config)

print(f"Category: {result['category']}")
print(f"Sentiment: {result['sentiment']}")
print(f"Response: {result['response']}")
```
### Example 2: Research Assistant

```python
class ResearchState(TypedDict):
    query: str
    search_results: list[str]
    relevant_docs: list[str]
    summary: str
    citations: list[str]

def search_node(state: ResearchState) -> ResearchState:
    """Search for information"""
    # Simulate search
    results = [
        f"Article 1 about {state['query']}",
        f"Article 2 about {state['query']}",
        f"Article 3 about {state['query']}"
    ]
    return {"search_results": results}

def filter_node(state: ResearchState) -> ResearchState:
    """Filter relevant documents"""
    # Simulate filtering
    relevant = state["search_results"][:2]
    return {"relevant_docs": relevant}

def summarize_node(state: ResearchState) -> ResearchState:
    """Summarize findings"""
    summary = f"Summary of {len(state['relevant_docs'])} documents about {state['query']}"
    citations = [f"[{i+1}] {doc}" for i, doc in enumerate(state['relevant_docs'])]
    return {
        "summary": summary,
        "citations": citations
    }

# Build research graph
workflow = StateGraph(ResearchState)
workflow.add_node("search", search_node)
workflow.add_node("filter", filter_node)
workflow.add_node("summarize", summarize_node)

workflow.set_entry_point("search")
workflow.add_edge("search", "filter")
workflow.add_edge("filter", "summarize")
workflow.add_edge("summarize", END)

app = workflow.compile()

result = app.invoke({"query": "quantum computing applications"})
print(result["summary"])
print("\nCitations:")
for citation in result["citations"]:
    print(citation)
```
### Example 3: Code Review Agent

```python
class CodeReviewState(TypedDict):
    code: str
    language: str
    issues: list[dict]
    suggestions: list[str]
    score: float
    approved: bool

def syntax_check_node(state: CodeReviewState) -> CodeReviewState:
    """Check syntax"""
    # Simulate syntax checking
    issues = []
    if ";" not in state["code"] and state["language"] == "javascript":
        issues.append({
            "type": "syntax",
            "severity": "error",
            "message": "Missing semicolons"
        })
    return {"issues": issues}

def style_check_node(state: CodeReviewState) -> CodeReviewState:
    """Check code style"""
    suggestions = []
    if not state["code"].startswith("def ") and state["language"] == "python":
        suggestions.append("Use descriptive function names")
    return {"suggestions": suggestions}

def security_check_node(state: CodeReviewState) -> CodeReviewState:
    """Check security issues"""
    issues = state.get("issues", [])
    if "eval(" in state["code"]:
        issues.append({
            "type": "security",
            "severity": "critical",
            "message": "Dangerous eval() usage"
        })
    return {"issues": issues}

def scoring_node(state: CodeReviewState) -> CodeReviewState:
    """Calculate code score"""
    issues = state.get("issues", [])
    suggestions = state.get("suggestions", [])
    
    score = 100.0
    score -= len(issues) * 10
    score -= len(suggestions) * 5
    score = max(0, score)
    
    approved = score >= 70 and not any(
        issue["severity"] == "critical" for issue in issues
    )
    
    return {
        "score": score,
        "approved": approved
    }

# Build code review graph
workflow = StateGraph(CodeReviewState)
workflow.add_node("syntax", syntax_check_node)
workflow.add_node("style", style_check_node)
workflow.add_node("security", security_check_node)
workflow.add_node("scoring", scoring_node)

workflow.set_entry_point("syntax")
workflow.add_edge("syntax", "style")
workflow.add_edge("style", "security")
workflow.add_edge("security", "scoring")
workflow.add_edge("scoring", END)

app = workflow.compile()

code_sample = """
def process_data(data):
    result = eval(data)
    return result
"""

result = app.invoke({
    "code": code_sample,
    "language": "python"
})

print(f"Score: {result['score']}")
print(f"Approved: {result['approved']}")
print(f"Issues: {result['issues']}")
print(f"Suggestions: {result['suggestions']}")
```
## 15. Advanced Patterns

### Pattern 1: Dynamic Graph Construction

```python
def create_dynamic_graph(num_stages: int):
    """Create graph with variable number of stages"""
    
    workflow = StateGraph(State)
    
    # Dynamically add nodes
    for i in range(num_stages):
        workflow.add_node(
            f"stage_{i}",
            lambda s, stage=i: {"stage": stage, "data": f"Processed stage {stage}"}
        )
    
    # Connect nodes
    workflow.set_entry_point("stage_0")
    for i in range(num_stages - 1):
        workflow.add_edge(f"stage_{i}", f"stage_{i+1}")
    workflow.add_edge(f"stage_{num_stages-1}", END)
    
    return workflow.compile()

# Use dynamic graph
app = create_dynamic_graph(5)
```
### Pattern 2: Map-Reduce Pattern

```python
class MapReduceState(TypedDict):
    inputs: list[str]
    mapped_results: list[str]
    reduced_result: str

def map_node(state: MapReduceState) -> MapReduceState:
    """Map operation on each input"""
    results = [f"Processed: {inp}" for inp in state["inputs"]]
    return {"mapped_results": results}

def reduce_node(state: MapReduceState) -> MapReduceState:
    """Reduce results to single output"""
    reduced = " | ".join(state["mapped_results"])
    return {"reduced_result": reduced}

workflow = StateGraph(MapReduceState)
workflow.add_node("map", map_node)
workflow.add_node("reduce", reduce_node)
workflow.set_entry_point("map")
workflow.add_edge("map", "reduce")
workflow.add_edge("reduce", END)
```
### Pattern 3: Saga Pattern (Distributed Transaction)

```python
class SagaState(TypedDict):
    transaction_id: str
    steps_completed: list[str]
    steps_failed: list[str]
    compensate: bool
    result: str

def step_1(state: SagaState) -> SagaState:
    """First transaction step"""
    try:
        # Perform operation
        return {"steps_completed": ["step_1"]}
    except:
        return {"steps_failed": ["step_1"], "compensate": True}

def step_2(state: SagaState) -> SagaState:
    """Second transaction step"""
    try:
        # Perform operation
        return {"steps_completed": ["step_2"]}
    except:
        return {"steps_failed": ["step_2"], "compensate": True}

def compensate_step_1(state: SagaState) -> SagaState:
    """Undo step 1"""
    # Compensation logic
    return {"result": "step_1 compensated"}

def compensate_step_2(state: SagaState) -> SagaState:
    """Undo step 2"""
    # Compensation logic
    return {"result": "step_2 compensated"}

def should_compensate(state: SagaState) -> Literal["compensate", "continue"]:
    return "compensate" if state.get("compensate") else "continue"

# Build saga graph with compensation
workflow = StateGraph(SagaState)
# Add forward and compensation paths
```
### Pattern 4: Circuit Breaker

```python
class CircuitBreakerState(TypedDict):
    consecutive_failures: int
    circuit_open: bool
    last_success_time: float
    result: str

def protected_operation(state: CircuitBreakerState) -> CircuitBreakerState:
    """Operation with circuit breaker"""
    import time
    
    # Check if circuit is open
    if state["circuit_open"]:
        time_since_opened = time.time() - state.get("last_success_time", 0)
        if time_since_opened < 60:  # 60 second cooldown
            return {
                "result": "Circuit breaker open, request rejected",
                "circuit_open": True
            }
    
    try:
        # Attempt operation
        result = risky_operation()
        return {
            "consecutive_failures": 0,
            "circuit_open": False,
            "last_success_time": time.time(),
            "result": result
        }
    except:
        failures = state["consecutive_failures"] + 1
        circuit_open = failures >= 3  # Open after 3 failures
        
        return {
            "consecutive_failures": failures,
            "circuit_open": circuit_open,
            "result": "Operation failed"
        }
```
### Pattern 5: Rate Limiting

```python
import time
from collections import deque

class RateLimitedState(TypedDict):
    request_times: list[float]
    rate_limit_exceeded: bool
    result: str

def rate_limited_node(state: RateLimitedState) -> RateLimitedState:
    """Node with rate limiting"""
    current_time = time.time()
    request_times = state.get("request_times", [])
    
    # Keep only requests from last minute
    recent_requests = [t for t in request_times if current_time - t < 60]
    
    # Check rate limit (10 requests per minute)
    if len(recent_requests) >= 10:
        return {
            "request_times": recent_requests,
            "rate_limit_exceeded": True,
            "result": "Rate limit exceeded"
        }
    
    # Process request
    result = process_request()
    recent_requests.append(current_time)
    
    return {
        "request_times": recent_requests,
        "rate_limit_exceeded": False,
        "result": result
    }
```
## Quick Reference

### Basic Graph Template

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class State(TypedDict):
    # Define your state

def node_function(state: State) -> State:
    # Process state
    return {"key": "value"}

workflow = StateGraph(State)
workflow.add_node("node_name", node_function)
workflow.set_entry_point("node_name")
workflow.add_edge("node_name", END)

app = workflow.compile()
result = app.invoke({"initial": "state"})
```
### With Checkpointing

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "1"}}
result = app.invoke(initial_state, config)
```
### With Conditional Edges

```python
def router(state: State) -> str:
    return "next_node_name"

workflow.add_conditional_edges(
    "source_node",
    router,
    {
        "next_node_name": "next_node",
        "other_option": "other_node"
    }
)
```
### Human-in-the-Loop

```python
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["node_name"]
)

# First call - runs until interrupt
result = app.invoke(state, config)

# Review and continue
result = app.invoke(None, config)
```

---