# LangGraph Learning Journey: My First Sequential Workflow (BMI Calculator)

This repository is my hands-on practice while learning **LangGraph**. Before writing any code, I learned the core ideas behind it:

- What an **agent** is and what a **workflow** is, and how they differ
- How **LangChain** and **LangGraph** differ, and when to use each
- LangGraph's building blocks: **state**, **nodes**, **edges** and how data (messages) moves between them
- The kinds of **workflows** you can build in LangGraph

To practice these ideas, I built a small **sequential workflow** that calculates a person's **BMI** (Body Mass Index), labels it with a category, and then asks a local **LLM** (running on **Ollama**) for a short health tip based on that category.

---

## Table of Contents

1. [Agents vs Workflows](#1-agents-vs-workflows)
2. [LangChain vs LangGraph](#2-langchain-vs-langgraph)
3. [Core LangGraph Concepts](#3-core-langgraph-concepts)
   - [State](#31-state)
   - [Nodes](#32-nodes)
   - [Edges](#33-edges)
   - [Message passing and state updates](#34-message-passing-and-state-updates)
   - [START, END and compile](#35-start-end-and-compile)
4. [Types of Workflows in LangGraph](#4-types-of-workflows-in-langgraph)
5. [My Project: BMI Sequential Workflow](#5-my-project-bmi-sequential-workflow)
6. [How to Run](#6-how-to-run)
7. [What I Learned](#7-what-i-learned)
8. [Next Steps](#8-next-steps)

---

## 1. Agents vs Workflows

Both agents and workflows are systems that complete a task in several steps. The difference is **who decides the steps**.

| | **Workflow** | **Agent** |
|---|---|---|
| **Who controls the flow?** | The developer. Steps and their order are written in code ahead of time. | The LLM. It decides at runtime what to do next and which tool to call. |
| **Predictability** | High: the same input follows the same path. | Lower: the path can change from run to run. |
| **Flexibility** | Limited to the paths you designed. | High: can handle open-ended tasks. |
| **Debugging** | Easy: you know which step runs when. | Harder: you need to trace the LLM's decisions. |
| **Cost and speed** | Usually cheaper and faster. | Usually more LLM calls, so more cost and latency. |
| **Best for** | Well-defined, repeatable tasks (e.g. extract → validate → save). | Open-ended problems where steps can't be known in advance (e.g. research assistants). |

**In short:**
- A **workflow** is a *predefined path*: "do A, then B, then C."
- An **agent** is a *loop of decisions*: "look at the goal, pick an action, look at the result, decide again."

LangGraph can build **both**. A workflow is a graph whose edges you fix in advance. An agent is a graph where an LLM node chooses which edge to follow next.

---

## 2. LangChain vs LangGraph

LangGraph is built by the LangChain team, and the two are often used together. They solve different problems.

| | **LangChain** | **LangGraph** |
|---|---|---|
| **Main idea** | A toolkit of components (LLMs, prompts, retrievers, tools, output parsers) that you **chain** together. | A framework for building **stateful graphs** of steps. |
| **Flow shape** | Mostly linear: `prompt → llm → parser`. | Any shape: sequential, branching, parallel, **loops/cycles**. |
| **State** | No built-in shared state across steps; each step passes its output to the next. | A **shared state** object that every node can read and update. |
| **Loops and retries** | Hard to express. | Natural: an edge can point back to an earlier node. |
| **Conditional logic** | Limited. | First-class with **conditional edges**. |
| **Memory and persistence** | Added separately. | Built-in checkpointing; a run can be paused, resumed or inspected. |
| **Human-in-the-loop** | Not built in. | Supported: pause the graph, get human input, continue. |
| **Best for** | Simple pipelines, RAG chains, quick prototypes. | Complex, multi-step, long-running workflows and agents. |

**How I think about it:**
LangChain gives you the **building blocks** (talking to models, prompts, tools).
LangGraph gives you the **control flow** (what runs, in what order, with what shared data).
You often use LangChain components *inside* LangGraph nodes.

---

## 3. Core LangGraph Concepts

A LangGraph application is a **graph**: a set of **nodes** (steps) connected by **edges** (the order between steps), all sharing one **state**.

```
           ┌──────────── shared STATE ────────────┐
           │                                       │
 START ──► [ Node A ] ──edge──► [ Node B ] ──edge──► END
```

### 3.1 State

The **state** is the shared memory of the graph. It is a data structure (usually a `TypedDict`) that holds every piece of data the workflow needs. Every node receives the current state, and every node can update it.

```python
from typing import TypedDict

class BMIState(TypedDict):
    weight_kg: int
    height_m: float
    bmi: float
    category: str
```

- You define the state **first**, because nodes and the graph are built around it.
- Its keys describe all the data that will exist at any point in the run: inputs (`weight_kg`, `height_m`) and values computed later (`bmi`, `category`).

### 3.2 Nodes

A **node** is a single step of work. In code, it is just a **Python function** that:
1. takes the current state as input,
2. does some work (a calculation, an LLM call, a tool call, an API call...),
3. returns the updated values of the state.

```python
def bmi_calculate(state: BMIState):
    bmi = state['weight_kg'] / (state['height_m'] ** 2)
    state['bmi'] = round(bmi, 2)
    return state
```

Nodes are registered on the graph with a name:

```python
graph.add_node('Calculate BMI', bmi_calculate)
```

### 3.3 Edges

An **edge** connects two nodes and decides **which node runs next**.

- **Normal edge**: always go from A to B.
  ```python
  graph.add_edge('Calculate BMI', 'Label BMI')
  ```
- **Conditional edge**: a function looks at the state and picks the next node (used for branching and loops).
  ```python
  graph.add_conditional_edges('some_node', choose_next_node)
  ```

Edges are what turn a set of functions into a **workflow**.

### 3.4 Message passing and state updates

Nodes do not call each other directly. They communicate **through the state**:

1. LangGraph gives the current state to a node.
2. The node returns an update (the keys it changed).
3. LangGraph **merges** that update into the shared state.
4. The updated state is passed along the edge to the next node.

```
initial state                 after "Calculate BMI"              after "Label BMI"
{weight_kg: 80,        ──►    {weight_kg: 80,             ──►    {weight_kg: 80,
 height_m: 1.73}               height_m: 1.73,                    height_m: 1.73,
                               bmi: 26.73}                        bmi: 26.73,
                                                                  category: "OverWeight"}
```

This is LangGraph's form of **message passing**: data flows from node to node as state updates. In chat apps the state often holds a list of `messages`, and each node appends new messages to it. A **reducer** (for example `add_messages`) tells LangGraph to *append* to that list instead of overwriting it.

> **Important lesson:** a node must **return** its update. LangGraph only uses what the node returns. Changing the `state` object inside the function without returning it does not update the graph's state.

### 3.5 START, END and compile

- **`START`** and **`END`** are special "dummy" nodes. They mark where the graph begins and where it finishes.
- **`graph.compile()`** checks the graph's structure (for example, that there are no orphan nodes) and returns a runnable **compiled graph**.
- **`workflow.invoke(initial_state)`** runs the graph with an initial state and returns the final state.

---

## 4. Types of Workflows in LangGraph

| Workflow | How it works | Example |
|---|---|---|
| **Sequential** | Nodes run one after another in a fixed order. | *This project:* calculate BMI → label BMI → LLM health tip |
| **Parallel** | Several nodes run at the same time from one point, then their results are combined. | Score an essay on grammar, clarity and depth at once |
| **Conditional (branching)** | A conditional edge picks one path based on the state. | Positive review → thank-you reply; negative review → escalate |
| **Iterative (looping)** | An edge points back to an earlier node until a condition is met. | Generate a post → evaluate it → improve it → repeat until approved |
| **Prompt chaining** | Each LLM call uses the output of the previous one. | Create an outline → write a blog from the outline |
| **Routing** | A router sends input to the right specialist node. | Send a support ticket to billing, tech or sales |
| **Orchestrator–workers** | An orchestrator splits a task into subtasks and hands them to workers. | Write each section of a report separately, then merge |
| **Evaluator–optimizer** | One node produces output, another judges it and gives feedback, in a loop. | Draft → critique → revise |

I started with the simplest one: **sequential**.

---

## 5. My Project: BMI Sequential Workflow

**File:** [`bmi_workflow.ipynb`](bmi_workflow.ipynb)

### Goal

Given a person's **weight (kg)** and **height (m)**:
1. calculate their **BMI**,
2. assign a **category** (under weight / normal / overweight / obese), then
3. ask an **LLM** for a short **health tip** for that category.

I first built steps 1 and 2 with plain Python only, to understand how state, nodes and edges work without the extra complexity of a model. Then I added step 3 as an **LLM node**, to see that an LLM call is just another node that reads from and writes to the state.

The LLM is **Qwen 3.5 (4B)**, running locally through **[Ollama](https://ollama.com)** and called with LangChain's `ChatOllama`. Because the model runs on my own machine, no API key is needed.

### The graph

```mermaid
flowchart TD
    S([START]) --> A[Calculate BMI]
    A --> B[Label BMI]
    B --> C[Health TIP<br/>LLM node]
    C --> E([END])
```

### Step by step: what I did

**Step 1: Imports**

```python
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from typing import TypedDict
```

**Step 2: Set up the LLM.** Connect to the model served by Ollama on my machine:

```python
llm = ChatOllama(
    model="qwen3.5:4b",
    base_url="http://localhost:11434",  # default Ollama address
    temperature=0                       # same input, (almost) same answer
)
```

**Step 3: Define the state.** All data the workflow will carry, including the new `health_tip` field that the LLM node fills in:

```python
class BMIState(TypedDict):
    weight_kg: int
    height_m: float
    bmi: float
    category: str
    health_tip: str
```

**Step 4: Write the nodes**

- `bmi_calculate`: reads `weight_kg` and `height_m`, computes `BMI = weight / height²`, rounds it to 2 decimals and stores it in `bmi`.
- `label_bmi`: reads `bmi` and stores a category in `category`:

| BMI | Category |
|---|---|
| below 18.5 | under weight |
| 18.5 to below 25.5 | normal |
| 25.5 to below 30 | OverWeight |
| 30 or above | Obese |

- `llm_health_tip`: reads `category`, builds a prompt, sends it to the LLM and stores the reply text in `health_tip`:

```python
def llm_health_tip(state: BMIState) -> BMIState:
    category = state['category']
    prompt = f"Provide a short health tip based on the BMI Category {category}"
    tip = llm.invoke(prompt)          # returns an AIMessage
    state['health_tip'] = tip.content # .content holds the text of the reply
    return state
```

**Step 5: Build the graph**

```python
graph = StateGraph(BMIState)                    # create a graph that uses BMIState

graph.add_node('Calculate BMI', bmi_calculate)  # add nodes
graph.add_node('Label BMI', label_bmi)
graph.add_node('Health TIP', llm_health_tip)

graph.add_edge(START, 'Calculate BMI')          # connect them in order
graph.add_edge('Calculate BMI', 'Label BMI')
graph.add_edge('Label BMI', 'Health TIP')
graph.add_edge('Health TIP', END)

workflow = graph.compile()                      # check structure, get runnable graph
```

**Step 6: Run it**

```python
initial_state = {'weight_kg': 80, 'height_m': 1.73}
output_state = workflow.invoke(initial_state)
print(output_state['health_tip'])
```

Final state (the tip's exact wording depends on the model):

```python
{'weight_kg': 80, 'height_m': 1.73, 'bmi': 26.73, 'category': 'OverWeight',
 'health_tip': 'Focus on small, sustainable habits like increasing daily activity and choosing nutrient-dense foods. ...'}
```

**Step 7: Visualize the graph**

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

This draws the graph so you can check that the nodes and edges are connected as intended.

---

## 6. How to Run

**Prerequisite:** install [Ollama](https://ollama.com/download) and download the model used in the notebook:

```bash
ollama pull qwen3.5:4b
```

Ollama must be running in the background (it listens on `http://localhost:11434`) while you run the notebook. You can use another model you have pulled by changing `model=` in the LLM cell.

```bash
# 1. Clone the repository
git clone https://github.com/minahilehsan27/langgraph-foundations.git
cd langgraph-foundations

# 2. Create and activate a virtual environment
python -m venv myvenv
# Windows
myvenv\Scripts\activate
# macOS / Linux
source myvenv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open the notebook
jupyter notebook bmi_workflow.ipynb
```

Run the cells from top to bottom. Change `weight_kg` and `height_m` in the run cell to try other values.

---

## 7. What I Learned

- **Workflows** follow paths I define; **agents** let an LLM choose the path. LangGraph supports both.
- **LangChain** provides the components; **LangGraph** provides stateful control flow with branching, loops and persistence.
- Always **design the state first**. It is the contract that every node shares.
- A **node** is just a function: state in, state update out.
- **Edges** define the order of execution. `START` and `END` mark the entry and exit.
- Nodes **communicate only through the state**, and a node has to **return** its update for it to take effect.
- `compile()` validates the graph, and `invoke()` runs it.
- Drawing the graph with `draw_mermaid_png()` is a quick way to catch wiring mistakes.
- An **LLM call is just another node**: it reads what it needs from the state (`category`), calls the model, and writes the answer back to the state (`health_tip`). The rest of the graph doesn't change.
- `llm.invoke()` returns a message object, not plain text. The text is in `.content`.
- With **Ollama**, I can run an open model locally for free, with no API key to manage or leak.

---

## 8. Next Steps

- [x] Add an LLM node (a short health tip based on the BMI category)
- [ ] Build a **parallel** workflow
- [ ] Build a **conditional** workflow with `add_conditional_edges`
- [ ] Build an **iterative** (looping) workflow
- [ ] Build a simple **chatbot** with a `messages` state and memory (checkpointer)

---

*Built as part of my LangGraph learning journey.*
