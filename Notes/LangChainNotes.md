# LangChain Notes

## Table of Contents
1. [Introduction to LangChain](#1-introduction-to-langchain)
2. [LangChain Components](#2-langchain-components)
3. [Models](#3-models)
4. [Prompts](#4-prompts)
5. [Structured Output](#5-structured-output)
6. [Output Parsers](#6-output-parsers)
7. [Chains](#7-chains)
8. [Runnables](#8-runnables)
9. [LCEL (LangChain Expression Language)](#9-lcel)
10. [Document Loaders](#10-document-loaders)
11. [Text Splitters](#11-text-splitters)
12. [Vector Stores](#12-vector-stores)
13. [Retrievers](#13-retrievers)
14. [RAG (Retrieval-Augmented Generation)](#14-rag)
15. [RAG using LangChain](#15-rag-using-langchain)
16. [Tools](#16-tools)
17. [Tool Calling](#17-tool-calling)
18. [Agents](#18-agents)

---

## 1. Introduction to LangChain

### What is LangChain?

LangChain is an **open-source framework** that helps in building LLM-based applications. It provides modular components and end-to-end tools that help developers build complex AI applications.

**Key Features:**
1. Supports all major LLMs (OpenAI, Anthropic, Google, etc.)
2. Simplifies developing LLM-based applications
3. Integrations available for all major tools
4. Open source, free, and actively developed
5. Supports all major GenAI use cases

### Why LangChain First?

LangChain provides:
- **Concept of chains**: Link multiple components together
- **Model Agnostic Development**: Easily switch between different LLMs
- **Complete ecosystem**: Document loaders, vector stores, retrievers, agents
- **Memory and state handling**: Manage conversational context

### Example Queries LangChain Can Handle

```python
# Example 1: Educational content generation
"Explain page number 5 as if I am a 5 year old"

# Example 2: Exercise generation
"Generate a True False exercise on Linear Regression"

# Example 3: Note generation
"Generate notes for Decision Trees"
```

### What Can You Build?

1. **Conversational Chatbots**
2. **AI Knowledge Assistants**
3. **AI Agents** (autonomous systems)
4. **Workflow Automation**
5. **Summarization/Research Helpers**

### Alternatives to LangChain

- **LlamaIndex**: Focused on data indexing and retrieval
- **Haystack**: End-to-end NLP framework

---

## 2. LangChain Components

LangChain consists of several core components that work together:

### 1. Models
The core interfaces through which you interact with AI models (LLMs, Chat Models, Embeddings).

### 2. Prompts
Templates and utilities for creating dynamic and reusable prompts.

**Features:**
- Dynamic & Reusable Prompts
- Role-Based Prompts
- Few-Shot Prompting

### 3. Chains
Sequences of operations that combine multiple components.

### 4. Indexes
Connect your application to external knowledge sources:
- PDFs
- Websites
- Databases

### 5. Memory
Manage conversational state and context.

**Types:**
- **ConversationBufferMemory**: Stores complete transcript of recent messages
- **ConversationBufferWindowMemory**: Keeps only last N interactions
- **Summarizer-Based Memory**: Periodically summarizes older segments
- **Custom Memory**: Store specialized state (user preferences, key facts)

**Note:** LLM API calls are stateless, so memory components are essential for maintaining context.

### 6. Agents
Systems that can make decisions and use tools autonomously.

---

## 3. Models

### What are Models?

The Model Component in LangChain is designed to facilitate interactions with various language models and embedding models. It abstracts the complexity of working directly with different LLMs, providing a uniform interface.

### Types of Language Models

#### 1. LLMs (Language Models)
- General-purpose models for raw text generation
- Take a **string** as input, return a **string** as output
- Traditionally older models, not used as much now

#### 2. Chat Models
- Specialized for conversational tasks
- Take a **sequence of messages** as input
- Return **chat messages** as output
- Traditionally newer models, more commonly used

### Setup Example

```python
# Import necessary libraries
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# OpenAI Setup
openai_model = ChatOpenAI(
    model="gpt-4",
    temperature=0.7,
    api_key="your-api-key"
)

# Anthropic Setup
anthropic_model = ChatAnthropic(
    model="claude-3-opus-20240229",
    temperature=0.7,
    api_key="your-api-key"
)

# Google Setup
google_model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0.7,
    api_key="your-api-key"
)
```

### Demo: Using Different Models

```python
from langchain_openai import ChatOpenAI

# Initialize the model
llm = ChatOpenAI(
    model="gpt-4",
    temperature=0.7
)

# Simple invocation
response = llm.invoke("What is the capital of France?")
print(response.content)
# Output: "The capital of France is Paris."
```

### Open Source Models

**Definition:** Open-source language models are freely available AI models that can be downloaded, modified, fine-tuned, and deployed without restrictions.

**Famous Open Source Models:**
- Meta Llama
- Mistral
- Falcon
- BLOOM

**Where to Find Them:**
- **HuggingFace**: The largest repository of open-source LLMs

**Ways to Use Open-Source Models:**
1. Download and run locally
2. Use via HuggingFace Inference API
3. Deploy on cloud infrastructure

**Using HuggingFace Models:**

```python
from langchain_community.llms import HuggingFaceHub

# Using HuggingFace Inference API
llm = HuggingFaceHub(
    repo_id="google/flan-t5-large",
    model_kwargs={"temperature": 0.7, "max_length": 512}
)

response = llm.invoke("Translate to French: Hello, how are you?")
print(response)
```

**Disadvantages:**
- Require computational resources for local deployment
- May need fine-tuning for specific tasks
- Performance varies compared to closed-source models

### Embedding Models

Embedding models convert text into numerical vectors (embeddings) that capture semantic meaning.

```python
from langchain_openai import OpenAIEmbeddings

# Initialize embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002"
)

# Embed a single text
text = "LangChain is awesome!"
vector = embeddings.embed_query(text)

print(f"Vector length: {len(vector)}")
print(f"First 5 values: {vector[:5]}")

# Embed multiple documents
documents = ["Doc 1", "Doc 2", "Doc 3"]
vectors = embeddings.embed_documents(documents)
print(f"Number of vectors: {len(vectors)}")
```

---

## 4. Prompts

### What are Prompts?

Prompts are the **input instructions or queries** given to a model to guide its output.

### Static vs Dynamic Prompts

**Static Prompt:**
```python
prompt = "Summarize the following research paper: [paper content here]"
```

**Dynamic Prompt with PromptTemplate:**
```python
from langchain.prompts import PromptTemplate

# Define a template with variables
template = """
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}

1. Mathematical Details: 
   - Include relevant mathematical equations if present in the paper. 
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable. 

2. Analogies: 
   - Use relatable analogies to simplify complex ideas. 

If certain information is not available in the paper, respond with: "Insufficient information available" 
instead of guessing. 

Ensure the summary is clear, accurate, and aligned with the provided style and length.
"""

prompt = PromptTemplate(
    input_variables=["paper_input", "style_input", "length_input"],
    template=template
)

# Use the template
formatted_prompt = prompt.format(
    paper_input="Attention Is All You Need",
    style_input="Beginner-Friendly",
    length_input="Medium (3-5 paragraphs)"
)
```

### Why Use PromptTemplate Over f-strings?

1. **Default Validation**: Ensures all required variables are provided
2. **Reusable**: Use the same template with different inputs
3. **LangChain Ecosystem**: Integrates seamlessly with other components

```python
# PromptTemplate with validation
from langchain.prompts import PromptTemplate

template = "Tell me about {topic} in {style} style."
prompt = PromptTemplate(
    input_variables=["topic", "style"],
    template=template
)

# This will work
result = prompt.format(topic="Python", style="simple")

# This will raise an error (missing variables)
# result = prompt.format(topic="Python")  # Error: missing 'style'
```

### Messages

In chat models, conversations are structured as sequences of messages with specific roles.

```python
from langchain.schema import HumanMessage, AIMessage, SystemMessage

messages = [
    SystemMessage(content="You are a helpful AI assistant."),
    HumanMessage(content="What is the capital of France?"),
    AIMessage(content="The capital of France is Paris."),
    HumanMessage(content="What is its population?")
]
```

### Chat Prompt Templates

```python
from langchain.prompts import ChatPromptTemplate

# Create a chat prompt template
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("human", "{text}")
])

# Format the prompt
formatted = chat_template.format_messages(
    input_language="English",
    output_language="French",
    text="Hello, how are you?"
)

print(formatted)
```

### Message Placeholder

A `MessagesPlaceholder` is used to dynamically insert chat history or a list of messages at runtime.

```python
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# Usage with chat history
from langchain.schema import HumanMessage, AIMessage

chat_history = [
    HumanMessage(content="Hi, my name is John"),
    AIMessage(content="Hello John! How can I help you today?")
]

formatted = prompt.format_messages(
    chat_history=chat_history,
    input="What's my name?"
)
```

---

## 5. Structured Output

### What is Structured Output?

Structured output refers to having language models return responses in a **well-defined data format** (e.g., JSON), rather than free-form text. This makes the output easier to parse and work with programmatically.

### Why Do We Need Structured Output?

1. **Data Extraction**: Extract specific information from text
2. **API Building**: Return consistent JSON responses
3. **Agents**: Tools need structured inputs/outputs

### Ways to Get Structured Output

1. **with_structured_output()**: Model-native structured output
2. **TypedDict**: Python type hints for dictionary structure
3. **Pydantic**: Data validation and parsing
4. **JSON Mode**: Force JSON output

### 1. with_structured_output

```python
from langchain_openai import ChatOpenAI
from typing import TypedDict

class ProductReview(TypedDict):
    summary: str
    sentiment: str  # positive, neutral, negative
    rating: int

llm = ChatOpenAI(model="gpt-4")

# Use with_structured_output
structured_llm = llm.with_structured_output(ProductReview)

review_text = """
This product is amazing! It exceeded all my expectations. 
The quality is top-notch and delivery was fast. Highly recommended!
"""

result = structured_llm.invoke(
    f"Extract insights from this review: {review_text}"
)

print(result)
# Output: {'summary': 'Excellent product with great quality...', 
#          'sentiment': 'positive', 
#          'rating': 5}
```

### 2. TypedDict

TypedDict defines a dictionary structure with specific keys and types.

```python
from typing import TypedDict, Literal

# Simple TypedDict
class UserInfo(TypedDict):
    name: str
    age: int
    email: str

# Annotated TypedDict
from typing_extensions import Annotated

class ProductInfo(TypedDict):
    name: Annotated[str, "Product name"]
    price: Annotated[float, "Price in USD"]
    category: str

# Using Literal for fixed choices
class Sentiment(TypedDict):
    text: str
    emotion: Literal["positive", "negative", "neutral"]
```

**Why Use TypedDict?**
- Type hints for better coding
- IDE autocomplete support
- Does NOT validate at runtime (just hints)

### 3. Pydantic

Pydantic provides **data validation and parsing** with runtime checks.

```python
from pydantic import BaseModel, Field
from typing import Optional

# Basic example
class Person(BaseModel):
    name: str
    age: int
    email: str

person = Person(name="John", age=30, email="john@example.com")
print(person.name)  # John

# Default values
class Product(BaseModel):
    name: str
    price: float = 0.0
    in_stock: bool = True

# Optional fields
class User(BaseModel):
    name: str
    email: Optional[str] = None

# Type coercion
class Item(BaseModel):
    quantity: int

item = Item(quantity="5")  # Automatically converts "5" to 5
print(item.quantity)  # 5 (int)

# Built-in validation
class Email(BaseModel):
    email: str

# email = Email(email="invalid")  # Raises validation error

# Field function with constraints
class OrderItem(BaseModel):
    product_name: str = Field(description="Name of the product")
    quantity: int = Field(gt=0, description="Must be greater than 0")
    price: float = Field(ge=0.0, description="Must be non-negative")
    discount_code: Optional[str] = Field(
        default=None,
        pattern=r"^[A-Z0-9]{6}$",  # Regex validation
        description="6-character uppercase code"
    )

# Convert to dict/json
person_dict = person.dict()
person_json = person.json()
```

### 4. JSON Mode

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")

prompt = """
Extract the following information from the text and return ONLY valid JSON:
- name
- age  
- occupation

Text: "John Smith is a 35-year-old software engineer."
"""

response = llm.invoke(prompt)
print(response.content)

# Parse JSON
import json
data = json.loads(response.content)
```

### When to Use What?

| Method | Use When | Validation | Output Type |
|--------|----------|------------|-------------|
| **TypedDict** | Simple type hints, no validation needed | No | dict |
| **Pydantic** | Need validation, complex models | Yes | Pydantic object |
| **with_structured_output** | Model supports native structured output | Yes | dict/Pydantic |
| **JSON Mode** | Manual JSON parsing acceptable | Manual | str (JSON) |

### Important Notes

- Always specify clear instructions in your prompt
- Different models have different structured output capabilities
- Test with sample data before production use
- Handle parsing errors gracefully

---

## 6. Output Parsers

### What are Output Parsers?

Output Parsers in LangChain help convert **raw LLM responses** into structured formats like JSON, CSV, Pydantic models, and more. They ensure consistency, validation, and ease of use.

### 1. StrOutputParser

The simplest output parser - returns plain string output.

```python
from langchain.schema import StrOutputParser
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")
parser = StrOutputParser()

# Chain together
chain = llm | parser

response = chain.invoke("What is the capital of France?")
print(response)  # "The capital of France is Paris."
print(type(response))  # <class 'str'>
```

### 2. JSONOutputParser

Parses JSON output from the LLM.

```python
from langchain.output_parsers import JSONOutputParser
from langchain.prompts import PromptTemplate

# Define what we want
parser = JSONOutputParser()

prompt = PromptTemplate(
    template="""
    Extract information about the person and return as JSON:
    {format_instructions}
    
    Text: {text}
    """,
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser

result = chain.invoke({
    "text": "John Doe is a 30-year-old software engineer from New York."
})

print(result)
# Output: {'name': 'John Doe', 'age': 30, 'occupation': 'software engineer', 'location': 'New York'}
```

### 3. StructuredOutputParser

Extracts structured JSON data based on predefined field schemas.

```python
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

# Define response schema
response_schemas = [
    ResponseSchema(name="name", description="Person's name"),
    ResponseSchema(name="age", description="Person's age"),
    ResponseSchema(name="occupation", description="Person's job")
]

parser = StructuredOutputParser.from_response_schemas(response_schemas)

prompt = PromptTemplate(
    template="""
    Extract information from the text below.
    {format_instructions}
    
    Text: {text}
    """,
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser

result = chain.invoke({
    "text": "Sarah Johnson is a 28-year-old data scientist."
})

print(result)
# Output: {'name': 'Sarah Johnson', 'age': '28', 'occupation': 'data scientist'}
```

### 4. PydanticOutputParser

Uses Pydantic models for validation and parsing.

```python
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# Define Pydantic model
class Person(BaseModel):
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age in years")
    occupation: str = Field(description="Person's job title")
    location: str = Field(description="Person's city")

parser = PydanticOutputParser(pydantic_object=Person)

prompt = PromptTemplate(
    template="""
    Extract person information from the text.
    {format_instructions}
    
    Text: {text}
    """,
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser

result = chain.invoke({
    "text": "Alice Williams, 32, works as a marketing manager in Boston."
})

print(result)
# Output: Person(name='Alice Williams', age=32, occupation='marketing manager', location='Boston')
print(result.name)  # 'Alice Williams'
print(result.age)   # 32
```

### Comparison of Output Parsers

| Parser | Output Type | Validation | Best For |
|--------|-------------|------------|----------|
| **StrOutputParser** | str | No | Simple text responses |
| **JSONOutputParser** | dict | Basic | Flexible JSON structure |
| **StructuredOutputParser** | dict | Field-level | Predefined schemas |
| **PydanticOutputParser** | Pydantic | Full | Complex models with validation |

---

## 7. Chains

### What & Why?

**Chains** allow you to combine multiple components (prompts, models, parsers, etc.) into a single workflow. They enable complex multi-step operations.

**Why use Chains?**
- Modular and reusable workflows
- Easy to debug and maintain
- Compose complex AI applications

### 1. Simple Chain

A basic chain linking prompt → model → parser.

```python
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

# Components
prompt = PromptTemplate(
    template="Tell me a {adjective} joke about {topic}",
    input_variables=["adjective", "topic"]
)
llm = ChatOpenAI(model="gpt-4")
parser = StrOutputParser()

# Create chain
chain = prompt | llm | parser

# Execute
result = chain.invoke({
    "adjective": "funny",
    "topic": "programming"
})

print(result)
```

### 2. Sequential Chain

Execute multiple chains in sequence, passing output from one to the next.

```python
from langchain.chains import LLMChain, SequentialChain

# Chain 1: Generate a topic
topic_prompt = PromptTemplate(
    template="Suggest a topic about {subject}",
    input_variables=["subject"]
)
topic_chain = LLMChain(llm=llm, prompt=topic_prompt, output_key="topic")

# Chain 2: Write about the topic
content_prompt = PromptTemplate(
    template="Write a short paragraph about {topic}",
    input_variables=["topic"]
)
content_chain = LLMChain(llm=llm, prompt=content_prompt, output_key="content")

# Combine into sequential chain
overall_chain = SequentialChain(
    chains=[topic_chain, content_chain],
    input_variables=["subject"],
    output_variables=["topic", "content"]
)

result = overall_chain({
    "subject": "artificial intelligence"
})

print("Topic:", result["topic"])
print("Content:", result["content"])
```

### 3. Parallel Chain

Execute multiple chains in parallel and combine results.

```python
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# Create multiple chains
chain1 = LLMChain(
    llm=llm,
    prompt=PromptTemplate(
        template="What are pros of {topic}?",
        input_variables=["topic"]
    ),
    output_key="pros"
)

chain2 = LLMChain(
    llm=llm,
    prompt=PromptTemplate(
        template="What are cons of {topic}?",
        input_variables=["topic"]
    ),
    output_key="cons"
)

# Execute in parallel using RunnableParallel (covered in LCEL section)
from langchain.schema.runnable import RunnableParallel

parallel_chain = RunnableParallel(
    pros=chain1,
    cons=chain2
)

result = parallel_chain.invoke({"topic": "remote work"})

print("Pros:", result["pros"])
print("Cons:", result["cons"])
```

### 4. Conditional Chain

Route to different chains based on conditions.

```python
from langchain.schema.runnable import RunnableBranch

# Define different chains for different languages
english_chain = PromptTemplate.from_template(
    "Translate to Spanish: {text}"
) | llm

spanish_chain = PromptTemplate.from_template(
    "Translate to English: {text}"
) | llm

# Condition function
def is_english(x):
    # Simple check (in practice, use language detection)
    return "hello" in x["text"].lower() or "hi" in x["text"].lower()

# Create branching
branch = RunnableBranch(
    (is_english, english_chain),  # if English, translate to Spanish
    spanish_chain  # default: translate to English
)

result1 = branch.invoke({"text": "Hello, how are you?"})
result2 = branch.invoke({"text": "Hola, ¿cómo estás?"})

print(result1.content)
print(result2.content)
```

---

## 8. Runnables

### The Why

**Runnables** are the core abstraction in LangChain that provide a standard interface for:
- **Composability**: Chain components together easily
- **Streaming**: Stream outputs in real-time
- **Async support**: Run operations asynchronously
- **Batch processing**: Process multiple inputs efficiently
- **Parallel execution**: Run multiple operations concurrently

### The What

A **Runnable** is any object that implements the `Runnable` interface with core methods:
- `invoke()`: Process a single input
- `batch()`: Process multiple inputs
- `stream()`: Stream output
- `ainvoke()`: Async version of invoke

### Core Runnable Methods

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import StrOutputParser

llm = ChatOpenAI(model="gpt-4")
prompt = PromptTemplate.from_template("Tell me about {topic}")
chain = prompt | llm | StrOutputParser()

# 1. invoke() - Single input
result = chain.invoke({"topic": "Python"})
print(result)

# 2. batch() - Multiple inputs
results = chain.batch([
    {"topic": "Python"},
    {"topic": "JavaScript"},
    {"topic": "Go"}
])
for r in results:
    print(r)

# 3. stream() - Streaming output
for chunk in chain.stream({"topic": "AI"}):
    print(chunk, end="", flush=True)

# 4. ainvoke() - Async invocation
import asyncio

async def async_example():
    result = await chain.ainvoke({"topic": "Quantum Computing"})
    print(result)

asyncio.run(async_example())
```

### Runnable Operators

```python
# Pipe operator | for sequential composition
chain = prompt | llm | parser

# Equivalent to:
# result = parser.invoke(llm.invoke(prompt.invoke(input)))

# Parallel composition with RunnableParallel
from langchain.schema.runnable import RunnableParallel

parallel = RunnableParallel(
    joke=joke_chain,
    poem=poem_chain
)
```

---

## 9. LCEL (LangChain Expression Language)

LCEL is a declarative way to compose chains using simple syntax (the `|` operator). It provides a clean, readable way to build complex pipelines.

### Key LCEL Primitives

### 1. RunnableSequence

Sequential execution of multiple runnables.

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

# Create components
prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
llm = ChatOpenAI(model="gpt-4")
output_parser = StrOutputParser()

# Chain using LCEL (| operator)
chain = prompt | llm | output_parser

# This creates a RunnableSequence internally
result = chain.invoke({"topic": "cats"})
print(result)
```

**What happens behind the scenes:**
1. `prompt.invoke({"topic": "cats"})` → creates ChatPromptValue
2. `llm.invoke(ChatPromptValue)` → generates AI message
3. `output_parser.invoke(AIMessage)` → extracts string

### 2. RunnableParallel

Execute multiple runnables in parallel with the same input.

```python
from langchain.schema.runnable import RunnableParallel

# Define individual chains
pros_chain = (
    ChatPromptTemplate.from_template("What are the pros of {topic}?")
    | llm
    | StrOutputParser()
)

cons_chain = (
    ChatPromptTemplate.from_template("What are the cons of {topic}?")
    | llm
    | StrOutputParser()
)

summary_chain = (
    ChatPromptTemplate.from_template("Give a one-line summary of {topic}")
    | llm
    | StrOutputParser()
)

# Combine in parallel
parallel_chain = RunnableParallel(
    pros=pros_chain,
    cons=cons_chain,
    summary=summary_chain
)

# Execute
result = parallel_chain.invoke({"topic": "artificial intelligence"})

print("Pros:", result["pros"])
print("Cons:", result["cons"])
print("Summary:", result["summary"])
```

### 3. RunnablePassthrough

Pass input through without modification (useful for preserving context).

```python
from langchain.schema.runnable import RunnablePassthrough

# Example: Pass original question along with answer
chain = (
    RunnableParallel(
        question=RunnablePassthrough(),  # Pass through original
        answer=ChatPromptTemplate.from_template("Answer: {question}") | llm
    )
)

result = chain.invoke({"question": "What is LangChain?"})

print("Original Question:", result["question"])
print("Answer:", result["answer"].content)
```

**Advanced usage with assign:**

```python
chain = (
    RunnablePassthrough.assign(
        answer=ChatPromptTemplate.from_template("Answer {question}") | llm
    )
)

result = chain.invoke({"question": "What is Python?"})
# Output: {"question": "What is Python?", "answer": AIMessage(...)}
```

### 4. RunnableLambda

Apply custom Python functions within a chain.

```python
from langchain.schema.runnable import RunnableLambda

# Custom function
def extract_first_word(text: str) -> str:
    return text.split()[0]

# Use in chain
chain = (
    ChatPromptTemplate.from_template("Write a sentence about {topic}")
    | llm
    | StrOutputParser()
    | RunnableLambda(extract_first_word)  # Custom processing
)

result = chain.invoke({"topic": "space"})
print(result)  # Prints only the first word

# Another example: Data transformation
def to_uppercase(data: dict) -> dict:
    return {k: v.upper() if isinstance(v, str) else v for k, v in data.items()}

transform_chain = (
    RunnablePassthrough()
    | RunnableLambda(to_uppercase)
)

result = transform_chain.invoke({"name": "john", "city": "paris"})
print(result)  # {'name': 'JOHN', 'city': 'PARIS'}
```

### 5. RunnableBranch

Conditional routing based on custom logic.

```python
from langchain.schema.runnable import RunnableBranch

# Define condition functions
def is_question(x):
    return "?" in x["text"]

def is_greeting(x):
    greetings = ["hello", "hi", "hey"]
    return any(g in x["text"].lower() for g in greetings)

# Define different chains
question_chain = (
    ChatPromptTemplate.from_template("Answer this question: {text}")
    | llm
    | StrOutputParser()
)

greeting_chain = (
    ChatPromptTemplate.from_template("Respond to greeting: {text}")
    | llm
    | StrOutputParser()
)

default_chain = (
    ChatPromptTemplate.from_template("Process statement: {text}")
    | llm
    | StrOutputParser()
)

# Create branch
branch = RunnableBranch(
    (is_question, question_chain),
    (is_greeting, greeting_chain),
    default_chain  # default if no condition matches
)

# Test different inputs
result1 = branch.invoke({"text": "What is AI?"})
result2 = branch.invoke({"text": "Hello there!"})
result3 = branch.invoke({"text": "The sky is blue."})

print(result1)
print(result2)
print(result3)
```

### Complete LCEL Example

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnablePassthrough

llm = ChatOpenAI(model="gpt-4", temperature=0.7)

# Step 1: Generate topic
topic_chain = (
    ChatPromptTemplate.from_template("Suggest a random topic about {subject}")
    | llm
    | StrOutputParser()
)

# Step 2: Parallel analysis
analysis_chain = RunnableParallel(
    pros=ChatPromptTemplate.from_template("List 3 pros of {topic}") | llm | StrOutputParser(),
    cons=ChatPromptTemplate.from_template("List 3 cons of {topic}") | llm | StrOutputParser(),
)

# Step 3: Combine everything
final_chain = (
    {"subject": RunnablePassthrough()}
    | RunnableParallel(
        subject=lambda x: x["subject"],
        topic=topic_chain
    )
    | RunnableParallel(
        original_subject=lambda x: x["subject"],
        generated_topic=lambda x: x["topic"],
        analysis=lambda x: analysis_chain.invoke({"topic": x["topic"]})
    )
)

# Execute
result = final_chain.invoke("technology")

print("Subject:", result["original_subject"])
print("Generated Topic:", result["generated_topic"])
print("Pros:", result["analysis"]["pros"])
print("Cons:", result["analysis"]["cons"])
```

---

## 10. Document Loaders

### What is RAG?

**RAG (Retrieval-Augmented Generation)** is a technique that combines information retrieval with language generation. The model retrieves relevant documents from a knowledge base and uses them as context to generate accurate responses.

**Benefits:**
1. Use of up-to-date information
2. Better privacy (data stays local)
3. No limit on document size
4. Reduces hallucinations

### What are Document Loaders?

Document loaders are components used to **load data from various sources** into a standardized format (Document objects), which can then be used for chunking, embedding, retrieval, and generation.

### Common Document Loaders

### 1. TextLoader

Reads plain text (.txt) files.

```python
from langchain.document_loaders import TextLoader

# Load a text file
loader = TextLoader("path/to/file.txt")
documents = loader.load()

print(documents[0].page_content)
print(documents[0].metadata)

# With encoding
loader = TextLoader("path/to/file.txt", encoding="utf-8")
documents = loader.load()
```

**Use Case:** Chat logs, transcripts, code snippets
**Limitation:** Works only with .txt files

### 2. PyPDFLoader

Load content from PDF files (each page becomes a Document).

```python
from langchain.document_loaders import PyPDFLoader

loader = PyPDFLoader("path/to/document.pdf")
documents = loader.load()

# Each page is a separate document
for i, doc in enumerate(documents):
    print(f"Page {i+1}:")
    print(doc.page_content[:200])
    print(doc.metadata)
    print()

# Load specific pages
pages = loader.load_and_split()
```

**Limitations:**
- Not great with scanned PDFs
- Struggles with complex layouts
- Uses PyPDF library under the hood

### 3. DirectoryLoader

Load multiple documents from a directory.

```python
from langchain.document_loaders import DirectoryLoader, TextLoader

# Load all .txt files from directory
loader = DirectoryLoader(
    "path/to/directory",
    glob="**/*.txt",
    loader_cls=TextLoader
)
documents = loader.load()

print(f"Loaded {len(documents)} documents")

# Load PDFs
from langchain.document_loaders import PyPDFLoader

pdf_loader = DirectoryLoader(
    "path/to/pdfs",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
)
pdf_documents = pdf_loader.load()
```

### 4. Load vs Lazy Load

```python
# Regular load() - loads all documents into memory
loader = DirectoryLoader("path/to/large_directory")
documents = loader.load()  # All loaded at once

# Lazy load() - loads documents one at a time (memory efficient)
loader = DirectoryLoader("path/to/large_directory")
for doc in loader.lazy_load():
    process(doc)  # Process one at a time
    # Previous documents can be garbage collected
```

**When to use lazy load:**
- Large directories with many files
- Limited memory
- Processing documents one at a time

### 5. WebBaseLoader

Load content from web pages.

```python
from langchain.document_loaders import WebBaseLoader

# Load single URL
loader = WebBaseLoader("https://example.com/article")
documents = loader.load()

print(documents[0].page_content)

# Load multiple URLs
urls = [
    "https://example.com/page1",
    "https://example.com/page2",
    "https://example.com/page3"
]
loader = WebBaseLoader(urls)
documents = loader.load()

# Custom BeautifulSoup parsing
from bs4 import BeautifulSoup

loader = WebBaseLoader(
    "https://example.com",
    bs_kwargs={"parse_only": BeautifulSoup.SoupStrainer(class_="article-content")}
)
```

**When to Use:** Blogs, news articles, static websites
**Limitations:**
- Doesn't handle JavaScript-heavy pages
- Only loads static content

### 6. CSVLoader

Load CSV files (one document per row by default).

```python
from langchain.document_loaders import CSVLoader

# Basic usage
loader = CSVLoader("path/to/data.csv")
documents = loader.load()

# Specify source column
loader = CSVLoader(
    "path/to/data.csv",
    source_column="title"
)

# Custom field names
loader = CSVLoader(
    "path/to/data.csv",
    csv_args={
        "delimiter": ",",
        "quotechar": '"',
        "fieldnames": ["name", "age", "city"]
    }
)
```

### 7. Other Document Loaders

```python
# UnstructuredFileLoader - handles many file types
from langchain.document_loaders import UnstructuredFileLoader
loader = UnstructuredFileLoader("document.docx")

# JSONLoader
from langchain.document_loaders import JSONLoader
loader = JSONLoader(
    file_path="data.json",
    jq_schema=".messages[].content"
)

# NotionDirectoryLoader
from langchain.document_loaders import NotionDirectoryLoader
loader = NotionDirectoryLoader("path/to/notion/export")

# GitLoader
from langchain.document_loaders import GitLoader
loader = GitLoader(
    clone_url="https://github.com/user/repo",
    repo_path="./repo",
    branch="main"
)
```

---

## 11. Text Splitters

### What is Text Splitting?

Text Splitting is the process of breaking **large chunks of text** into smaller, manageable pieces (chunks) that an LLM can handle effectively.

### Why Text Splitting?

1. **Overcoming model limitations**: Many models have maximum input size constraints
2. **Downstream tasks**: Improves embeddings, retrieval, and generation
3. **Optimizing resources**: More memory-efficient and allows parallelization

### Types of Text Splitters

### 1. Length-Based Text Splitting

Split by character count or token count.

```python
from langchain.text_splitter import CharacterTextSplitter

text = """
Space exploration has led to incredible scientific discoveries. 
From landing on the Moon to exploring Mars, humanity continues 
to push the boundaries of what's possible beyond our planet.

These missions have not only expanded our knowledge of the 
universe but have also contributed to advancements in technology 
here on Earth. Satellite communications, GPS, and even certain 
medical imaging techniques trace their roots back to innovations 
driven by space programs.
"""

# Character-based splitting
splitter = CharacterTextSplitter(
    chunk_size=100,  # Maximum characters per chunk
    chunk_overlap=20,  # Overlap between chunks
    separator="\n"
)

chunks = splitter.split_text(text)

for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(chunk)
    print(f"Length: {len(chunk)}")
    print()
```

**Output example:**
```
Chunk 1:
Space exploration has led to incredible scientific discoveries. From landing 
on the Moon to explorin
Length: 100

Chunk 2:
g Mars, humanity continues to push the boundaries of what's possible beyond our 
planet. These missi
Length: 100
```

### 2. Text-Structured Based (RecursiveCharacterTextSplitter)

Intelligently splits on multiple separators in order of preference.

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text = """
My name is Nitish 
I am 35 years old
I live in Gurgaon
How are you
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
    separators=["\n\n", "\n", " ", ""]  # Try in this order
)

chunks = splitter.split_text(text)

for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}: {chunk}")
```

**How it works:**
1. First tries to split on `\n\n` (paragraphs)
2. If chunks still too large, tries `\n` (lines)
3. Then spaces
4. Finally individual characters

### 3. Document-Structured Based

Specialized splitters for specific document types.

```python
# Markdown Splitter
from langchain.text_splitter import MarkdownTextSplitter

markdown_text = """
# Heading 1
Content under heading 1

## Heading 2
Content under heading 2

### Heading 3
More content
"""

markdown_splitter = MarkdownTextSplitter(chunk_size=100)
chunks = markdown_splitter.split_text(markdown_text)

# Python Code Splitter
from langchain.text_splitter import PythonCodeTextSplitter

python_code = """
def hello():
    print("Hello")

class MyClass:
    def __init__(self):
        self.value = 42
    
    def method(self):
        return self.value
"""

code_splitter = PythonCodeTextSplitter(chunk_size=100)
chunks = code_splitter.split_text(python_code)

# HTML Splitter
from langchain.text_splitter import HTMLHeaderTextSplitter

html = """
<html>
    <h1>Title</h1>
    <p>Paragraph 1</p>
    <h2>Subtitle</h2>
    <p>Paragraph 2</p>
</html>
"""

headers_to_split_on = [
    ("h1", "Header 1"),
    ("h2", "Header 2"),
]

html_splitter = HTMLHeaderTextSplitter(headers_to_split_on)
chunks = html_splitter.split_text(html)
```

### 4. Semantic Meaning Based

Split based on semantic similarity rather than fixed rules.

```python
from langchain.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

text = """
Farmers were working hard in the fields, preparing the soil and 
planting seeds for the next season. The sun was bright, and the 
air smelled of earth and fresh grass. 

The Indian Premier League (IPL) is the biggest cricket league in 
the world. People all over the world watch the matches and cheer 
for their favourite teams.

Terrorism is a big danger to peace and safety. It causes harm to 
people and creates fear in cities and villages.
"""

embeddings = OpenAIEmbeddings()

semantic_splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="percentile"  # or "standard_deviation", "interquartile"
)

chunks = semantic_splitter.split_text(text)

for i, chunk in enumerate(chunks):
    print(f"Semantic Chunk {i+1}:")
    print(chunk)
    print()
```

**How it works:**
- Embeds sentences
- Measures similarity between adjacent sentences
- Splits where similarity drops significantly

### Best Practices

```python
# For general text documents
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

# For code
from langchain.text_splitter import Language, RecursiveCharacterTextSplitter

python_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=500,
    chunk_overlap=50
)

# For semantic splitting
from langchain.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

semantic_splitter = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95
)
```

---

## 12. Vector Stores

### Why Vector Stores?

Vector stores are essential for:
- **Semantic search**: Find similar content based on meaning
- **RAG applications**: Retrieve relevant context for generation
- **Recommendation systems**: Find similar items
- **Image/multimedia search**: Search by content similarity

### What are Vector Stores?

A **vector store** is a system designed to store and retrieve data represented as numerical vectors (embeddings).

**Key Features:**
1. **Storage**: Store vectors and metadata (in-memory or on-disk)
2. **Similarity Search**: Retrieve vectors most similar to a query
3. **Indexing**: Fast similarity searches on high-dimensional vectors
4. **CRUD Operations**: Add, read, update, delete vectors

### Vector Store vs Vector Database

**Vector Store:**
- Lightweight library for storing vectors
- Focuses on similarity search
- May lack traditional database features
- Ideal for prototyping, smaller-scale apps
- Example: FAISS

**Vector Database:**
- Full-fledged database system
- Distributed architecture
- Durability, replication, backup
- Authentication/authorization
- Geared for production
- Examples: Milvus, Qdrant, Weaviate, Pinecone

### Vector Stores in LangChain

**Features:**
- Supports multiple backends (FAISS, Pinecone, Chroma, Qdrant, Weaviate)
- Common interface (easy to swap backends)
- Metadata handling (filter by metadata)

### Chroma Vector Store

Chroma is a lightweight, open-source vector database ideal for local development.

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader

# Step 1: Load documents
loader = TextLoader("documents.txt")
documents = loader.load()

# Step 2: Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)

# Step 3: Create embeddings
embeddings = OpenAIEmbeddings()

# Step 4: Create vector store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  # Save to disk
)

# Persist the database
vectorstore.persist()

# Later, load existing database
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)
```

### Basic Vector Store Operations

```python
# 1. Add documents
vectorstore.add_documents(new_chunks)

# 2. Similarity search
query = "What is LangChain?"
results = vectorstore.similarity_search(query, k=3)

for doc in results:
    print(doc.page_content)
    print(doc.metadata)
    print()

# 3. Similarity search with scores
results_with_scores = vectorstore.similarity_search_with_score(query, k=3)

for doc, score in results_with_scores:
    print(f"Score: {score}")
    print(doc.page_content)
    print()

# 4. Search with metadata filter
results = vectorstore.similarity_search(
    query,
    k=3,
    filter={"source": "document1.pdf"}
)

# 5. MMR search (Maximal Marginal Relevance)
results = vectorstore.max_marginal_relevance_search(
    query,
    k=3,
    fetch_k=10  # Fetch more candidates, return diverse top k
)

# 6. Delete documents
vectorstore.delete(ids=["doc_id_1", "doc_id_2"])
```

### Complete Example

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# Sample documents
documents = [
    "LangChain is a framework for developing applications powered by language models.",
    "Vector stores help in similarity search and retrieval.",
    "RAG combines retrieval with generation for better answers.",
    "Python is a popular programming language for AI development."
]

# Create chunks (in real scenario, load from files)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100)
chunks = text_splitter.create_documents(documents)

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

# Create retrieval chain
llm = ChatOpenAI(model="gpt-4")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 2})
)

# Query
question = "What is RAG?"
answer = qa_chain.invoke(question)
print(answer)
```

### Other Vector Store Options

```python
# FAISS (Facebook AI Similarity Search)
from langchain_community.vectorstores import FAISS

faiss_db = FAISS.from_documents(chunks, embeddings)
faiss_db.save_local("faiss_index")

# Pinecone (cloud-based)
from langchain_community.vectorstores import Pinecone
import pinecone

pinecone.init(api_key="your-api-key", environment="us-west1-gcp")
pinecone_db = Pinecone.from_documents(chunks, embeddings, index_name="my-index")

# Qdrant
from langchain_community.vectorstores import Qdrant

qdrant_db = Qdrant.from_documents(
    chunks,
    embeddings,
    location=":memory:"  # or URL for cloud
)
```

---

## 13. Retrievers

### What are Retrievers?

A **retriever** is a component that fetches relevant documents from a data source in response to a user's query.

**Key Points:**
- Multiple types of retrievers available
- All retrievers in LangChain are runnables
- Can be chained with other components

### Types of Retrievers

### 1. Wikipedia Retriever

Queries Wikipedia API for relevant content.

```python
from langchain.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(
    top_k_results=3,
    doc_content_chars_max=1000
)

# Retrieve documents
docs = retriever.get_relevant_documents("Artificial Intelligence")

for doc in docs:
    print(doc.page_content[:200])
    print(doc.metadata)
    print()
```

### 2. Vector Store Retriever

Most common retriever - searches vector store by semantic similarity.

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(documents, embeddings)

# Create retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Use retriever
docs = retriever.get_relevant_documents("What is LangChain?")

# In a chain
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

llm = ChatOpenAI()
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

answer = qa_chain.invoke("What is LangChain?")
```

### 3. Maximal Marginal Relevance (MMR)

MMR reduces redundancy while maintaining relevance.

**How it works:**
1. Retrieve top-k most similar documents
2. Select most similar document
3. Select next documents that are both:
   - Similar to query
   - Dissimilar to already selected documents

```python
# Create MMR retriever
mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,           # Number of documents to return
        "fetch_k": 20,    # Number of documents to fetch before MMR
        "lambda_mult": 0.5  # 0 = max diversity, 1 = max relevance
    }
)

docs = mmr_retriever.get_relevant_documents("machine learning")

# lambda_mult examples:
# lambda_mult=1.0 → Only relevance (like similarity search)
# lambda_mult=0.5 → Balance between relevance and diversity
# lambda_mult=0.0 → Maximum diversity
```

### 4. Multi-Query Retriever

Generates multiple queries from a single user query to improve retrieval.

```python
from langchain.retrievers import MultiQueryRetriever
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)

# Create multi-query retriever
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

# Single user query → Multiple generated queries
question = "What are the applications of AI?"

# Internally generates queries like:
# - "What are AI applications?"
# - "How is AI used in practice?"
# - "What problems does AI solve?"

docs = multi_query_retriever.get_relevant_documents(question)

# See generated queries
import logging
logging.basicConfig()
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

docs = multi_query_retriever.get_relevant_documents(question)
```

### 5. Contextual Compression Retriever

Compresses retrieved documents to keep only relevant content.

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)

# Create compressor
compressor = LLMChainExtractor.from_llm(llm)

# Create compression retriever
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever()
)

# Retrieve and compress
compressed_docs = compression_retriever.get_relevant_documents(
    "What is machine learning?"
)

# Documents are automatically compressed to relevant parts only
for doc in compressed_docs:
    print(doc.page_content)
```

**With Embeddings Filter:**

```python
from langchain.retrievers.document_compressors import EmbeddingsFilter

embeddings_filter = EmbeddingsFilter(
    embeddings=embeddings,
    similarity_threshold=0.76
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=embeddings_filter,
    base_retriever=vectorstore.as_retriever()
)
```

### 6. More Retrievers

```python
# Parent Document Retriever
# Retrieve small chunks but return larger parent documents
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore

store = InMemoryStore()

parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=small_splitter,
    parent_splitter=large_splitter
)

# Self-Query Retriever
# Parse natural language queries into structured metadata filters
from langchain.retrievers import SelfQueryRetriever

metadata_field_info = [
    {
        "name": "genre",
        "description": "The genre of the movie",
        "type": "string"
    },
    {
        "name": "year",
        "description": "The year the movie was released",
        "type": "integer"
    }
]

self_query_retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="Movie information",
    metadata_field_info=metadata_field_info
)

# Query: "Show me action movies from 2020"
# Automatically converts to: similarity search + filter {"genre": "action", "year": 2020}
```

---

## 14. RAG (Retrieval-Augmented Generation)

### What is In-Context Learning?

**In-Context Learning** is a core capability of LLMs where the model learns to solve a task purely by seeing examples in the prompt—without updating its weights.

**Emergent Property:** A behavior that suddenly appears when a system reaches certain scale/complexity, even though not explicitly programmed.

### Understanding RAG

RAG consists of 4 main steps:

### 1. Indexing

Preparing your knowledge base for efficient search.

**Sub-steps:**

**a) Document Ingestion**
```python
from langchain.document_loaders import PyPDFLoader

loader = PyPDFLoader("research_paper.pdf")
documents = loader.load()
```

**b) Text Chunking**
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)
```

**c) Embedding Generation**
```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()
# Converts each chunk into a dense vector
```

**d) Storage in Vector Store**
```python
from langchain_community.vectorstores import Chroma

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./db"
)
```

### 2. Retrieval

Finding the most relevant pieces of information based on user's question.

```python
# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Retrieve relevant documents
query = "What is the attention mechanism?"
relevant_docs = retriever.get_relevant_documents(query)
```

### 3. Augmentation

Combining retrieved documents with user's query to form enriched prompt.

```python
from langchain.prompts import ChatPromptTemplate

template = """
Answer the question based on the following context:

Context: {context}

Question: {question}

Answer:
"""

prompt = ChatPromptTemplate.from_template(template)

# Format with retrieved context
context = "\n\n".join([doc.page_content for doc in relevant_docs])
formatted_prompt = prompt.format(context=context, question=query)
```

### 4. Generation

LLM generates response using query and retrieved context.

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")
response = llm.invoke(formatted_prompt)
print(response.content)
```

### Complete RAG Example

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA

# 1. Indexing
loader = PyPDFLoader("document.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)

embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)

# 2. Retrieval + 3. Augmentation + 4. Generation
llm = ChatOpenAI(model="gpt-4", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",  # or "map_reduce", "refine", "map_rerank"
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
)

# Query
question = "What are the main findings of the paper?"
answer = qa_chain.invoke(question)
print(answer["result"])
```

---

## 15. RAG using LangChain

### Problem Statement

Build a production-ready RAG system with:
- Document ingestion
- Efficient retrieval
- High-quality generation
- Proper evaluation

### Plan of Action

1. **Indexing**: Document Ingestion, Text Splitting, Vector Store
2. **Retrieval**: Pre-retrieval, During Retrieval, Post-Retrieval
3. **Augmentation**: Prompt Templating, Answer grounding, Context optimization
4. **Generation**: Answer with Citation, Guard railing
5. **Evaluation**: Ragas, LangSmith
6. **System Design**: Multimodal, Agentic, Memory-based
7. **UI Enhancements**

### Improvements

#### Pre-Retrieval

**Query Rewriting:**
```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

query_rewriter_prompt = ChatPromptTemplate.from_template("""
Rewrite the following query to be more specific and clear for retrieval:

Original Query: {query}

Rewritten Query:
""")

llm = ChatOpenAI()
query_rewriter = query_rewriter_prompt | llm

original_query = "AI stuff"
rewritten = query_rewriter.invoke({"query": original_query})
# Output: "Applications and techniques in Artificial Intelligence"
```

**Multi-Query Generation:**
```python
from langchain.retrievers import MultiQueryRetriever

multi_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

# Generates multiple variations of the query
docs = multi_retriever.get_relevant_documents("AI applications")
```

**Domain-Aware Routing:**
```python
from langchain.schema.runnable import RunnableBranch

def is_technical_query(x):
    technical_keywords = ["algorithm", "implementation", "code"]
    return any(kw in x["query"].lower() for kw in technical_keywords)

technical_retriever = vectorstore_technical.as_retriever()
general_retriever = vectorstore_general.as_retriever()

routing_retriever = RunnableBranch(
    (is_technical_query, technical_retriever),
    general_retriever
)
```

#### During Retrieval

**MMR (Maximal Marginal Relevance):**
```python
mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5}
)
```

**Hybrid Retrieval:**
```python
from langchain.retrievers import BM25Retriever, EnsembleRetriever

# Keyword-based retriever
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

# Vector-based retriever
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Combine both
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

docs = ensemble_retriever.get_relevant_documents("machine learning")
```

**Reranking:**
```python
from langchain.retrievers.document_compressors import CohereRerank
from langchain.retrievers import ContextualCompressionRetriever

reranker = CohereRerank(api_key="your-api-key", top_n=3)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 10})
)

# Retrieves 10, reranks, returns top 3
docs = compression_retriever.get_relevant_documents(query)
```

#### Post-Retrieval

**Contextual Compression:**
```python
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever()
)
```

#### Augmentation

**Prompt Templating:**
```python
template = """
You are a helpful assistant. Answer based ONLY on the context provided.

Context:
{context}

Question: {question}

If the answer cannot be found in the context, say "I don't have enough information to answer this question."

Answer:
"""

prompt = ChatPromptTemplate.from_template(template)
```

**Answer Grounding:**
```python
grounded_template = """
Context:
{context}

Question: {question}

Instructions:
1. Answer based ONLY on the provided context
2. Quote relevant parts of the context to support your answer
3. If the context doesn't contain the answer, explicitly state this

Answer:
"""
```

**Context Window Optimization:**
```python
# Limit context size
def optimize_context(docs, max_tokens=2000):
    context = ""
    token_count = 0
    
    for doc in docs:
        doc_tokens = len(doc.page_content.split())
        if token_count + doc_tokens > max_tokens:
            break
        context += doc.page_content + "\n\n"
        token_count += doc_tokens
    
    return context

optimized_context = optimize_context(relevant_docs)
```

#### Generation

**Answer with Citations:**
```python
citation_template = """
Answer the question based on the context. Include citations [1], [2], etc.

Context:
{context_with_numbers}

Question: {question}

Answer (with citations):
"""

def add_citations(docs):
    context = ""
    for i, doc in enumerate(docs, 1):
        context += f"[{i}] {doc.page_content}\n\n"
    return context

context_with_numbers = add_citations(relevant_docs)
```

**Guard Railing:**
```python
from langchain.chains import LLMChain

guard_prompt = ChatPromptTemplate.from_template("""
Evaluate if the following answer is appropriate and factual:

Answer: {answer}

Is this answer appropriate? (yes/no)
Explanation:
""")

guard_chain = guard_prompt | llm

# Check generated answer
result = qa_chain.invoke(question)
guard_result = guard_chain.invoke({"answer": result})
```

### Complete Production RAG System

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.prompts import ChatPromptTemplate
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema import StrOutputParser

# 1. Indexing
loader = PyPDFLoader("document.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)

embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)

# 2. Advanced Retrieval
base_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20}
)

llm = ChatOpenAI(model="gpt-4", temperature=0)

compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

# 3. Augmentation + Generation
template = """
Answer the question based ONLY on the following context:

{context}

Question: {question}

Provide a detailed answer with citations [1], [2], etc. where applicable.
If the answer is not in the context, say so explicitly.

Answer:
"""

prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join([f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs)])

rag_chain = (
    {
        "context": compression_retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# Use the chain
question = "What are the key findings?"
answer = rag_chain.invoke(question)
print(answer)
```

---

## 16. Tools

### Overview

A **tool** is a Python function (or API) packaged so the LLM can understand and call it when needed.

### How Tools Fit into the Agent Ecosystem

An **AI agent** is an LLM-powered system that can autonomously think, decide, and take actions using external tools or APIs to achieve a goal.

**Flow:**
1. User gives task to agent
2. Agent thinks about what to do
3. Agent decides to use a tool
4. Agent calls tool and gets result
5. Agent uses result to continue or complete task

### Built-in Tools

Pre-built, production-ready tools provided by LangChain.

```python
# Wikipedia Tool
from langchain.tools import WikipediaQueryRun
from langchain.utilities import WikipediaAPIWrapper

wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

result = wikipedia.run("Artificial Intelligence")
print(result)

# DuckDuckGo Search Tool
from langchain.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()
result = search.run("latest AI news")
print(result)

# Calculator Tool
from langchain.tools import Tool
from langchain.chains import LLMMathChain

llm_math = LLMMathChain.from_llm(llm=llm)

calculator = Tool(
    name="Calculator",
    func=llm_math.run,
    description="Useful for math calculations"
)

result = calculator.run("What is 25 * 4 + 10?")
print(result)
```

### Custom Tools

Tools you define yourself.

#### Method 1: Using @tool Decorator

```python
from langchain.tools import tool

@tool
def get_word_length(word: str) -> int:
    """Returns the length of a word."""
    return len(word)

# Use the tool
result = get_word_length.run("LangChain")
print(result)  # 9

# Tool has automatic schema
print(get_word_length.name)  # get_word_length
print(get_word_length.description)  # Returns the length of a word.
```

#### Method 2: Using StructuredTool

For tools with multiple parameters and structured schema.

```python
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class CalculatorInput(BaseModel):
    a: int = Field(description="First number")
    b: int = Field(description="Second number")
    operation: str = Field(description="Operation: add, subtract, multiply, divide")

def calculator(a: int, b: int, operation: str) -> int:
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        return a / b

calculator_tool = StructuredTool.from_function(
    func=calculator,
    name="Calculator",
    description="Performs basic arithmetic operations",
    args_schema=CalculatorInput
)

result = calculator_tool.run({"a": 10, "b": 5, "operation": "multiply"})
print(result)  # 50
```

#### Method 3: Using BaseTool

Most flexible approach - define a class.

```python
from langchain.tools import BaseTool
from pydantic import Field

class CustomSearchTool(BaseTool):
    name: str = "custom_search"
    description: str = "Searches for information in custom database"
    api_key: str = Field(default="")
    
    def _run(self, query: str) -> str:
        # Your custom logic
        return f"Search results for: {query}"
    
    async def _arun(self, query: str) -> str:
        # Async version
        return self._run(query)

search_tool = CustomSearchTool(api_key="my-key")
result = search_tool.run("LangChain")
print(result)
```

### Toolkits

A **toolkit** is a collection of related tools bundled together.

```python
# Example: SQL Database Toolkit
from langchain.agents.agent_toolkits import SQLDatabaseToolkit
from langchain.sql_database import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///example.db")

toolkit = SQLDatabaseToolkit(db=db, llm=llm)

tools = toolkit.get_tools()

for tool in tools:
    print(f"{tool.name}: {tool.description}")

# Output:
# sql_db_query: Execute SQL queries
# sql_db_schema: Get database schema
# sql_db_list_tables: List all tables
# sql_db_query_checker: Validate SQL queries
```

**Other Toolkits:**
- `VectorStoreToolkit`: Tools for vector store operations
- `OpenAPIToolkit`: Tools from OpenAPI specs
- `NaturalLanguageAPIToolkit`: Convert natural language to API calls

### Custom Toolkit Example

```python
from langchain.tools import BaseTool
from typing import List

class FileOperationsToolkit:
    @staticmethod
    def get_tools() -> List[BaseTool]:
        return [
            ReadFileTool(),
            WriteFileTool(),
            DeleteFileTool()
        ]

class ReadFileTool(BaseTool):
    name = "read_file"
    description = "Read contents of a file"
    
    def _run(self, filename: str) -> str:
        with open(filename, 'r') as f:
            return f.read()

class WriteFileTool(BaseTool):
    name = "write_file"
    description = "Write content to a file"
    
    def _run(self, filename: str, content: str) -> str:
        with open(filename, 'w') as f:
            f.write(content)
        return f"Written to {filename}"

class DeleteFileTool(BaseTool):
    name = "delete_file"
    description = "Delete a file"
    
    def _run(self, filename: str) -> str:
        import os
        os.remove(filename)
        return f"Deleted {filename}"

# Use toolkit
toolkit = FileOperationsToolkit()
tools = toolkit.get_tools()
```

---

## 17. Tool Calling

### Quick Revision

Tool calling involves:
1. **Tool Binding**: Attaching tools to LLM
2. **Tool Calling**: LLM decides to call a tool
3. **Tool Execution**: Running the tool and getting results

### 1. Tool Binding

Make tools available to the LLM.

```python
from langchain_openai import ChatOpenAI
from langchain.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

llm = ChatOpenAI(model="gpt-4")

# Bind tools to LLM
llm_with_tools = llm.bind_tools([multiply, add])

# Now the LLM knows about these tools
```

### 2. Tool Calling

LLM decides when to call tools.

```python
from langchain.schema import HumanMessage

# LLM decides to use tool
response = llm_with_tools.invoke([
    HumanMessage(content="What is 25 multiplied by 4?")
])

print(response.content)  # May be empty
print(response.tool_calls)  # Shows tool calls

# Example output:
# [
#     {
#         'name': 'multiply',
#         'args': {'a': 25, 'b': 4},
#         'id': 'call_123'
#     }
# ]
```

### 3. Tool Execution

Actually run the tools and process results.

```python
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate

# Define prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Create agent
tools = [multiply, add]
agent = create_tool_calling_agent(llm, tools, prompt)

# Create executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

# Execute
result = agent_executor.invoke({
    "input": "What is (25 * 4) + 10?"
})

print(result["output"])
# Agent will:
# 1. Call multiply(25, 4) → 100
# 2. Call add(100, 10) → 110
# 3. Return "The answer is 110"
```

### Currency Conversion Tool Example

```python
from langchain.tools import tool
import requests

@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """
    Convert currency from one type to another.
    
    Args:
        amount: Amount to convert
        from_currency: Source currency code (e.g., USD)
        to_currency: Target currency code (e.g., EUR)
    """
    # Call exchange rate API
    url = f"https://api.exchangerate-api.com/v4/latest/{from_currency}"
    response = requests.get(url)
    data = response.json()
    
    rate = data['rates'][to_currency]
    converted = amount * rate
    
    return f"{amount} {from_currency} = {converted:.2f} {to_currency}"

# Bind to LLM
llm_with_tools = llm.bind_tools([convert_currency])

# Use
result = llm_with_tools.invoke("Convert 100 USD to EUR")
```

### Complete Tool Calling Example

```python
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate

# Define tools
@tool
def search_web(query: str) -> str:
    """Search the web for information."""
    # Simplified - would call actual search API
    return f"Search results for: {query}"

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        result = eval(expression)
        return f"The result is {result}"
    except:
        return "Invalid expression"

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    # Simplified - would call weather API
    return f"Weather in {city}: Sunny, 72°F"

# Setup
llm = ChatOpenAI(model="gpt-4")
tools = [search_web, calculate, get_weather]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with access to tools."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Test
result = agent_executor.invoke({
    "input": "What's the weather in Paris and calculate 15 * 8"
})

print(result["output"])
```

---

## 18. Agents

### What are AI Agents?

An **AI agent** is an autonomous system that:
1. Perceives its environment
2. Makes decisions
3. Takes actions to achieve goals
4. Uses tools and external resources
5. Learns and adapts

**Key Characteristics:**
- **Autonomy**: Makes decisions independently
- **Reactivity**: Responds to changes
- **Pro-activeness**: Takes initiative
- **Tool Use**: Leverages external resources

### Agent Components

1. **LLM (Brain)**: Makes decisions
2. **Tools**: Actions the agent can take
3. **Memory**: Maintains context
4. **Prompt**: Instructions and strategy

### 1. ReAct (Reasoning + Acting)

**ReAct** is a design pattern where LLM interleaves internal reasoning (Thought) with external actions (tool use).

**Flow:**
1. **Thought**: What should I do?
2. **Action**: Use a tool
3. **Observation**: See tool result
4. **Thought**: What next?
5. Repeat until task complete

```python
# Example ReAct loop:
# Thought: I need to find current weather
# Action: get_weather("Paris")
# Observation: Weather in Paris: Sunny, 72°F
# Thought: Now I have the info
# Final Answer: The weather in Paris is sunny and 72°F
```

### 2. Agent & Agent Executor

**Agent:**
- Decides what actions to take
- Uses LLM for reasoning
- Has access to tools

**Agent Executor:**
- Runs the agent
- Executes tools
- Manages iteration loop
- Handles errors

```python
from langchain.agents import AgentExecutor, create_tool_calling_agent

# Agent: The decision maker
agent = create_tool_calling_agent(llm, tools, prompt)

# Agent Executor: The runtime
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10,
    handle_parsing_errors=True
)
```

### 3. Creating an Agent

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate
from langchain.tools import tool

# 1. Define tools
@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

@tool
def calculator(expression: str) -> str:
    """Calculate mathematical expressions."""
    return str(eval(expression))

tools = [search, calculator]

# 2. Create LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# 3. Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. 
    Use tools when necessary to answer questions.
    Think step by step."""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# 4. Create agent
agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)
```

### 4. Creating an Agent Executor

```python
from langchain.agents import AgentExecutor

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,  # Show reasoning steps
    max_iterations=15,  # Max tool calls
    handle_parsing_errors=True,  # Handle errors gracefully
    return_intermediate_steps=True  # Return reasoning trace
)

# Execute
result = agent_executor.invoke({
    "input": "What is 25 * 4, and search for information about LangChain?"
})

print(result["output"])
```

### 5. Flow Chart

```
User Input
    ↓
Agent (LLM)
    ↓
Decision: Need Tool?
    ├─ No → Generate Response → Return to User
    └─ Yes → Select Tool
              ↓
         Execute Tool
              ↓
         Get Observation
              ↓
         Back to Agent (LLM)
              ↓
         Decision: Done?
              ├─ No → Select Another Tool (loop)
              └─ Yes → Generate Final Response → Return to User
```

### 6. Complete Agent Example

```python
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate
from langchain.tools import tool
import requests

# Define comprehensive tools
@tool
def web_search(query: str) -> str:
    """Search the web for current information."""
    # Simplified - would use actual search API
    return f"Web results for '{query}': [Sample search results]"

@tool
def calculate(expression: str) -> str:
    """Evaluate mathematical expressions. Use Python syntax."""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def get_current_time() -> str:
    """Get the current date and time."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def python_repl(code: str) -> str:
    """Execute Python code and return the output."""
    try:
        exec_globals = {}
        exec(code, exec_globals)
        return str(exec_globals.get('result', 'Code executed successfully'))
    except Exception as e:
        return f"Error: {str(e)}"

# Setup agent
llm = ChatOpenAI(model="gpt-4", temperature=0)
tools = [web_search, calculate, get_current_time, python_repl]

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant with access to various tools.

When answering questions:
1. Think step by step
2. Use tools when you need specific information or calculations
3. Be precise and accurate
4. Cite your sources when using web search

Available tools:
- web_search: For current information
- calculate: For math operations
- get_current_time: For current date/time
- python_repl: For complex computations
    """),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10,
    handle_parsing_errors=True,
    return_intermediate_steps=True
)

# Test the agent
test_queries = [
    "What is the current time?",
    "Calculate (25 * 4) + (10 / 2)",
    "Search for recent developments in AI and summarize in one sentence",
    "What is 15% of 240?"
]

for query in test_queries:
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print('='*60)
    
    result = agent_executor.invoke({"input": query})
    print(f"\nAnswer: {result['output']}")
    
    if result.get('intermediate_steps'):
        print("\nReasoning Steps:")
        for step in result['intermediate_steps']:
            action, observation = step
            print(f"  Tool: {action.tool}")
            print(f"  Input: {action.tool_input}")
            print(f"  Output: {observation}")
```

### Advanced Agent Patterns

**Multi-Agent Systems:**
```python
# Research agent
research_agent = create_tool_calling_agent(llm, [web_search], research_prompt)

# Analysis agent
analysis_agent = create_tool_calling_agent(llm, [calculate, python_repl], analysis_prompt)

# Coordinator agent that delegates to specialized agents
coordinator_tools = [
    Tool(name="research", func=research_agent_executor.run, description="Research information"),
    Tool(name="analyze", func=analysis_agent_executor.run, description="Analyze data")
]

coordinator_agent = create_tool_calling_agent(llm, coordinator_tools, coordinator_prompt)
```

### Best Practices

1. **Clear Tool Descriptions**: Help LLM understand when to use tools
2. **Error Handling**: Always handle tool errors gracefully
3. **Limit Iterations**: Prevent infinite loops
4. **Verbose Mode**: Use during development to see reasoning
5. **Test Incrementally**: Start simple, add complexity gradually
6. **Prompt Engineering**: Clear system prompts improve performance

---

