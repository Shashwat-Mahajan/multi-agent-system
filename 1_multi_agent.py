import os
from dotenv import load_dotenv
load_dotenv()
import logging
from typing import Any, Dict, List, Optional
from agno.agent import Agent
from agno.team import Team
from agno.models.groq import Groq
from agno.tools import Toolkit

# 1. Logging Setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# 2. Memory Class (very simple)
class SimpleMemory:
    def __init__(self):
        self.queries: List[str] = []

    def add(self, query: str):
        self.queries.append(query)

    def get_history(self) -> List[str]:
        return self.queries[-5:]  # last 5 queries

memory = SimpleMemory()

# 3. Tool Definitions

## Inventory Tool
class InventoryTool(Toolkit):
    def __init__(self):
        super().__init__(name="inventory_toolkit", tools=[self.check_phone_inventory])

    def check_phone_inventory(self) -> Dict[str, Dict[str, int]]:
        """Checks the available phone models and their current stock levels."""
        logger.info("InventoryTool: Returning mock inventory data.")
        inventory = {
            "iPhone 15": {"stock": 10},
            "Samsung S23": {"stock": 0},
            "Google Pixel 8": {"stock": 4}
        }
        return inventory

## Tavily (Search) Tool
class TavilySearchTool(Toolkit):
    def __init__(self):
        super().__init__(name="search_toolkit", tools=[self.tavily_search])

    def tavily_search(self, query: str) -> str:
        """Conducts a real-time web search and returns a concise summary for the query."""
        logger.info(f"TavilySearchTool called with query: '{query}'")
        api_key = os.getenv("TAVILY_API_KEY", "")
        if not api_key:
            raise EnvironmentError("TAVILY_API_KEY not set in the environment.")
        try:
            from tavily import TavilyClient
        except ImportError:
            raise ImportError("tavily-python package is required. Install with: pip install tavily-python")
        client = TavilyClient(api_key=api_key)
        results = client.search(query=query, max_results=3, include_answer=True)
        top_summary = results.get("answer") or "No summary available."
        return top_summary

# 4. Agent Definitions

## Inventory Agent
class InventoryAgent(Agent):
    def __init__(self, llm: Any):
        super().__init__(
            model=llm,
            name="InventoryAgent",
            description="Agent that can check phone stock using the inventory tool.",
            tools=[InventoryTool()]
        )

## Search Agent
class SearchAgent(Agent):
    def __init__(self, llm: Any):
        super().__init__(
            model=llm,
            name="SearchAgent",
            description="Agent that can search the internet using the Tavily tool.",
            tools=[TavilySearchTool()]
        )

## Coordinator Agent (Entry Point)
class CoordinatorAgent(Agent):
    def __init__(self, llm: Any, teammates: Dict[str, Agent]):
        self.teammates = teammates
        super().__init__(
            model=llm,
            name="CoordinatorAgent",
            description="The top-level agent that breaks down user questions, decides which agent(s) to involve, and synthesizes the final answer."
        )

    def act(self, input_query: str, memory: Optional[SimpleMemory] = None) -> Dict[str, Any]:
        # Log incoming query & add it to memory
        logger.info(f"CoordinatorAgent received query: {input_query}")
        if memory:
            memory.add(input_query)

        # Prompt the LLM to decompose the query with strict JSON-only output.
        decomposition_prompt = (
            "You are a coordinator AI. Decompose the user query into sub-tasks and assign each to one agent.\n\n"
            "AGENTS:\n"
            "- InventoryAgent: use for product stock, inventory, availability, in-stock/out-of-stock questions.\n"
            "- SearchAgent: use for policies, return rules, general information, or web-lookups.\n\n"
            "STRICT OUTPUT REQUIREMENTS (MANDATORY):\n"
            "1) Output MUST be valid JSON.\n"
            "2) Output MUST be a JSON array of objects.\n"
            "3) Each object MUST have exactly: \"agent\" and \"question\".\n"
            "4) \"agent\" MUST be either \"InventoryAgent\" or \"SearchAgent\".\n"
            "5) Do NOT include markdown, code fences, comments, or any text before/after JSON.\n\n"
            "REQUIRED FORMAT:\n"
            "[{\"agent\":\"InventoryAgent\",\"question\":\"...\"},{\"agent\":\"SearchAgent\",\"question\":\"...\"}]\n\n"
            "EXAMPLES:\n"
            "User: Is the iPhone 15 in stock?\n"
            "Output: [{\"agent\":\"InventoryAgent\",\"question\":\"Is the iPhone 15 in stock?\"}]\n\n"
            "User: What's your return policy on electronics?\n"
            "Output: [{\"agent\":\"SearchAgent\",\"question\":\"What is the return policy on electronics?\"}]\n\n"
            "User: Is the iPhone 15 in stock? Also what's your return policy?\n"
            "Output: [{\"agent\":\"InventoryAgent\",\"question\":\"Is the iPhone 15 in stock?\"},{\"agent\":\"SearchAgent\",\"question\":\"What is the return policy?\"}]\n\n"
            f"Now decompose this query:\n{input_query}"
        )
        sub_tasks = self.run(decomposition_prompt).content
        import json
        import re

        def _fallback_subtasks() -> List[Dict[str, str]]:
            logger.warning("CoordinatorAgent: Could not parse LLM output as JSON, passing whole input to SearchAgent.")
            return [{"agent": "SearchAgent", "question": input_query}]

        parsed_subtasks: List[Dict[str, str]]
        try:
            parsed_subtasks = json.loads(sub_tasks)
        except Exception:
            # Try to recover by extracting the first JSON array from the response.
            recovered_match = re.search(r"\[\s*\{.*\}\s*\]", str(sub_tasks), re.DOTALL)
            if recovered_match:
                try:
                    parsed_subtasks = json.loads(recovered_match.group(0))
                except Exception:
                    parsed_subtasks = _fallback_subtasks()
            else:
                parsed_subtasks = _fallback_subtasks()

        if not isinstance(parsed_subtasks, list):
            parsed_subtasks = _fallback_subtasks()
        else:
            validated_subtasks: List[Dict[str, str]] = []
            for task in parsed_subtasks:
                if not isinstance(task, dict):
                    continue
                agent_name = task.get("agent")
                question = task.get("question")
                if agent_name in {"InventoryAgent", "SearchAgent"} and isinstance(question, str) and question.strip():
                    validated_subtasks.append({"agent": agent_name, "question": question.strip()})
            parsed_subtasks = validated_subtasks or _fallback_subtasks()

        responses = []
        log_entries = []

        # Call each delegated agent and collect responses
        for task in parsed_subtasks:
            agent_name = task.get("agent", "")
            question = task.get("question", "")
            agent = self.teammates.get(agent_name)
            if not agent:
                logger.warning(f"CoordinatorAgent: Unknown agent {agent_name}, skipping.")
                continue
            logger.info(f"CoordinatorAgent: Delegating to {agent_name} for: '{question}'")
            log_entries.append({
                "delegated_agent": agent_name,
                "question": question,
            })
            if isinstance(agent, InventoryAgent):
                # InventoryAgent expects tool use via LLM
                agent_prompt = (
                    f"You are an inventory assistant. The following user question was delegated to you: '{question}'. "
                    "Please reason whether to check the phone inventory using the available tool. "
                    "If so, use the tool and return the relevant stock information."
                )
                inv_response = agent.run(agent_prompt)
                logger.info("InventoryAgent: Tool usage and LLM reasoning complete.")
                responses.append(inv_response.content)
                # Optionally, log tool call info from intermediate steps?
                log_entries[-1]["tool_used"] = "InventoryTool"
            elif isinstance(agent, SearchAgent):
                # SearchAgent expects tool use via LLM
                agent_prompt = (
                    f"You are the web research assistant. The following user question was delegated to you: '{question}'. "
                    "Please decide how to use the Tavily search tool to answer, and return a concise answer."
                )
                search_response = agent.run(agent_prompt)
                logger.info("SearchAgent: Tool usage and LLM reasoning complete.")
                responses.append(search_response.content)
                log_entries[-1]["tool_used"] = "TavilySearchTool"
            else:
                logger.warning(f"CoordinatorAgent: No logic for agent type {agent_name}")

        # Synthesize final answer
        synthesis_prompt = (
            "You are an expert assistant. Based on the following agent outputs, write a single, fluent, comprehensible answer for the user. "
            "If there are multiple responses, combine them naturally, do not simply concatenate. Here are the agent responses:\n"
            f"{responses}\nFinal answer:"
        )
        final_answer = self.run(synthesis_prompt).content

        log = {
            "query": input_query,
            "delegation_log": log_entries,
            "memory": memory.get_history() if memory else [],
            "final_answer": final_answer,
        }
        return log

# 5. Main Multi-Agent Team Setup

def get_llm():
    return Groq(
        id="llama-3.3-70b-versatile",  # or another Groq-supported model
        api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=2000
    )

def main():
    # Initialize LLMs
    llm = get_llm()
    llm_search = get_llm()
    llm_inventory = get_llm()

    # Create agents
    inventory_agent = InventoryAgent(llm=llm_inventory)
    search_agent = SearchAgent(llm=llm_search)

    # Multi-agent team (agents register teammates for Coordinator delegation)
    teammates = {
        "InventoryAgent": inventory_agent,
        "SearchAgent": search_agent
    }
    coordinator_agent = CoordinatorAgent(llm=llm, teammates=teammates)

    # Create Agno Team
    agents = [
        coordinator_agent,
        inventory_agent,
        search_agent
    ]
    agno_team = Team(members=agents)

    # Example query
    user_query = "Is the iPhone 15 in stock? Also what's your return policy on electronics?"

    # Coordinator is the team's entry point: returns the log
    result_log = coordinator_agent.act(input_query=user_query, memory=memory)

    print("----- Agent Delegation Log -----")
    for step in result_log['delegation_log']:
        print(f"Delegated to: {step['delegated_agent']} | Tool used: {step['tool_used']}\nTask: {step['question']}\n")

    print("----- Memory (Past Queries) -----")
    for q in result_log['memory']:
        print(f"- {q}")

    print("----- FINAL ANSWER -----")
    print(result_log['final_answer'])

if __name__ == "__main__":
    main()