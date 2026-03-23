"""
Gemini CLI Feedback Loop Agent (v2)
An iterative agent that:
  - Remembers conversation history
  - Classifies queries (conversational vs CLI tasks)
  - Generates CLI commands via Gemini for system tasks
  - Responds directly for conversational queries
"""

import subprocess
import json
import re
import os
import logging
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

import google.generativeai as genai

# ─── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger(__name__)

# ─── Configuration ─────────────────────────────────────────────────────────────
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise EnvironmentError(
        "Set the GEMINI_API_KEY environment variable before running.\n"
        "  export GEMINI_API_KEY='your-key-here'"
    )

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemma-3-27b-it")

# ─── Constants ─────────────────────────────────────────────────────────────────
MAX_OUTPUT_CHARS = 5000
CONTEXT_RESPONSE_LIMIT = 500
DEFAULT_MAX_ATTEMPTS = 5
COMMAND_TIMEOUT = 10
MAX_CONVERSATION_HISTORY = 20  # Keep last N conversation turns

# ─── Dangerous command patterns ────────────────────────────────────────────────
DANGEROUS_PATTERNS = [
]


# ─── Data Structures ──────────────────────────────────────────────────────────

class Decision(str, Enum):
    CONTINUE = "continue"
    SUCCESS = "success"
    ERROR = "error"
    DEEPER = "deeper"


class QueryType(str, Enum):
    CLI_TASK = "cli_task"
    CONVERSATIONAL = "conversational"
    MEMORY_RECALL = "memory_recall"
    HYBRID = "hybrid"  # Needs both memory context and CLI


@dataclass
class ConversationTurn:
    """Represents a single turn in the conversation."""
    timestamp: str
    query: str
    response: str
    query_type: QueryType
    
    def __repr__(self) -> str:
        return f"[{self.timestamp}] User: {self.query}\nAssistant: {self.response[:100]}..."


@dataclass
class AttemptNode:
    """Represents a single attempt in the feedback loop chain."""
    attempt_num: int
    command: str
    output: str
    generation_reasoning: str
    evaluation_reasoning: str
    decision: Decision

    def __repr__(self) -> str:
        output_preview = (self.output[:100] + "...") if len(self.output) > 100 else self.output
        return (
            f"\n{'─'*50}"
            f"\n📍 ATTEMPT {self.attempt_num}"
            f"\n  Command   : {self.command}"
            f"\n  Output    : {output_preview}"
            f"\n  Reasoning : {self.generation_reasoning}"
            f"\n  Evaluation: {self.evaluation_reasoning}"
            f"\n  Decision  : {self.decision.value}"
        )


# ─── JSON Parsing ─────────────────────────────────────────────────────────────

def parse_json_response(response_text: str) -> dict:
    """Robustly extract JSON from an LLM response."""
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?\s*", "", response_text)
    cleaned = cleaned.replace("```", "").strip()

    # Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Find outermost balanced braces
    depth = 0
    start = None
    for i, char in enumerate(cleaned):
        if char == "{":
            if depth == 0:
                start = i
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(cleaned[start : i + 1])
                except json.JSONDecodeError:
                    start = None

    raise ValueError(f"Could not parse JSON from LLM response:\n{response_text[:300]}")


# ─── Command Safety ───────────────────────────────────────────────────────────

def is_command_safe(command: str) -> tuple[bool, str]:
    """Check a command against dangerous patterns. Returns (safe, reason)."""
    for pattern in DANGEROUS_PATTERNS:
        match = re.search(pattern, command, re.IGNORECASE)
        if match:
            return False, f"Matched dangerous pattern: {pattern!r} (found '{match.group()}')"
    return True, ""


# ─── Conversation Memory ──────────────────────────────────────────────────────

class ConversationMemory:
    """Stores and retrieves conversation history."""
    
    def __init__(self, max_turns: int = MAX_CONVERSATION_HISTORY):
        self.turns: list[ConversationTurn] = []
        self.max_turns = max_turns
    
    def add_turn(self, query: str, response: str, query_type: QueryType) -> None:
        """Add a conversation turn to memory."""
        turn = ConversationTurn(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            query=query,
            response=response,
            query_type=query_type,
        )
        self.turns.append(turn)
        
        # Keep only the last N turns
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
    
    def get_recent_turns(self, n: int = 5) -> list[ConversationTurn]:
        """Get the N most recent turns."""
        return self.turns[-n:]
    
    def get_previous_query(self) -> str | None:
        """Get the previous user query."""
        if len(self.turns) >= 1:
            return self.turns[-1].query
        return None
    
    def format_for_prompt(self, n: int = 5) -> str:
        """Format recent history for inclusion in a prompt."""
        recent = self.get_recent_turns(n)
        if not recent:
            return "(No previous conversation history)"
        
        lines = ["Recent conversation history:"]
        for turn in recent:
            lines.append(f"  [{turn.timestamp}]")
            lines.append(f"    User: {turn.query}")
            lines.append(f"    Assistant: {turn.response[:200]}...")
        return "\n".join(lines)
    
    def clear(self) -> None:
        """Clear all conversation history."""
        self.turns = []


# ─── Agent ─────────────────────────────────────────────────────────────────────

class FeedbackLoopAgent:
    """
    Generic agent that:
      1. Classifies the query (CLI vs conversational)
      2. For CLI tasks: generates, validates, executes, evaluates commands
      3. For conversational: responds directly using LLM + memory
    """

    def __init__(
        self,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        require_confirmation: bool = True,
        memory: ConversationMemory | None = None,
    ):
        self.max_attempts = max_attempts
        self.require_confirmation = require_confirmation
        self.attempts: list[AttemptNode] = []
        self.memory = memory or ConversationMemory()

    # ── Query Classification ───────────────────────────────────────────────

    def _classify_query(self, user_query: str) -> tuple[QueryType, str]:
        """Classify the query type using LLM."""
        
        history_context = self.memory.format_for_prompt(n=3)
        
        prompt = f"""Classify this user query into one of these categories:

1. "cli_task" — Requires executing CLI/shell commands (e.g., check logs, list files, docker commands, system info)
2. "conversational" — General chat, explanations, questions about concepts, greetings
3. "memory_recall" — Questions about previous conversation/queries (e.g., "what did I ask before?", "repeat that")
4. "hybrid" — Needs both conversation context AND CLI execution

User query: "{user_query}"

{history_context}

Respond ONLY with JSON:
{{"query_type": "cli_task|conversational|memory_recall|hybrid", "reasoning": "why this classification"}}"""

        try:
            parsed = self._ask_llm(prompt)
            raw_type = parsed.get("query_type", "conversational").lower().strip()
            reasoning = parsed.get("reasoning", "")
            
            try:
                query_type = QueryType(raw_type)
            except ValueError:
                logger.warning("Unknown query type %r, defaulting to conversational", raw_type)
                query_type = QueryType.CONVERSATIONAL
            
            return query_type, reasoning
            
        except Exception as exc:
            logger.error("Classification failed: %s, defaulting to conversational", exc)
            return QueryType.CONVERSATIONAL, str(exc)

    # ── Conversational Response ────────────────────────────────────────────

    def _handle_conversational(self, user_query: str) -> str:
        """Handle a conversational (non-CLI) query."""
        
        history_context = self.memory.format_for_prompt(n=5)
        
        prompt = f"""You are a helpful CLI assistant with memory of past conversations.

{history_context}

User query: "{user_query}"

Respond naturally and helpfully. If they ask about previous conversations, use the history above.
Keep responses concise but informative."""

        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as exc:
            return f"Sorry, I encountered an error: {exc}"

    # ── Memory Recall ──────────────────────────────────────────────────────

    def _handle_memory_recall(self, user_query: str) -> str:
        """Handle queries about previous conversations."""
        
        history_context = self.memory.format_for_prompt(n=10)
        previous_query = self.memory.get_previous_query()
        
        prompt = f"""You are a helpful assistant with memory of past conversations.

{history_context}

The user's PREVIOUS query was: "{previous_query if previous_query else '(No previous query)'}"

Current user query: "{user_query}"

Answer based on the conversation history. Be specific and reference actual past queries/responses."""

        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as exc:
            if previous_query:
                return f"Your previous query was: \"{previous_query}\""
            return "I don't have any previous queries in my memory yet."

    # ── Command execution ──────────────────────────────────────────────────

    def _execute_command(self, command: str) -> str:
        """Execute a shell command with timeout and output truncation."""
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=COMMAND_TIMEOUT,
            )
            output = result.stdout.strip() if result.stdout.strip() else result.stderr.strip()
            if not output:
                output = "(command executed with no output)"
        except subprocess.TimeoutExpired:
            output = f"ERROR: Command timed out after {COMMAND_TIMEOUT}s"
        except Exception as exc:
            output = f"ERROR: {exc}"

        # Truncate oversized output
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS] + f"\n... [TRUNCATED — {len(output)} total chars]"

        return output

    # ── Prompt builders ────────────────────────────────────────────────────

    @staticmethod
    def _build_context(attempts: list[AttemptNode]) -> str:
        """Serialize previous attempts into a prompt‑friendly string."""
        if not attempts:
            return ""
        lines = ["Previous attempts:"]
        for a in attempts:
            lines.append(
                f"  Attempt {a.attempt_num}:\n"
                f"    Command : {a.command}\n"
                f"    Output  : {a.output[:CONTEXT_RESPONSE_LIMIT]}\n"
                f"    Decision: {a.decision.value}\n"
                f"    Eval    : {a.evaluation_reasoning}"
            )
        return "\n".join(lines)

    def _generate_command_prompt(self, user_query: str) -> str:
        """Prompt for the first command (no prior context)."""
        history_context = self.memory.format_for_prompt(n=3)
        
        return f"""You are a CLI command generator. The user wants: "{user_query}"

{history_context}

Generate a SINGLE CLI command that helps achieve this goal. Rules:
1. The command must be safe (no destructive writes/deletes on a first attempt).
2. Prefer read‑only / verification / search commands first.
3. NEVER use -f or --follow flags (they cause timeouts).
4. For potentially large outputs, add --tail or head -n (30‑300 lines).

Respond ONLY with JSON:
{{"command": "the cli command", "reasoning": "why this command"}}"""

    def _generate_next_command_prompt(self, user_query: str, context: str) -> str:
        """Prompt for subsequent commands using prior context."""
        history_context = self.memory.format_for_prompt(n=3)
        
        return f"""You are a CLI command generator helping with: "{user_query}"

{history_context}

{context}

Based on the previous attempt(s), generate the NEXT command.
- If the previous command was wrong, correct it.
- If more information is needed, dig deeper.
- If the task is fully complete, set command to "TASK_COMPLETE".

Rules:
- NEVER use -f or --follow flags.
- For large outputs use --tail / head -n (30‑300 lines).


Respond ONLY with JSON:
{{"command": "next cli command or TASK_COMPLETE", "reasoning": "why"}}"""

    def _evaluate_prompt(
        self, user_query: str, command: str, output: str, context: str
    ) -> str:
        """Prompt to evaluate whether the command output satisfies the goal."""
        return f"""Evaluate whether this command output satisfies the user's goal.

User goal : "{user_query}"
Command   : {command}
Output    : {output[:CONTEXT_RESPONSE_LIMIT]}

{context}

Decide one of:
  • "success"  — the goal is fully achieved.
  • "continue" — partial progress; another command is needed.
  • "deeper"   — need more specific / detailed investigation.
  • "error"    — something went wrong; need a different approach.

Respond ONLY with JSON:
{{"decision": "success|continue|deeper|error", "reasoning": "explain"}}"""

    # ── LLM calls ──────────────────────────────────────────────────────────

    def _ask_llm(self, prompt: str) -> dict:
        """Send a prompt to Gemini and return parsed JSON."""
        response = model.generate_content(prompt)
        return parse_json_response(response.text)

    def _generate_command(self, user_query: str) -> tuple[str, str]:
        """Generate the next command. Returns (command, reasoning)."""
        context = self._build_context(self.attempts)

        if not self.attempts:
            prompt = self._generate_command_prompt(user_query)
        else:
            prompt = self._generate_next_command_prompt(user_query, context)

        parsed = self._ask_llm(prompt)
        command = parsed.get("command", "").strip()
        reasoning = parsed.get("reasoning", "")
        return command, reasoning

    def _evaluate_output(
        self, user_query: str, command: str, output: str
    ) -> tuple[Decision, str]:
        """Evaluate the output of a command. Returns (decision, reasoning)."""
        context = self._build_context(self.attempts)
        prompt = self._evaluate_prompt(user_query, command, output, context)
        parsed = self._ask_llm(prompt)

        raw_decision = parsed.get("decision", "continue").lower().strip()
        try:
            decision = Decision(raw_decision)
        except ValueError:
            logger.warning("LLM returned unknown decision %r, defaulting to CONTINUE", raw_decision)
            decision = Decision.CONTINUE

        reasoning = parsed.get("reasoning", "")
        return decision, reasoning

    # ── Safety & confirmation ──────────────────────────────────────────────

    def _confirm_execution(self, command: str) -> bool:
        """Ask the user whether to execute the command."""
        if not self.require_confirmation:
            return True
        answer = input(f"\n⚠️  Execute: `{command}` ? [y/N]: ").strip().lower()
        return answer == "y"

    # ── CLI Task Loop ──────────────────────────────────────────────────────

    def _run_cli_task(self, user_query: str) -> str:
        """
        CLI feedback loop:
          generate → validate → confirm → execute → evaluate → repeat
        """
        self.attempts = []
        user_declined_count = 0
        logger.info("Starting CLI feedback loop (max %d attempts)", self.max_attempts)

        final_response = ""

        for attempt_num in range(1, self.max_attempts + 1):
            # ── Step 1: Generate command ───────────────────────────────────
            logger.info("Attempt %d/%d — generating command...", attempt_num, self.max_attempts)

            try:
                command, gen_reasoning = self._generate_command(user_query)
            except Exception as exc:
                logger.error("Command generation failed: %s", exc)
                self.attempts.append(
                    AttemptNode(
                        attempt_num=attempt_num,
                        command="(generation failed)",
                        output=str(exc),
                        generation_reasoning="",
                        evaluation_reasoning=str(exc),
                        decision=Decision.ERROR,
                    )
                )
                final_response = f"Failed to generate command: {exc}"
                break

            # ── Step 1a: Check for task‑complete signal ────────────────────
            if command.upper() == "TASK_COMPLETE":
                logger.info("✅ LLM signalled TASK_COMPLETE: %s", gen_reasoning)
                self.attempts.append(
                    AttemptNode(
                        attempt_num=attempt_num,
                        command="TASK_COMPLETE",
                        output="",
                        generation_reasoning=gen_reasoning,
                        evaluation_reasoning="Task completed by LLM assessment.",
                        decision=Decision.SUCCESS,
                    )
                )
                final_response = f"Task completed: {gen_reasoning}"
                break

            # ── Step 2: Safety validation ──────────────────────────────────
            safe, reason = is_command_safe(command)
            if not safe:
                logger.warning("🚫 Command blocked — %s", reason)
                self.attempts.append(
                    AttemptNode(
                        attempt_num=attempt_num,
                        command=command,
                        output=f"BLOCKED: {reason}",
                        generation_reasoning=gen_reasoning,
                        evaluation_reasoning=f"Blocked by safety filter: {reason}",
                        decision=Decision.ERROR,
                    )
                )
                # Don't break — let the loop try to self‑correct
                continue

            # ── Step 3: User confirmation ──────────────────────────────────
            if not self._confirm_execution(command):
                logger.info("User declined execution.")
                self.attempts.append(
                    AttemptNode(
                        attempt_num=attempt_num,
                        command=command,
                        output="SKIPPED: User declined execution",
                        generation_reasoning=gen_reasoning,
                        evaluation_reasoning="Skipped by user.",
                        decision=Decision.CONTINUE,
                    )
                )
                user_declined_count += 1
                # Force terminate if user declines
                if user_declined_count >= 1:
                    logger.warning("⚠️  User declined execution. Terminating loop.")
                    final_response = "Operation cancelled by user. Returning to prompt."
                    break
                continue

            # ── Step 4: Execute ────────────────────────────────────────────
            logger.info("$ %s", command)
            output = self._execute_command(command)
            if output:
                logger.info("%s", output)
            else:
                logger.info("(no output)")

            # ── Step 5: Evaluate ───────────────────────────────────────────
            logger.info("Evaluating output...")
            try:
                decision, eval_reasoning = self._evaluate_output(user_query, command, output)
            except Exception as exc:
                logger.error("Evaluation failed: %s", exc)
                decision = Decision.CONTINUE
                eval_reasoning = f"Evaluation error: {exc}"

            # ── Step 6: Record & decide ────────────────────────────────────
            attempt = AttemptNode(
                attempt_num=attempt_num,
                command=command,
                output=output,
                generation_reasoning=gen_reasoning,
                evaluation_reasoning=eval_reasoning,
                decision=decision,
            )
            self.attempts.append(attempt)
            logger.info("Decision: %s — %s", decision.value, eval_reasoning)

            if decision == Decision.SUCCESS:
                logger.info("✅ Task succeeded.")
                final_response = f"Task completed successfully.\n\nFinal output:\n{output}"
                break
            if decision == Decision.ERROR:
                logger.warning("❌ Error detected, will attempt correction...")
                # continue loop so the next iteration can self‑correct

        else:
            logger.warning("⚠️  Reached max attempts (%d) without success.", self.max_attempts)
            if self.attempts:
                last_output = self.attempts[-1].output
                final_response = f"Reached max attempts. Last output:\n{last_output}"
            else:
                final_response = "Failed to complete the task."

        return final_response

    # ── Main Entry Point ───────────────────────────────────────────────────

    def run(self, user_query: str) -> str:
        """
        Main entry point:
          1. Classify the query
          2. Route to appropriate handler
          3. Store in memory
          4. Return response
        """
        logger.info("Processing query: %s", user_query[:50])
        
        # ── Step 1: Classify ───────────────────────────────────────────────
        query_type, classification_reason = self._classify_query(user_query)
        logger.info("Query classified as: %s (%s)", query_type.value, classification_reason)
        
        # ── Step 2: Route & handle ─────────────────────────────────────────
        if query_type == QueryType.CLI_TASK:
            response = self._run_cli_task(user_query)
            
        elif query_type == QueryType.CONVERSATIONAL:
            response = self._handle_conversational(user_query)
            
        elif query_type == QueryType.MEMORY_RECALL:
            response = self._handle_memory_recall(user_query)
            
        elif query_type == QueryType.HYBRID:
            # First get conversational context, then run CLI
            context_response = self._handle_conversational(user_query)
            cli_response = self._run_cli_task(user_query)
            response = f"{context_response}\n\n--- CLI Execution ---\n{cli_response}"
            
        else:
            response = self._handle_conversational(user_query)
        
        # ── Step 3: Store in memory ────────────────────────────────────────
        self.memory.add_turn(user_query, response, query_type)
        
        return response

    # ── Reporting ──────────────────────────────────────────────────────────

    def print_chain(self) -> None:
        """Pretty‑print the entire attempt chain (only for CLI tasks)."""
        if not self.attempts:
            return
            
        print("\n" + "=" * 60)
        print("  FEEDBACK LOOP CHAIN")
        print("=" * 60)
        for attempt in self.attempts:
            print(attempt)
        print("\n" + "=" * 60)


# ─── CLI Entry Point ───────────────────────────────────────────────────────────

def main() -> None:
    print("\n🤖 GEMINI CLI FEEDBACK LOOP AGENT (v2)")
    print("=" * 60)
    print("Now with conversation memory and smart query routing!")
    print("I can handle both CLI tasks and general questions.\n")

    # Create agent with persistent memory across queries
    memory = ConversationMemory()
    
    while True:
        try:
            user_query = input("📝 Enter your query (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        
        if user_query.lower() == "clear history":
            memory.clear()
            print("🗑️  Conversation history cleared.")
            continue

        if not user_query:
            print("Please enter a valid query.\n")
            continue

        # Create agent with shared memory
        agent = FeedbackLoopAgent(
            max_attempts=DEFAULT_MAX_ATTEMPTS, 
            require_confirmation=True,
            memory=memory,
        )
        
        response = agent.run(user_query)
        
        print("\n" + "─" * 60)
        print("💬 RESPONSE:")
        print("─" * 60)
        print(response)
        print("─" * 60 + "\n")
        
        # Print CLI chain if there were attempts
        agent.print_chain()


if __name__ == "__main__":
    main()