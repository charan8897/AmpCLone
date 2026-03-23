import subprocess
import json
from typing import Optional
import google.generativeai as genai

# Configure Gemini API
API_KEY = "AIzaSyB_R1IyNoViLuHX313A9vUyXd1M-Vr5uR4"
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemma-3-27b-it")


class AttemptNode:
    """Represents a single attempt in the feedback loop chain"""
    
    def __init__(self, attempt_num: int, command: str, response: str, feedback: str, decision: str):
        self.attempt_num = attempt_num
        self.command = command
        self.response = response
        self.feedback = feedback
        self.decision = decision  # 'continue', 'success', 'error', 'deeper'
        
    def __repr__(self):
        return f"\n📍 ATTEMPT {self.attempt_num}:\n  Command: {self.command}\n  Response: {self.response[:100]}...\n  Feedback: {self.feedback}\n  Decision: {self.decision}"


class FeedbackLoopAgent:
    """Generic agent that creates CLI commands via Gemini and evaluates responses"""
    
    def __init__(self, max_attempts: int = 5):
        self.max_attempts = max_attempts
        self.attempts = []
        self.conversation_history = []
        
    def execute_command(self, command: str) -> str:
        """Execute CLI command and return response"""
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=10)
            response = result.stdout if result.stdout else result.stderr
            return response.strip() if response else "Command executed with no output"
        except subprocess.TimeoutExpired:
            return "ERROR: Command timeout (10s)"
        except Exception as e:
            return f"ERROR: {str(e)}"
    
    def generate_next_command(self, user_query: str, attempt_num: int, previous_attempts: list) -> tuple:
        """Use Gemini to generate next CLI command and decide on feedback"""
        
        # Build context from previous attempts
        context = ""
        if previous_attempts:
            context = "Previous attempts:\n"
            for attempt in previous_attempts:
                context += f"  Attempt {attempt.attempt_num}: {attempt.command}\n    Response: {attempt.response[:150]}\n"
        
        if attempt_num == 1:
            prompt = f"""You are a CLI command generator. User wants: "{user_query}"
            
Generate a CLI command that will help achieve this goal. The command should be:
1. Safe to execute
2. Relevant to the user's query
3. Preferably a verification/search command first (don't delete/modify immediately)

Respond in JSON format:
{{"command": "the cli command here", "reasoning": "why this command"}}"""
        else:
            prompt = f"""You are a CLI command generator helping with: "{user_query}"

{context}

Based on the previous attempt(s) and their responses, generate the NEXT command.
Decide if:
1. Command was wrong → Generate a corrected command
2. Info insufficient → Generate deeper/more specific command
3. Task succeeded → Return "TASK_COMPLETE"

Respond in JSON format:
{{"command": "next cli command or TASK_COMPLETE", "decision": "continue/success/error/deeper", "reasoning": "why this decision"}}"""
        
        try:
            response = model.generate_content(prompt)
            response_text = response.text
            
            # Parse JSON from response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            json_str = response_text[json_start:json_end]
            parsed = json.loads(json_str)
            
            command = parsed.get("command", "")
            decision = parsed.get("decision", "continue")
            feedback = parsed.get("reasoning", "")
            
            return command, decision, feedback
            
        except Exception as e:
            return f"ERROR: Failed to generate command - {str(e)}", "error", str(e)
    
    def run(self, user_query: str) -> list:
        """Main loop: generate command → execute → get feedback → repeat"""
        
        print(f"\n🚀 Starting feedback loop for: {user_query}")
        print(f"Max attempts: {self.max_attempts}\n")
        
        attempt_num = 1
        
        while attempt_num <= self.max_attempts:
            print(f"⏳ Generating command for attempt {attempt_num}...")
            
            # Generate command using Gemini
            command, decision, feedback = self.generate_next_command(
                user_query, 
                attempt_num, 
                self.attempts
            )
            
            # Check for early exit
            if command == "TASK_COMPLETE":
                print(f"✅ TASK COMPLETE\n  Feedback: {feedback}")
                attempt = AttemptNode(attempt_num, "TASK_COMPLETE", "", feedback, "success")
                self.attempts.append(attempt)
                break
            
            if command.startswith("ERROR"):
                print(f"❌ ERROR in command generation: {command}")
                break
            
            print(f"  Generated: {command}")
            print(f"  Decision: {decision}")
            
            # Execute command
            print(f"⚙️  Executing command...")
            response = self.execute_command(command)
            
            # Create attempt node
            attempt = AttemptNode(
                attempt_num=attempt_num,
                command=command,
                response=response,
                feedback=feedback,
                decision=decision
            )
            self.attempts.append(attempt)
            
            print(f"  Response: {response[:100]}...")
            
            # Check decision
            if decision == "success":
                print(f"✅ SUCCESS: {feedback}")
                break
            elif decision == "error":
                print(f"❌ ERROR: {feedback}")
                break
            elif decision == "continue" or decision == "deeper":
                attempt_num += 1
                continue
            else:
                print(f"⚠️  Unknown decision: {decision}, continuing...")
                attempt_num += 1
        
        if attempt_num > self.max_attempts:
            print(f"⚠️  Max attempts ({self.max_attempts}) reached")
        
        return self.attempts
    
    def print_chain(self):
        """Print the entire feedback loop chain"""
        print("\n" + "="*60)
        print("FEEDBACK LOOP CHAIN")
        print("="*60)
        for attempt in self.attempts:
            print(attempt)
        print("="*60)


def main():
    # Interactive CLI
    print("\n🤖 GEMINI CLI FEEDBACK LOOP AGENT")
    print("=" * 60)
    
    while True:
        user_query = input("\n📝 Enter your query (or 'exit' to quit): ").strip()
        
        if user_query.lower() == 'exit':
            print("Goodbye!")
            break
        
        if not user_query:
            print("Please enter a valid query")
            continue
        
        # Create and run agent
        agent = FeedbackLoopAgent(max_attempts=5)
        agent.run(user_query)
        agent.print_chain()


if __name__ == "__main__":
    main()
