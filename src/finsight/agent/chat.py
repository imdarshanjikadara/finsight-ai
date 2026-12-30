"""A conversation: several questions that share one memory and one set of source ids."""

from finsight.agent.agent import AgentResult
from finsight.agent.graph import GraphAgent
from finsight.agent.sources import SourceLog


class ChatSession:
    def __init__(self, agent: GraphAgent, log: SourceLog) -> None:
        self.agent = agent  # needs a checkpointer: that's where the memory lives
        self.log = log
        self.thread = 1

    def ask(self, question: str) -> AgentResult:
        self.log.start_turn()
        return self.agent.run(question, thread_id=str(self.thread))

    def reset(self) -> None:
        """Forget the conversation by starting a new thread."""
        self.thread += 1
