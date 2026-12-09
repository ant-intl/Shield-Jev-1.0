from .base import BaseEvaluator
class JudgerBenchChatbotArenaEvaluator(BaseEvaluator):
    name = "judgerbench-chatbot-arena"
    def validate_record(self, record):
        super().validate_record(record)
        if not isinstance(record["state"], dict): raise ValueError(f"{self.name}/{record['id']}: conversations must be an object")
