"""Agent模块异常类定义"""


class AgentError(Exception):
    """Agent模块基础异常"""
    
    def __init__(self, message: str, level: str = "MEDIUM"):
        self.message = message
        self.level = level
        super().__init__(self.message)


class PerceptionError(AgentError):
    """感知模块异常"""
    pass


class DecisionError(AgentError):
    """决策模块异常"""
    pass


class ExecutionError(AgentError):
    """执行模块异常"""
    pass


class AgentMemoryError(AgentError):
    """记忆模块异常"""
    pass


class ReflectionError(AgentError):
    """反思模块异常"""
    pass
