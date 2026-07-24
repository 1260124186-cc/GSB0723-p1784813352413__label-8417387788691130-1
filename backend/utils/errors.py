# -*- coding: utf-8 -*-
"""
分类异常模块：环境、配置、数据三类错误基类

所有可预期的运行时错误都应继承这些类，以便 CLI 层统一分类处理。
"""


class LithoSimError(Exception):
    def __init__(self, message: str, suggestion: str = "", details: dict = None):
        super().__init__(message)
        self.suggestion = suggestion
        self.details = details or {}


class EnvironmentError(LithoSimError):
    pass


class ConfigError(LithoSimError):
    pass


class DataError(LithoSimError):
    pass
