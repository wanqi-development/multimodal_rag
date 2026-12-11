"""一次导入任务的远程图片总预算。

Markdown loader 是按文件实例化的，而 ``max_images_per_run`` 要跨这些实例累计。
ContextVar 让预算随当前导入调用传递，也不会串到并发 IndexGraph 的另一个文件任务。
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass


@dataclass
class RemoteImageBudget:
    limit: int
    used: int = 0

    def claim(self) -> bool:
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


_CURRENT: ContextVar[RemoteImageBudget | None] = ContextVar("remote_image_budget", default=None)


def activate_remote_image_budget(limit: int) -> Token[RemoteImageBudget | None]:
    return _CURRENT.set(RemoteImageBudget(limit=limit))


def reset_remote_image_budget(token: Token[RemoteImageBudget | None]) -> None:
    _CURRENT.reset(token)


def current_remote_image_budget(*, create_limit: int) -> RemoteImageBudget:
    budget = _CURRENT.get()
    if budget is not None:
        return budget
    # 直接调用 loader（不走 load_paths）时仍要有上限，不能让 1500 变成无限。
    return RemoteImageBudget(limit=create_limit)
