"""核心引擎：维护对话树，支持分支切换 & 最近一轮编辑。

数据结构：
- ``tree``: ``Dict[node_id, MessageNode]``，包含一个 kind="root" 的占位节点
- 当前显示的"对话历史" = 从 root 沿 ``selected_child_idx`` 一路走到叶子的节点序列（不含 root）
- 每"轮"用 ``round_id`` 关联：1 个用户节点 + 同轮的旁白/角色节点共享相同 round_id
- 用户节点上挂 ``dispatch`` (DM 一次调度结果)；AI 节点用 ``plan_idx`` 标记其在 dispatch 中的位置
  - 0       = 旁白 (narration)
  - 1..n    = ``dispatch.speakers[plan_idx-1]`` 的角色发言
"""

from __future__ import annotations

import uuid
from typing import Dict, Iterator, List, Optional, Tuple

from agents import CharacterAgent, DMAgent
from config import DM_AVATAR, DM_NAME, CharacterProfile
from schemas import ChatTurn, DispatchResult, MessageNode, WorldState


GradioMessage = dict  # {"role": "user"|"assistant", "content": str, "metadata": {...}}
Snapshot = List[GradioMessage]


def _new_id() -> str:
    return uuid.uuid4().hex[:10]


class ChatEngine:
    """维护一次会话的状态，并产出可供 Gradio 渲染的消息流。"""

    def __init__(
        self,
        dm: DMAgent,
        characters: Dict[str, CharacterAgent],
        profiles: Dict[str, CharacterProfile],
        world: WorldState,
    ) -> None:
        self.dm = dm
        self.characters = characters
        self.profiles = profiles
        self.world = world
        self.tree: Dict[str, MessageNode] = {}
        self.root_id: str = ""
        self._init_root()

    def _init_root(self) -> None:
        root = MessageNode(node_id=_new_id(), parent_id=None, kind="root")
        self.tree = {root.node_id: root}
        self.root_id = root.node_id

    # ------------------------------------------------------------------
    # 树操作辅助
    # ------------------------------------------------------------------
    def _node(self, node_id: str) -> MessageNode:
        return self.tree[node_id]

    def _append_child(self, parent_id: str, **fields) -> MessageNode:
        """在 parent 下创建一个新节点，并把 selected_child_idx 指向它。"""
        parent = self._node(parent_id)
        node = MessageNode(node_id=_new_id(), parent_id=parent_id, **fields)
        self.tree[node.node_id] = node
        parent.children_ids.append(node.node_id)
        parent.selected_child_idx = len(parent.children_ids) - 1
        return node

    def _current_leaf_id(self) -> str:
        """沿 selected_child_idx 从 root 走到叶子。"""
        cur = self._node(self.root_id)
        while cur.children_ids:
            idx = min(cur.selected_child_idx, len(cur.children_ids) - 1)
            cur = self._node(cur.children_ids[idx])
        return cur.node_id

    def current_path(self) -> List[MessageNode]:
        """从 root 沿 selected_child 一路到叶子的节点列表（不含 root）。"""
        out: List[MessageNode] = []
        cur = self._node(self.root_id)
        while cur.children_ids:
            idx = min(cur.selected_child_idx, len(cur.children_ids) - 1)
            cur = self._node(cur.children_ids[idx])
            out.append(cur)
        return out

    def _path_to_node(self, node_id: str) -> List[MessageNode]:
        """从 root 走到 node_id 的路径节点列表（含 target，不含 root）。"""
        target = self._node(node_id)
        chain: List[MessageNode] = []
        cur: Optional[MessageNode] = target
        while cur is not None and cur.node_id != self.root_id:
            chain.append(cur)
            cur = self._node(cur.parent_id) if cur.parent_id else None
        chain.reverse()
        return chain

    def _focus_on(self, node_id: str) -> None:
        """把所有祖先的 selected_child_idx 调整为指向通往 node_id 的路径。"""
        chain = self._path_to_node(node_id)
        for child in chain:
            parent = self._node(child.parent_id) if child.parent_id else None
            if parent is None:
                continue
            try:
                parent.selected_child_idx = parent.children_ids.index(child.node_id)
            except ValueError:
                pass

    def _path_as_chat_turns(self, path: List[MessageNode]) -> List[ChatTurn]:
        """把节点路径转换成 Agent 看得懂的 ChatTurn 列表（跳过空内容/root）。"""
        turns: List[ChatTurn] = []
        for n in path:
            if n.kind == "root":
                continue
            if not n.content.strip() and n.kind != "user":
                continue
            turns.append(
                ChatTurn(
                    speaker_id=n.speaker_id or n.kind,
                    speaker_name=n.speaker_name,
                    content=n.content,
                    kind="user" if n.kind == "user" else ("narration" if n.kind == "narration" else "character"),
                )
            )
        return turns

    def _find_round_user_node(self, node: MessageNode) -> Optional[MessageNode]:
        """沿 path 向上找同一 round_id 的 user 节点（dispatch 持有者）。"""
        if node.round_id is None:
            return None
        cur: Optional[MessageNode] = node
        while cur is not None and cur.node_id != self.root_id:
            if cur.kind == "user" and cur.round_id == node.round_id:
                return cur
            cur = self._node(cur.parent_id) if cur.parent_id else None
        return None

    # ------------------------------------------------------------------
    # UI 辅助查询
    # ------------------------------------------------------------------
    def latest_round_nodes(self) -> List[MessageNode]:
        """当前 path 末尾连续同一 round_id 的所有节点（最近一轮）。"""
        path = self.current_path()
        if not path:
            return []
        last_round = None
        for n in reversed(path):
            if n.round_id is not None:
                last_round = n.round_id
                break
        if last_round is None:
            return []
        result: List[MessageNode] = []
        for n in path:
            if n.round_id == last_round:
                result.append(n)
        return result

    def last_user_node_id(self) -> Optional[str]:
        """最近一轮的用户节点 id；没有就 None。"""
        for n in reversed(self.current_path()):
            if n.kind == "user":
                return n.node_id
        return None

    def branch_choice_at(self, node_id: str) -> Optional[Tuple[int, int]]:
        """返回该节点在父级中的 (1-based index, total siblings)，仅在多分支时返回。"""
        node = self._node(node_id)
        if not node.parent_id:
            return None
        parent = self._node(node.parent_id)
        if len(parent.children_ids) <= 1:
            return None
        try:
            idx = parent.children_ids.index(node_id)
        except ValueError:
            return None
        return (idx + 1, len(parent.children_ids))

    def last_branched_node_id(self) -> Optional[str]:
        """current_path 中最后一个具有多个兄弟的节点 id。"""
        for n in reversed(self.current_path()):
            if self.branch_choice_at(n.node_id) is not None:
                return n.node_id
        return None

    # ------------------------------------------------------------------
    # 对外主入口
    # ------------------------------------------------------------------
    def submit_user(self, text: str) -> Iterator[Snapshot]:
        """提交一条新用户发言：追加 user 节点 → DM 调度 → 流式追加 AI 节点。"""
        text = (text or "").strip()
        if not text:
            yield self._render()
            return

        parent_id = self._current_leaf_id()
        round_id = _new_id()
        user_node = self._append_child(
            parent_id,
            kind="user",
            speaker_id="user",
            speaker_name="你",
            content=text,
            round_id=round_id,
        )
        yield self._render()

        yield from self._run_round_from_user(user_node)

    def regenerate_round(self, user_node_id: str) -> Iterator[Snapshot]:
        """在 user_node 下再开一个分支：复制其内容，重新跑 DM + 生成。"""
        old = self._node(user_node_id)
        if old.kind != "user" or old.parent_id is None:
            yield self._render()
            return
        new_round = _new_id()
        new_user = self._append_child(
            old.parent_id,
            kind="user",
            speaker_id="user",
            speaker_name="你",
            content=old.content,
            round_id=new_round,
        )
        yield self._render()
        yield from self._run_round_from_user(new_user)

    def edit_message(self, node_id: str, new_content: str) -> Iterator[Snapshot]:
        """在 node 的同级新建一个分支节点，然后重生本轮后续。"""
        new_content = (new_content or "").strip()
        if not new_content:
            yield self._render()
            return
        node = self._node(node_id)
        if node.parent_id is None or node.kind == "root":
            yield self._render()
            return

        new_kind = node.kind
        if new_kind == "user":
            new_round = _new_id()
            new_node = self._append_child(
                node.parent_id,
                kind="user",
                speaker_id="user",
                speaker_name="你",
                content=new_content,
                round_id=new_round,
            )
            yield self._render()
            yield from self._run_round_from_user(new_node)
            return

        new_node = self._append_child(
            node.parent_id,
            kind=node.kind,
            speaker_id=node.speaker_id,
            speaker_name=node.speaker_name,
            content=new_content,
            round_id=node.round_id,
            plan_idx=node.plan_idx,
        )
        yield self._render()
        yield from self._continue_round_after(new_node)

    def switch_branch(self, node_id: str, direction: int) -> Snapshot:
        """在 node 的兄弟中切换 selected。direction: -1 或 +1。"""
        node = self._node(node_id)
        if not node.parent_id:
            return self._render()
        parent = self._node(node.parent_id)
        if len(parent.children_ids) <= 1:
            return self._render()
        try:
            cur = parent.children_ids.index(node_id)
        except ValueError:
            return self._render()
        new_idx = (cur + direction) % len(parent.children_ids)
        parent.selected_child_idx = new_idx
        return self._render()

    def reset(self, world: WorldState) -> None:
        """清空整棵树并替换世界状态。"""
        self.world = world
        self._init_root()

    # ------------------------------------------------------------------
    # 内部：跑一轮 / 续一轮
    # ------------------------------------------------------------------
    def _run_round_from_user(self, user_node: MessageNode) -> Iterator[Snapshot]:
        """对一个新建的 user 节点：跑 DM，依次挂上 narration + character 节点。"""
        history = self._path_as_chat_turns(self._path_to_node(user_node.node_id))
        dispatch = self.dm.dispatch(self.world, history)
        user_node.dispatch = dispatch

        if dispatch.scene_update and dispatch.scene_update.strip():
            self.world = WorldState(
                setting=self.world.setting,
                current_scene=dispatch.scene_update.strip(),
            )

        last_id = user_node.node_id

        if dispatch.narration and dispatch.narration.strip():
            narr_node = self._append_child(
                last_id,
                kind="narration",
                speaker_id="narration",
                speaker_name=DM_NAME,
                content=dispatch.narration.strip(),
                round_id=user_node.round_id,
                plan_idx=0,
            )
            last_id = narr_node.node_id
            yield self._render()

        for i, plan in enumerate(dispatch.speakers):
            character = self.characters.get(plan.role_id)
            if character is None:
                continue
            char_node = self._append_child(
                last_id,
                kind="character",
                speaker_id=character.agent_id,
                speaker_name=character.name,
                content="",
                round_id=user_node.round_id,
                plan_idx=i + 1,
            )
            last_id = char_node.node_id
            history_for_char = self._path_as_chat_turns(
                self._path_to_node(char_node.node_id)[:-1]
            )
            for delta in character.stream_reply(self.world, history_for_char, plan.hint):
                char_node.content += delta
                yield self._render()

    def _continue_round_after(self, node: MessageNode) -> Iterator[Snapshot]:
        """node 是刚刚被手改/新建的 AI 节点；按其所在轮的 dispatch 续生剩余角色。"""
        user_node = self._find_round_user_node(node)
        if user_node is None or user_node.dispatch is None:
            return
        dispatch = user_node.dispatch
        cur_plan = node.plan_idx if node.plan_idx is not None else -1
        last_id = node.node_id

        for i, plan in enumerate(dispatch.speakers):
            target_plan_idx = i + 1
            if target_plan_idx <= cur_plan:
                continue
            character = self.characters.get(plan.role_id)
            if character is None:
                continue
            char_node = self._append_child(
                last_id,
                kind="character",
                speaker_id=character.agent_id,
                speaker_name=character.name,
                content="",
                round_id=user_node.round_id,
                plan_idx=target_plan_idx,
            )
            last_id = char_node.node_id
            history_for_char = self._path_as_chat_turns(
                self._path_to_node(char_node.node_id)[:-1]
            )
            for delta in character.stream_reply(self.world, history_for_char, plan.hint):
                char_node.content += delta
                yield self._render()

    # ------------------------------------------------------------------
    # 渲染
    # ------------------------------------------------------------------
    def _render(self) -> Snapshot:
        out: Snapshot = []
        path = self.current_path()
        for node in path:
            if node.kind == "root":
                continue
            branch_suffix = ""
            choice = self.branch_choice_at(node.node_id)
            if choice is not None:
                branch_suffix = f"  ({choice[0]}/{choice[1]})"

            if node.kind == "user":
                out.append(
                    {
                        "role": "user",
                        "content": node.content + (branch_suffix if branch_suffix else ""),
                    }
                )
            elif node.kind == "narration":
                out.append(
                    {
                        "role": "assistant",
                        "content": f"*{node.content}*" if node.content else "",
                        "metadata": {"title": f"{DM_AVATAR} {DM_NAME}{branch_suffix}"},
                    }
                )
            else:
                profile = self.profiles.get(node.speaker_id)
                title = (
                    f"{profile.avatar} {profile.name}"
                    if profile is not None
                    else node.speaker_name
                )
                out.append(
                    {
                        "role": "assistant",
                        "content": node.content,
                        "metadata": {"title": f"{title}{branch_suffix}"},
                    }
                )
        return out

    def render(self) -> Snapshot:
        """对外暴露的渲染入口。"""
        return self._render()
