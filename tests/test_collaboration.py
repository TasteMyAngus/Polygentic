from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Sequence

import pytest

from context_server.memory import CollabRequestResult, MemoryService, RequestDigest
from context_server.storage import (
    MAX_REQUEST_HOPS,
    MemoryAccessError,
    MemoryConflictError,
    MemoryDatabase,
    MemoryNotFoundError,
)


class FakeEmbedder:
    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        vectors = []
        for text in texts:
            values = [0.0] * 384
            index = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") % 384
            values[index] = 1.0
            vectors.append(tuple(values))
        return vectors


class Workspace:
    """A shared space owned by a Codex session with an accepted Claude member."""

    def __init__(self, database: MemoryDatabase, memory: MemoryService) -> None:
        self.database = database
        self.memory = memory

    async def setup(self) -> Workspace:
        self.owner = await self.memory.register_session("codex", "Owner", "owner-register")
        self.member = await self.memory.register_session("claude", "Member", "member-register")
        self.outsider = await self.memory.register_session(
            "copilot", "Outsider", "outsider-register"
        )
        self.space = await self.memory.create_space(
            "codex", self.owner.session_id, "shared", "Pairing", "create-pairing"
        )
        invitation = await self.memory.invite_session(
            "codex", self.owner.session_id, self.space.space_id, self.member.session_id
        )
        await self.memory.accept_invitation(
            "claude", self.member.session_id, invitation.invitation_id
        )
        return self

    async def ask(self, key: str = "ask-1", **overrides: object) -> CollabRequestResult:
        arguments: dict[str, object] = {
            "provider": "codex",
            "session_id": self.owner.session_id,
            "space_id": self.space.space_id,
            "target_session_id": self.member.session_id,
            "kind": "review",
            "title": "Review the retry policy",
            "body": "Please check whether three retries with jitter is enough.",
            "idempotency_key": key,
        }
        arguments.update(overrides)
        return await self.memory.request_collaboration(**arguments)  # type: ignore[arg-type]


@pytest.fixture
async def workspace() -> AsyncIterator[Workspace]:
    database = MemoryDatabase()
    memory = MemoryService(database, FakeEmbedder())
    try:
        yield await Workspace(database, memory).setup()
    finally:
        database.close()


async def _assembled_requests(
    memory: MemoryService, provider: str, session_id: str
) -> RequestDigest:
    assembly = await memory.assemble_context(
        provider=provider, session_id=session_id, task_id="task", query="retry policy"
    )
    return assembly.requests


@pytest.mark.asyncio
async def test_request_round_trip_reaches_the_target_and_returns_an_answer(
    workspace: Workspace,
) -> None:
    memory = workspace.memory
    member_id = workspace.member.session_id
    owner_id = workspace.owner.session_id

    request = await workspace.ask()
    assert request.status == "pending"
    assert request.hop == 0
    assert request.body_available

    inbox = await _assembled_requests(memory, "claude", member_id)
    assert inbox.open_request_count == 1
    assert inbox.open_requests[0].request_id == request.request_id
    assert inbox.open_requests[0].body is None

    listed = await memory.list_requests("claude", member_id, "inbox")
    assert [item.request_id for item in listed] == [request.request_id]
    assert listed[0].body is None
    outbox = await memory.list_requests("codex", owner_id, "outbox")
    assert [item.request_id for item in outbox] == [request.request_id]

    read = await memory.get_request("claude", member_id, request.request_id)
    assert read.body == "Please check whether three retries with jitter is enough."
    assert read.seen_at is not None

    claimed = await memory.claim_request("claude", member_id, request.request_id)
    assert claimed.status == "claimed"
    assert claimed.claim_expires_at is not None

    answered = await memory.respond_to_request(
        provider="claude",
        session_id=member_id,
        request_id=request.request_id,
        outcome="completed",
        response="Three retries is enough; add a cap of 30 seconds.",
        record_type="finding",
    )
    assert answered.status == "completed"
    assert answered.result_document_id is not None

    record = await memory.get_context(
        "codex", owner_id, answered.result_document_id, offset=0, max_chars=4000
    )
    assert record.space_id == workspace.space.space_id
    assert record.record_type == "finding"
    assert record.title == "Response: Review the retry policy"
    assert record.author_session_id == member_id
    assert record.metadata == {"collab_request_id": request.request_id}
    assert record.source_ref == f"polygentic:request:{request.request_id}"

    assert (await _assembled_requests(memory, "claude", member_id)).open_request_count == 0
    sender_view = await _assembled_requests(memory, "codex", owner_id)
    assert sender_view.answered_request_count == 1
    assert sender_view.answered_requests[0].request_id == request.request_id
    summary = await memory.inbox_summary("codex")
    assert [(item.session_id, item.answered_requests) for item in summary] == [(owner_id, 1)]

    await memory.get_request("codex", owner_id, request.request_id)
    assert (await _assembled_requests(memory, "codex", owner_id)).answered_request_count == 0
    assert await memory.inbox_summary("codex") == []


@pytest.mark.asyncio
async def test_request_creation_is_idempotent_and_rejects_duplicates(
    workspace: Workspace,
) -> None:
    first = await workspace.ask()
    replay = await workspace.ask()
    assert replay.request_id == first.request_id

    with pytest.raises(MemoryConflictError, match="different request"):
        await workspace.ask(body="A different question.")
    with pytest.raises(MemoryConflictError, match="identical request is already open"):
        await workspace.ask(key="ask-2")


@pytest.mark.asyncio
async def test_request_validation_and_provider_boundaries(workspace: Workspace) -> None:
    memory = workspace.memory
    with pytest.raises(ValueError, match="itself"):
        await workspace.ask(target_session_id=workspace.owner.session_id)
    with pytest.raises(ValueError, match="kind"):
        await workspace.ask(kind="chat")
    with pytest.raises(ValueError, match="expires_in_minutes"):
        await workspace.ask(expires_in_minutes=1)
    with pytest.raises(MemoryNotFoundError, match="authenticated provider"):
        await workspace.ask(provider="claude")

    private_note = await memory.put_context(
        provider="codex",
        session_id=workspace.owner.session_id,
        title="Private",
        content="Only in the owner's own session space.",
        record_type="note",
        idempotency_key="private-note",
    )
    with pytest.raises(MemoryNotFoundError, match="Linked context record"):
        await workspace.ask(record_ids=[private_note.document_id])

    request = await workspace.ask()
    with pytest.raises(MemoryNotFoundError, match="request not found"):
        await memory.get_request("copilot", workspace.outsider.session_id, request.request_id)
    with pytest.raises(MemoryNotFoundError, match="authenticated provider"):
        await memory.get_request("codex", workspace.member.session_id, request.request_id)
    with pytest.raises(MemoryAccessError, match="target session can claim"):
        await memory.claim_request("codex", workspace.owner.session_id, request.request_id)
    with pytest.raises(MemoryNotFoundError, match="Shared space not found"):
        await memory.request_collaboration(
            provider="copilot",
            session_id=workspace.outsider.session_id,
            space_id=workspace.space.space_id,
            target_session_id=workspace.member.session_id,
            kind="question",
            title="Sneaky",
            body="Not a member of this space.",
            idempotency_key="outsider-ask",
        )


@pytest.mark.asyncio
async def test_non_member_target_needs_an_owner_invitation_before_reading(
    workspace: Workspace,
) -> None:
    memory = workspace.memory
    outsider_id = workspace.outsider.session_id

    with pytest.raises(MemoryAccessError, match="not a member"):
        await workspace.ask(target_session_id=outsider_id)
    with pytest.raises(MemoryAccessError, match="Only the space owner"):
        await memory.request_collaboration(
            provider="claude",
            session_id=workspace.member.session_id,
            space_id=workspace.space.space_id,
            target_session_id=outsider_id,
            kind="question",
            title="Join us",
            body="Members cannot invite.",
            idempotency_key="member-invite",
            invite=True,
        )

    request = await workspace.ask(target_session_id=outsider_id, invite=True)
    assert request.invitation_id is not None

    hidden = await memory.get_request("copilot", outsider_id, request.request_id)
    assert hidden.body is None
    assert not hidden.body_available
    assert hidden.seen_at is None
    with pytest.raises(MemoryAccessError, match="Accept the space invitation"):
        await memory.claim_request("copilot", outsider_id, request.request_id)

    setup = await memory.get_collaboration_setup("copilot", outsider_id)
    assert [item.invitation_id for item in setup.pending_invitations] == [request.invitation_id]
    assert setup.requests.open_request_count == 1
    assert any("accept_invitation" in step for step in setup.next_steps)

    await memory.accept_invitation("copilot", outsider_id, request.invitation_id)
    visible = await memory.get_request("copilot", outsider_id, request.request_id)
    assert visible.body == "Please check whether three retries with jitter is enough."


@pytest.mark.asyncio
async def test_follow_up_chains_stop_at_the_hop_limit(workspace: Workspace) -> None:
    memory = workspace.memory
    owner = ("codex", workspace.owner.session_id)
    member = ("claude", workspace.member.session_id)
    parent = await workspace.ask()
    sender, target = member, owner
    for hop in range(1, MAX_REQUEST_HOPS + 1):
        parent = await memory.request_collaboration(
            provider=sender[0],
            session_id=sender[1],
            space_id=workspace.space.space_id,
            target_session_id=target[1],
            kind="question",
            title=f"Follow-up {hop}",
            body=f"Follow-up number {hop}.",
            idempotency_key=f"follow-up-{hop}",
            parent_request_id=parent.request_id,
        )
        assert parent.hop == hop
        sender, target = target, sender

    with pytest.raises(MemoryConflictError, match="chain depth limit"):
        await memory.request_collaboration(
            provider=sender[0],
            session_id=sender[1],
            space_id=workspace.space.space_id,
            target_session_id=target[1],
            kind="question",
            title="One too many",
            body="This should be refused.",
            idempotency_key="follow-up-too-many",
            parent_request_id=parent.request_id,
        )
    invitation = await memory.invite_session(
        "codex", workspace.owner.session_id, workspace.space.space_id,
        workspace.outsider.session_id,
    )
    await memory.accept_invitation(
        "copilot", workspace.outsider.session_id, invitation.invitation_id
    )
    with pytest.raises(MemoryNotFoundError, match="Parent collaboration request"):
        await memory.request_collaboration(
            provider="copilot",
            session_id=workspace.outsider.session_id,
            space_id=workspace.space.space_id,
            target_session_id=workspace.owner.session_id,
            kind="question",
            title="Not my chain",
            body="I was never part of it.",
            idempotency_key="foreign-parent",
            parent_request_id=parent.request_id,
        )


@pytest.mark.asyncio
async def test_responses_are_final_and_replays_are_idempotent(workspace: Workspace) -> None:
    memory = workspace.memory
    member_id = workspace.member.session_id
    request = await workspace.ask()

    with pytest.raises(ValueError, match="needs a response"):
        await memory.respond_to_request(
            provider="claude", session_id=member_id, request_id=request.request_id,
            outcome="completed",
        )
    declined = await memory.respond_to_request(
        provider="claude",
        session_id=member_id,
        request_id=request.request_id,
        outcome="declined",
        response="Out of scope for this session.",
    )
    assert declined.status == "declined"
    assert declined.response_note == "Out of scope for this session."
    assert declined.result_document_id is None

    replay = await memory.respond_to_request(
        provider="claude",
        session_id=member_id,
        request_id=request.request_id,
        outcome="declined",
        response="Out of scope for this session.",
    )
    assert replay.updated_at == declined.updated_at
    with pytest.raises(MemoryConflictError, match="already declined"):
        await memory.respond_to_request(
            provider="claude",
            session_id=member_id,
            request_id=request.request_id,
            outcome="completed",
            response="Changed my mind.",
        )
    with pytest.raises(MemoryConflictError, match="already declined"):
        await memory.claim_request("claude", member_id, request.request_id)
    with pytest.raises(MemoryConflictError, match="already declined"):
        await memory.cancel_request("codex", workspace.owner.session_id, request.request_id)


@pytest.mark.asyncio
async def test_sender_can_cancel_and_target_cannot(workspace: Workspace) -> None:
    memory = workspace.memory
    request = await workspace.ask()
    with pytest.raises(MemoryAccessError, match="sender can cancel"):
        await memory.cancel_request("claude", workspace.member.session_id, request.request_id)
    cancelled = await memory.cancel_request(
        "codex", workspace.owner.session_id, request.request_id
    )
    assert cancelled.status == "cancelled"
    again = await memory.cancel_request("codex", workspace.owner.session_id, request.request_id)
    assert again.status == "cancelled"
    with pytest.raises(MemoryConflictError, match="already cancelled"):
        await memory.respond_to_request(
            provider="claude",
            session_id=workspace.member.session_id,
            request_id=request.request_id,
            outcome="declined",
        )
    assert (
        await _assembled_requests(memory, "claude", workspace.member.session_id)
    ).open_request_count == 0


@pytest.mark.asyncio
async def test_overdue_requests_expire_and_lapsed_claims_return_to_pending(
    workspace: Workspace,
) -> None:
    memory = workspace.memory
    member_id = workspace.member.session_id
    claimed = await workspace.ask(key="ask-claimed", title="Claimed")
    overdue = await workspace.ask(key="ask-overdue", title="Overdue")
    await memory.claim_request("claude", member_id, claimed.request_id)

    connection = workspace.database._connection
    past = "2000-01-01T00:00:00.000000+00:00"
    connection.execute(
        "UPDATE collab_requests SET claim_expires_at = ? WHERE id = ?",
        (past, claimed.request_id),
    )
    connection.execute(
        "UPDATE collab_requests SET expires_at = ? WHERE id = ?", (past, overdue.request_id)
    )

    released = await memory.get_request("claude", member_id, claimed.request_id)
    assert released.status == "pending"
    assert released.claim_expires_at is None
    expired = await memory.get_request("claude", member_id, overdue.request_id)
    assert expired.status == "expired"
    with pytest.raises(MemoryConflictError, match="already expired"):
        await memory.claim_request("claude", member_id, overdue.request_id)

    events = [
        row["event"]
        for row in connection.execute(
            "SELECT event FROM collab_request_events WHERE request_id IN (?, ?) ORDER BY id",
            (claimed.request_id, overdue.request_id),
        )
    ]
    assert events.count("expired") == 1
    assert events.count("released") == 1
