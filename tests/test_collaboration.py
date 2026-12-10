from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import datetime
from pathlib import Path

import pytest

from context_server import storage
from context_server.memory import (
    MAX_CLAIM_MINUTES,
    MAX_REQUEST_BODY_BYTES,
    MAX_RESPONSE_NOTE_CHARACTERS,
    CollabRequestResult,
    MemoryService,
    RequestDigest,
)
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
    assert request.content_available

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

    assert request.title == "Review the retry policy"
    assert request.content_available

    hidden = await memory.get_request("copilot", outsider_id, request.request_id)
    assert hidden.title is None
    assert hidden.body is None
    assert hidden.record_ids is None
    assert not hidden.content_available
    assert hidden.seen_at is None
    assert hidden.from_session_id == workspace.owner.session_id
    [listed] = await memory.list_requests("copilot", outsider_id, "inbox")
    assert listed.title is None
    assert not listed.content_available
    with pytest.raises(MemoryAccessError, match="Accept the space invitation"):
        await memory.claim_request("copilot", outsider_id, request.request_id)
    with pytest.raises(MemoryAccessError, match="Accept the space invitation"):
        await memory.respond_to_request(
            provider="copilot",
            session_id=outsider_id,
            request_id=request.request_id,
            outcome="completed",
            response="Answering without joining.",
        )

    # Invited requests are only counted, so their titles never reach the target's context.
    setup = await memory.get_collaboration_setup("copilot", outsider_id)
    assert [item.invitation_id for item in setup.pending_invitations] == [request.invitation_id]
    assert setup.requests.open_request_count == 0
    assert setup.requests.open_requests == []
    assert setup.requests.invited_request_count == 1
    assert any("accept_invitation" in step for step in setup.next_steps)
    assert any("declined" in step for step in setup.next_steps)
    [summary] = await memory.inbox_summary("copilot")
    assert (summary.open_requests, summary.invited_requests) == (0, 1)

    await memory.accept_invitation("copilot", outsider_id, request.invitation_id)
    visible = await memory.get_request("copilot", outsider_id, request.request_id)
    assert visible.title == "Review the retry policy"
    assert visible.body == "Please check whether three retries with jitter is enough."
    assert visible.seen_at is not None
    digest = await _assembled_requests(memory, "copilot", outsider_id)
    assert (digest.open_request_count, digest.invited_request_count) == (1, 0)


@pytest.mark.asyncio
async def test_invited_target_can_decline_without_joining(workspace: Workspace) -> None:
    memory = workspace.memory
    outsider_id = workspace.outsider.session_id
    request = await workspace.ask(target_session_id=outsider_id, invite=True)

    declined = await memory.respond_to_request(
        provider="copilot",
        session_id=outsider_id,
        request_id=request.request_id,
        outcome="declined",
        response="I do not know this space.",
    )
    assert declined.status == "declined"
    assert declined.title is None
    assert declined.response_note is None
    joined = [space.space_id for space in await memory.list_spaces("copilot", outsider_id)]
    assert workspace.space.space_id not in joined
    assert await memory.inbox_summary("copilot") == []

    sender_view = await memory.get_request("codex", workspace.owner.session_id, request.request_id)
    assert sender_view.response_note == "I do not know this space."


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


async def _decline(workspace: Workspace, request_id: str, provider: str, session_id: str,
                   note: str | None = None) -> CollabRequestResult:
    return await workspace.memory.respond_to_request(
        provider=provider,
        session_id=session_id,
        request_id=request_id,
        outcome="declined",
        response=note,
    )


@pytest.mark.asyncio
async def test_only_the_target_can_respond_and_providers_are_enforced(
    workspace: Workspace,
) -> None:
    memory = workspace.memory
    request = await workspace.ask()
    with pytest.raises(MemoryAccessError, match="target session can respond"):
        await _decline(workspace, request.request_id, "codex", workspace.owner.session_id)
    with pytest.raises(MemoryAccessError, match="target session can respond"):
        await memory.respond_to_request(
            provider="codex",
            session_id=workspace.owner.session_id,
            request_id=request.request_id,
            outcome="completed",
            response="Answering my own question.",
        )
    with pytest.raises(MemoryNotFoundError, match="authenticated provider"):
        await memory.list_requests("codex", workspace.member.session_id, "inbox")
    with pytest.raises(MemoryNotFoundError, match="authenticated provider"):
        await _decline(workspace, request.request_id, "codex", workspace.member.session_id)

    # Each provider's hook sees only its own sessions.
    assert [item.session_id for item in await memory.inbox_summary("claude")] == [
        workspace.member.session_id
    ]
    assert await memory.inbox_summary("codex") == []
    assert await memory.inbox_summary("copilot") == []


@pytest.mark.asyncio
async def test_request_size_and_lease_limits(workspace: Workspace) -> None:
    memory = workspace.memory
    member_id = workspace.member.session_id
    with pytest.raises(ValueError, match="body exceeds"):
        await workspace.ask(body="x" * (MAX_REQUEST_BODY_BYTES + 1))
    assert (await workspace.ask(key="max-body", body="x" * MAX_REQUEST_BODY_BYTES)).hop == 0

    request = await workspace.ask()
    for minutes in (0, MAX_CLAIM_MINUTES + 1):
        with pytest.raises(ValueError, match="lease_minutes"):
            await memory.claim_request("claude", member_id, request.request_id, minutes)
    await memory.claim_request("claude", member_id, request.request_id, MAX_CLAIM_MINUTES)

    with pytest.raises(ValueError, match="response exceeds"):
        await _decline(
            workspace, request.request_id, "claude", member_id,
            "n" * (MAX_RESPONSE_NOTE_CHARACTERS + 1),
        )
    declined = await _decline(
        workspace, request.request_id, "claude", member_id, "n" * MAX_RESPONSE_NOTE_CHARACTERS
    )
    assert declined.status == "declined"


@pytest.mark.asyncio
async def test_a_lease_never_outlives_its_request(workspace: Workspace) -> None:
    memory = workspace.memory
    request = await workspace.ask(expires_in_minutes=5)
    claimed = await memory.claim_request(
        "claude", workspace.member.session_id, request.request_id, MAX_CLAIM_MINUTES
    )
    assert claimed.claim_expires_at == request.expires_at


@pytest.mark.asyncio
async def test_open_request_caps_keep_invitation_floods_apart(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = workspace.memory
    monkeypatch.setattr(storage, "MAX_OPEN_REQUESTS_PER_PAIR", 2)
    monkeypatch.setattr(storage, "MAX_INVITED_REQUESTS_PER_TARGET", 2)
    monkeypatch.setattr(storage, "MAX_OPEN_REQUESTS_PER_TARGET", 3)
    monkeypatch.setattr(storage, "MAX_OPEN_REQUESTS_PER_SENDER", 4)

    # A stranger floods the member with invitations from spaces of its own.
    stranger = await memory.register_session("copilot", "Stranger", "stranger-register")
    for index in range(2):
        space = await memory.create_space(
            "copilot", stranger.session_id, "shared", f"Spam {index}", f"spam-space-{index}"
        )
        await memory.request_collaboration(
            provider="copilot",
            session_id=stranger.session_id,
            space_id=space.space_id,
            target_session_id=workspace.member.session_id,
            kind="task",
            title=f"Spam {index}",
            body="Join my space.",
            idempotency_key=f"spam-{index}",
            invite=True,
        )
    extra = await memory.create_space(
        "copilot", stranger.session_id, "shared", "Spam extra", "spam-space-extra"
    )
    with pytest.raises(MemoryConflictError, match="spaces it has not joined"):
        await memory.request_collaboration(
            provider="copilot",
            session_id=stranger.session_id,
            space_id=extra.space_id,
            target_session_id=workspace.member.session_id,
            kind="task",
            title="Spam extra",
            body="Join my space.",
            idempotency_key="spam-extra",
            invite=True,
        )
    assert (
        await memory.get_collaboration_setup("claude", workspace.member.session_id)
    ).requests.invited_request_count == 2

    # The flood does not block the member's own collaborators.
    await workspace.ask(key="pair-1", title="One")
    await workspace.ask(key="pair-2", title="Two")
    with pytest.raises(MemoryConflictError, match="too many open requests to the target"):
        await workspace.ask(key="pair-3", title="Three")

    invitation = await memory.invite_session(
        "codex", workspace.owner.session_id, workspace.space.space_id,
        workspace.outsider.session_id,
    )
    await memory.accept_invitation(
        "copilot", workspace.outsider.session_id, invitation.invitation_id
    )
    await memory.request_collaboration(
        provider="copilot",
        session_id=workspace.outsider.session_id,
        space_id=workspace.space.space_id,
        target_session_id=workspace.member.session_id,
        kind="question",
        title="Third member request",
        body="Fills the member cap.",
        idempotency_key="outsider-to-member",
    )
    with pytest.raises(MemoryConflictError, match="Target session has too many open requests"):
        await memory.request_collaboration(
            provider="copilot",
            session_id=workspace.outsider.session_id,
            space_id=workspace.space.space_id,
            target_session_id=workspace.member.session_id,
            kind="question",
            title="Fourth member request",
            body="Over the member cap.",
            idempotency_key="outsider-to-member-2",
        )

    await workspace.ask(key="to-outsider-1", target_session_id=workspace.outsider.session_id,
                        title="A")
    await workspace.ask(key="to-outsider-2", target_session_id=workspace.outsider.session_id,
                        title="B")
    third_party = await memory.register_session("claude", "Third", "third-register")
    invitation = await memory.invite_session(
        "codex", workspace.owner.session_id, workspace.space.space_id, third_party.session_id
    )
    await memory.accept_invitation("claude", third_party.session_id, invitation.invitation_id)
    with pytest.raises(MemoryConflictError, match="This session has too many open requests"):
        await workspace.ask(key="to-third", target_session_id=third_party.session_id)


@pytest.mark.asyncio
async def test_revoking_or_leaving_cancels_requests_and_hides_their_content(
    workspace: Workspace,
) -> None:
    memory = workspace.memory
    owner_id = workspace.owner.session_id
    member_id = workspace.member.session_id
    open_request = await workspace.ask(key="open", title="Open")
    answered = await workspace.ask(key="answered", title="Answered")
    await _decline(workspace, answered.request_id, "claude", member_id, "No time.")
    asked_back = await memory.request_collaboration(
        provider="claude",
        session_id=member_id,
        space_id=workspace.space.space_id,
        target_session_id=owner_id,
        kind="question",
        title="Asked back",
        body="A question for the owner.",
        idempotency_key="asked-back",
    )
    await _decline(workspace, asked_back.request_id, "codex", owner_id, "Not now.")
    assert (await _assembled_requests(memory, "claude", member_id)).answered_request_count == 1

    await memory.revoke_membership("codex", owner_id, workspace.space.space_id, member_id)
    assert (await _assembled_requests(memory, "claude", member_id)).answered_request_count == 0
    assert await memory.inbox_summary("claude") == []

    cancelled = await memory.get_request("codex", owner_id, open_request.request_id)
    assert cancelled.status == "cancelled"
    assert (await _assembled_requests(memory, "claude", member_id)).open_request_count == 0
    for request_id in (open_request.request_id, answered.request_id):
        removed_view = await memory.get_request("claude", member_id, request_id)
        assert removed_view.title is None
        assert removed_view.body is None
        assert not removed_view.content_available
    replay = await _decline(workspace, answered.request_id, "claude", member_id, "No time.")
    assert replay.status == "declined"
    assert replay.body is None
    assert replay.title is None
    with pytest.raises(MemoryConflictError, match="already cancelled"):
        await _decline(workspace, open_request.request_id, "claude", member_id)

    events = [
        (row["event"], row["actor_session_id"])
        for row in workspace.database._connection.execute(
            "SELECT event, actor_session_id FROM collab_request_events "
            "WHERE request_id = ? ORDER BY id",
            (open_request.request_id,),
        )
    ]
    assert events[-1] == ("cancelled", owner_id)

    # A member who leaves takes its own outgoing requests with it.
    invitation = await memory.invite_session(
        "codex", owner_id, workspace.space.space_id, workspace.outsider.session_id
    )
    await memory.accept_invitation(
        "copilot", workspace.outsider.session_id, invitation.invitation_id
    )
    outgoing = await memory.request_collaboration(
        provider="copilot",
        session_id=workspace.outsider.session_id,
        space_id=workspace.space.space_id,
        target_session_id=owner_id,
        kind="question",
        title="Before I go",
        body="One last question.",
        idempotency_key="leaving",
    )
    staying = await workspace.ask(key="stay", target_session_id=workspace.outsider.session_id)
    await memory.leave_space("copilot", workspace.outsider.session_id, workspace.space.space_id)
    assert (await memory.get_request("codex", owner_id, outgoing.request_id)).status == (
        "cancelled"
    )
    assert (await memory.get_request("codex", owner_id, staying.request_id)).status == (
        "cancelled"
    )
    assert (await _assembled_requests(memory, "codex", owner_id)).open_request_count == 0


@pytest.mark.asyncio
async def test_archiving_a_space_cancels_requests_and_refuses_new_ones(
    workspace: Workspace,
) -> None:
    memory = workspace.memory
    owner_id = workspace.owner.session_id
    request = await workspace.ask()
    invited = await workspace.ask(
        key="invited", target_session_id=workspace.outsider.session_id, invite=True
    )
    await memory.archive_space("codex", owner_id, workspace.space.space_id)

    for request_id in (request.request_id, invited.request_id):
        assert (await memory.get_request("codex", owner_id, request_id)).status == "cancelled"
    member_view = await memory.get_request(
        "claude", workspace.member.session_id, request.request_id
    )
    assert member_view.body is None
    assert await memory.inbox_summary("claude") == []
    assert await memory.inbox_summary("copilot") == []
    with pytest.raises(MemoryNotFoundError, match="Shared space not found"):
        await workspace.ask(key="after-archive")


@pytest.mark.asyncio
async def test_parent_request_must_be_in_the_same_space(workspace: Workspace) -> None:
    memory = workspace.memory
    parent = await workspace.ask()
    other = await memory.create_space(
        "codex", workspace.owner.session_id, "shared", "Other", "create-other"
    )
    invitation = await memory.invite_session(
        "codex", workspace.owner.session_id, other.space_id, workspace.member.session_id
    )
    await memory.accept_invitation(
        "claude", workspace.member.session_id, invitation.invitation_id
    )
    with pytest.raises(MemoryNotFoundError, match="Parent collaboration request"):
        await workspace.ask(
            key="cross-space", space_id=other.space_id, parent_request_id=parent.request_id
        )


@pytest.mark.asyncio
async def test_reading_requests_never_writes(workspace: Workspace) -> None:
    memory = workspace.memory
    member_id = workspace.member.session_id
    overdue = await workspace.ask()
    connection = workspace.database._connection
    past = "2000-01-01T00:00:00.000000+00:00"
    connection.execute(
        "UPDATE collab_requests SET expires_at = ? WHERE id = ?", (past, overdue.request_id)
    )

    [listed] = await memory.list_requests("claude", member_id, "inbox")
    assert listed.status == "expired"
    assert (await _assembled_requests(memory, "claude", member_id)).open_request_count == 0
    assert await memory.inbox_summary("claude") == []
    stored = connection.execute(
        "SELECT status FROM collab_requests WHERE id = ?", (overdue.request_id,)
    ).fetchone()
    assert stored["status"] == "pending"
    assert connection.execute("SELECT COUNT(*) FROM collab_request_events").fetchone()[0] == 1


def test_populated_schema_v3_migrates_to_current(
    tmp_path: Path, strip_v6_schema: Callable[[sqlite3.Connection], None]
) -> None:
    data_dir = tmp_path / "v3-memory"
    initial = MemoryDatabase(data_dir)
    session = initial.register_session("codex", "Legacy", "legacy-registration")
    space = initial.create_space(
        "codex", session.session_id, "shared", "Kept", "kept-space", "kept-hash"
    )
    initial.close()

    connection = sqlite3.connect(data_dir / "context.sqlite3")
    for (trigger,) in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'activity_%'"
    ).fetchall():
        connection.execute(f"DROP TRIGGER {trigger}")
    connection.execute("DROP TABLE activity")
    for table in ("collab_request_creations", "collab_request_events", "collab_requests"):
        connection.execute(f"DROP TABLE {table}")
    strip_v6_schema(connection)
    connection.execute("PRAGMA user_version = 3")
    connection.commit()
    connection.close()

    migrated = MemoryDatabase(data_dir)
    try:
        assert migrated._connection.execute("PRAGMA user_version").fetchone()[0] == 6
        indexes = {
            row["name"]
            for row in migrated._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert {
            "collab_requests_by_target",
            "collab_requests_by_sender",
            "collab_requests_by_chain",
            "collab_requests_by_expiry",
            "collab_request_events_by_request",
        } <= indexes
        resumed = migrated.resume_session("codex", session.session_id)
        assert resumed.label == "Legacy"
        [kept] = [
            item for item in migrated.list_spaces("codex", session.session_id)
            if item.space_id == space.space_id
        ]
        assert kept.name == "Kept"
        assert migrated.inbox_counts("codex") == []
    finally:
        migrated.close()


def test_timestamps_compare_as_text() -> None:
    # Expiry and lease checks compare ISO timestamps as text; this holds only while every
    # timestamp is UTC with a fixed width.
    early = MemoryDatabase._now()
    later = MemoryDatabase._timestamp_after(1)
    assert early < later
    assert datetime.fromisoformat(early).utcoffset() is not None
