# Polygentic

Shared context server for multi-provider workflows.

An authenticated MCP context server for sharing persistent context between agent providers.

## Current milestone

The initial persistent-memory slice is implemented: authenticated logical sessions,
revisioned text records, local embeddings, hybrid retrieval, typed task checkpoints, and
bounded context assembly. The real embedding model has passed a local retrieval smoke test;
an automated MCP client recovered local state across a real server-process restart.
Exact-session shared/project spaces and SQLite backup/restore are also implemented.
Embedding model identity and safe database reindexing are supported; a real-model
reindex/restore CLI round-trip passed locally.
Codex and Claude CLI fresh-process logical-session recovery has passed with synthetic
records; automatic recovery instructions and production deployment still need validation. See the
[macOS LaunchAgent guide](docs/macos-launchd.md) for a local service template and its limits.

The user provisionally accepted Gate 0 for proceeding on 2026-11-16, with the
client-compatibility gaps documented below; this is not approval for public exposure or
production deployment.

The service binds to loopback by default. Do not expose it through Tailscale Funnel or any
other public endpoint until production deployment and exposure checks are complete. A
bearer token is a secret; configure clients to supply it as an authorization header and
never put it in a repository or agent-visible instructions.

## Supported platforms

The server and every command that works with the local database run on macOS, Linux and
Windows: `context-server`, `context-session-state`, `context-backup`, `context-restore`,
`context-reindex` and `context-evaluate-retrieval`. GitHub Actions runs the test suite,
`ruff check` and `mypy src tests` on all three operating systems: Python 3.12 and 3.13 on Linux
and Windows, and Python 3.12 on macOS, which is the version the deployment host runs. Only
one macOS runner is available to this repository at a time, so asking for two gets one of
them cancelled. The type check runs on every job because `mypy` resolves `sys.platform` for
the host it runs on, so a single-platform run leaves the other platforms' branches
unchecked.

Automated client setup for the hub is macOS-only. `context-setup` installs a launchd
LaunchAgent and refuses to run anywhere else; there is no systemd or Windows service
equivalent yet. `context-setup join`, which connects a client on another machine to a hub
(see [Other machines](#other-machines)), runs on all three. On
Linux and Windows, configure an MCP client against the running server by hand, using the
credentials procedure below.

Owner-only file permissions are enforced on macOS and Linux. Windows does not implement the
POSIX permission bits, so the checks that depend on them do not run there; confidentiality
on Windows rests on the account's own profile ACLs instead. Most of the tests that skip on
Windows skip for this reason, and some POSIX-only assertions sit inside tests that still
run, conditioned at the assertion itself -- so a passing Windows run is not a claim that
those modes were checked. `context_server.platform_support` keeps those branches in one place, so the rest of
the package never reaches for a POSIX-only attribute of `os` directly.

### The interpreter must be able to load SQLite extensions

Vector search is `sqlite-vec`, a loadable SQLite extension, so the Python running this
project must have been built with `--enable-loadable-sqlite-extensions`. Not every build
is: the Python preinstalled on GitHub's macOS runner images is not, and neither are some
other macOS builds. On such an interpreter the server refuses to start with a message
naming this cause. Check a candidate interpreter before installing against it:

```sh
python -c "import sqlite3; print(hasattr(sqlite3.connect(':memory:'), 'enable_load_extension'))"
```

`True` means it will work. `uv`'s managed interpreters have the support, which is why CI
pins `UV_PYTHON_PREFERENCE=only-managed` rather than using whatever Python a runner image
carries. This is worth checking on a deployment host before installing the LaunchAgent,
because `python3` on a Mac may resolve to a build without it.

## Local development

Requirements: Python 3.12 or 3.13, on macOS, Linux or Windows.

With `uv`, on any of the three:

```sh
uv sync --locked --extra dev
uv run pytest
uv run ruff check .
uv run mypy src tests
```

Without `uv`, on macOS or Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/mypy src tests
```

The equivalent on Windows PowerShell uses `.venv\Scripts\` in place of `.venv/bin/`.

The rest of this document spells paths as `.venv/bin/<command>`, which is the macOS and
Linux layout; read them as `.venv\Scripts\<command>` on Windows, or run the same command
through `uv run`.

If Python was installed by `uv`, add `~/.local/bin` to your `PATH` when needed.
`pyproject.toml` and `uv.lock` are the dependency sources of truth.
`requirements.txt` is a pinned export including development dependencies. After changing
dependencies, install `uv`, update the lock with `uv lock`, and regenerate the export:

```sh
uv export --locked --extra dev --no-emit-project --no-hashes --no-header \
  --format requirements-txt --output-file requirements.txt --quiet
```

Create a credentials JSON file outside the repository. The server stores only SHA-256
digests of high-entropy bearer tokens, not the bearer tokens themselves.

### macOS Codex CLI setup

With the project installed in `.venv` and Codex CLI available on `PATH`, run:

```sh
.venv/bin/context-setup codex --rotate
```

This configures Codex to retrieve its bearer token through a protected local helper,
creates the loopback-only macOS LaunchAgent, and starts it. The raw token stays in an
owner-only file under `~/.config/polygentic`; it is not printed or written to Codex's
configuration. Use `--rotate` when an existing server digest has no corresponding private
client token, as in a first setup after manual credential configuration. Later runs are
idempotent and should omit `--rotate`; rotating replaces the prior token. See the
[macOS LaunchAgent guide](docs/macos-launchd.md) for what the command installs.

### macOS Claude Code CLI setup

After Codex setup has installed the LaunchAgent, with Claude Code available on `PATH`, run:

```sh
.venv/bin/context-setup claude
```

This adds a user-scoped HTTP MCP server to Claude Code and uses a provider-specific token
through its local `headersHelper`. The token stays in the owner-only Polygentic config
directory, not in Claude's MCP configuration. The command restarts the existing
loopback-only LaunchAgent so it loads the Claude credential. The user-reported Claude Code
Desktop Code-tab round trip also succeeded with this local server. The hosted `claude.ai`
connector is separate and has not been verified with persistent access.

### macOS Copilot CLI setup

After the LaunchAgent is installed, with GitHub Copilot CLI available on `PATH`, run:

```sh
.venv/bin/context-setup copilot
```

This adds a user-scoped server to `~/.copilot/mcp-config.json` (or under `COPILOT_HOME`).
A local stdio adapter forwards MCP calls to the loopback HTTP service, reading a separate
Copilot token from the owner-only Polygentic configuration directory. The raw token is
never written to Copilot's MCP configuration or passed as a command argument. Existing
unrelated MCP entries are preserved; conflicting Polygentic entries are rejected.
This configures Copilot CLI, not VS Code Copilot or the cloud agent.

All three setup commands wait for an authenticated `whoami` response with the expected
provider after starting or restarting the service. They fail explicitly if readiness is
not reached within 30 seconds; launchd registration alone is not considered success.
The installed project and `.venv` must remain at their configured paths.

Copilot's own GitHub sign-in is separate from the local MCP credential. If needed, run
`copilot login --device-code` and complete the approval yourself. Classic GitHub PATs are
not supported by Copilot CLI. Local adapter authentication and forwarding have passed,
but an AI-driven Copilot CLI round trip is blocked until a supported sign-in is available.

For manual local testing or another MCP client, use the lower-level credentials procedure
below. Do not put the bearer token in an agent-visible file or paste it into chat.

### Windows PowerShell

For local testing, generate a token and digest without writing the token to disk:

```powershell
$token = python -c "import secrets; print(secrets.token_urlsafe(32))"
$digest = python -c "import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest())" $token
```

Set `CONTEXT_SERVER_CREDENTIALS_FILE` to the file path, then run:

```powershell
$env:CONTEXT_SERVER_CREDENTIALS_FILE = "C:\secure\context-server-credentials.json"
uv run context-server
```

### Credentials file

For manual setup, generate a high-entropy token and store only its SHA-256 digest in the
server credentials file. The automated Codex setup above manages both sides of this
credential exchange for you.

Create a JSON file such as:

```json
{
  "version": 1,
  "credentials": [
    {
      "provider": "codex",
      "token_sha256": "REPLACE_WITH_THE_DIGEST"
    }
  ]
}
```

On macOS, restrict the file to the service account (`chmod 600 <file>`). The production
deployment must use OS-protected configuration and a private persistent path. The file
contains verifier material and should still be kept private. Do not commit it.

Configure an MCP client for Streamable HTTP at `http://127.0.0.1:8000/mcp`, with the
header `Authorization: Bearer <token>`. HTTP requests are limited to 1 MiB and the
process accepts at most 600 requests per minute. These application-level limits are not
a substitute for upstream DDoS protection. Configure `CONTEXT_SERVER_ALLOWED_HOSTS` and
`CONTEXT_SERVER_ALLOWED_ORIGINS` explicitly when testing a different local host/origin.
Origins are denied by default when supplied; native MCP clients that do not send an Origin
header are unaffected. The HTTP host must always match the configured host allowlist.

The server refuses to start without configured provider credentials. `whoami` returns the
provider bound to the verified credential; callers cannot select a provider through tool
arguments. `echo` accepts at most 2,048 characters.

## Persistent memory (Milestone 1 in progress)

The MCP tools include `register_session`, `list_sessions`, `list_registered_sessions`,
`resume_session`, `create_space`, `list_spaces`, `get_space`, `invite_session`,
`list_invitations`, `accept_invitation`, `revoke_membership`, `leave_space`,
`archive_space`, `put_context`, `get_context`, `search_context`, `supersede_context`,
`put_checkpoint`, `assemble_context`, and the collaboration-request tools described
[below](#collaboration-requests), in addition to `whoami` and `echo`. Records are
typed as notes, decisions, constraints, findings, unresolved items, lessons, checkpoints,
or handoffs. Context writes and space creation use idempotency keys, and record updates use
revision checks. Retrieval supports keyword, semantic, or hybrid search, with hybrid as the
default. Supersession is explicit and same-space only; default searches hide superseded
records, while history can be requested explicitly. Checkpoint heads are revisioned per
logical session and task, and context assembly returns the exact checkpoint with bounded
supporting evidence.
See the [client session workflow](docs/client-workflow.md) for local state management,
recovery, and checkpoint guidance.

SQLite stores records, FTS5 indexes, and sqlite-vec vectors locally. The first memory write
or semantic/hybrid search initializes FastEmbed and may download `BAAI/bge-small-en-v1.5`;
afterward inference is local. Defaults use the operating system's Polygentic application
data/cache directories. Override them with `CONTEXT_SERVER_DATA_DIR` and
`CONTEXT_SERVER_MODEL_CACHE_DIR`; select a 384-dimensional model with
`CONTEXT_SERVER_EMBEDDING_MODEL` (default `BAAI/bge-small-en-v1.5`). Stored chunk vectors
record their model identity, and the server refuses to start if the configured model does
not match existing vectors.

To change models, stop all server processes, build a validated reindexed database file with
`context-reindex /path/to/reindexed.sqlite3 --model-name MODEL_ID` (replace `MODEL_ID` with
the target model name), update
`CONTEXT_SERVER_EMBEDDING_MODEL` in the server configuration, then install the reindexed
database with `context-restore /path/to/reindexed.sqlite3 --overwrite` (add `--data-dir`
when using a non-default directory). Reindexing never edits the live database; restore
atomically replaces it after validation. The reindex command accepts `--data-dir` and
`--model-cache-dir` for non-default paths, and its output is owner-only. The target model
must also produce 384-dimensional vectors. Data and model caches are intended to remain
private to the service account. Retrieved context is still sent to the connected provider
when used; local embeddings do not mean retrieved text stays on the Mac.

Create an owner-only, SQLite-consistent backup with `context-backup /path/to/backup.sqlite3`.
The command uses the configured `CONTEXT_SERVER_DATA_DIR` (or the default application data
directory); pass `--data-dir` to select another database. Existing backups are not replaced
unless `--overwrite` is specified. Restore with
`context-restore /path/to/backup.sqlite3 [--data-dir /path/to/data] --overwrite` when the
destination database already exists. Stop all server processes before restoring. Restore
validates and stages the backup before replacing the database. These commands cover the
SQLite memory database only, not credentials, OAuth state, or the model cache.

Authenticated providers can read all provider and session spaces. A provider can write its
own provider space, and a session can write its own session space. Project and ad-hoc
shared spaces are visible only to their owner and exact accepted member sessions; sharing a
provider credential does not grant a sibling session membership. Space owners invite
registered session IDs, and the invited session must accept. Only the owner can manage
membership or archive the space; owners cannot leave their own spaces. Revocation and
archiving immediately remove access from future reads, searches, and writes while retaining
stored records. An ad-hoc shared space may reference a project, but the link does not
inherit project membership or access.

Session IDs are server-generated and bound to a provider and a machine (see
[Other machines](#other-machines)). Clients sharing one credential, which means the same
provider on the same machine, can claim one another's sessions; logical sessions are not a
strict security boundary within one machine and provider. A credential from another machine
cannot act as them. `list_registered_sessions` exposes only session IDs, provider names and
machine names to support exact-session invitations. Supersession is limited
to records in the same space. Record tombstones are not implemented.

### Collaboration requests

One session can ask another for help with a collaboration request: a question, review, task,
or handoff addressed to one exact session in a shared space. Both sessions must be accepted
members, so the space membership rules above are the authorization rule. The space owner can
send a request to a non-member with `invite=true`, which also creates the space invitation.
Until the target accepts it, the target sees only who sent the request, from which space, and
when: the title, body and linked records stay hidden, and `assemble_context` and the prompt
hook only count such requests. The target can decline one without joining. Removing a session
from a space (revoke or leave) cancels the open requests it sent or received there, archiving
a space cancels all of its open requests, and a session that is no longer a member stops
seeing the content of that space's requests, replays included.

The tools are `request_collaboration`, `list_requests`, `get_request`, `claim_request`,
`respond_to_request`, `cancel_request`, `get_collaboration_setup`, and `inbox_summary`. A
request is pending until it is completed or declined by its target, cancelled by its sender,
or expired (7 days by default, at most 30). Claiming is optional: `claim_request` takes a
lease (30 minutes by default, never past the request's own expiry) that tells the sender work
has begun, and the request returns to pending when the lease lapses. A completed request's answer is stored as an
ordinary context record in the same space, with the request ID in its metadata, so it is
searchable like any other record. `assemble_context` now returns a `requests` block listing
open requests addressed to the session and answers to requests it sent that it has not yet
read, so a session that already follows the checkpoint protocol sees new requests at its next
task without new instructions. That block lists at most 10 requests of each kind as summaries
without bodies, and it is not counted against `max_chars`. The server's MCP instructions, which clients receive on
connect, describe this protocol, and `get_collaboration_setup` returns a session's spaces,
pending invitations, requests and the next calls to make.

Limits are enforced by the server: request creation is idempotent and an identical open
request is refused. A session can have at most 50 open requests sent, 50 open requests
received from spaces it has joined, and, kept separately so a flood of invitations cannot
crowd out its collaborators, 20 open requests that arrive with an invitation. One sender can
have at most 5 open requests to the same target. A chain of follow-ups stops after 3 hops; the
limit counts only requests that name their `parent_request_id` in the same space, so it slows
an accidental loop rather than preventing a deliberate one. Request bodies are capped at 32
KiB and can link up to 20 active records from the same space.

Known limit: the existing session model applies to requests too. Any client holding a
credential can act as any session of that provider on that machine, so it can read, claim,
answer or cancel requests addressed to or sent by them. Requests stop sessions from different
providers or different machines, and sessions outside a space, from reading each other's
requests; they do not separate sessions that share one credential.

Nothing wakes a session yet. A request's `wake` value (`none`, `if_idle`, or `now`) is
recorded for a later local dispatcher; today the target sees a request only at its next
`assemble_context`, `get_collaboration_setup`, or prompt hook. For a client that runs prompt
hooks, `context-inbox --provider claude` (or `codex`, `copilot`) prints a one-line notice
when any of that provider's sessions has an open request, a request waiting behind an
invitation, or an unread answer, and prints nothing otherwise. It also prints nothing and
exits 0 on any failure, such as an unreachable server or an older server without
`inbox_summary`, so it never blocks a prompt; `--strict` reports the error and exits 1
instead. See the
[client session workflow](docs/client-workflow.md#collaboration-requests) for installing it
as a Claude Code hook.

### Other machines

Agents on other machines can reach the server through a second loopback port that only a
private-network proxy forwards to, such as Tailscale Serve on the hub. The server still binds
only to loopback. The remote port is off unless both of these are set:

```sh
CONTEXT_SERVER_REMOTE_PORT=8001
CONTEXT_SERVER_REMOTE_ALLOWED_HOSTS=hub-name.your-tailnet.ts.net
```

A request is remote when it arrives on that port. The server reads the port from the
listening socket, never from a header. On the remote port the `Host` must be one of the
remote hosts, a request with an `Origin` header is refused, and only `/mcp` and `/enroll` are
served: the control center, OAuth and discovery routes answer 404. Remote requests share a
budget of 300 a minute that does not count against the hub's own 600.

The remote port accepts only machine credentials, and the hub's port accepts only the
credential file's tokens (and local GitHub OAuth), so a hub token copied to another machine
opens nothing from there. A machine credential belongs to one machine and one provider. Only
its SHA-256 digest is stored, in the database, and it is checked on every call, so revoking
takes effect at once without a restart. Manage machines on the hub, as the account the
server runs as:

```sh
.venv/bin/context-machine add windows-pc --provider claude   # prints a one-time code
.venv/bin/context-machine rotate windows-pc --provider claude
.venv/bin/context-machine revoke windows-pc
.venv/bin/context-machine list
```

A code works once, expires after 15 minutes by default (`--minutes`, 1 to 1440), and is
exchanged on the other machine for its token with `POST /enroll` and a JSON body
`{"code": "..."}`. A newer code for the same machine and provider ends the older unused one.
`rotate` keeps the current token working until the new code is used. Ten failed redemptions
within ten minutes close enrollment for the rest of that window. `revoke` stops all of the
machine's tokens and unused codes, cancels open requests sent by or to its sessions and
pending invitations to or from them, and stops anyone inviting or sending requests to those
sessions again; the sessions and their records stay, and the name cannot be added again. Every
request is checked, so a client that is already connected is refused at its next call; an
event stream it already holds stays open until it closes but carries no new calls. The hub itself is the
machine `local`, and sessions from before machines existed belong to it.

Every session belongs to the machine whose credential registered it, and every tool that
takes a `session_id` checks the provider and the machine. `whoami` returns both. Sessions on
different machines work together through shared spaces and requests, exactly as sessions of
different providers do. Provider spaces and session spaces stay readable by every
authenticated caller, remote machines included, as they are for every provider today. A
provider space is shared by that provider's sessions on every machine, so only the hub's own
sessions can write to it or supersede records in it; other machines write to their session
spaces and to shared spaces.

On the other machine, with this project installed and the machine on the same private
network as the hub, connect Claude Code or Codex (`.venv\Scripts\` in place of `.venv/bin/`
on Windows). `join` asks for the code, which keeps it out of shell history and the process
list; `--code` also works for scripts:

```sh
.venv/bin/context-setup join claude --server https://hub-name.your-tailnet.ts.net
.venv/bin/context-setup join codex --server https://hub-name.your-tailnet.ts.net
```

`join` works on macOS, Linux and Windows and starts no service. It checks the client's
configuration and the helper first, so a conflicting `polygentic` entry is reported before the
code is spent. It then redeems the code, writes the token to
`~/.config/polygentic/remote-token-<provider>` (owner-only on macOS and Linux; on Windows the
profile's ACLs protect it) and the hub's address to `remote-server.json`, checks that `whoami`
answers with this provider and machine, and adds a user-scoped `polygentic` server pointing at
`https://<hub>/mcp`. The client gets the token from `context-remote-auth-headers`, so it never
appears in the client's configuration. If anything fails after the code is spent, or the code
was for the other client, the token is kept: run the same command again, and `join` finishes
with the saved token instead of asking for a code. The hub's address must be HTTPS; a machine
joins one hub. Each provider needs its own code.

On Windows, Claude Code runs the header helper through `cmd.exe`, so `join` refuses to set it
up from a folder whose path contains `"`, `%`, `!`, `` ` `` or `$`; install the project
somewhere else in that case. See the
[cross-machine design](https://claude.ai/artifact/HFxX331euHwnCGoZPU7mXm) for the Tailscale
side. Do not forward the remote port with Tailscale Funnel or any other public route.

### Control center (watch-only)

The server also serves a read-only live view at `http://127.0.0.1:8000/ui`. Each session is
a small pixel avatar in a room for each project or shared space it has joined; avatars walk
between rooms as they claim and answer collaboration requests, and a feed and timeline list
what happened. The timeline can pause, step back through history and return to live. Nothing
on the page changes server state yet.

The page needs its own operator credential, which is separate from every agent token: an
agent token never opens it, and the operator token is refused on `/mcp`. Create it once,
then restart the server so it loads the new digest:

```sh
.venv/bin/context-operator-token
launchctl kickstart -k "gui/$(id -u)/com.polygentic.context-server"
```

This adds an `"operator": {"token_sha256": ...}` entry to `credentials.json`, keeps the
provider entries, and writes the token to `~/.config/polygentic/operator-token` (mode
0600). Paste that token on the sign-in page. `--rotate` replaces it; after the restart every
open page is signed out. Without an operator entry the page only says that the control
center is off. Re-running a provider's `context-setup` keeps the operator entry.

The same view is available from a terminal with `context-operator`, which reads the
operator token file itself, signs in to the control center like the page does, and signs
out when it finishes:

```sh
.venv/bin/context-operator status              # counts and the latest activity ID
.venv/bin/context-operator sessions            # every registered session
.venv/bin/context-operator spaces --all        # shared and project spaces, archived too
.venv/bin/context-operator space SPACE_ID      # members, recent records, checkpoint, requests
.venv/bin/context-operator requests --all      # open requests, plus recently closed ones
.venv/bin/context-operator request REQUEST_ID  # one request in full
.venv/bin/context-operator feed --limit 50     # recent activity, oldest first
.venv/bin/context-operator tail                # follow the activity log live; Ctrl-C stops
```

`space` accepts a unique ID prefix. `tail --after ID` replays from that activity ID first,
and `--count N` or `--timeout SECONDS` end it for scripts. `--json` prints the raw JSON of
any command. Like the page, it is read-only and never marks a request as seen. It sends the
token only to a loopback URL (`--url`, default `http://127.0.0.1:8000`) and reads it from
`--token-file` (default `~/.config/polygentic/operator-token`), which must be owner-only.

The control center answers only on a loopback host name and from a loopback client. Any
other host name is refused (403 from the host allowlist, or 404 if that name is allowed for
`/mcp`). Sign-in sets an HttpOnly, SameSite=Strict cookie scoped to `/ui` (12 hours idle, 7
days at most, held in memory, so a restart signs out). The live stream does not count as
use, so an unattended tab signs out after 12 hours. Sign-out needs a CSRF header, and the page
runs under a strict Content-Security-Policy with no inline script. Live updates arrive over
server-sent events at `/ui/events`, which resume from the last event ID after a reconnect;
at most 8 streams are open at once, and they end promptly when the server shuts down.

The operator token keeps agent tokens out of the control center, but it does not protect
against a local agent: agents run as the same OS user and can read
`~/.config/polygentic/` directly. Cookies also ignore the port, so another local web server
on `localhost` receives the cookie for paths under `/ui`; the page is read-only and checks
Origin, but avoid signing in while running untrusted local web servers.

The view reads an append-only `activity` table added in schema version 5. Database triggers
write a row in the same transaction as each session registration or resume, membership
event, record write or status change, and request event, and the migration backfills it
from those tables. Reads (`get_context`, `search_context`, `assemble_context`) are logged at
most once per session and kind every 10 seconds, and name a space only when the session is a
member of it. Expiry and lease release are recorded when the server next sweeps requests
(on a later request change), so those rows carry the sweep time and can arrive late. Each
record revision gets a row, but only a record's first revision adds to a room's count.
Checkpoints are written to a session's private space, so a room shows the latest checkpoint
by any of its members. Rows older than 30 days are pruned when the server starts. The
operator sees the full content of every space and request; nothing it opens marks a request
as seen.

### Retrieval evaluation

Run the local synthetic retrieval benchmark with:

```sh
.venv/bin/context-evaluate-retrieval
```

The versioned fixture contains 40 records and 24 labeled questions covering exact
identifiers, paraphrased decisions, active conflicts, and current-versus-superseded
history. The JSON report includes per-question evidence spans and ranks, scores, statuses,
latency, response budgets, and question-level misses separately from threshold failures.
The command exits nonzero when a frozen threshold fails. It uses the local embedding model
and may download `BAAI/bge-small-en-v1.5` on its first run. This synthetic benchmark is a
regression signal, not a substitute for evaluation with representative project data.

### Local GitHub OAuth spike

The optional OAuth mode binds an OAuth login for the configured GitHub account to the
`claude` provider by default, while existing bearer credentials continue to work. The
administrator can select another provider at startup with
`CONTEXT_SERVER_GITHUB_PROVIDER`. This binding applies to every OAuth login in that
server instance; the caller cannot select its own provider. FastMCP stores OAuth state
and tokens in its encrypted file-backed store by default. A synthetic OAuth registration
and consent transaction survived an actual loopback server-process restart using a
temporary data home; production state-path and key recovery remain unverified. This test
setup is not approved for persistent public exposure or production deployment.

Create a GitHub OAuth app with callback `http://localhost:8000/auth/callback`, and store
its client secret in an owner-only file outside the repository. With the bearer
credentials file configured as above, start the local server with:

```sh
CONTEXT_SERVER_CREDENTIALS_FILE=/path/to/private/credentials.json \
CONTEXT_SERVER_GITHUB_CLIENT_ID=YOUR_CLIENT_ID \
CONTEXT_SERVER_GITHUB_CLIENT_SECRET_FILE=/path/to/private/github-oauth-secret \
CONTEXT_SERVER_GITHUB_ADMIN_USER_ID="$(gh api user --jq .id)" \
CONTEXT_SERVER_ALLOWED_ORIGINS=http://localhost:8000 \
.venv/bin/context-server
```

The GitHub CLI account used for the administrator ID must be the approved account.
Access logging is disabled in this mode to avoid logging OAuth callback codes.
For hosted-connector compatibility preparation, `CONTEXT_SERVER_OAUTH_BASE_URL` can
set the HTTPS origin used in OAuth metadata and enable Claude's exact hosted callback
URI (`https://claude.ai/api/mcp/auth_callback`). This setting does not expose the server;
the process still binds to loopback. When using an external HTTPS origin, the GitHub OAuth
app callback must be changed to that origin's `/auth/callback`. A single Claude.ai hosted
connector test over temporary Funnel HTTPS passed; the temporary server and route were
stopped afterward. Persistent public access and production deployment remain unverified.
The advertised OAuth revocation endpoint immediately invalidates the local MCP token
mapping. Revoking the GitHub OAuth app grant itself remains a separate action in GitHub.

## Gate 0 status

The suite covers the memory service, configuration, and MCP cross-provider workflows. The
CI matrix described under [Supported platforms](#supported-platforms) is what establishes
the three-platform result: every pull request, and every push to `main`, runs the full
suite, `ruff check` and `mypy src tests` on Linux, macOS and Windows, and the `ci-complete` check
passes only when every job in the matrix did. Some tests skip on Windows: most assert POSIX
permission bits, one asserts quoting for a POSIX shell, and the symbolic-link ones run only
where the account is allowed to create a symlink. Test counts are not quoted here because they go stale on the next
commit that adds one; `ci-complete` on the pull request is the live answer.

A local server process has completed synthetic
authenticated MCP round trips with Codex, Claude, and Copilot provider credentials.
Missing/invalid credentials and unexpected Host/Origin headers were rejected. The real
FastEmbed model loaded locally and returned 384-dimensional embeddings; a real-model hybrid
retrieval smoke test returned the expected record.

FastMCP was upgraded from 2.14.7 to 3.4.11, which includes the fix for
[GHSA-rww4-4w9c-7733](https://github.com/advisories/GHSA-rww4-4w9c-7733).
A regression test checks that an OAuth callback from a different browser is rejected
before the upstream token exchange. This upgrade alone does not establish that the
service is ready for public exposure.

A local FastMCP client completed GitHub OAuth and called `whoami` and `echo` with the
configured administrator account on FastMCP 3.4.11. This is not a test of the hosted
connector.

| Client | Local Streamable HTTP result | Authentication |
|---|---|---|
| Codex CLI 0.169.0 | Actual CLI wrote a synthetic note, read Claude's reply exactly, and recovered its logical session in a fresh CLI process; direct MCP restart and temporary backup/restore passed | Private token file via `http_headers_helper` |
| Codex in ChatGPT app | User confirms Polygentic is listed; app-originated tool call not tested | Shared Codex MCP config and local helper |
| Claude Code CLI 2.1.311 | Actual CLI read Codex's synthetic note exactly, wrote a reply, and recovered its logical session in a fresh CLI process; direct MCP restart and temporary backup/restore passed | Private token file via `headersHelper` |
| Claude Code Desktop Code tab | User-reported `register_session`, `create_space`, `put_context`, hybrid `search_context`, and exact `get_context` round trip succeeded | User-scoped local HTTP MCP server via `headersHelper` |
| VS Code Copilot | Discovered and called `whoami` and `echo`; `whoami` returned `copilot` on FastMCP 3.4.11 | Temporary bearer header in owner-only workspace MCP config |
| GitHub Copilot CLI | User-scoped stdio adapter passed authenticated `whoami` and `echo`; AI-driven CLI test blocked by missing supported GitHub sign-in | Private token file read by `context-copilot-proxy`, forwarding to loopback HTTP |
| Claude.ai hosted connector | Prior temporary Funnel test succeeded; current hosted route returns HTTP 502 while the route is stopped | GitHub OAuth through a temporary Tailscale Funnel route |
| GitHub Copilot cloud agent | Deferred; not tested because the account is on Copilot Free | Not verified |

The earlier client compatibility tests used isolated synthetic data and temporary
credentials. The Codex and Claude checks used dedicated test records in the local
production database, and the reported Claude Code Desktop check added the `roundtrip-test`
space and note; these test records remain there. The tools advertise read-only annotations;
those hints are not an authorization boundary.

On 2026-11-17, actual Codex and Claude CLI processes completed a bidirectional synthetic
handoff with exact content and metadata checks. Separate fresh CLI processes discovered
their unique test-session labels with `list_sessions`, resumed those existing sessions,
and recovered the opposite provider's note without being supplied session IDs or creating
replacement sessions. These checks used default session spaces, which are provider-readable,
not private shared-space membership. The two synthetic sessions and notes remain in the
local database. Recovery was explicitly prompted; automatic conversation-start recovery
has not been verified. No desktop UI was controlled.

The Claude hosted-connector test used synthetic echo text and a temporary Funnel route.
The route was reset and the server stopped after the test; no public server is currently
exposed. On 2026-11-16, the user accepted Gate 0 provisionally for continued development.
This records a scope decision, not a pass for the unverified hosted Claude.ai connector or
deferred GitHub Copilot cloud agent. The local LaunchAgent is installed and running; an explicit
restart and temporary backup/restore were verified, but reboot/sleep-wake behavior, routine
backup scheduling, and key recovery remain unverified. Upstream GitHub grant revocation
and persistent external operation also remain unverified. The local process-restart checks
stopped before OAuth approval or any upstream GitHub request. Request-size and process-wide
rate limits are implemented, but they are not a substitute for upstream DDoS protection.
Do not enable persistent public access until the remaining deployment checks pass.
