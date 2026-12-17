# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.5.x   | ✅ Experimental preview — security issues accepted |

## Reporting a Vulnerability

**Do not open a public issue.** Email the maintainer directly.

If you discover a security vulnerability:

1. Describe the issue with steps to reproduce.
2. Include affected versions.
3. If applicable, note whether the issue could expose provider credentials, job output, or environment variables.

You will receive an acknowledgment within 72 hours and a timeline for resolution.

## Credential Safety

Local audit logs under `telemetry/` contain full MCP requests and responses.
Job artifacts can contain prompts, commands, paths and provider output.
Keep secrets out of prompts and review logs before sharing them. Redaction
of known patterns in tool labels cannot guarantee that all secrets are removed.

Keep the state directory private to a trusted user. Clients can request
cross-session access with `client_session_id="*"`, including permission
decisions and stops. Use separate OS accounts and state roots for clients
that must remain isolated.

If you believe credentials have leaked through Agent Crossbar output:

1. Rotate the affected credentials immediately.
2. Report the leak path via the vulnerability process above.

## Supply Chain

- PyPI releases use [trusted publishing](https://docs.pypi.org/trusted-publishers/).
- npm releases follow only after PyPI install smoke passes.
- The [security workflow](.github/workflows/security.yml) runs secret scanning, dependency and artifact audits, and CodeQL on pushes and pull requests to main and on a weekly schedule.
- The [release workflow](.github/workflows/release.yml) verifies signed tags and checks Python and npm versions against the tag.
