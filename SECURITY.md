# Security Policy

This prototype is not production security infrastructure. Run it on a trusted
interface, keep remote egress disabled unless intentionally configured, and do
not enable debug logging for sensitive traffic.

Please report suspected vulnerabilities privately through the repository's
GitHub security contact or by opening a minimal issue that does not include
secrets or exploit payloads. Do not include raw prompts, API keys, private
paths, or customer data in reports.

The default audit surface records route metadata only. It is still the
operator's responsibility to protect process logs, upstream credentials, and
the local inference server.
